import torch
import torch.nn as nn
import numpy as np
from einops.layers.torch import Rearrange
from loss import ClipLoss

# 原 ImprovedEEGFrequencyAttention 重命名为 CoOccurrenceBlock
# 对应 NCT-C (Co-occurrence) 的核心模块
class CoOccurrenceBlock(nn.Module):
    def __init__(self, embed_dim, num_heads=2, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        
        self.multihead_attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # 原 freq_position_encoding 改为 learnable_tok_pos
        # 因为这是针对 token 共现的特定位置编码，而非显式频率
        self.learnable_tok_pos = nn.Parameter(
            torch.randn(1, 100, embed_dim) * 0.02  
        )
        
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Dropout(dropout)
        )
        
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        
    def forward(self, x, return_attention=False):  
        seq_len = x.shape[1]
        
        # 动态截取或插值位置编码
        if seq_len <= self.learnable_tok_pos.shape[1]:
            pos_encoding = self.learnable_tok_pos[:, :seq_len, :]
        else:
            # 简单的重复或扩展逻辑，视具体需求而定
            pos_encoding = self.learnable_tok_pos.repeat(1, seq_len // self.learnable_tok_pos.shape[1] + 1, 1)[:, :seq_len, :]

        # 加上位置编码 (Co-occurrence Prior)
        x = x + pos_encoding
        
        attn_out, attn_weights = self.multihead_attention(
            x, x, x, need_weights=return_attention, average_attn_weights=False
        )
        x = self.norm1(x + attn_out)
        
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)
        
        if return_attention:
            return x, attn_weights
        else:
            return x

# 提取基类，包含公共的 patch embedding 和 projection (CLIP对齐头)
class NCT_Base(nn.Module):
    def __init__(self, config, input_shape=(63, 250), d_model=1024, num_subjects=10):
        super().__init__()
        self.config = config
        n_channels, seq_length = input_shape
        
        # Subject Embedding
        self.subject_embedding = nn.Embedding(num_subjects, d_model)
        
        # Patch Embedding
        self.patch_embedding = self._build_strong_patch_embedding(self.config.emb_size)
        
        # Projection Head (Mapping to Joint Space)
        self.flatten = nn.Flatten()
        # 这里 flat_dim 取决于 patch embedding 的输出尺寸，假设和原来一样是 emb_size * 50
        # 实际代码中可能需要根据 patch 输出动态计算，维持原逻辑不变
        flat_dim = self.config.emb_size * 50 
        
        self.projection = nn.Sequential(
            nn.Linear(flat_dim, d_model * 2),
            nn.LayerNorm(d_model * 2), nn.GELU(), nn.Dropout(self.config.dropout),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(self.config.dropout * 0.5),
            nn.Linear(d_model, d_model), nn.LayerNorm(d_model)
        )
        
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.loss_func = ClipLoss()

    def _build_strong_patch_embedding(self, emb_size):
        return nn.Sequential(
            nn.Conv2d(1, 32, (1, 25), stride=(1, 1), padding=(0, 12)),
            nn.BatchNorm2d(32), nn.ELU(), nn.AvgPool2d((1, 5), (1, 5)),
            nn.Conv2d(32, 64, (63, 1), stride=(1, 1)),
            nn.BatchNorm2d(64), nn.ELU(), nn.Dropout(0.3),
            nn.Conv2d(64, emb_size, (1, 1)), nn.BatchNorm2d(emb_size), nn.ELU(),
            Rearrange('b e (h) (w) -> b (h w) e')
        )

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d)):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(module, (nn.LayerNorm, nn.BatchNorm2d)):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

    def forward_features(self, x):
        raise NotImplementedError

    def forward(self, x, subject_ids=None, return_dict=False, return_attention=False):
        if len(x.shape) == 4:
            x = x.squeeze(1) # [B, 1, C, T] -> [B, C, T]
        
        # [B, C, T] -> [B, 1, C, T] for Conv2d input
        x = x.unsqueeze(1)
        
        # Patch Embed
        x = self.patch_embedding(x) # [B, L, D]

        # Process features (implemented by subclasses)
        x = self.forward_features(x)
        
        # Flatten and Project
        x = self.flatten(x)
        x = self.projection(x)
        
        # Add Subject Embedding if needed (Projected space or Feature space?)
        # 原逻辑看似是在 encoder 内部甚至 embedding 层加，这里直接加在输出前，或者保持原样。
        # 原 efficient_encoder.py 中 subject_embedding 基本未被显式使用或逻辑被省略，这里恢复简单加法
        if subject_ids is not None and self.config.use_subject_embedding:
             subj_emb = self.subject_embedding(subject_ids)
             x = x + subj_emb
             
        # Normalization
        x = x / x.norm(dim=-1, keepdim=True)
        
        return x

# NCT-S: Sequential (Original Temporal Stream)
class NCT_S(NCT_Base):
    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        
        # 使用标准的 Transformer Encoder 处理序列依赖
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.config.emb_size, 
            nhead=self.config.num_heads, 
            dropout=self.config.dropout,
            batch_first=True
        )
        self.sequential_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2) # 假设2层或从config读取
        
        self._init_weights()

    def forward_features(self, x):
        # x: [B, Seq_len, Emb_size]
        x = self.sequential_encoder(x)
        return x

# NCT-C: Co-occurrence (Original Frequency Stream)
class NCT_C(NCT_Base):
    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        
        # 使用 CoOccurrenceBlock 处理共现特征
        self.co_occurrence_encoder = CoOccurrenceBlock(
            embed_dim=self.config.emb_size,
            num_heads=self.config.num_heads,
            dropout=self.config.dropout
        )
        
        self._init_weights()
        
    def forward_features(self, x):
        # x: [B, Seq_len, Emb_size]
        x = self.co_occurrence_encoder(x)
        return x

