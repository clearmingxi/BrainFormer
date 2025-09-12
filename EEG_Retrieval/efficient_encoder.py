import torch
import torch.nn as nn
import torch.nn.functional as F
from einops.layers.torch import Rearrange
import math
import numpy as np
from loss import ClipLoss

class ImprovedEEGFrequencyAttention(nn.Module):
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
        
        self.freq_position_encoding = nn.Parameter(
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
        
        if seq_len <= self.freq_position_encoding.shape[1]:
            pos_encoding = self.freq_position_encoding[:, :seq_len, :]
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

class EnhancedFeatureFusion(nn.Module):
    def __init__(self, embed_dim, num_features=2):
        super().__init__()
        self.num_features = num_features
        self.embed_dim = embed_dim
        
        self.gate = nn.Sequential(
            nn.Linear(embed_dim * num_features, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, num_features),
            nn.Sigmoid() 
        )
        
        self.interaction = nn.Sequential(
            nn.Linear(embed_dim * num_features, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(0.1)
        )
        
        self.residual_weight = nn.Parameter(torch.tensor(0.1))
        
    def forward(self, feature_list):
        batch_size, seq_len, embed_dim = feature_list[0].shape
        
        concat_features = torch.cat(feature_list, dim=-1)  # [B, S, D*N]
        
        global_features = concat_features.mean(dim=1)  # [B, D*N]
        
        gate_weights = self.gate(global_features)  # [B, N]
        
        weighted_features = []
        for i, feat in enumerate(feature_list):
            weight = gate_weights[:, i].unsqueeze(1).unsqueeze(-1)
            weighted_features.append(feat * weight)
        
        basic_fused = sum(weighted_features) / len(weighted_features)
        
        interaction_out = self.interaction(concat_features.mean(dim=1))  # [B, D]
        interaction_out = interaction_out.unsqueeze(1).expand(-1, seq_len, -1)  # [B, S, D]
        
        final_output = basic_fused + self.residual_weight * interaction_out
        
        return final_output

class EfficientEEGEncoderV2(nn.Module):

    def __init__(self, 
                 config,  
                 input_shape=(63, 250),
                 d_model=1024,
                 num_subjects=10):
        super().__init__()
        
        self.config = config
        n_channels, seq_length = input_shape
        
        self.subject_embedding = nn.Embedding(num_subjects, d_model)
        
        self.patch_embedding = self._build_strong_patch_embedding(self.config.emb_size)
        
        if self.config.use_temporal_stream:
            self.max_temporal_tokens = 512
            
            self.temporal_pos_encoding = nn.Parameter(
                torch.randn(1, self.max_temporal_tokens, self.config.emb_size) * 0.02
            )
            
            self.pos_scale = nn.Parameter(torch.tensor(1.0))
            
            self.temporal_layers = nn.ModuleList([
                nn.TransformerEncoderLayer(
                    d_model=self.config.emb_size,
                    nhead=4,
                    dim_feedforward=self.config.emb_size * 2,
                    dropout=self.config.dropout * 0.5,
                    batch_first=True
                ) for _ in range(2)
            ])
        
        if self.config.use_frequency_stream:
            self.frequency_attention = ImprovedEEGFrequencyAttention(
                self.config.emb_size, num_heads=self.config.num_heads, dropout=self.config.dropout * 0.5
            )
        
        num_fusion_features = int(self.config.use_temporal_stream) + int(self.config.use_frequency_stream)
        
        if self.config.use_fusion_module and num_fusion_features > 1:
            self.feature_fusion = EnhancedFeatureFusion(self.config.emb_size, num_features=num_fusion_features)
        
        self.flatten = nn.Flatten()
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
        self._init_weights()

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
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=1.0)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(module, nn.LayerNorm):
                nn.init.constant_(module.bias, 0)
                nn.init.constant_(module.weight, 1.0)

    def forward(self, x, subject_ids=None, return_dict=False, return_attention=False):
        if len(x.shape) == 4:
            x = x.mean(dim=1) if x.shape[1] > 1 else x.squeeze(1)
        x = x.unsqueeze(1)
        patch_embeds = self.patch_embedding(x)

        features_to_fuse = []
        attn_dict = {}
        temporal_attns = []
        frequency_attn = None

        if self.config.use_temporal_stream:
            S = patch_embeds.size(1)
            pos = self.temporal_pos_encoding[:, :S, :]
            
            temporal_feat = patch_embeds + self.pos_scale * pos
            
            for layer in self.temporal_layers:
                temporal_feat = layer(temporal_feat)
            
            features_to_fuse.append(temporal_feat)

        if self.config.use_frequency_stream:
            if return_attention:
                frequency_feat, frequency_attn = self.frequency_attention(patch_embeds, return_attention=True)
            else:
                frequency_feat = self.frequency_attention(patch_embeds, return_attention=False)
            features_to_fuse.append(frequency_feat)
            if return_attention:
                attn_dict["frequency_stream_attn"] = frequency_attn

        if len(features_to_fuse) == 0:
            final_features = patch_embeds
        elif len(features_to_fuse) == 1:
            final_features = features_to_fuse[0]
        else:
            if self.config.use_fusion_module and hasattr(self, 'feature_fusion'):
                final_features = self.feature_fusion(features_to_fuse)
            elif self.config.fusion_type == 'add':
                final_features = torch.stack(features_to_fuse, dim=0).sum(dim=0)
            elif self.config.fusion_type == 'mean':
                final_features = torch.stack(features_to_fuse, dim=0).mean(dim=0)
            else:
                final_features = torch.stack(features_to_fuse, dim=0).mean(dim=0)

        x = self.flatten(final_features)
        embeddings = self.projection(x)
        if subject_ids is not None:
            subject_emb = self.subject_embedding(subject_ids)
            embeddings = embeddings + subject_emb

        if return_attention:
            return embeddings, attn_dict
        elif return_dict:
            return {"embeddings": embeddings}
        else:
            return embeddings

