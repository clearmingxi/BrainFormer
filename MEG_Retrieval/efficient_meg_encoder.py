import torch
import torch.nn as nn
import torch.nn.functional as F
from einops.layers.torch import Rearrange
import math
import numpy as np
from loss import ClipLoss
import matplotlib.pyplot as plt
import seaborn as sns

class ImprovedEEGFrequencyAttention(nn.Module):
    def __init__(self, embed_dim, num_heads=4, dropout=0.1):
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
            x, x, x, 
            need_weights=return_attention,
            average_attn_weights=False  
        )
        
        if return_attention and attn_weights is not None:
            print(f"Attention weights shape in ImprovedEEGFrequencyAttention: {attn_weights.shape}")
            print(f"Expected shape: [batch, heads, seq, seq] = [{x.shape[0]}, {self.num_heads}, {seq_len}, {seq_len}]")
        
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
        
        # 门控机制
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

class EfficientMEGEncoderV2(nn.Module):

    def __init__(self, 
                 config, 
                 input_shape=(271, 201), 
                 d_model=1024,
                 num_subjects=4):
        super().__init__()
        
        self.config = config
        n_channels, seq_length = input_shape
        
        self.subject_embedding = nn.Embedding(num_subjects, d_model)
        
        # Patch embedding
        self.patch_embedding = self._build_strong_patch_embedding(self.config.emb_size, n_channels)
        
        if self.config.use_temporal_stream:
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
                self.config.emb_size, num_heads=4, dropout=self.config.dropout * 0.5
            )
        
        num_fusion_features = int(self.config.use_temporal_stream) + int(self.config.use_frequency_stream)
        
        if self.config.use_fusion_module and num_fusion_features > 1:
            self.feature_fusion = EnhancedFeatureFusion(self.config.emb_size, num_features=num_fusion_features)
        
        self.flatten = nn.Flatten()

        with torch.no_grad():
            dummy_input = torch.randn(1, 1, n_channels, seq_length)
            patch_embeds = self.patch_embedding(dummy_input)
            final_features = patch_embeds
            flattened_output = self.flatten(final_features)
            flat_dim = flattened_output.shape[1]
        print(f"Dynamically calculated flat_dim for projection layer: {flat_dim}")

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

    def _build_strong_patch_embedding(self, emb_size, num_channels):
        return nn.Sequential(
            nn.Conv2d(1, 32, (1, 25), stride=(1, 1), padding=(0, 12)),
            nn.BatchNorm2d(32), nn.ELU(), nn.AvgPool2d((1, 5), (1, 5)),
            nn.Conv2d(32, 64, (num_channels, 1), stride=(1, 1)), 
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

        if self.config.use_temporal_stream:
            temporal_feat = patch_embeds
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


class PatchEmbeddingMEG(nn.Module):
    def __init__(self, emb_size=64):
        super().__init__()
        self.tsconv = nn.Sequential(
            nn.Conv2d(1, 32, (1, 25), stride=(1, 1), padding=(0, 12)),  
            nn.BatchNorm2d(32), nn.ELU(), nn.AvgPool2d((1, 5), (1, 5)),
            nn.Conv2d(32, 64, (271, 1), stride=(1, 1)), 
            nn.BatchNorm2d(64), nn.ELU(), nn.Dropout(0.3),
            nn.Conv2d(64, emb_size, (1, 1)), nn.BatchNorm2d(emb_size), nn.ELU(),
            Rearrange('b e (h) (w) -> b (h w) e')
        )
    def forward(self, x):
        # x: [B, 1, 271, 201]
        return self.tsconv(x)

def visualize_attention(model, dataloader, device, subject_id, filename="attention_maps.png"):
    model.eval()
    eeg_data, *_ = next(iter(dataloader))
    eeg_data = eeg_data.to(device)
    batch_size = eeg_data.size(0)
    subject_ids = torch.full((batch_size,), subject_id, dtype=torch.long).to(device)
    
    with torch.no_grad():
        if hasattr(model, "encoder"):
            embeddings, attn_weights = model.encoder(eeg_data, subject_ids, return_attention=True)
        else:
            embeddings, attn_weights = model(eeg_data, subject_ids, return_attention=True)
    
    if attn_weights is None:
        print("This model does not have attention weights, skip attention visualization.")
        return
    
    if isinstance(attn_weights, dict):
        if "frequency_stream_attn" in attn_weights:
            attn_weights = attn_weights["frequency_stream_attn"]
        else:
            print("No frequency_stream_attn in attn_weights, skip attention visualization.")
            return
    
    print(f"Original attention weights shape: {attn_weights.shape}")
    
    if attn_weights.dim() == 4:  # [batch, heads, seq, seq]
        attn_weights_sample = attn_weights[0].cpu().numpy()  # [heads, seq, seq]
    elif attn_weights.dim() == 3:
        if attn_weights.shape[1] == attn_weights.shape[2]:  # seq == seq
            attn_weights_sample = attn_weights.cpu().numpy()  # [heads, seq, seq]
        else:
            print(f"Unexpected 3D attention weights shape: {attn_weights.shape}")
            return
    else:
        print(f"Unexpected attention weights dimension: {attn_weights.shape}")
        return
    
    num_heads = attn_weights_sample.shape[0]
    print(f"Number of attention heads: {num_heads}")
    
    fig, axes = plt.subplots(1, num_heads, figsize=(4*num_heads, 4))
    fig.suptitle("Attention Maps for Each Head")
    
    if num_heads == 1:
        axes = [axes]
    
    for i in range(num_heads):
        sns.heatmap(attn_weights_sample[i], ax=axes[i], cmap='viridis', cbar=True)
        axes[i].set_title(f"Head {i+1}")
        axes[i].set_xlabel("Key Positions (Patches)")
        axes[i].set_ylabel("Query Positions (Patches)")
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Attention maps saved to {filename}")