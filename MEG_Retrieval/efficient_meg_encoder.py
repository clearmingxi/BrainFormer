import torch
import torch.nn as nn
import numpy as np
from einops.layers.torch import Rearrange
from loss import ClipLoss

class CoOccurrenceBlockMEG(nn.Module):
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
        
        # Handle position encoding length dynamically
        if seq_len <= self.freq_position_encoding.shape[1]:
            pos_enc = self.freq_position_encoding[:, :seq_len, :]
        else:
            # Simple interpolation if sequence is longer than pretrained pos encoding
            pos_enc = torch.nn.functional.interpolate(
                self.freq_position_encoding.permute(0, 2, 1), 
                size=seq_len, 
                mode='linear'
            ).permute(0, 2, 1)
        
        x = x + pos_enc
        
        attn_out, attn_weights = self.multihead_attention(
            x, x, x, 
            need_weights=return_attention,
            average_attn_weights=False
        )
        
        x = self.norm1(x + attn_out)
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)
        
        if return_attention:
            return x, attn_weights
        return x

class NCT_Base_MEG(nn.Module):
    def __init__(self, config, input_shape=(271, 201), d_model=1024, num_subjects=4):
        super().__init__()
        self.config = config
        n_channels, seq_length = input_shape
        
        self.subject_embedding = nn.Embedding(num_subjects, d_model)
        self.patch_embedding = self._build_strong_patch_embedding(self.config.emb_size, n_channels)
        self.flatten = nn.Flatten()
        
        # Calculate flat_dim dynamically
        with torch.no_grad():
             dummy = torch.zeros(1, 1, n_channels, seq_length)
             emb = self.patch_embedding(dummy)
             flat_dim = emb.shape[1] * emb.shape[2]
        
        self.projection = nn.Sequential(
            nn.Linear(flat_dim, d_model * 2),
            nn.LayerNorm(d_model * 2), nn.GELU(), nn.Dropout(self.config.dropout),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(self.config.dropout * 0.5),
            nn.Linear(d_model, d_model), nn.LayerNorm(d_model)
        )
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.loss_func = ClipLoss()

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
            if isinstance(module, (nn.Linear, nn.Embedding)):
                module.weight.data.normal_(mean=0.0, std=0.02)
            elif isinstance(module, nn.LayerNorm):
                module.bias.data.zero_()
                module.weight.data.fill_(1.0)
            if isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.data.zero_()

class NCT_S_MEG(NCT_Base_MEG):
    def __init__(self, config, num_channels=271, sequence_length=201, num_subjects=4, num_features=64, num_latents=1024, num_blocks=1):
        # Adapt arguments to match base class signature
        super().__init__(config, input_shape=(num_channels, sequence_length), d_model=num_latents, num_subjects=num_subjects)
        
        # Default depth if not in config
        depth = getattr(config, 'depth', 2)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.emb_size, 
            nhead=4, 
            dim_feedforward=config.emb_size*2, # Usually 2x or 4x
            dropout=config.dropout, 
            batch_first=True
        )
        self.temporal_encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self._init_weights()

    def forward(self, x, subject_ids=None, return_dict=False, return_attention=False):
        if len(x.shape) == 4:
            x = x.squeeze(1)
        x = x.unsqueeze(1)
        
        x = self.patch_embedding(x)
        x = self.temporal_encoder(x)
        
        features = self.projection(self.flatten(x))
        
        if subject_ids is not None:
            features = features + self.subject_embedding(subject_ids)
            
        if return_dict:
            return {'eeg_features': features, 'logit_scale': self.logit_scale}
        if return_attention:
            return features, None
        return features

class NCT_C_MEG(NCT_Base_MEG):
    def __init__(self, config, num_channels=271, sequence_length=201, num_subjects=4, num_features=64, num_latents=1024, num_blocks=1):
        super().__init__(config, input_shape=(num_channels, sequence_length), d_model=num_latents, num_subjects=num_subjects)
        
        depth = getattr(config, 'depth', 1) # Generally Co-occurrence is shallower or same depth
        
        self.frequency_encoder = nn.ModuleList([
            CoOccurrenceBlockMEG(config.emb_size, num_heads=4, dropout=config.dropout)
            for _ in range(depth)
        ])
        self._init_weights()
        
    def forward(self, x, subject_ids=None, return_dict=False, return_attention=False):
        if len(x.shape) == 4:
            x = x.squeeze(1)
        x = x.unsqueeze(1)
        
        x = self.patch_embedding(x)
        
        attn_weights = {}
        for i, layer in enumerate(self.frequency_encoder):
            if return_attention:
                x, attn = layer(x, return_attention=True)
                attn_weights[f'layer_{i}'] = attn
            else:
                x = layer(x)
                
        features = self.projection(self.flatten(x))
        
        if subject_ids is not None:
            features = features + self.subject_embedding(subject_ids)
            
        if return_dict:
            return {'eeg_features': features, 'logit_scale': self.logit_scale}
        if return_attention:
            return features, attn_weights
        return features
