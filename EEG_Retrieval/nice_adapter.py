import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from einops.layers.torch import Rearrange
import numpy as np
import re
from loss import ClipLoss
import math
from torch_geometric.nn import GATConv

def _build_knn_edge_index(coords: torch.Tensor, k: int = 6) -> torch.Tensor:

    C = coords.size(0)
    coords = coords.float()
    dist = torch.cdist(coords, coords, p=2)  # [C, C]
    knn_idx = dist.topk(k + 1, largest=False).indices[:, 1:]  # [C, k]
    src = torch.arange(C).unsqueeze(1).expand(C, k).reshape(-1)
    dst = knn_idx.reshape(-1)
    edge_index = torch.stack([src, dst], dim=0).long().contiguous()
    return edge_index

class PatchEmbedding(nn.Module):
    def __init__(self, emb_size=40):
        super().__init__()
        self.tsconv = nn.Sequential(
            nn.Conv2d(1, 40, (1, 25), (1, 1)),
            nn.AvgPool2d((1, 51), (1, 5)),  
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.Conv2d(40, 40, (63, 1), (1, 1)),  
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.Dropout(0.5),
        )

        self.projection = nn.Sequential(
            nn.Conv2d(40, emb_size, (1, 1), stride=(1, 1)),
            Rearrange('b e (h) (w) -> b (h w) e'),
        )

    def forward(self, x):
        # 输入: [batch, channels, time] -> [batch, 1, channels, time]
        if x.dim() == 3:
            x = x.unsqueeze(1)
        
        x = self.tsconv(x)
        x = self.projection(x)
        return x

class ResidualAdd(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        res = x
        x = self.fn(x, **kwargs)
        x += res
        return x

class FlattenHead(nn.Sequential):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous().view(x.size(0), -1)
        return x

class channel_attention(nn.Module):
    def __init__(self, sequence_num=250, inter=30):
        super(channel_attention, self).__init__()
        self.sequence_num = sequence_num
        self.inter = inter
        self.extract_sequence = int(self.sequence_num / self.inter)

        self.query = nn.Sequential(
            nn.Linear(63, 63),
            nn.LayerNorm(63),
            nn.Dropout(0.3)
        )
        self.key = nn.Sequential(
            nn.Linear(63, 63),
            nn.LayerNorm(63),
            nn.Dropout(0.3)
        )
        self.projection = nn.Sequential(
            nn.Linear(63, 63),
            nn.LayerNorm(63),
            nn.Dropout(0.3),
        )
        self.drop_out = nn.Dropout(0)
        self.pooling = nn.AvgPool2d(kernel_size=(1, self.inter), stride=(1, self.inter))

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)

        temp = rearrange(x, 'b o c s -> b o s c')
        temp_query = rearrange(self.query(temp), 'b o s c -> b o c s')
        temp_key   = rearrange(self.key(temp),   'b o s c -> b o c s')

        scaling = self.extract_sequence ** 0.5
        channel_atten = torch.einsum('b o c s, b o m s -> b o c m', temp_query, temp_key) / scaling
        channel_atten_score = F.softmax(channel_atten, dim=-1)
        channel_atten_score = self.drop_out(channel_atten_score)

        out = torch.einsum('b o c s, b o c m -> b o c s', x, channel_atten_score)
        out = rearrange(out, 'b o c s -> b o s c')
        out = self.projection(out)
        out = rearrange(out, 'b o s c -> b o c s')
        return out

class SimpleGraphConv(nn.Module):
    def __init__(self, in_channels, out_channels, num_channels=63, hidden_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_channels = num_channels
        self.hidden_dim = hidden_dim

        self.to_node = nn.Linear(1, hidden_dim)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(num_channels)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        if x.dim() == 4:
            x = x.squeeze(1)
        elif x.dim() != 3:
            raise ValueError(f"Expected 3D or 4D input, got {x.dim()}D")

        node_scalar = x.mean(dim=-1, keepdim=True)        # [B,C,1]
        h = torch.tanh(self.to_node(node_scalar))         # [B,C,H]
        q = self.q_proj(h)                                # [B,C,H]
        k = self.k_proj(h)                                # [B,C,H]

        attn = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.hidden_dim)
        attn = F.softmax(attn, dim=-1)
        attn = self.drop(attn)

        x_mixed = torch.matmul(attn, x)
        out = x + x_mixed                                 
        out = self.norm(out.transpose(1, 2)).transpose(1, 2)  
        return out

class EEG_GAT(nn.Module):
    def __init__(self, in_channels=250, out_channels=250):
        super(EEG_GAT, self).__init__()
        self.conv1 = SimpleGraphConv(in_channels, out_channels, num_channels=63)

    def forward(self, x):
        return self.conv1(x)

class EEG_GAT_ORI(nn.Module):

    def __init__(self,
                 in_channels: int = 250,   # T
                 out_channels: int = 250,  # T
                 num_channels: int = 63,
                 heads: int = 1,
                 dropout: float = 0.1,
                 external_edge_index: torch.Tensor = None,
                 knn_coords: torch.Tensor = None,
                 knn_k: int = 6):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_channels = num_channels
        self.conv1 = GATConv(in_channels=in_channels, out_channels=out_channels, heads=heads, dropout=dropout, concat=True)

        if external_edge_index is not None:
            edge_index_base = external_edge_index.long().contiguous()
        elif knn_coords is not None:
            edge_index_base = _build_knn_edge_index(knn_coords, k=knn_k)
        else:
            edge_index_list = [(i, j) for i in range(self.num_channels) for j in range(self.num_channels) if i != j]
            edge_index_base = torch.tensor(edge_index_list, dtype=torch.long).t().contiguous()  # [2, E]
        self.register_buffer("edge_index_base", edge_index_base, persistent=False)

        self._edge_index_cache = {}  
        self.gamma = nn.Parameter(torch.tensor(0.0))

    def _get_block_edge_index_batch(self, B: int, device: torch.device):
        key = (B, device.index if device.type == 'cuda' else -1)
        if key in self._edge_index_cache:
            return self._edge_index_cache[key]
        C = self.num_channels
        ei_list = [self.edge_index_base + b * C for b in range(B)]
        edge_index_big = torch.cat(ei_list, dim=1).to(device, non_blocking=True)
        self._edge_index_cache[key] = edge_index_big
        return edge_index_big

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            x = x.squeeze(1)
        B, C, T = x.shape
        assert C == self.num_channels, f"通道数不匹配: got {C}, expected {self.num_channels}"
        assert T == self.in_channels, f"时间维不匹配: got {T}, expected {self.in_channels}"

        feat = x.contiguous().view(B * C, T)                        # [B*C, T]
        edge_index_big = self._get_block_edge_index_batch(B, x.device)
        feat_out = self.conv1(feat, edge_index_big)                 # [B*C, out_channels*heads]，heads=1→[B*C, T]

        if feat_out.dim() == 2 and feat_out.size(-1) == T:
            y = feat_out.view(B, C, T)
        else:
            y = feat_out.view(B, C, -1).mean(-1, keepdim=True).expand(-1, -1, T)

        y = x + self.gamma * y
        return y

class EEG_GAT_ORI_v2(nn.Module):

    def __init__(self,
                 in_channels: int = 1,
                 out_channels: int = 1,
                 num_channels: int = 63,
                 seq_len: int = 250,
                 heads: int = 1,
                 dropout: float = 0.1,
                 time_downsample: int = 1,
                 external_edge_index: torch.Tensor = None,
                 knn_coords: torch.Tensor = None,
                 knn_k: int = 6):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_channels = num_channels
        self.seq_len = seq_len
        self.time_downsample = max(1, int(time_downsample))
        self.conv1 = GATConv(in_channels=in_channels, out_channels=out_channels, heads=heads, dropout=dropout, concat=True)

        if external_edge_index is not None:
            edge_index_base = external_edge_index.long().contiguous()
        elif knn_coords is not None:
            edge_index_base = _build_knn_edge_index(knn_coords, k=knn_k)
        else:
            edge_index_list = [(i, j) for i in range(self.num_channels) for j in range(self.num_channels) if i != j]
            edge_index_base = torch.tensor(edge_index_list, dtype=torch.long).t().contiguous()  # [2, E]

        self.register_buffer("edge_index_base", edge_index_base, persistent=False)

        self._edge_index_cache = {}  # key: (T_eff, device.index) -> edge_index_big

        self.gamma = nn.Parameter(torch.tensor(1.0)) 

    def _get_block_edge_index(self, T_eff: int, device: torch.device):
        key = (T_eff, device.index if device.type == 'cuda' else -1)
        if key in self._edge_index_cache:
            return self._edge_index_cache[key]
        C = self.num_channels
        ei_list = [self.edge_index_base + k * C for k in range(T_eff)]
        edge_index_big = torch.cat(ei_list, dim=1).to(device, non_blocking=True)
        self._edge_index_cache[key] = edge_index_big
        return edge_index_big

    def _layer_norm_channel(self, x_ct: torch.Tensor) -> torch.Tensor:
        C, T = x_ct.shape
        xt = x_ct.transpose(0, 1)  # [T, C]
        xt = F.layer_norm(xt, normalized_shape=(C,))
        return xt.transpose(0, 1).contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            x = x.squeeze(1)
        B, C, T = x.shape
        device = x.device

        out_list = []
        for b in range(B):
            x_b = x[b]  # [C, T]

            if self.time_downsample > 1:
                x_b_ds = F.avg_pool1d(x_b.unsqueeze(0), kernel_size=self.time_downsample, stride=self.time_downsample).squeeze(0)
                T_eff = x_b_ds.size(1)
            else:
                x_b_ds = x_b
                T_eff = T

            feat = x_b_ds.permute(1, 0).contiguous().view(T_eff * C, self.in_channels)

            edge_index_big = self._get_block_edge_index(T_eff, device)

            feat_out = self.conv1(feat, edge_index_big)  # [T_eff*C, out_channels * heads]
            if feat_out.dim() == 2:
                x_b_out = feat_out.view(T_eff, C, -1).mean(-1).permute(1, 0).contiguous() 
            else:
                x_b_out = feat_out.view(T_eff, C).permute(1, 0).contiguous()

            if self.time_downsample > 1 and T_eff != T:
                x_b_out = F.interpolate(x_b_out.unsqueeze(0), size=T, mode='linear', align_corners=False).squeeze(0)

            y = x_b + self.gamma * x_b_out
            y = self._layer_norm_channel(y)

            out_list.append(y)

        out = torch.stack(out_list, dim=0)  # [B, C, T]
        return out

# 投影网络（参考原始NICE设计）
class Proj_eeg(nn.Sequential):
    def __init__(self, embedding_dim=1560, proj_dim=1024, drop_proj=0.5):  
        super().__init__(
            nn.Linear(embedding_dim, proj_dim),
            ResidualAdd(nn.Sequential(
                nn.GELU(),
                nn.Linear(proj_dim, proj_dim),
                nn.Dropout(drop_proj),
            )),
            nn.LayerNorm(proj_dim),
        )

class Proj_img(nn.Sequential):
    def __init__(self, embedding_dim=1024, proj_dim=1024, drop_proj=0.3): 
        super().__init__(
            nn.Linear(embedding_dim, proj_dim),
            ResidualAdd(nn.Sequential(
                nn.GELU(),
                nn.Linear(proj_dim, proj_dim),
                nn.Dropout(drop_proj),
            )),
            nn.LayerNorm(proj_dim),
        )

class NICE_Base(nn.Module):
    def __init__(self, num_channels=63, sequence_length=250, num_subjects=10, num_latents=1024):
        super().__init__()
        
        self.enc_eeg = nn.Sequential(
            PatchEmbedding(emb_size=40),
            FlattenHead()
        )
        
        self.feature_dim = self._get_feature_dim(num_channels, sequence_length)
        
        self.proj_eeg = Proj_eeg(embedding_dim=self.feature_dim, proj_dim=num_latents)
        
        self.proj_img = None
        
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.loss_func = ClipLoss()
    
    def _get_feature_dim(self, num_channels, sequence_length):
        with torch.no_grad():
            dummy_input = torch.randn(1, num_channels, sequence_length)
            dummy_output = self.enc_eeg(dummy_input)
            return dummy_output.shape[-1]
    
    def _init_img_projector(self, img_dim):
        if self.proj_img is None:
            self.proj_img = Proj_img(embedding_dim=img_dim, proj_dim=1024)
            if next(self.parameters()).is_cuda:
                self.proj_img = self.proj_img.cuda()
    
    def forward(self, x, subject_ids=None, img_features=None, return_loss=False):
        if x.dim() == 4:
            x = x.squeeze(1)
        
        eeg_features = self.enc_eeg(x)
        eeg_features = self.proj_eeg(eeg_features)
        
        if img_features is None or not return_loss:
            return eeg_features
        
        self._init_img_projector(img_features.shape[-1])
        img_features = self.proj_img(img_features)
        
        eeg_features = eeg_features / eeg_features.norm(dim=1, keepdim=True)
        img_features = img_features / img_features.norm(dim=1, keepdim=True)
        
        if return_loss:
            labels = torch.arange(eeg_features.shape[0], device=eeg_features.device)
            logit_scale = self.logit_scale.exp()
            logits_per_eeg = logit_scale * eeg_features @ img_features.t()
            logits_per_img = logits_per_eeg.t()
            
            loss_eeg = F.cross_entropy(logits_per_eeg, labels)
            loss_img = F.cross_entropy(logits_per_img, labels)
            loss = (loss_eeg + loss_img) / 2
            
            return eeg_features, loss
        
        return eeg_features

class NICE_SA(nn.Module):
    def __init__(self, num_channels=63, sequence_length=250, num_subjects=10, num_latents=1024):
        super().__init__()
        
        self.attention = channel_attention(sequence_num=sequence_length)
        
        self.enc_eeg = nn.Sequential(
            PatchEmbedding(emb_size=40),
            FlattenHead()
        )
        
        self.feature_dim = self._get_feature_dim(num_channels, sequence_length)
        
        self.proj_eeg = Proj_eeg(embedding_dim=self.feature_dim, proj_dim=num_latents)
        self.proj_img = None
        
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.loss_func = ClipLoss()
    
    def _get_feature_dim(self, num_channels, sequence_length):
        with torch.no_grad():
            dummy_input = torch.randn(1, num_channels, sequence_length)
            dummy_attn = self.attention(dummy_input)
            dummy_output = self.enc_eeg(dummy_attn)
            return dummy_output.shape[-1]
    
    def _init_img_projector(self, img_dim):
        if self.proj_img is None:
            self.proj_img = Proj_img(embedding_dim=img_dim, proj_dim=1024)
            if next(self.parameters()).is_cuda:
                self.proj_img = self.proj_img.cuda()
    
    def forward(self, x, subject_ids=None, img_features=None, return_loss=False):
        if x.dim() == 4:
            x = x.squeeze(1)
        
        x = self.attention(x)
        
        eeg_features = self.enc_eeg(x)
        eeg_features = self.proj_eeg(eeg_features)
        
        if img_features is None or not return_loss:
            return eeg_features
        
        self._init_img_projector(img_features.shape[-1])
        img_features = self.proj_img(img_features)
        
        eeg_features = eeg_features / eeg_features.norm(dim=1, keepdim=True)
        img_features = img_features / img_features.norm(dim=1, keepdim=True)
        
        if return_loss:
            labels = torch.arange(eeg_features.shape[0], device=eeg_features.device)
            logit_scale = self.logit_scale.exp()
            logits_per_eeg = logit_scale * eeg_features @ img_features.t()
            logits_per_img = logits_per_eeg.t()
            
            loss_eeg = F.cross_entropy(logits_per_eeg, labels)
            loss_img = F.cross_entropy(logits_per_img, labels)
            loss = (loss_eeg + loss_img) / 2
            
            return eeg_features, loss
        
        return eeg_features

class NICE_GNN(nn.Module):
    def __init__(self, num_channels=63, sequence_length=250, num_subjects=10, num_latents=1024, gnn_type="ori",
                 ori_time_downsample: int = 1, ori_heads: int = 1, ori_dropout: float = 0.1,
                 edge_index: torch.Tensor = None, knn_coords: torch.Tensor = None, knn_k: int = 6):
        super().__init__()
        if gnn_type == "ori":
            self.gnn = EEG_GAT_ORI(
                in_channels=sequence_length, out_channels=sequence_length, num_channels=num_channels,
                heads=ori_heads, dropout=ori_dropout,
                external_edge_index=edge_index, knn_coords=knn_coords, knn_k=knn_k
            )
        else:
            self.gnn = EEG_GAT(in_channels=sequence_length, out_channels=sequence_length)
        self.enc_eeg = nn.Sequential(
            PatchEmbedding(emb_size=40),
            FlattenHead()
        )
        self.feature_dim = self._get_feature_dim(num_channels, sequence_length)
        self.proj_eeg = Proj_eeg(embedding_dim=self.feature_dim, proj_dim=num_latents)
        self.proj_img = None
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.loss_func = ClipLoss()
    
    def _get_feature_dim(self, num_channels, sequence_length):
        with torch.no_grad():
            dummy_input = torch.randn(1, num_channels, sequence_length)
            dummy_gnn = self.gnn(dummy_input)
            dummy_output = self.enc_eeg(dummy_gnn)
            return dummy_output.shape[-1]
    
    def _init_img_projector(self, img_dim):
        if self.proj_img is None:
            self.proj_img = Proj_img(embedding_dim=img_dim, proj_dim=1024)
            if next(self.parameters()).is_cuda:
                self.proj_img = self.proj_img.cuda()
    
    def forward(self, x, subject_ids=None, img_features=None, return_loss=False):
        if x.dim() == 4:
            x = x.squeeze(1)
        
        x = self.gnn(x)
        
        eeg_features = self.enc_eeg(x)
        eeg_features = self.proj_eeg(eeg_features)
        
        if img_features is None or not return_loss:
            return eeg_features
        
        self._init_img_projector(img_features.shape[-1])
        img_features = self.proj_img(img_features)
        
        eeg_features = eeg_features / eeg_features.norm(dim=1, keepdim=True)
        img_features = img_features / img_features.norm(dim=1, keepdim=True)
        
        if return_loss:
            labels = torch.arange(eeg_features.shape[0], device=eeg_features.device)
            logit_scale = self.logit_scale.exp()
            logits_per_eeg = logit_scale * eeg_features @ img_features.t()
            logits_per_img = logits_per_eeg.t()
            
            loss_eeg = F.cross_entropy(logits_per_eeg, labels)
            loss_img = F.cross_entropy(logits_per_img, labels)
            loss = (loss_eeg + loss_img) / 2
            
            return eeg_features, loss
        
        return eeg_features

class MultiHeadAttention(nn.Module):
    def __init__(self, emb_size, num_heads, dropout=0.1):
        super().__init__()
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.keys = nn.Linear(emb_size, emb_size)
        self.queries = nn.Linear(emb_size, emb_size)
        self.values = nn.Linear(emb_size, emb_size)
        self.att_drop = nn.Dropout(dropout)
        self.projection = nn.Linear(emb_size, emb_size)

    def forward(self, x, mask=None):
        queries = rearrange(self.queries(x), "b n (h d) -> b h n d", h=self.num_heads)
        keys    = rearrange(self.keys(x),    "b n (h d) -> b h n d", h=self.num_heads)
        values  = rearrange(self.values(x),  "b n (h d) -> b h n d", h=self.num_heads)

        energy = torch.einsum('bhqd,bhkd->bhqk', queries, keys)  
        if mask is not None:
            fill_value = torch.finfo(torch.float32).min
            energy = energy.masked_fill(~mask, fill_value)      

        head_dim = queries.shape[-1]
        att = F.softmax(energy / (head_dim ** 0.5), dim=-1)
        att = self.att_drop(att)

        out = torch.einsum('bhqk,bhkd->bhqd', att, values)   
        out = rearrange(out, "b h n d -> b n (h d)")             
        out = self.projection(out)
        return out

class TransformerBlock(nn.Module):
    def __init__(self, emb_size, num_heads=8, drop_p=0.1, forward_expansion=4):
        super().__init__()
        self.attention = MultiHeadAttention(emb_size, num_heads, drop_p)
        self.norm1 = nn.LayerNorm(emb_size)
        self.norm2 = nn.LayerNorm(emb_size)
        
        self.feed_forward = nn.Sequential(
            nn.Linear(emb_size, forward_expansion * emb_size),
            nn.GELU(),
            nn.Linear(forward_expansion * emb_size, emb_size),
            nn.Dropout(drop_p)
        )

    def forward(self, x):
        attention_out = self.attention(x)
        x = self.norm1(attention_out + x)
        
        feed_forward_out = self.feed_forward(x)
        x = self.norm2(feed_forward_out + x)
        return x

class NICE_Transformer(nn.Module):
    def __init__(self, num_channels=63, sequence_length=250, num_subjects=10, num_latents=1024, depth=3, num_heads=8):
        super().__init__()
        
        self.patch_embedding = PatchEmbedding(emb_size=40)
        
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(emb_size=40, num_heads=num_heads, drop_p=0.1)
            for _ in range(depth)
        ])
        
        self.flatten = FlattenHead()
        
        self.feature_dim = self._get_feature_dim(num_channels, sequence_length)
        
        self.proj_eeg = Proj_eeg(embedding_dim=self.feature_dim, proj_dim=num_latents)
        self.proj_img = None
        
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.loss_func = ClipLoss()
    
    def _get_feature_dim(self, num_channels, sequence_length):
        with torch.no_grad():
            dummy_input = torch.randn(1, num_channels, sequence_length)
            x = self.patch_embedding(dummy_input)
            for block in self.transformer_blocks:
                x = block(x)
            x = self.flatten(x)
            return x.shape[-1]
    
    def _init_img_projector(self, img_dim):
        if self.proj_img is None:
            self.proj_img = Proj_img(embedding_dim=img_dim, proj_dim=1024)
            if next(self.parameters()).is_cuda:
                self.proj_img = self.proj_img.cuda()
    
    def forward(self, x, subject_ids=None, img_features=None, return_loss=False):
        if x.dim() == 4:
            x = x.squeeze(1)
        
        # Patch embedding
        x = self.patch_embedding(x)
        
        # Transformer blocks
        for block in self.transformer_blocks:
            x = block(x)
        
        # Flatten and project
        eeg_features = self.flatten(x)
        eeg_features = self.proj_eeg(eeg_features)
        
        if img_features is None or not return_loss:
            return eeg_features
        
        self._init_img_projector(img_features.shape[-1])
        img_features = self.proj_img(img_features)
        
        eeg_features = eeg_features / eeg_features.norm(dim=1, keepdim=True)
        img_features = img_features / img_features.norm(dim=1, keepdim=True)
        
        if return_loss:
            labels = torch.arange(eeg_features.shape[0], device=eeg_features.device)
            logit_scale = self.logit_scale.exp()
            logits_per_eeg = logit_scale * eeg_features @ img_features.t()
            logits_per_img = logits_per_eeg.t()
            
            loss_eeg = F.cross_entropy(logits_per_eeg, labels)
            loss_img = F.cross_entropy(logits_per_img, labels)
            loss = (loss_eeg + loss_img) / 2
            
            return eeg_features, loss
        
        return eeg_features

class NICE_Hybrid(nn.Module):
    def __init__(self, num_channels=63, sequence_length=250, num_subjects=10, num_latents=1024, depth=2, num_heads=8):
        super().__init__()
        
        self.spatial_attention = channel_attention(sequence_num=sequence_length)
        
        self.gnn = EEG_GAT(in_channels=sequence_length, out_channels=sequence_length)
        
        self.fusion_weight = nn.Parameter(torch.tensor(0.5))
        
        self.patch_embedding = PatchEmbedding(emb_size=40)
        
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(emb_size=40, num_heads=num_heads, drop_p=0.1)
            for _ in range(depth)
        ])
        
        self.flatten = FlattenHead()
        
        self.feature_dim = self._get_feature_dim(num_channels, sequence_length)
        
        self.proj_eeg = Proj_eeg(embedding_dim=self.feature_dim, proj_dim=num_latents)
        self.proj_img = None
        
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.loss_func = ClipLoss()
    
    def _get_feature_dim(self, num_channels, sequence_length):
        with torch.no_grad():
            dummy_input = torch.randn(1, num_channels, sequence_length)
            x1 = self.spatial_attention(dummy_input)
            x2 = self.gnn(dummy_input)
            x = self.fusion_weight * x1 + (1 - self.fusion_weight) * x2
            x = self.patch_embedding(x)
            for block in self.transformer_blocks:
                x = block(x)
            x = self.flatten(x)
            return x.shape[-1]
    
    def _init_img_projector(self, img_dim):
        if self.proj_img is None:
            self.proj_img = Proj_img(embedding_dim=img_dim, proj_dim=1024)
            if next(self.parameters()).is_cuda:
                self.proj_img = self.proj_img.cuda()
    
    def forward(self, x, subject_ids=None, img_features=None, return_loss=False):
        if x.dim() == 4:
            x = x.squeeze(1)
        
        x1 = self.spatial_attention(x)
        x2 = self.gnn(x)
        
        x = self.fusion_weight * x1 + (1 - self.fusion_weight) * x2
        
        # Patch embedding
        x = self.patch_embedding(x)
        
        # Transformer blocks
        for block in self.transformer_blocks:
            x = block(x)
        
        # Flatten and project
        eeg_features = self.flatten(x)
        eeg_features = self.proj_eeg(eeg_features)
        
        if img_features is None or not return_loss:
            return eeg_features
        
        self._init_img_projector(img_features.shape[-1])
        img_features = self.proj_img(img_features)
        
        eeg_features = eeg_features / eeg_features.norm(dim=1, keepdim=True)
        img_features = img_features / img_features.norm(dim=1, keepdim=True)
        
        if return_loss:
            labels = torch.arange(eeg_features.shape[0], device=eeg_features.device)
            logit_scale = self.logit_scale.exp()
            logits_per_eeg = logit_scale * eeg_features @ img_features.t()
            logits_per_img = logits_per_eeg.t()
            
            loss_eeg = F.cross_entropy(logits_per_eeg, labels)
            loss_img = F.cross_entropy(logits_per_img, labels)
            loss = (loss_eeg + loss_img) / 2
            
            return eeg_features, loss
        
        return eeg_features