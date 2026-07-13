"""
kv_cache.py - Core KV Cache Implementation (FIXED)
"""

import math
from dataclasses import dataclass
from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------- CONFIG ----------------
@dataclass
class ModelConfig:
    vocab_size:   int   = 32000
    d_model:      int   = 512
    n_heads:      int   = 8
    n_layers:     int   = 6
    d_ff:         int   = 2048
    max_seq_len:  int   = 2048
    dropout:      float = 0.1
    use_kv_cache: bool  = True


# ---------------- KV CACHE ----------------
class KVCache:
    def __init__(self):
        self.cache: Dict[int, Dict[str, torch.Tensor]] = {}

    def update(self, layer_idx, new_k, new_v):
        if layer_idx not in self.cache:
            self.cache[layer_idx] = {'k': new_k, 'v': new_v}
        else:
            self.cache[layer_idx]['k'] = torch.cat(
                [self.cache[layer_idx]['k'], new_k], dim=2
            )
            self.cache[layer_idx]['v'] = torch.cat(
                [self.cache[layer_idx]['v'], new_v], dim=2
            )
        return self.cache[layer_idx]['k'], self.cache[layer_idx]['v']

    def clear(self):
        self.cache.clear()

    @property
    def size_bytes(self):
        total = 0
        for layer_data in self.cache.values():
            for tensor in layer_data.values():
                total += tensor.numel() * tensor.element_size()
        return total

    @property
    def seq_len(self):
        if not self.cache:
            return 0
        first_layer = next(iter(self.cache.values()))
        return first_layer['k'].shape[2]


# ---------------- ATTENTION ----------------
class MultiHeadAttention(nn.Module):
    def __init__(self, config: ModelConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads   = config.n_heads
        self.d_model   = config.d_model
        self.head_dim  = config.d_model // config.n_heads

        self.W_q = nn.Linear(config.d_model, config.d_model, bias=False)
        self.W_k = nn.Linear(config.d_model, config.d_model, bias=False)
        self.W_v = nn.Linear(config.d_model, config.d_model, bias=False)
        self.W_o = nn.Linear(config.d_model, config.d_model, bias=False)

        self.dropout = nn.Dropout(config.dropout)

    def split_heads(self, x):
        B, T, _ = x.shape
        return x.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

    def merge_heads(self, x):
        B, _, T, _ = x.shape
        return x.transpose(1, 2).contiguous().view(B, T, self.d_model)

    def forward(self, x, mask, cache):
        q = self.split_heads(self.W_q(x))
        k = self.split_heads(self.W_k(x))
        v = self.split_heads(self.W_v(x))

        if cache is not None:
            k, v = cache.update(self.layer_idx, k, v)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        if mask is not None:
            T = q.shape[2]
            S = k.shape[2]
            scores = scores + mask[:T, :S].unsqueeze(0).unsqueeze(0)

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = self.merge_heads(out)
        return self.W_o(out)


# ---------------- FEED FORWARD ----------------
class FeedForward(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.d_model, config.d_ff),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_ff, config.d_model),
        )

    def forward(self, x):
        return self.net(x)


# ---------------- TRANSFORMER BLOCK ----------------
class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig, layer_idx: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.d_model)
        self.norm2 = nn.LayerNorm(config.d_model)
        self.attn  = MultiHeadAttention(config, layer_idx)
        self.ffn   = FeedForward(config)

    def forward(self, x, mask, cache):
        x = x + self.attn(self.norm1(x), mask, cache)
        x = x + self.ffn(self.norm2(x))
        return x


# ---------------- MAIN MODEL ----------------
class CachedTransformer(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb   = nn.Embedding(config.max_seq_len, config.d_model)

        self.blocks = nn.ModuleList([
            TransformerBlock(config, i) for i in range(config.n_layers)
        ])

        self.norm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # causal mask
        mask = torch.full((config.max_seq_len, config.max_seq_len), float('-inf'))
        mask = torch.triu(mask, diagonal=1)
        self.register_buffer("mask", mask)

        self.kv_cache = KVCache() if config.use_kv_cache else None

    def forward(self, input_ids, use_cache=True):
        B, T = input_ids.shape
        device = input_ids.device

        pos = torch.arange(T, device=device)

        x = self.token_emb(input_ids) + self.pos_emb(pos)

        cache = self.kv_cache if use_cache else None

        for block in self.blocks:
            x = block(x, self.mask, cache)

        x = self.norm(x)
        return self.lm_head(x)

    def reset_cache(self):
        if self.kv_cache:
            self.kv_cache.clear()

    @property
    def cache_stats(self):
        if not self.kv_cache:
            return {'enabled': False}

        return {
            'enabled': True,
            'seq_len': self.kv_cache.seq_len,
            'size_kb': round(self.kv_cache.size_bytes / 1024, 2)
        }