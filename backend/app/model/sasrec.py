"""Self-Attentive Sequential Recommendation (SASRec) in PyTorch."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PointwiseFeedForward(nn.Module):
    def __init__(self, hidden_size: int, inner_size: int, dropout: float) -> None:
        super().__init__()
        self.linear1 = nn.Linear(hidden_size, inner_size)
        self.linear2 = nn.Linear(inner_size, hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout(F.gelu(self.linear1(x))))


class MultiHeadSelfAttention(nn.Module):
    """Causal self-attention with separate Q/K/V projections (LoRA-friendly)."""

    def __init__(self, hidden_size: int, num_heads: int, attn_dropout: float) -> None:
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)
        self.attn_dropout = nn.Dropout(attn_dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        # x: [B, L, H], attn_mask: [B, L, L] float/bool — 1 = allow attention
        b, l, h = x.shape
        q = self.query(x).view(b, l, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.key(x).view(b, l, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.value(x).view(b, l, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        scores = scores.masked_fill(attn_mask.unsqueeze(1) == 0, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        attn = torch.nan_to_num(attn, nan=0.0)
        attn = self.attn_dropout(attn)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(b, l, h)
        return self.out_proj(out)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        inner_size: int,
        hidden_dropout: float,
        attn_dropout: float,
    ) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(hidden_size)
        self.attn = MultiHeadSelfAttention(hidden_size, num_heads, attn_dropout)
        self.dropout1 = nn.Dropout(hidden_dropout)
        self.ln2 = nn.LayerNorm(hidden_size)
        self.ffn = PointwiseFeedForward(hidden_size, inner_size, hidden_dropout)
        self.dropout2 = nn.Dropout(hidden_dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        h = self.attn(h, attn_mask)
        x = x + self.dropout1(h)
        h2 = self.ln2(x)
        h2 = self.ffn(h2)
        x = x + self.dropout2(h2)
        return x


class SASRec(nn.Module):
    def __init__(
        self,
        num_items: int,
        max_seq_len: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        num_heads: int = 2,
        inner_size: int = 256,
        hidden_dropout: float = 0.5,
        attn_dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.num_items = num_items
        self.max_seq_len = max_seq_len
        self.hidden_size = hidden_size

        self.item_embedding = nn.Embedding(num_items + 1, hidden_size, padding_idx=0)
        self.pos_embedding = nn.Embedding(max_seq_len + 1, hidden_size, padding_idx=0)

        self.layers = nn.ModuleList(
            [
                TransformerBlock(hidden_size, num_heads, inner_size, hidden_dropout, attn_dropout)
                for _ in range(num_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(hidden_size)

        nn.init.normal_(self.item_embedding.weight, std=0.02)
        nn.init.normal_(self.pos_embedding.weight, std=0.02)

    def build_attn_mask(self, item_ids: torch.Tensor) -> torch.Tensor:
        """Causal + key padding mask [B, L, L]."""
        mask = item_ids != 0
        b, l = mask.shape
        causal = torch.tril(torch.ones(l, l, device=item_ids.device, dtype=torch.bool))
        key_padding = mask.unsqueeze(2) & mask.unsqueeze(1)
        attn = causal.unsqueeze(0) & key_padding
        return attn.float()

    def forward(
        self,
        item_ids: torch.Tensor,
        positions: torch.Tensor,
        return_embeddings: bool = False,
    ) -> torch.Tensor:
        mask = item_ids != 0
        x = self.item_embedding(item_ids) + self.pos_embedding(positions)
        attn_mask = self.build_attn_mask(item_ids)

        for layer in self.layers:
            x = layer(x, attn_mask)

        x = self.ln_f(x)
        if return_embeddings:
            return x

        b = item_ids.size(0)
        lengths = mask.sum(dim=1).long()
        idx = (lengths - 1).clamp(min=0)
        last_hidden = x[torch.arange(b, device=x.device), idx]
        logits = torch.matmul(last_hidden, self.item_embedding.weight.transpose(0, 1))
        return logits
