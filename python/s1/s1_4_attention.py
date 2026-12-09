"""S1-4 Attention : chaque token construit son vecteur de sortie en regardant les tokens passés.

Shapes (B = batch, T = tokens, C = d_model, h = têtes, hd = C // h) :
    x                  (B, T, C)
    qkv = c_attn(x)    (B, T, 3C)
    q, k, v            (B, h, T, hd)   après view + transpose
    scores = q k^T     (B, h, T, T)    / sqrt(hd), futur masqué à -inf
    poids              (B, h, T, T)    softmax sur la dernière dimension
    y = poids @ v      (B, h, T, hd)
    fusion des têtes   (B, T, C)
    c_proj             (B, T, C)
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


def attention_scores(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """(..., Tq, d), (..., Tk, d) -> (..., Tq, Tk) : produits scalaires divisés par sqrt(d)."""
    return q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])


def causal_mask(T: int, device: torch.device | None = None) -> torch.Tensor:
    """(T, T) booléen ; True = position future, interdite."""
    return torch.triu(torch.ones(T, T, dtype=torch.bool, device=device), diagonal=1)


def scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = True,
    dropout: float = 0.0,
    training: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Renvoie (sortie (..., T, hd), poids (..., T, T)). Écrit à la main, comparé à F.sdpa."""
    scores = attention_scores(q, k)  # (..., T, T)
    if causal:
        scores = scores.masked_fill(causal_mask(q.shape[-2], q.device), float("-inf"))
    weights = torch.softmax(scores, dim=-1)  # chaque ligne somme à 1
    weights = F.dropout(weights, p=dropout, training=training)
    return weights @ v, weights


def count_attention_params(d_model: int) -> int:
    """c_attn (C -> 3C, avec biais) + c_proj (C -> C, avec biais) = 4C² + 4C."""
    return 3 * d_model * d_model + 3 * d_model + d_model * d_model + d_model


class CausalSelfAttention(nn.Module):
    """Attention multi-têtes causale, avec les noms de couches de GPT-2 (c_attn, c_proj)."""

    def __init__(self, d_model: int, n_heads: int, context_length: int, dropout: float = 0.0):
        super().__init__()
        if d_model % n_heads:
            raise ValueError(f"d_model = {d_model} n'est pas divisible par n_heads = {n_heads}")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.context_length = context_length
        self.dropout = dropout
        self.c_attn = nn.Linear(d_model, 3 * d_model)  # q, k, v d'un coup
        self.c_proj = nn.Linear(d_model, d_model)
        self.resid_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        if T > self.context_length:
            raise ValueError(f"séquence de {T} tokens > context_length = {self.context_length}")
        q, k, v = self.c_attn(x).split(C, dim=2)  # 3 x (B, T, C)
        # (B, T, C) -> (B, T, h, hd) -> (B, h, T, hd) : chaque tête travaille à part
        q, k, v = (t.view(B, T, self.n_heads, self.head_dim).transpose(1, 2) for t in (q, k, v))
        y, _ = scaled_dot_product_attention(
            q, k, v, causal=True, dropout=self.dropout, training=self.training
        )  # (B, h, T, hd)
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # on recolle les têtes
        return self.resid_drop(self.c_proj(y))
