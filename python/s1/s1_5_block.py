"""S1-5 Bloc Transformer : le motif répété 12 fois dans GPT-2 124M.

    x = x + attn(ln_1(x))      # communiquer : chaque token lit les tokens passés
    x = x + mlp(ln_2(x))       # calculer : chaque token transforme son propre vecteur

Shapes : tout reste (B, T, C) ; seule la couche cachée du MLP passe par (B, T, 4C).
"""

from __future__ import annotations

import math

import torch
from torch import nn

from s1.s1_4_attention import CausalSelfAttention, count_attention_params


class LayerNorm(nn.Module):
    """Normalise chaque vecteur (dernière dimension) : moyenne 0, variance 1, puis gamma, beta."""

    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))  # gamma
        self.bias = nn.Parameter(torch.zeros(d_model))  # beta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)  # (B, T, 1)
        var = x.var(dim=-1, keepdim=True, unbiased=False)  # variance biaisée, comme PyTorch
        return (x - mean) / torch.sqrt(var + self.eps) * self.weight + self.bias


def gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    """GELU, approximation tanh utilisée par GPT-2."""
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x**3)))


class MLP(nn.Module):
    """C -> 4C -> GELU -> C, appliqué à chaque token séparément."""

    def __init__(self, d_model: int, dropout: float = 0.0):
        super().__init__()
        self.c_fc = nn.Linear(d_model, 4 * d_model)
        self.c_proj = nn.Linear(4 * d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(
            self.c_proj(gelu_tanh(self.c_fc(x)))
        )  # (B, T, C) -> (B, T, 4C) -> (B, T, C)


def count_block_params(d_model: int) -> int:
    """attention 4C² + 4C, MLP 8C² + 5C, deux LayerNorm 4C : 12C² + 13C."""
    mlp = d_model * 4 * d_model + 4 * d_model + 4 * d_model * d_model + d_model
    return count_attention_params(d_model) + mlp + 2 * 2 * d_model


class TransformerBlock(nn.Module):
    """Bloc pré-normalisé de GPT-2 : la normalisation se fait AVANT chaque sous-couche."""

    def __init__(self, d_model: int, n_heads: int, context_length: int, dropout: float = 0.0):
        super().__init__()
        self.ln_1 = LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, context_length, dropout)
        self.ln_2 = LayerNorm(d_model)
        self.mlp = MLP(d_model, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))  # (B, T, C)
        x = x + self.mlp(self.ln_2(x))  # (B, T, C)
        return x
