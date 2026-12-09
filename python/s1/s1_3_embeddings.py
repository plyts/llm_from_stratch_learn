"""S1-3 Embeddings : des identifiants aux vecteurs, avec la position.

Shapes (B = batch, T = longueur de la séquence <= context_length, V = vocabulaire, C = d_model) :
    idx             (B, T)    int64
    tok_emb.weight  (V, C)
    pos_emb.weight  (context_length, C)
    tok             (B, T, C)  = tok_emb.weight[idx]
    pos             (T, C)     = pos_emb.weight[0..T-1]
    x               (B, T, C)  = tok + pos  (diffusion sur B)
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


def embedding_lookup(W: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """(V, C), (...) -> (..., C) : on lit la ligne ids de la table. C'est tout nn.Embedding."""
    return W[ids]


def one_hot_matmul(W: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Même résultat, version « couche linéaire » : one_hot (..., V) @ W (V, C) -> (..., C)."""
    return F.one_hot(ids, W.shape[0]).to(W.dtype) @ W


def count_embedding_params(vocab_size: int, context_length: int, d_model: int) -> int:
    return vocab_size * d_model + context_length * d_model


class GPTEmbeddings(nn.Module):
    """Entrée de GPT-2 : embedding du token + embedding (appris) de la position."""

    def __init__(self, vocab_size: int, context_length: int, d_model: int, std: float = 0.02):
        super().__init__()
        self.context_length = context_length
        self.tok_emb = nn.Embedding(vocab_size, d_model)  # (V, C)
        self.pos_emb = nn.Embedding(context_length, d_model)  # (context_length, C)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=std)  # initialisation de GPT-2
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=std)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        _B, T = idx.shape
        if T > self.context_length:
            raise ValueError(f"séquence de {T} tokens > context_length = {self.context_length}")
        tok = self.tok_emb(idx)  # (B, T, C)
        pos = self.pos_emb(torch.arange(T, device=idx.device))  # (T, C)
        return tok + pos  # (B, T, C) : pos est diffusé sur le batch


def sinusoidal_positions(T: int, d_model: int) -> torch.Tensor:
    """Positions fixes du Transformer original : PE[p, 2i] = sin(p / 10000^(2i/d)), PE[p, 2i+1] = cos(...)."""
    if d_model % 2:
        raise ValueError(f"d_model doit être pair, reçu {d_model}")
    pos = torch.arange(T, dtype=torch.float64)[:, None]  # (T, 1)
    i2 = torch.arange(0, d_model, 2, dtype=torch.float64)  # (d/2,) = 2i
    angle = pos / torch.pow(10000.0, i2 / d_model)  # (T, d/2)
    pe = torch.empty(T, d_model, dtype=torch.float64)
    pe[:, 0::2] = torch.sin(angle)
    pe[:, 1::2] = torch.cos(angle)
    assert math.isfinite(float(pe.abs().max()))
    return pe.float()
