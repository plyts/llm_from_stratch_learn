"""S1-6 GPT-2 124M complet : du texte (ids) aux logits, puis génération gloutonne.

    idx (B, T) -> wte + wpe -> dropout -> 12 blocs -> ln_f -> lm_head -> logits (B, T, V)

Les noms des sous-modules suivent GPT-2 (wte, wpe, h.<i>, ln_f, lm_head) : en S2-3, les poids
publiés par OpenAI se chargeront nom par nom.

Architecture et init réduite des couches résiduelles : papier GPT-2 (Radford et al., 2019). Lecture
« N = 2L » de cette init, comme dans nanoGPT d'Andrej Karpathy (https://github.com/karpathy/nanoGPT,
MIT). Code réécrit, aucun fichier copié (voir CREDITS.md).
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from s1.s1_5_block import LayerNorm, TransformerBlock, count_block_params  # noqa: E402


@dataclass
class GPTConfig:
    vocab_size: int = 50257  # 50 000 fusions BPE + 256 octets + <|endoftext|>
    context_length: int = 1024
    d_model: int = 768
    n_heads: int = 12
    n_layers: int = 12
    dropout: float = 0.1  # actif seulement en mode train() ; .eval() avant de générer
    tie_weights: bool = True  # lm_head.weight est wte.weight


class GPTModel(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        C = cfg.d_model
        self.wte = nn.Embedding(cfg.vocab_size, C)  # (V, C)
        self.wpe = nn.Embedding(cfg.context_length, C)  # (ctx, C)
        self.drop = nn.Dropout(cfg.dropout)
        self.h = nn.ModuleList(
            TransformerBlock(C, cfg.n_heads, cfg.context_length, cfg.dropout)
            for _ in range(cfg.n_layers)
        )
        self.ln_f = LayerNorm(C)
        self.lm_head = nn.Linear(C, cfg.vocab_size, bias=False)  # (V, C)
        self._init_weights()
        if cfg.tie_weights:
            self.lm_head.weight = self.wte.weight  # un seul Parameter, partagé

    def _init_weights(self) -> None:
        """Init de GPT-2 : N(0, 0,02) partout, biais à 0 ; les projections qui écrivent dans le
        flux résiduel (c_proj) sont divisées par sqrt(2 x n_layers), car 2 x n_layers sous-couches
        s'y additionnent."""
        resid_std = 0.02 / math.sqrt(2 * self.cfg.n_layers)
        for name, mod in self.named_modules():
            if isinstance(mod, nn.Linear):
                std = resid_std if name.endswith("c_proj") else 0.02
                nn.init.normal_(mod.weight, mean=0.0, std=std)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape  # (B, T) entiers
        if T > self.cfg.context_length:
            raise ValueError(f"T = {T} dépasse context_length = {self.cfg.context_length}")
        pos = torch.arange(T, device=idx.device)  # (T,)
        x = self.drop(self.wte(idx) + self.wpe(pos))  # (B, T, C) + (T, C) -> (B, T, C)
        for block in self.h:
            x = block(x)  # (B, T, C)
        x = self.ln_f(x)  # (B, T, C)
        return self.lm_head(x)  # (B, T, V)


def count_gpt_params(cfg: GPTConfig) -> int:
    """V·C (wte) + ctx·C (wpe) + L·(12C² + 13C) + 2C (ln_f) [+ V·C si la tête n'est pas liée]."""
    C, V = cfg.d_model, cfg.vocab_size
    n = V * C + cfg.context_length * C + cfg.n_layers * count_block_params(C) + 2 * C
    return n if cfg.tie_weights else n + V * C


@torch.no_grad()
def generate_greedy(
    model: nn.Module, idx: torch.Tensor, max_new_tokens: int, context_length: int
) -> torch.Tensor:
    """Ajoute max_new_tokens tokens, chacun = argmax des logits de la dernière position.

    Le modèle ne voit jamais plus de context_length tokens : on garde les derniers.
    Pense à model.eval() avant : sinon le dropout rend la génération aléatoire.
    """
    for _ in range(max_new_tokens):
        ctx = idx[:, -context_length:]  # (B, min(T, ctx))
        logits = model(ctx)  # (B, t, V)
        nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)  # (B, 1)
        idx = torch.cat([idx, nxt], dim=1)  # (B, T + 1)
    return idx
