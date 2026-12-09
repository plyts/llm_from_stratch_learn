"""S2-2 Décodage : choisir le token suivant autrement qu'en prenant toujours le plus probable.

    logits (B, V) -> / température -> top-k -> top-p -> softmax -> tirage -> (B,)

Ordre appliqué ici : température, puis top-k, puis top-p (le top-p lit les probabilités après la
température et le top-k). Le noyau (top-p) : Holtzman et al., « The Curious Case of Neural Text
Degeneration », 2019. Code original.
"""

from __future__ import annotations

import torch
from torch import nn

NEG_INF = float("-inf")


def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """logits / T. T < 1 accentue les écarts (plus sûr), T > 1 les aplatit (plus varié)."""
    if temperature <= 0:
        raise ValueError(
            f"température > 0 attendue, reçu {temperature} (0 = glouton : voir sample_next)"
        )
    return logits / temperature


def entropy(probs: torch.Tensor) -> torch.Tensor:
    """-Σ p log p sur la dernière dimension, avec 0·log 0 = 0. (..., V) -> (...)."""
    logp = torch.where(probs > 0, torch.log(probs), torch.zeros_like(probs))
    return -(probs * logp).sum(dim=-1)


def top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Garde les k plus grands logits de chaque ligne (et les égalités au seuil), -inf ailleurs."""
    if k <= 0:
        raise ValueError(f"top_k > 0 attendu, reçu {k}")
    if k >= logits.shape[-1]:
        return logits
    seuil = torch.topk(logits, k, dim=-1).values[..., -1:]  # (B, 1) : le k-ième plus grand
    return logits.masked_fill(logits < seuil, NEG_INF)


def top_p_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Noyau : le plus petit ensemble de tokens, pris du plus probable au moins probable, dont la
    probabilité cumulée atteint p. Le plus probable est toujours gardé."""
    if not 0.0 < p <= 1.0:
        raise ValueError(f"top_p dans ]0, 1] attendu, reçu {p}")
    if p == 1.0:
        return logits
    sorted_logits, order = torch.sort(logits, dim=-1, descending=True)  # (B, V)
    probs = torch.softmax(sorted_logits, dim=-1)
    cum_before = torch.cumsum(probs, dim=-1) - probs  # masse des tokens AVANT celui-ci
    remove_sorted = cum_before >= p  # le 1er a cum_before = 0 < p : toujours gardé
    remove = torch.zeros_like(remove_sorted).scatter(-1, order, remove_sorted)  # ordre d'origine
    return logits.masked_fill(remove, NEG_INF)


def sample_next(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """(B, V) -> (B,) ids. temperature = 0 : argmax (glouton), filtres ignorés."""
    if temperature == 0:
        return logits.argmax(dim=-1)
    z = apply_temperature(logits, temperature)
    if top_k is not None:
        z = top_k_filter(z, top_k)
    if top_p is not None:
        z = top_p_filter(z, top_p)
    probs = torch.softmax(z, dim=-1)  # -inf -> probabilité 0
    return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)


@torch.no_grad()
def generate(
    model: nn.Module,
    idx: torch.Tensor,
    max_new_tokens: int,
    context_length: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    eos_id: int | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """(B, T) -> (B, T + n), n ≤ max_new_tokens. Une ligne qui a produit eos_id ne produit plus que
    eos_id ; la boucle s'arrête quand toutes les lignes ont fini. Appeler model.eval() avant."""
    done = torch.zeros(idx.shape[0], dtype=torch.bool, device=idx.device)
    for _ in range(max_new_tokens):
        logits = model(idx[:, -context_length:])[:, -1, :]  # (B, V) : dernière position
        nxt = sample_next(logits, temperature, top_k, top_p, generator)  # (B,)
        if eos_id is not None:
            nxt = torch.where(done, torch.full_like(nxt, eos_id), nxt)
            done = done | (nxt == eos_id)
        idx = torch.cat([idx, nxt.unsqueeze(-1)], dim=1)
        if eos_id is not None and bool(done.all()):
            break
    return idx
