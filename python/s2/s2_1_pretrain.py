"""S2-1 Perte, perplexité, pré-entraînement.

    logits (B, T, V), cibles (B, T) -> entropie croisée (scalaire) -> rétropropagation -> AdamW

Un modèle de langue s'entraîne à donner une forte probabilité au token suivant. La perte est la
moyenne, sur les B·T positions, de -log p(cible). Au départ, un modèle qui ne sait rien répartit sa
probabilité à peu près uniformément : perte ≈ ln V, soit 10,82 pour V = 50 257.

Planning du taux d'apprentissage (échauffement linéaire puis cosinus jusqu'à un plancher) : forme
utilisée dans nanoGPT d'Andrej Karpathy (https://github.com/karpathy/nanoGPT, MIT). Code réécrit,
aucun fichier copié (voir CREDITS.md).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator
from pathlib import Path

import torch
from torch import nn

Batch = tuple[torch.Tensor, torch.Tensor]


# --------------------------------------------------------------------------- perte


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Entropie croisée moyenne. logits (..., V), targets (...) entiers -> scalaire.

    log softmax(z)_c = z_c - log Σ exp(z_j). On soustrait le max avant exp (log-sum-exp) :
    exp(z - m) ≤ 1, donc pas de dépassement, et le résultat est mathématiquement identique.
    """
    z = logits.reshape(-1, logits.shape[-1])  # (N, V) avec N = B·T
    t = targets.reshape(-1)  # (N,)
    m = z.max(dim=-1, keepdim=True).values.detach()  # (N, 1) ; constante pour le gradient
    lse = m.squeeze(-1) + torch.log(torch.exp(z - m).sum(dim=-1))  # (N,) log Σ exp
    picked = z.gather(-1, t.unsqueeze(-1)).squeeze(-1)  # (N,) logit de la bonne réponse
    return (lse - picked).mean()  # moyenne de -log p(cible)


def perplexity(loss: float | torch.Tensor) -> float:
    """exp(perte) : le nombre de choix « équiprobables » auquel le modèle hésite en moyenne."""
    return math.exp(float(loss))


# ----------------------------------------------------------------------- évaluation


@torch.no_grad()
def evaluate(model: nn.Module, batches: Iterable[Batch], max_batches: int | None = None) -> float:
    """Perte moyenne sur au plus `max_batches` batches, en mode eval ; le mode d'origine est rétabli."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    total, n = 0.0, 0
    try:
        for i, (x, y) in enumerate(batches):
            if max_batches is not None and i >= max_batches:
                break
            total += float(cross_entropy(model(x.to(device)), y.to(device)))
            n += 1
    finally:
        model.train(was_training)
    if n == 0:
        raise ValueError("aucun batch à évaluer")
    return total / n


# ------------------------------------------------------------------------- planning


def lr_at(step: int, max_lr: float, min_lr: float, warmup: int, total: int) -> float:
    """Échauffement linéaire sur `warmup` pas, puis cosinus de max_lr à min_lr au pas `total`."""
    if step < warmup:
        return max_lr * (step + 1) / warmup
    if step >= total:
        return min_lr
    ratio = (step - warmup) / (total - warmup)  # 0 -> 1
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * ratio)) * (max_lr - min_lr)


# ---------------------------------------------------------------------- entraînement


def train_step(
    model: nn.Module,
    opt: torch.optim.Optimizer,
    x: torch.Tensor,
    y: torch.Tensor,
    clip: float | None = 1.0,
) -> float:
    """Un pas : remise à zéro, avant, perte, arrière, rognage de la norme du gradient, mise à jour."""
    model.train()
    opt.zero_grad(set_to_none=True)
    loss = cross_entropy(model(x), y)  # (B, T, V) contre (B, T)
    loss.backward()
    if clip is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)  # norme globale ≤ clip
    opt.step()
    return loss.item()


def _cycle(batches: Iterable[Batch]) -> Iterator[Batch]:
    """Parcourt les batches sans fin (une liste ou un DataLoader, relancé à chaque époque)."""
    while True:
        empty = True
        for b in batches:
            empty = False
            yield b
        if empty:
            raise ValueError("aucun batch d'entraînement")


def train(
    model: nn.Module,
    opt: torch.optim.Optimizer,
    train_batches: Iterable[Batch],
    val_batches: Iterable[Batch],
    steps: int,
    eval_every: int,
    eval_batches: int | None = None,
    sched: dict | None = None,
    clip: float | None = 1.0,
    log=None,
) -> dict[str, list]:
    """Boucle d'entraînement. Évalue aux pas 0, eval_every, 2·eval_every… et au dernier pas.

    sched : arguments de lr_at (max_lr, min_lr, warmup, total), ou None pour un lr constant.
    log : fonction appelée avec chaque ligne d'historique (dict), par exemple print.
    """
    device = next(model.parameters()).device
    hist: dict[str, list] = {k: [] for k in ("step", "tokens_seen", "lr", "train_loss", "val_loss")}
    tokens_seen = 0
    it = _cycle(train_batches)
    for step in range(steps):
        if sched is not None:
            for g in opt.param_groups:
                g["lr"] = lr_at(step, **sched)
        x, y = next(it)
        train_step(model, opt, x.to(device), y.to(device), clip=clip)
        tokens_seen += x.numel()
        if step % eval_every == 0 or step == steps - 1:
            row = {
                "step": step,
                "tokens_seen": tokens_seen,
                "lr": opt.param_groups[0]["lr"],
                "train_loss": evaluate(model, train_batches, eval_batches),
                "val_loss": evaluate(model, val_batches, eval_batches),
            }
            for k, v in row.items():
                hist[k].append(v)
            if log is not None:
                log(row)
    return hist


# ------------------------------------------------------------------ point de contrôle


def save_checkpoint(
    path: str | Path, model: nn.Module, opt: torch.optim.Optimizer, step: int
) -> None:
    """Poids + état de l'optimiseur (moments d'AdamW) + pas : de quoi reprendre exactement."""
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "step": step}, path)


def load_checkpoint(
    path: str | Path, model: nn.Module, opt: torch.optim.Optimizer | None = None
) -> int:
    """Recharge dans `model` (et `opt`), sur le device du modèle. Renvoie le pas enregistré."""
    device = next(model.parameters()).device
    ckpt = torch.load(path, map_location=device, weights_only=True)  # pas de code arbitraire
    model.load_state_dict(ckpt["model"])
    if opt is not None:
        opt.load_state_dict(ckpt["optimizer"])
    return int(ckpt["step"])


def pick_device(name: str = "auto") -> torch.device:
    """ "auto" : CUDA si visible, sinon CPU. "cuda" sans GPU visible : erreur explicite."""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("device cuda demandé, mais torch.cuda.is_available() est False")
        return torch.device("cuda")
    raise ValueError(f"device inconnu : {name!r} (attendu : auto, cpu ou cuda)")
