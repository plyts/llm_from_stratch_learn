"""S1-2 Données : de la suite de tokens aux batches (x, y) d'entraînement.

Idée : un modèle de langage apprend à prédire le token suivant. Une fenêtre de
L + 1 tokens consécutifs donne une entrée x (les L premiers) et une cible y
(les L derniers) : y[t] = x[t + 1]. On fait glisser la fenêtre d'un pas `stride`.

Shapes (W = nombre de fenêtres, B = taille du batch, L = longueur de contexte) :
    ids               (N,)      int64
    sliding_windows   X, Y      (W, L)
    dataset[i]        x, y      (L,)
    batch du loader   x, y      (B, L)
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch.utils.data import DataLoader, Dataset


def _check(context_length: int, stride: int) -> None:
    if context_length < 1:
        raise ValueError(f"context_length doit être >= 1, reçu {context_length}")
    if stride < 1:
        raise ValueError(f"stride doit être >= 1, reçu {stride}")


def _as_tensor(ids: Sequence[int] | torch.Tensor) -> torch.Tensor:
    t = torch.as_tensor(ids, dtype=torch.int64)
    if t.dim() != 1:
        raise ValueError(f"ids doit être 1D, shape reçue {tuple(t.shape)}")
    return t


def count_windows(n_tokens: int, context_length: int, stride: int) -> int:
    """Nombre de paires (x, y) : il faut L + 1 tokens à partir de chaque départ 0, s, 2s…"""
    _check(context_length, stride)
    if n_tokens < context_length + 1:
        return 0
    return (n_tokens - context_length - 1) // stride + 1


def sliding_windows(
    ids: Sequence[int] | torch.Tensor, context_length: int, stride: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Toutes les fenêtres d'un coup : X, Y de shape (W, L).

    `unfold` ne copie rien : il crée une vue (W, L + 1) sur le même stockage.
    """
    t = _as_tensor(ids)
    W = count_windows(len(t), context_length, stride)
    if W == 0:
        empty = torch.empty((0, context_length), dtype=torch.int64)
        return empty, empty.clone()
    win = t.unfold(0, context_length + 1, stride)  # (W, L + 1), vue
    assert win.shape[0] == W
    return win[:, :-1], win[:, 1:]  # x = L premiers, y = L derniers


class SlidingWindowDataset(Dataset):
    """Dataset paresseux : ne stocke que les N tokens, découpe la fenêtre i à la demande."""

    def __init__(self, ids: Sequence[int] | torch.Tensor, context_length: int, stride: int):
        _check(context_length, stride)
        self.ids = _as_tensor(ids)  # (N,)
        self.context_length = context_length
        self.stride = stride
        self._n = count_windows(len(self.ids), context_length, stride)

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        if not 0 <= i < self._n:
            raise IndexError(i)
        start = i * self.stride
        chunk = self.ids[start : start + self.context_length + 1]  # (L + 1,)
        return chunk[:-1], chunk[1:]  # (L,), (L,)


def count_batches(n_windows: int, batch_size: int, drop_last: bool) -> int:
    if drop_last:
        return n_windows // batch_size
    return -(-n_windows // batch_size)  # division entière arrondie au-dessus


def create_dataloader(
    ids: Sequence[int] | torch.Tensor,
    batch_size: int,
    context_length: int,
    stride: int,
    shuffle: bool = True,
    drop_last: bool = True,
    seed: int = 0,
    num_workers: int = 0,
) -> DataLoader:
    """Batches (x, y) de shape (B, L). Avec shuffle, l'ordre dépend seulement de `seed`."""
    ds = SlidingWindowDataset(ids, context_length, stride)
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
        generator=gen,
    )


def train_val_split(
    ids: Sequence[int] | torch.Tensor, train_ratio: float = 0.9
) -> tuple[torch.Tensor, torch.Tensor]:
    """Coupe la suite en deux par POSITION : aucune fenêtre ne peut traverser la frontière."""
    if not 0.0 < train_ratio < 1.0:
        raise ValueError(f"train_ratio doit être dans ]0, 1[, reçu {train_ratio}")
    t = _as_tensor(ids)
    cut = int(train_ratio * len(t))
    return t[:cut], t[cut:]
