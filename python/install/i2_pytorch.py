"""I-2 Remise à niveau PyTorch — code de référence.

Tout ce dont GPT-2 aura besoin plus tard, en version miniature :
shapes et broadcasting, gradient d'une couche linéaire calculé à la main,
entropie croisée numériquement stable, nn.Module, boucle d'entraînement.

Notation des shapes : B = batch, T = longueur de séquence, d_in / d_out = dimensions.
"""

from __future__ import annotations

import torch
import torch.nn as nn

# ---------------------------------------------------------------- broadcasting


def broadcast_shape(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    """Shape résultant du broadcasting de deux shapes (règle NumPy/PyTorch).

    On aligne les shapes par la droite ; deux dimensions sont compatibles si elles
    sont égales ou si l'une vaut 1. Lève ValueError sinon.
    """
    out = []
    n = max(len(a), len(b))
    pa = (1,) * (n - len(a)) + tuple(a)  # complète à gauche avec des 1
    pb = (1,) * (n - len(b)) + tuple(b)
    for da, db in zip(pa, pb, strict=True):
        if da == db or db == 1:
            out.append(da)
        elif da == 1:
            out.append(db)
        else:
            raise ValueError(f"shapes incompatibles : {a} et {b}")
    return tuple(out)


# ------------------------------------------------------ couche linéaire à la main


def linear_forward(x: torch.Tensor, W: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """y = x @ W.T + b.   x: (..., d_in)  W: (d_out, d_in)  b: (d_out,)  ->  y: (..., d_out)"""
    return x @ W.T + b  # (..., d_in) @ (d_in, d_out) -> (..., d_out) ; + b diffusé


def linear_backward(
    x: torch.Tensor, W: torch.Tensor, b: torch.Tensor, dy: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gradients de y = x @ W.T + b, sans autograd.

    dy: (..., d_out) = dL/dy.  Renvoie dx (..., d_in), dW (d_out, d_in), db (d_out,).
    Les dimensions de tête (B, T, ...) sont aplaties : W et b sont partagés par
    toutes les positions, donc leurs gradients SOMMENT sur ces positions.
    """
    d_in, d_out = W.shape[1], W.shape[0]
    x2 = x.reshape(-1, d_in)  # (N, d_in) avec N = B*T*...
    dy2 = dy.reshape(-1, d_out)  # (N, d_out)
    dx = (dy2 @ W).reshape(x.shape)  # (N, d_out) @ (d_out, d_in) -> (N, d_in) -> (..., d_in)
    dW = dy2.T @ x2  # (d_out, N) @ (N, d_in) -> (d_out, d_in)
    db = dy2.sum(dim=0)  # (d_out,)
    return dx, dW, db


# -------------------------------------------------------- entropie croisée stable


def log_softmax(z: torch.Tensor) -> torch.Tensor:
    """log_softmax sur la dernière dimension, stable : on retire le max avant exp."""
    m = z.max(dim=-1, keepdim=True).values  # (..., 1)
    zs = z - m  # (..., V), valeurs <= 0 : exp ne déborde pas
    return zs - torch.log(torch.exp(zs).sum(dim=-1, keepdim=True))  # (..., V)


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Moyenne de -log p(cible).  logits: (N, V)  targets: (N,) long  ->  scalaire ()."""
    lp = log_softmax(logits)  # (N, V)
    picked = lp[torch.arange(logits.shape[0]), targets]  # (N,)
    return -picked.mean()  # ()


# ------------------------------------------------------------------ nn.Module


class MLP(nn.Module):
    """Linear -> ReLU -> Linear.  (B, d_in) -> (B, d_out)."""

    def __init__(self, d_in: int, d_hidden: int, d_out: int):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hidden)  # W: (d_hidden, d_in), b: (d_hidden,)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(d_hidden, d_out)  # W: (d_out, d_hidden), b: (d_out,)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))  # (B, d_in) -> (B, d_hidden) -> (B, d_out)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def mlp_param_formula(sizes: list[int]) -> int:
    """Paramètres d'une pile de nn.Linear avec biais : somme de d_i*d_{i+1} + d_{i+1}."""
    return sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:], strict=True))


# ---------------------------------------------------------- boucle d'entraînement


def make_blobs(n: int = 64, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Deux nuages 2D bien séparés, n/2 points chacun.  X: (n, 2) float32, y: (n,) long."""
    g = torch.Generator().manual_seed(seed)
    half = n // 2
    a = torch.randn(half, 2, generator=g) * 0.5 + torch.tensor([2.0, 2.0])
    b = torch.randn(n - half, 2, generator=g) * 0.5 + torch.tensor([-2.0, -2.0])
    X = torch.cat([a, b])  # (n, 2)
    y = torch.cat([torch.ones(half), torch.zeros(n - half)]).long()  # (n,)
    return X, y


def count_correct(logits: torch.Tensor, y: torch.Tensor) -> int:
    """Nombre de prédictions justes.  logits: (N, C) -> argmax sur les CLASSES (dim=-1)."""
    return int((logits.argmax(dim=-1) == y).sum().item())


def train(
    X: torch.Tensor, y: torch.Tensor, steps: int = 200, lr: float = 0.1, seed: int = 0
) -> dict:
    """Boucle d'entraînement minimale (SGD, entropie croisée)."""
    torch.manual_seed(seed)
    model = MLP(X.shape[1], 16, 2)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    losses = []
    model.train()
    for _ in range(steps):
        opt.zero_grad()  # 1. remettre les gradients à zéro (sinon ils s'accumulent)
        logits = model(X)  # 2. forward : (n, 2)
        loss = nn.functional.cross_entropy(logits, y)  # 3. perte scalaire
        loss.backward()  # 4. backward : remplit p.grad
        opt.step()  # 5. mise à jour des poids
        losses.append(loss.item())
    model.eval()
    with torch.no_grad():
        correct = count_correct(model(X), y)
    return {"losses": losses, "correct": correct, "model": model}
