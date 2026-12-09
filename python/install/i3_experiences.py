"""I-3 : expériences micrograd (sorties réelles reprises dans le guide).

uv run python python/install/i3_experiences.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from install import i3_micrograd as mg  # noqa: E402

V = mg.Value

print("## 1. Dérivée analytique (backward) contre dérivée numérique (différence centrée)")


def f(x):
    return (x * x * 3 + x.tanh() * 2 - (x + 1).exp() / 4) if isinstance(x, V) else None


def f_float(x):
    import math

    return 3 * x * x + 2 * math.tanh(x) - math.exp(x + 1) / 4


x = V(0.8)
y = f(x)
y.backward()
h = 1e-6
num = (f_float(0.8 + h) - f_float(0.8 - h)) / (2 * h)
print(f"backward : {x.grad:.9f}   numérique : {num:.9f}   écart : {abs(x.grad - num):.1e}")

print("\n## 2. Piège : '=' au lieu de '+=' quand un nœud sert deux fois")


class BadValue(V):
    __slots__ = ()

    def __add__(self, other):
        out = BadValue(self.data + other.data, (self, other), "+")

        def _backward():
            self.grad = out.grad  # BUG : écrase au lieu d'accumuler
            other.grad = out.grad

        out._backward = _backward
        return out


for cls, name in ((V, "correct (+=)"), (BadValue, "bogué (=)")):
    a = cls(3.0)
    c = a + a
    c.backward()
    print(f"{name:14s} : c = a + a, dc/da = {a.grad:.1f}   (attendu 2.0)")
# Cas où le bug se cache : c = a*b + a. Le backward de '+' passe en premier (écrase), puis
# celui de '*' ajoute sa part : le résultat est juste par chance d'ordre.
a, b = BadValue(2.0), BadValue(-3.0)
prod = V.__mul__(a, b)
c = BadValue(prod.data + a.data, (prod, a), "+")


def _bw():
    prod.grad = c.grad
    a.grad = c.grad


c._backward = _bw
c.backward()
print(f"bogué, c = a*b + a : dc/da = {a.grad:.1f} (attendu -2.0) : bug masqué par l'ordre")

print("\n## 3. Deux backward successifs : PyTorch accumule seulement dans les feuilles")
a = V(2.0)
y = a * 3
y.backward()
y.backward()
at = torch.tensor(2.0, requires_grad=True)
yt = at * 3
yt.backward(retain_graph=True)
yt.backward()
print(f"micrograd a.grad = {a.grad}   PyTorch a.grad = {at.grad.item()}")

print("\n## 4. Taille du graphe et vitesse : pourquoi on passera aux tenseurs")
X, ylab = mg.make_moons(40, seed=0)
mg.seed(0)
model = mg.MLP(2, [16, 16, 1])
t0 = time.perf_counter()
loss = sum(((1 + -yi * model(xi)).relu() for xi, yi in zip(X, ylab, strict=True)), V(0.0))
t1 = time.perf_counter()
loss.backward()
t2 = time.perf_counter()
n_nodes = len(mg.topo_order(loss))
print(f"paramètres : {len(model.parameters())}   nœuds du graphe : {n_nodes}")
print(f"micrograd : forward {1000 * (t1 - t0):.1f} ms, backward {1000 * (t2 - t1):.1f} ms")
torch.manual_seed(0)
net = torch.nn.Sequential(
    torch.nn.Linear(2, 16),
    torch.nn.Tanh(),
    torch.nn.Linear(16, 16),
    torch.nn.Tanh(),
    torch.nn.Linear(16, 1),
).double()
Xt, yt_ = torch.tensor(X, dtype=torch.float64), torch.tensor(ylab, dtype=torch.float64)
t0 = time.perf_counter()
lt = torch.relu(1 - yt_ * net(Xt).squeeze(1)).sum()
t1 = time.perf_counter()
lt.backward()
t2 = time.perf_counter()
print(
    f"PyTorch   : forward {1000 * (t1 - t0):.2f} ms, backward {1000 * (t2 - t1):.2f} ms (même taille)"
)

print("\n## 5. Entraînement sur deux demi-lunes (MLP 2-8-8-1, perte charnière, 60 pas)")
X, ylab = mg.make_moons(40, seed=0)
t0 = time.perf_counter()
hist = mg.train(X, ylab, steps=60, seed=0)
for k in (0, 10, 20, 40, 59):
    print(f"pas {k:2d}  perte {hist['losses'][k]:.4f}")
print(f"exactitude finale {hist['accuracy']:.3f}   durée {time.perf_counter() - t0:.1f} s")
