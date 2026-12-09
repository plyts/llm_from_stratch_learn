"""I-2 : petites expériences qui montrent POURQUOI chaque pièce existe.

    uv run python python/install/i2_experiences.py
Chaque expérience affiche une sortie réelle ; les pièges du guide en viennent.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from install import i2_pytorch as i2  # noqa: E402

torch.manual_seed(0)
print(f"torch {torch.__version__} | threads {torch.get_num_threads()}")

print("\n## 1. Broadcasting : (B,) + (B,1) ne donne pas (B,)")
pred = torch.tensor([1.0, 2.0, 3.0])  # (3,)
target = torch.tensor([[1.0], [2.0], [3.0]])  # (3, 1)
diff = pred - target
print("pred", tuple(pred.shape), "- target", tuple(target.shape), "->", tuple(diff.shape))
print("MSE naïve      :", (diff**2).mean().item(), " (fausse : moyenne sur 9 paires)")
print("MSE correcte   :", ((pred - target.squeeze(1)) ** 2).mean().item())

print("\n## 2. Softmax naïf : exp(1000) déborde")
z = torch.tensor([[1000.0, 1001.0, 1002.0]])
naive = torch.log(torch.exp(z) / torch.exp(z).sum(dim=-1, keepdim=True))
print("naïf   :", naive.tolist())
print("stable :", [[round(v, 6) for v in i2.log_softmax(z)[0].tolist()]])

print("\n## 3. Sans zero_grad, les gradients s'accumulent")
w = torch.tensor([2.0], requires_grad=True)
for i in range(3):
    (w * 3).sum().backward()
    print(f"backward n°{i + 1} : w.grad = {w.grad.item()}")

print("\n## 4. Gradient de la couche linéaire : main vs autograd")
g = torch.Generator().manual_seed(1)
x, W, b, dy = (torch.randn(*s, generator=g) for s in ((4, 5), (3, 5), (3,), (4, 3)))
dx, dW, db = i2.linear_backward(x, W, b, dy)
xr, Wr, br = (t.clone().requires_grad_(True) for t in (x, W, b))
i2.linear_forward(xr, Wr, br).backward(dy)
for name, a, r in (("dx", dx, xr.grad), ("dW", dW, Wr.grad), ("db", db, br.grad)):
    print(f"{name} {tuple(a.shape)} écart max = {(a - r).abs().max().item():.2e}")

print("\n## 5. Entraînement : 2 nuages, MLP 2-16-2, SGD lr=0.1")
X, y = i2.make_blobs(64, seed=0)
t0 = time.perf_counter()
hist = i2.train(X, y, steps=200, lr=0.1, seed=0)
dt = time.perf_counter() - t0
for s in (0, 25, 50, 100, 199):
    print(f"pas {s:3d}  perte {hist['losses'][s]:.4f}")
print(f"correct {hist['correct']}/64 | paramètres {i2.count_params(hist['model'])} | {dt:.2f} s")
