"""S2-1 : expériences sur la perte (sorties réelles, CPU).

uv run python python/s2/s2_1_experiences.py            # expériences
uv run python python/s2/s2_1_experiences.py --bench    # + écrit benchmarks/results/s2_1_ce.csv

Le pré-entraînement complet est dans s2_1_train.py (plus long, capture séparée).
"""

from __future__ import annotations

import csv
import datetime as dt
import math
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from s1.s1_6_gpt import GPTConfig, GPTModel  # noqa: E402

from s2 import s2_1_pretrain as pt  # noqa: E402
from s2 import s2_1_train as tr  # noqa: E402


def titre(t: str) -> None:
    print(f"\n## {t}")


def naive_ce(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """softmax « à la lettre » : exp(z) / Σ exp(z), puis -log. Déborde pour de grands logits."""
    z = logits.reshape(-1, logits.shape[-1])
    p = torch.exp(z) / torch.exp(z).sum(-1, keepdim=True)
    return -torch.log(p.gather(-1, targets.reshape(-1, 1))).mean()


def main() -> int:
    torch.manual_seed(0)

    titre("1. Entropie croisée à la main contre F.cross_entropy")
    logits = torch.randn(8, 128, 50257)
    targets = torch.randint(0, 50257, (8, 128))
    a = pt.cross_entropy(logits, targets)
    b = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
    print(f"  logits (8, 128, 50257) ~ N(0, 1) : main {float(a):.6f} | PyTorch {float(b):.6f}")
    print(f"  écart absolu : {abs(float(a) - float(b)):.2e}")

    titre("2. Pourquoi soustraire le max : softmax naïf contre log-sum-exp (float32)")
    for big in (10.0, 80.0, 89.0, 1000.0):
        z = torch.tensor([[[big, 0.0, -1.0]]])
        y = torch.tensor([[0]])
        print(
            f"  logits [{big:g}, 0, -1], cible 0 : naïf {float(naive_ce(z, y)):.6f} | "
            f"stable {float(pt.cross_entropy(z, y)):.6f} | exp({big:g}) en float32 = "
            f"{float(torch.exp(torch.tensor(big))):.3e}"
        )

    titre("3. Perte et perplexité")
    for loss in (math.log(50257), 7.0, 5.0, 3.0, 1.0, 0.1):
        print(f"  perte {loss:6.3f} -> perplexité {pt.perplexity(loss):10.1f}")

    titre("4. Perte d'un GPT non entraîné sur le corpus figé (preset cpu, 10 batches de val)")
    p = tr.PRESETS["cpu"]
    cfg = GPTConfig(
        vocab_size=50257,
        context_length=p.context_length,
        d_model=p.d_model,
        n_heads=p.n_heads,
        n_layers=p.n_layers,
        dropout=p.dropout,
    )
    model = GPTModel(cfg)
    _, val_ids = tr.split_corpus()
    val_dl = tr.create_dataloader(
        val_ids, p.batch_size, p.context_length, p.context_length, shuffle=False, drop_last=False
    )
    v0 = pt.evaluate(model, val_dl, max_batches=10)
    print(
        f"  ln(50257) = {math.log(50257):.4f} | perte mesurée = {v0:.4f} | écart {v0 - math.log(50257):+.4f}"
    )

    titre("4b. Pourquoi sous ln V ? Tête liée à wte contre tête séparée (3 graines)")
    xs = [b for i, b in enumerate(val_dl) if i < 10]
    rep = sum(int((x == y).sum()) for x, y in xs) / sum(y.numel() for _, y in xs)
    print(f"  positions où la cible répète le token d'entrée : {rep:.2%}")
    for tie in (True, False):
        res = []
        for seed in range(3):
            torch.manual_seed(seed)
            m = GPTModel(
                GPTConfig(
                    vocab_size=50257,
                    context_length=p.context_length,
                    d_model=p.d_model,
                    n_heads=p.n_heads,
                    n_layers=p.n_layers,
                    dropout=p.dropout,
                    tie_weights=tie,
                )
            )
            res.append(pt.evaluate(m, xs))
        print(f"  tie_weights={tie!s:5} : pertes initiales {', '.join(f'{r:.4f}' for r in res)}")
    torch.manual_seed(0)
    m = GPTModel(cfg).eval()
    with torch.no_grad():
        same, other = [], []
        for x, y in xs:
            nll = -torch.log_softmax(m(x), -1).gather(-1, y.unsqueeze(-1)).squeeze(-1)
            same.append(nll[x == y])
            other.append(nll[x != y])
    a, b = torch.cat(same), torch.cat(other)
    print(
        f"  tête liée, graine 0 : perte {a.mean():.3f} sur les {a.numel()} positions répétées, "
        f"{b.mean():.3f} sur les {b.numel()} autres"
    )

    titre("5. Planning du taux d'apprentissage (preset cpu)")
    sched = dict(max_lr=p.max_lr, min_lr=p.min_lr, warmup=p.warmup, total=p.steps)
    for s in (0, 14, 29, 30, 180, 330, 480, 629):
        print(f"  pas {s:4d} : lr = {pt.lr_at(s, **sched):.3e}")

    titre("6. Surapprendre UN batch : test de santé de la boucle")
    torch.manual_seed(1)
    small = GPTModel(
        GPTConfig(
            vocab_size=50257, context_length=64, d_model=64, n_heads=2, n_layers=2, dropout=0.0
        )
    )
    train_ids, _ = tr.split_corpus()
    x = train_ids[:256].view(4, 64)
    y = train_ids[1:257].view(4, 64)
    opt = torch.optim.AdamW(small.parameters(), lr=3e-3, weight_decay=0.0)
    for step in range(201):
        loss = pt.train_step(small, opt, x, y)
        if step % 50 == 0:
            print(f"  pas {step:3d} : perte sur ce batch {loss:.4f}")
    print("  un seul batch, 256 tokens : la perte doit tendre vers 0 ; sinon la boucle a un bug")

    if "--bench" in sys.argv:
        bench()
    return 0


def chrono(fn, n: int = 5) -> float:
    fn()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t0) / n


def bench() -> None:
    titre("7. Banc d'essai : entropie croisée (avant + arrière, CPU, float32)")
    machine = f"IA cloud Linux CPU {os.cpu_count()} vCPU, Python {platform.python_version()}"
    now = dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M")
    rows = []
    g = torch.Generator().manual_seed(3)
    for N in (1024, 4096):
        z = torch.randn(N, 50257, generator=g, requires_grad=True)
        t = torch.randint(0, 50257, (N,), generator=g)
        for name, fn in (("main", pt.cross_entropy), ("pytorch", F.cross_entropy)):
            s = chrono(lambda fn=fn, z=z, t=t: fn(z, t).backward())
            print(f"  {name:8s} N = {N:5d} × V = 50257 : {s * 1e3:8.1f} ms")
            rows.append([now, machine, name, N, 50257, f"{s * 1e3:.1f}"])
    out = ROOT / "benchmarks" / "results" / "s2_1_ce.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["date", "machine", "implementation", "N", "V", "ms_avant_arriere"])
        w.writerows(rows)
    print(f"  écrit : {out.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
