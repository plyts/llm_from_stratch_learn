"""S2-2 : expériences de décodage sur le petit GPT entraîné en S2-1 (sorties réelles, CPU).

Prérequis : le point de contrôle de S2-1 (build/checkpoints/s2_1_cpu_cpu.pt), produit par
    uv run python python/s2/s2_1_train.py --preset cpu --device cpu

uv run python python/s2/s2_2_experiences.py            # expériences
uv run python python/s2/s2_2_experiences.py --bench    # + écrit benchmarks/results/s2_2_decoding.csv
"""

from __future__ import annotations

import csv
import datetime as dt
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import tiktoken  # noqa: E402
import torch  # noqa: E402
from s1.s1_6_gpt import GPTConfig, GPTModel  # noqa: E402

from s2 import s2_1_pretrain as pt  # noqa: E402
from s2 import s2_1_train as tr  # noqa: E402
from s2 import s2_2_decoding as dec  # noqa: E402

CKPT = ROOT / "build" / "checkpoints" / "s2_1_cpu_cpu.pt"
PROMPTS = ["La perte d'entraînement", "def forward(self, x):"]
SETTINGS = [
    ("glouton", dict(temperature=0.0)),
    ("T=0,7 top-k=40", dict(temperature=0.7, top_k=40)),
    ("T=1,0 top-p=0,9", dict(temperature=1.0, top_p=0.9)),
    ("T=1,5 sans filtre", dict(temperature=1.5)),
]


def titre(t: str) -> None:
    print(f"\n## {t}")


def load_model() -> GPTModel:
    if not CKPT.exists():
        raise SystemExit(
            f"point de contrôle absent : lance d'abord s2_1_train.py --preset cpu ({CKPT.name})"
        )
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
    step = pt.load_checkpoint(CKPT, model)
    print(
        f"modèle S2-1 rechargé : pas {step}, {sum(t.numel() for t in model.parameters()):,} paramètres"
    )
    return model.eval()


def repetition(ids: list[int], n: int = 4) -> float:
    """Part des n-grammes déjà vus plus tôt dans la même suite (0 = aucune répétition)."""
    grams = [tuple(ids[i : i + n]) for i in range(len(ids) - n + 1)]
    seen, rep = set(), 0
    for g in grams:
        rep += g in seen
        seen.add(g)
    return rep / max(1, len(grams))


def main() -> int:
    enc = tiktoken.get_encoding("gpt2")
    model = load_model()
    ctx = model.cfg.context_length

    titre("1. Distribution du token suivant après « def forward(self, x): » (T = 1)")
    idx = torch.tensor([enc.encode(PROMPTS[1])])
    with torch.no_grad():
        logits = model(idx)[:, -1, :]  # (1, V)
    probs = torch.softmax(logits, -1)[0]
    top = torch.topk(probs, 8)
    for pr, i in zip(top.values.tolist(), top.indices.tolist(), strict=True):
        print(f"  {pr:7.4f}  {i:6d}  {enc.decode([i])!r}")
    for T in (0.5, 1.0, 1.5, 2.0):
        pT = torch.softmax(dec.apply_temperature(logits, T), -1)
        noyau = int(torch.isfinite(dec.top_p_filter(dec.apply_temperature(logits, T), 0.9)).sum())
        print(
            f"  T = {T:3.1f} : entropie {float(dec.entropy(pT)):.3f} nats | p(max) {float(pT.max()):.4f} | "
            f"noyau p = 0,9 : {noyau} tokens"
        )

    titre("2. Taille du noyau (top-p = 0,9, T = 1) sur 1 024 positions de validation")
    _, val_ids = tr.split_corpus()
    x = val_ids[: 8 * ctx].view(8, ctx)
    with torch.no_grad():
        lg = model(x).reshape(-1, 50257)  # (1024, V)
    sizes = torch.isfinite(dec.top_p_filter(lg, 0.9)).sum(-1).float()
    q = torch.quantile(sizes, torch.tensor([0.1, 0.5, 0.9]))
    print(
        f"  min {int(sizes.min())} | 10 % {q[0]:.0f} | médiane {q[1]:.0f} | 90 % {q[2]:.0f} | max {int(sizes.max())}"
    )
    print(f"  positions où le noyau tient en 1 token : {float((sizes == 1).float().mean()):.1%}")
    print("  un top-k fixe garderait le même nombre de tokens partout")

    titre("3. Mêmes débuts, quatre réglages (60 tokens, graine 0)")
    for prompt in PROMPTS:
        idx = torch.tensor([enc.encode(prompt)])
        for name, kw in SETTINGS:
            out = dec.generate(
                model, idx, 60, ctx, generator=torch.Generator().manual_seed(0), **kw
            )
            print(f"  [{name}] {enc.decode(out[0].tolist())!r}")

    titre("4. Répétition : part des 4-grammes déjà vus (5 suites de 100 tokens par réglage)")
    idx = torch.tensor([enc.encode(PROMPTS[0])])
    for name, kw in SETTINGS:
        reps, distinct = [], set()
        for seed in range(5):
            out = dec.generate(
                model, idx, 100, ctx, generator=torch.Generator().manual_seed(seed), **kw
            )
            gen = out[0, idx.shape[1] :].tolist()
            reps.append(repetition(gen))
            distinct.add(tuple(gen))
        print(
            f"  {name:18s} : répétition moyenne {sum(reps) / len(reps):.3f} | suites distinctes {len(distinct)}/5"
        )

    titre("5. Reproductibilité")
    kw = dict(temperature=1.0, top_p=0.9)
    a = dec.generate(model, idx, 30, ctx, generator=torch.Generator().manual_seed(42), **kw)
    b = dec.generate(model, idx, 30, ctx, generator=torch.Generator().manual_seed(42), **kw)
    c = dec.generate(model, idx, 30, ctx, generator=torch.Generator().manual_seed(43), **kw)
    print(
        f"  graine 42 deux fois : identiques = {torch.equal(a, b)} | graine 43 : identique = {torch.equal(a, c)}"
    )

    if "--bench" in sys.argv:
        bench(model)
    return 0


def chrono(fn, n: int = 20) -> float:
    fn()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t0) / n


def bench(model: GPTModel) -> None:
    titre("6. Banc d'essai : coût du choix du token contre un forward (CPU, float32)")
    machine = f"IA cloud Linux CPU {os.cpu_count()} vCPU, Python {platform.python_version()}"
    now = dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M")
    rows = []
    g = torch.Generator().manual_seed(5)
    for B in (1, 8):
        z = torch.randn(B, 50257, generator=g)
        for name, kw in (
            ("glouton", dict(temperature=0.0)),
            ("top_k_40", dict(temperature=1.0, top_k=40)),
            ("top_p_0.9", dict(temperature=1.0, top_p=0.9)),
        ):
            s = chrono(lambda kw=kw, z=z: dec.sample_next(z, generator=g, **kw))
            print(f"  {name:10s} B = {B} : {s * 1e3:7.3f} ms par pas")
            rows.append([now, machine, name, B, 50257, f"{s * 1e3:.3f}"])
        x = torch.randint(0, 50257, (B, model.cfg.context_length), generator=g)
        with torch.no_grad():
            s = chrono(lambda x=x: model(x), n=5)
        print(
            f"  forward    B = {B} : {s * 1e3:7.3f} ms (T = {model.cfg.context_length}, modèle S2-1)"
        )
        rows.append([now, machine, "forward_modele_s2_1", B, 50257, f"{s * 1e3:.3f}"])
    out = ROOT / "benchmarks" / "results" / "s2_2_decoding.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["date", "machine", "mesure", "B", "V", "ms"])
        w.writerows(rows)
    print(f"  écrit : {out.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
