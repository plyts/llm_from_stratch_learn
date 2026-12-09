"""S1-2 : expériences sur la fenêtre glissante (sorties réelles, CPU).

    uv run python python/s1/s1_2_experiences.py            # expériences
    uv run python python/s1/s1_2_experiences.py --bench    # + écrit benchmarks/results/s1_2_dataloader.csv

Corpus : le même que S1-1 (textes et code Python du dépôt), tokenisé avec GPT-2 (tiktoken).
"""

from __future__ import annotations

import csv
import datetime as dt
import os
import platform
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import tiktoken  # noqa: E402
import torch  # noqa: E402

from s1 import s1_2_data as data  # noqa: E402
from s1.s1_1_experiences import corpus_code, corpus_texte  # noqa: E402


def titre(t: str) -> None:
    print(f"\n## {t}")


def mio(n_bytes: int) -> str:
    return f"{n_bytes / 2**20:.1f} Mio"


def main() -> int:
    enc = tiktoken.get_encoding("gpt2")

    titre("1. Une phrase, trois pas (L = 4)")
    ids = enc.encode("Le chat dort sur le tapis rouge du salon.")
    print(f"{len(ids)} tokens : {[enc.decode([i]) for i in ids]}")
    for stride in (1, 2, 4):
        X, Y = data.sliding_windows(ids, 4, stride)
        print(f"  stride {stride} : {len(X)} fenêtres ; X.shape = {tuple(X.shape)}")
        for x, y in zip(X[:2], Y[:2], strict=True):
            print(f"    x = {enc.decode(x.tolist())!r:28} -> y = {enc.decode(y.tolist())!r}")

    texte = corpus_texte() + "\n" + corpus_code()
    ids = torch.tensor(enc.encode(texte, disallowed_special=()), dtype=torch.int64)
    N = len(ids)
    titre(f"2. Le pas fixe la taille de l'époque (corpus : {N} tokens, L = 256)")
    for stride in (1, 64, 128, 256):
        W = data.count_windows(N, 256, stride)
        print(
            f"  stride {stride:>3} : {W:>6} fenêtres ; {W * 256:>9} cibles par époque ; "
            f"chaque token vu ~{W * 256 / N:.1f} fois"
        )

    titre("3. Mémoire : vue unfold contre copie (L = 256, stride 1)")
    X, _ = data.sliding_windows(ids, 256, 1)
    copie = X.contiguous()
    print(f"  ids            : {tuple(ids.shape)} -> {mio(ids.nbytes)}")
    print(
        f"  X (vue)        : {tuple(X.shape)}, même stockage que ids = "
        f"{X.untyped_storage().data_ptr() == ids.untyped_storage().data_ptr()}"
    )
    print(f"  X.contiguous() : {tuple(copie.shape)} -> {mio(copie.nbytes)} (copie)")
    W1024 = data.count_windows(N, 1024, 1)
    print(
        f"  calcul, L = 1024 : X et Y copiés = 2 x {W1024} x 1024 x 8 octets = "
        f"{mio(2 * W1024 * 1024 * 8)}"
    )
    ds = data.SlidingWindowDataset(ids, 1024, 1)
    print(
        f"  SlidingWindowDataset(L = 1024) : {len(ds)} fenêtres, garde seulement {mio(ds.ids.nbytes)}"
    )
    del copie

    titre("4. Mélange reproductible (ids remplacés par leurs positions : x[0] = départ)")
    pos = torch.arange(N)
    for seed in (0, 0, 1):
        dl = data.create_dataloader(pos, 4, 8, 8, shuffle=True, seed=seed)
        x, _ = next(iter(dl))
        print(f"  seed {seed} : départs du premier batch = {x[:, 0].tolist()}")

    titre("5. Fuite train/val : découper les FENÊTRES au hasard ou la SUITE par position ?")
    L, stride = 64, 1
    W = data.count_windows(N, L, stride)
    rng = random.Random(0)
    order = list(range(W))
    rng.shuffle(order)
    n_val = W // 10
    val_w, train_w = order[:n_val], order[n_val:]
    train_pos = _covered(train_w, L, stride)
    val_pos = _covered(val_w, L, stride)
    print(
        f"  fenêtres au hasard (stride {stride}, L = {L}) : {len(val_pos & train_pos) / len(val_pos):.1%} "
        "des positions de val aussi vues en train"
    )
    train, val = data.train_val_split(ids, 0.9)
    Xt, Yt = data.sliding_windows(train, L, stride)
    Xv, Yv = data.sliding_windows(val, L, stride)
    cut = len(train)
    tp = set(range(1, len(train)))
    vp = {cut + p for p in range(1, len(val))}
    print(
        f"  découpe par position (90 %) : train {len(train)} tokens / {len(Xt)} fenêtres ; "
        f"val {len(val)} tokens / {len(Xv)} fenêtres ; positions communes : {len(tp & vp)}"
    )
    del Yt, Yv

    if "--bench" in sys.argv:
        bench(ids)
    return 0


def _covered(windows: list[int], L: int, stride: int) -> set[int]:
    """Positions des cibles couvertes par une liste de fenêtres (cible = positions start+1..start+L)."""
    out: set[int] = set()
    for w in windows:
        s = w * stride
        out.update(range(s + 1, s + L + 1))
    return out


def bench(ids: torch.Tensor) -> None:
    titre("6. Banc d'essai du DataLoader (époques répétées >= 1 s, CPU, num_workers = 0)")
    machine = f"IA cloud Linux CPU {os.cpu_count()} vCPU, Python {platform.python_version()}"
    rows = []
    for L, stride, B, shuffle in ((256, 256, 8, True), (256, 1, 8, True), (1024, 1024, 4, True)):
        dl = data.create_dataloader(ids, B, L, stride, shuffle=shuffle, seed=0)
        t0 = time.perf_counter()
        n_tok = n_b = epochs = 0
        while time.perf_counter() - t0 < 1.0:  # au moins 1 s de mesure
            for x, _y in dl:
                n_tok += x.numel()
                n_b += 1
            epochs += 1
        dt_s = time.perf_counter() - t0
        tps = n_tok / dt_s
        print(
            f"  L={L:>4} stride={stride:>4} B={B} : {epochs:>3} époque(s), {n_b:>6} batches, "
            f"{n_tok:>9} tokens en "
            f"{dt_s:.3f} s -> {tps:,.0f} tokens/s"
        )
        rows.append(
            [
                dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M"),
                machine,
                L,
                stride,
                B,
                epochs,
                n_b,
                n_tok,
                f"{dt_s:.3f}",
                f"{tps:.0f}",
            ]
        )
    out = ROOT / "benchmarks" / "results" / "s1_2_dataloader.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "date",
                "machine",
                "L",
                "stride",
                "batch",
                "epoques",
                "batches",
                "tokens",
                "secondes",
                "tokens_par_s",
            ]
        )
        w.writerows(rows)
    print(f"  écrit : {out.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
