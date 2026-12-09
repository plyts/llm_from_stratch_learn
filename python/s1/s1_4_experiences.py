"""S1-4 : expériences sur l'attention (sorties réelles, CPU).

uv run python python/s1/s1_4_experiences.py            # expériences
uv run python python/s1/s1_4_experiences.py --bench    # + écrit benchmarks/results/s1_4_attention.csv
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
import torch.nn.functional as F  # noqa: E402

from s1 import s1_4_attention as att  # noqa: E402


def titre(t: str) -> None:
    print(f"\n## {t}")


def mio(n: int) -> str:
    return f"{n / 2**20:.1f} Mio"


def chrono(fn, min_s: float = 0.5) -> float:
    fn()
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < min_s:
        fn()
        n += 1
    return (time.perf_counter() - t0) / n


def main() -> int:
    torch.manual_seed(0)
    enc = tiktoken.get_encoding("gpt2")

    titre("1. Une tête à la main : poids d'attention causaux (hd = 8)")
    ids = enc.encode(" Le chat dort sur le")
    mots = [enc.decode([i]) for i in ids]
    T = len(ids)
    x = torch.randn(T, 8)
    Wq, Wk, Wv = (torch.randn(8, 8) / 8**0.5 for _ in range(3))
    _, w = att.scaled_dot_product_attention(x @ Wq, x @ Wk, x @ Wv, causal=True)
    print("  " + " " * 8 + "".join(f"{m!r:>9}" for m in mots))
    for i, m in enumerate(mots):
        print(f"  {m!r:>8}" + "".join(f"{float(w[i, j]):9.3f}" for j in range(T)))
    print(f"  sommes des lignes : {[round(float(s), 6) for s in w.sum(-1)]}")

    titre(
        "2. Pourquoi diviser par sqrt(hd) : écart-type des scores et poids maximal moyen (T = 16)"
    )
    for hd in (16, 64, 256):
        q, k = torch.randn(1000, 16, hd), torch.randn(1000, 16, hd)
        raw = q @ k.transpose(-2, -1)
        scaled = raw / hd**0.5
        wr = torch.softmax(raw, -1).amax(-1).mean().item()
        ws = torch.softmax(scaled, -1).amax(-1).mean().item()
        print(
            f"  hd = {hd:>3} : écart-type brut {raw.std().item():6.2f}, mis à l'échelle "
            f"{scaled.std().item():4.2f} ; poids max moyen brut {wr:.3f}, mis à l'échelle {ws:.3f}"
        )

    titre("3. Le masque causal : changer le futur change-t-il le passé ? (positions 0 à 4 sur 8)")
    q, k, v = (torch.randn(1, 8, 16) for _ in range(3))
    q2, k2, v2 = q.clone(), k.clone(), v.clone()
    for t in (q2, k2, v2):
        t[:, 5:] = torch.randn(1, 3, 16)
    for causal in (False, True):
        a, _ = att.scaled_dot_product_attention(q, k, v, causal=causal)
        b, _ = att.scaled_dot_product_attention(q2, k2, v2, causal=causal)
        print(
            f"  causal = {causal!s:5} : écart max sur le passé = {(a[:, :5] - b[:, :5]).abs().max().item():.3e}"
        )

    titre(
        "4. Écrit à la main contre F.scaled_dot_product_attention (B = 4, h = 12, T = 1024, hd = 64)"
    )
    q, k, v = (torch.randn(4, 12, 1024, 64) for _ in range(3))
    mine, _ = att.scaled_dot_product_attention(q, k, v, causal=True)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    print(f"  écart max = {(mine - ref).abs().max().item():.3e}")
    t_mine = chrono(lambda q=q, k=k, v=v: att.scaled_dot_product_attention(q, k, v, causal=True))
    t_ref = chrono(lambda q=q, k=k, v=v: F.scaled_dot_product_attention(q, k, v, is_causal=True))
    print(
        f"  à la main : {t_mine * 1e3:8.1f} ms ; matrice des poids (B, h, T, T) float32 = {mio(4 * 12 * 1024 * 1024 * 4)}"
    )
    print(f"  F.sdpa    : {t_ref * 1e3:8.1f} ms")
    del q, k, v, mine, ref

    titre("5. Paramètres de l'attention de GPT-2 124M (C = 768)")
    p = att.count_attention_params(768)
    print(f"  par bloc : {p:,} = 4 x 768² + 4 x 768 ; 12 blocs : {12 * p:,}")
    print(f"  part de 124,439,808 (total par la formule de S1-3) : {12 * p / 124_439_808:.1%}")

    if "--bench" in sys.argv:
        bench()
    return 0


def bench() -> None:
    titre("6. Banc d'essai : CausalSelfAttention de GPT-2 (C = 768, h = 12, B = 1, CPU, float32)")
    machine = f"IA cloud Linux CPU {os.cpu_count()} vCPU, Python {platform.python_version()}"
    m = att.CausalSelfAttention(768, 12, 1024).eval()
    rows = []
    with torch.no_grad():
        for T in (128, 256, 512, 1024):
            x = torch.randn(1, T, 768)
            s = chrono(lambda x=x: m(x), min_s=1.0)
            poids = 12 * T * T * 4
            print(
                f"  T = {T:>4} : {s * 1e3:8.2f} ms par passe -> {T / s:>9,.0f} tokens/s ; poids d'attention {mio(poids)}"
            )
            rows.append(
                [
                    dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M"),
                    machine,
                    1,
                    T,
                    f"{s * 1e3:.2f}",
                    f"{T / s:.0f}",
                    f"{poids / 2**20:.1f}",
                ]
            )
    out = ROOT / "benchmarks" / "results" / "s1_4_attention.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["date", "machine", "B", "T", "ms_par_passe", "tokens_par_s", "poids_mio"])
        w.writerows(rows)
    print(f"  écrit : {out.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
