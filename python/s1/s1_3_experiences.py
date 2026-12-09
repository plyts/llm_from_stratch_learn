"""S1-3 : expériences sur les embeddings (sorties réelles, CPU).

uv run python python/s1/s1_3_experiences.py            # expériences
uv run python python/s1/s1_3_experiences.py --bench    # + écrit benchmarks/results/s1_3_embeddings.csv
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

from s1 import s1_2_data as data  # noqa: E402
from s1 import s1_3_embeddings as emb  # noqa: E402
from s1.s1_1_experiences import corpus_code, corpus_texte  # noqa: E402

V, CTX, C = 50257, 1024, 768  # GPT-2 124M


def titre(t: str) -> None:
    print(f"\n## {t}")


def mio(n: int) -> str:
    return f"{n / 2**20:.1f} Mio"


def chrono(fn, reps: int = 5) -> float:
    fn()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) / reps


def gpt2_params() -> dict[str, int]:
    """Formule (vérifiée contre le vrai module en S1-6) : d = 768, 12 blocs, poids de sortie partagés."""
    d = C
    bloc = (4 * d * d + 4 * d) + (8 * d * d + 5 * d) + 4 * d  # attention + MLP + 2 LayerNorm
    return {
        "embeddings": emb.count_embedding_params(V, CTX, d),
        "blocs": 12 * bloc,
        "ln_final": 2 * d,
    }


def main() -> int:
    torch.manual_seed(0)
    enc = tiktoken.get_encoding("gpt2")

    titre("1. Lookup = one-hot @ W (table de GPT-2 : 50257 x 768, B = 4, T = 256)")
    m = emb.GPTEmbeddings(V, CTX, C)
    W = m.tok_emb.weight.detach()
    ids = torch.randint(0, V, (4, 256))
    a, b = emb.embedding_lookup(W, ids), emb.one_hot_matmul(W, ids)
    print(
        f"  shapes : ids {tuple(ids.shape)} -> {tuple(a.shape)} ; écart max = {(a - b).abs().max().item():.3e}"
    )
    t_look = chrono(lambda: emb.embedding_lookup(W, ids))
    t_oh = chrono(lambda: emb.one_hot_matmul(W, ids))
    print(f"  lookup        : {t_look * 1e3:8.2f} ms")
    print(
        f"  one-hot @ W   : {t_oh * 1e3:8.2f} ms ; one-hot float32 = 4 x 256 x 50257 x 4 octets = {mio(4 * 256 * V * 4)}"
    )

    titre("2. Shapes à l'entrée de GPT-2 (B = 4, T = 256)")
    idx = torch.randint(0, V, (4, 256))
    tok = m.tok_emb(idx)
    pos = m.pos_emb(torch.arange(256))
    x = m(idx)
    print(
        f"  idx {tuple(idx.shape)} -> tok {tuple(tok.shape)} + pos {tuple(pos.shape)} -> x {tuple(x.shape)}"
    )
    p = gpt2_params()
    total = sum(p.values())
    print(f"  paramètres d'embedding : {p['embeddings']:,} (wte {V * C:,} + wpe {CTX * C:,})")
    print(
        f"  GPT-2 124M par la formule : {total:,} ; part des embeddings = {p['embeddings'] / total:.1%}"
    )
    print(f"  wte en float32 : {mio(V * C * 4)}")

    titre("3. Sans positions, l'ordre des tokens disparaît")
    m_small = emb.GPTEmbeddings(V, CTX, 16)
    i1 = torch.tensor([enc.encode("Le chat mange la souris")])
    i2 = i1.flip(1)  # mêmes tokens, ordre inversé
    print(f"  séquence 1 : {[enc.decode([t]) for t in i1[0].tolist()]}")
    print(f"  séquence 2 : {[enc.decode([t]) for t in i2[0].tolist()]} (mêmes tokens, autre ordre)")
    t1, t2 = m_small.tok_emb(i1)[0], m_small.tok_emb(i2)[0]
    print(
        "  tokens seuls : mêmes vecteurs à l'ordre près = "
        f"{torch.equal(t1.sort(dim=0).values, t2.sort(dim=0).values)}"
    )
    x1, x2 = m_small(i1)[0], m_small(i2)[0]
    print(
        "  tokens + positions : mêmes vecteurs à l'ordre près = "
        f"{torch.equal(x1.sort(dim=0).values, x2.sort(dim=0).values)}"
    )

    titre("4. Gradient creux : seules les lignes vues reçoivent un gradient")
    ids_corpus = enc.encode(corpus_texte() + "\n" + corpus_code(), disallowed_special=())
    dl = data.create_dataloader(ids_corpus, 8, 256, 256, shuffle=True, seed=0)
    xb, _ = next(iter(dl))
    m.zero_grad()
    m(xb).pow(2).sum().backward()
    g = m.tok_emb.weight.grad
    rows = int((g.abs().sum(dim=1) > 0).sum())
    print(
        f"  batch (8, 256) = {xb.numel()} tokens, {int(xb.unique().numel())} distincts ; "
        f"lignes de wte avec gradient : {rows} / {V} ({rows / V:.2%})"
    )
    vals, counts = xb.unique(return_counts=True)
    top = counts.argsort(descending=True)[:3]
    print(
        "  tokens les plus fréquents du batch : "
        + ", ".join(f"{enc.decode([int(vals[k])])!r} x{int(counts[k])}" for k in top)
    )

    titre("5. Positions sinusoïdales (Transformer original) : similarité avec la position 0")
    pe = emb.sinusoidal_positions(CTX, C)
    for k in (0, 1, 2, 4, 8, 16, 64, 256):
        cos = torch.nn.functional.cosine_similarity(pe[0], pe[k], dim=0).item()
        print(f"  cos(PE[0], PE[{k:>3}]) = {cos:.3f}")

    if "--bench" in sys.argv:
        bench(m)
    return 0


def bench(m: emb.GPTEmbeddings) -> None:
    titre("6. Banc d'essai : forward des embeddings GPT-2 (CPU, float32)")
    machine = f"IA cloud Linux CPU {os.cpu_count()} vCPU, Python {platform.python_version()}"
    rows = []
    with torch.no_grad():
        for B, T in ((1, 1024), (8, 256), (8, 1024)):
            idx = torch.randint(0, V, (B, T))
            t0 = time.perf_counter()
            n = 0
            while time.perf_counter() - t0 < 1.0:
                m(idx)
                n += 1
            dt_s = time.perf_counter() - t0
            tps = n * B * T / dt_s
            out_bytes = B * T * C * 4
            print(
                f"  B={B} T={T:>4} : {n:>5} passes en {dt_s:.3f} s -> {tps:,.0f} tokens/s ; sortie {mio(out_bytes)}"
            )
            rows.append(
                [
                    dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M"),
                    machine,
                    B,
                    T,
                    n,
                    f"{dt_s:.3f}",
                    f"{tps:.0f}",
                    f"{out_bytes / 2**20:.1f}",
                ]
            )
    out = ROOT / "benchmarks" / "results" / "s1_3_embeddings.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            ["date", "machine", "B", "T", "passes", "secondes", "tokens_par_s", "sortie_mio"]
        )
        w.writerows(rows)
    print(f"  écrit : {out.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
