"""S1-6 : expériences sur GPT-2 124M non entraîné (sorties réelles, CPU).

uv run python python/s1/s1_6_experiences.py            # expériences
uv run python python/s1/s1_6_experiences.py --bench    # + écrit benchmarks/results/s1_6_gpt.csv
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

import tiktoken  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from s1 import s1_6_gpt as gpt  # noqa: E402
from s1.s1_1_experiences import corpus_texte  # noqa: E402
from s1.s1_5_block import count_block_params  # noqa: E402

MIO = 2**20


def titre(t: str) -> None:
    print(f"\n## {t}")


def chrono(fn, min_s: float = 1.0) -> float:
    fn()
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < min_s:
        fn()
        n += 1
    return (time.perf_counter() - t0) / n


def rss_mio() -> float | None:
    """Pic de mémoire résidente du processus (Linux, macOS) ; None ailleurs (Windows)."""
    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1024 if sys.platform != "darwin" else peak / MIO


def main() -> int:
    torch.manual_seed(123)
    cfg = gpt.GPTConfig(dropout=0.0)
    avant = rss_mio()
    model = gpt.GPTModel(cfg).eval()
    apres = rss_mio()

    titre("1. Inventaire de GPT-2 124M (module réel, float32)")
    C, V = cfg.d_model, cfg.vocab_size
    parts = {
        "wte (V x C)": model.wte.weight.numel(),
        "wpe (ctx x C)": model.wpe.weight.numel(),
        f"{cfg.n_layers} blocs": sum(p.numel() for p in model.h.parameters()),
        "ln_f": sum(p.numel() for p in model.ln_f.parameters()),
    }
    total = sum(p.numel() for p in model.parameters())  # le Parameter partagé compte une fois
    for k, v in parts.items():
        print(f"  {k:<14} {v:>12,}  ({100 * v / total:4.1f} %)")
    print(f"  {'total':<14} {total:>12,}  (formule : {gpt.count_gpt_params(cfg):,})")
    print(f"  lm_head.weight is wte.weight : {model.lm_head.weight is model.wte.weight}")
    print(f"  sans liaison : {gpt.count_gpt_params(gpt.GPTConfig(tie_weights=False)):,}")
    print(f"  un bloc : {count_block_params(C):,} ; V x C : {V * C:,}")
    octets = sum(p.numel() * p.element_size() for p in model.parameters())
    print(f"  poids float32 : {octets / MIO:.1f} Mio ; en float16 : {octets / 2 / MIO:.1f} Mio")
    print(
        f"  entraînement avec Adam (poids + gradients + 2 moments, float32) : "
        f"{4 * octets / MIO:.1f} Mio, hors activations (calculé, pas mesuré)"
    )
    if avant is not None and apres is not None:
        print(f"  pic de mémoire du processus : {avant:.0f} -> {apres:.0f} Mio (mesuré, Linux)")

    titre("2. Init GPT-2 : écart-type du flux résiduel après chaque bloc (B = 2, T = 64)")
    idx = torch.randint(0, V, (2, 64), generator=torch.Generator().manual_seed(7))

    def flux(m: gpt.GPTModel) -> list[float]:
        out = []
        with torch.no_grad():
            x = m.wte(idx) + m.wpe(torch.arange(64))
            out.append(x.std().item())
            for b in m.h:
                x = b(x)
                out.append(x.std().item())
        return out

    avec = flux(model)
    torch.manual_seed(123)
    naif = gpt.GPTModel(cfg).eval()
    for name, p in naif.named_parameters():
        if name.endswith("c_proj.weight"):
            torch.nn.init.normal_(p, 0.0, 0.02)  # sans la division par sqrt(2 x 12)
    sans = flux(naif)
    del naif
    print(f"  c_proj : std {0.02 / math.sqrt(2 * cfg.n_layers):.5f} (GPT-2) contre 0.02 (naïf)")
    for i in (0, 1, 3, 6, 12):
        print(f"  après {i:>2} bloc(s) : GPT-2 {avec[i]:.4f} ; naïf {sans[i]:.4f}")

    titre("3. Générer avec un GPT-2 non entraîné (glouton, 10 tokens)")
    enc = tiktoken.get_encoding("gpt2")
    prompt = "Hello, I am"
    ids = torch.tensor([enc.encode(prompt)])
    out = gpt.generate_greedy(model, ids, max_new_tokens=10, context_length=cfg.context_length)
    nouveaux = out[0, ids.shape[1] :].tolist()
    print(f"  prompt : {prompt!r} -> ids {ids[0].tolist()}")
    print(f"  nouveaux ids : {nouveaux}")
    print(f"  texte : {enc.decode(out[0].tolist())!r}")
    for t in sorted(set(nouveaux)):
        print(f"  token {t} = octets {enc.decode_single_token_bytes(t)!r}")

    titre("4. Perte initiale sur un vrai texte (attendu : environ ln V)")
    texte = enc.encode(corpus_texte(), disallowed_special=())
    T = 256
    n_seq = 8
    data = torch.tensor(texte[: n_seq * T + 1])
    X = torch.stack([data[i * T : (i + 1) * T] for i in range(n_seq)])
    Y = torch.stack([data[i * T + 1 : (i + 1) * T + 1] for i in range(n_seq)])
    with torch.no_grad():
        logits = model(X)
        loss = F.cross_entropy(logits.flatten(0, 1), Y.flatten()).item()
        p_max = logits.softmax(-1).max(-1).values.mean().item()
        top = logits.argmax(-1).flatten()
    vals, counts = top.unique(return_counts=True)
    print(f"  {n_seq} séquences x {T} tokens = {n_seq * T:,} prédictions")
    print(f"  perte {loss:.4f} ; ln V = {math.log(V):.4f} ; perplexité {math.exp(loss):,.0f}")
    print(f"  probabilité moyenne du token le plus probable : {p_max:.2e} (1 / V = {1 / V:.2e})")
    print(
        f"  argmax distincts sur les {top.numel():,} positions : {vals.numel()} ; "
        f"le plus fréquent ({int(vals[counts.argmax()])}) : {int(counts.max()):,} fois"
    )

    if "--bench" in sys.argv:
        bench(model, cfg)
    return 0


def bench(model: gpt.GPTModel, cfg: gpt.GPTConfig) -> None:
    titre("5. Banc d'essai : GPT-2 124M (B = 1, CPU, float32)")
    machine = f"IA cloud Linux CPU {os.cpu_count()} vCPU, Python {platform.python_version()}"
    now = dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M")
    rows = []
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for T in (128, 256, 512, 1024):
            x = torch.randint(0, cfg.vocab_size, (1, T), generator=g)
            s = chrono(lambda x=x: model(x))
            print(f"  forward T = {T:>4} : {s * 1e3:8.1f} ms -> {T / s:>8,.0f} tokens/s")
            rows.append([now, machine, "forward", 1, T, f"{s * 1e3:.1f}", f"{T / s:.0f}"])
        for T0, n in ((16, 20), (1000, 5)):
            x = torch.randint(0, cfg.vocab_size, (1, T0), generator=g)
            t0 = time.perf_counter()
            gpt.generate_greedy(model, x, n, cfg.context_length)
            s = time.perf_counter() - t0
            print(
                f"  génération {n} tokens après {T0} : {s * 1e3 / n:8.1f} ms par token "
                f"-> {n / s:6.2f} tokens/s (sans cache KV)"
            )
            rows.append(
                [
                    now,
                    machine,
                    f"generation_apres_{T0}",
                    1,
                    T0,
                    f"{s * 1e3 / n:.1f}",
                    f"{n / s:.2f}",
                ]
            )
    out = ROOT / "benchmarks" / "results" / "s1_6_gpt.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["date", "machine", "mesure", "B", "T", "ms_par_passe", "tokens_par_s"])
        w.writerows(rows)
    print(f"  écrit : {out.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
