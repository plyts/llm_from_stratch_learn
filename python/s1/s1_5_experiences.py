"""S1-5 : expériences sur le bloc Transformer (sorties réelles, CPU).

uv run python python/s1/s1_5_experiences.py            # expériences
uv run python python/s1/s1_5_experiences.py --bench    # + écrit benchmarks/results/s1_5_block.csv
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

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from s1 import s1_5_block as blk  # noqa: E402
from s1.s1_4_attention import count_attention_params  # noqa: E402


def titre(t: str) -> None:
    print(f"\n## {t}")


def chrono(fn, min_s: float = 1.0) -> float:
    fn()
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < min_s:
        fn()
        n += 1
    return (time.perf_counter() - t0) / n


def init_gpt2_(module: torch.nn.Module) -> None:
    """Initialisation de GPT-2 : poids N(0, 0,02), biais 0, LayerNorm (1, 0)."""
    for m in module.modules():
        if isinstance(m, torch.nn.Linear):
            torch.nn.init.normal_(m.weight, 0.0, 0.02)
            torch.nn.init.zeros_(m.bias)


def run_stack(blocks, x, mode: str) -> torch.Tensor:
    for b in blocks:
        if mode == "pre-norm + résidus (GPT-2)":
            x = b(x)
        elif mode == "sans résidus":
            x = b.attn(b.ln_1(x))
            x = b.mlp(b.ln_2(x))
        else:  # "post-norm + résidus"
            x = b.ln_1(x + b.attn(x))
            x = b.ln_2(x + b.mlp(x))
    return x


def main() -> int:
    torch.manual_seed(0)

    titre("1. LayerNorm sur une ligne")
    x = torch.tensor([[2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]])
    ln = blk.LayerNorm(8)
    y = ln(x)
    print(f"  x           = {x.tolist()[0]}")
    print(f"  moyenne {x.mean().item():.3f}, écart-type biaisé {x.std(unbiased=False).item():.3f}")
    print(f"  LayerNorm(x) = {[round(v, 3) for v in y.tolist()[0]]}")
    print(
        f"  après : moyenne {y.mean().item():.1e}, variance biaisée {y.var(unbiased=False).item():.5f}"
    )
    ref = torch.nn.LayerNorm(8)
    big = torch.randn(64, 256, 8) * 3 + 1
    print(
        f"  écart max avec nn.LayerNorm sur (64, 256, 8) : {(ln(big) - ref(big)).abs().max().item():.3e}"
    )

    titre("2. GELU (approximation tanh de GPT-2), GELU exacte et ReLU")
    for v in (-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0):
        t = torch.tensor(v)
        print(
            f"  x = {v:5.1f} : gelu_tanh {blk.gelu_tanh(t).item():8.5f} ; gelu exacte "
            f"{F.gelu(t).item():8.5f} ; relu {F.relu(t).item():5.2f}"
        )
    z = torch.linspace(-8, 8, 100001)
    print(
        f"  écart max tanh contre exacte sur [-8, 8] : {(blk.gelu_tanh(z) - F.gelu(z)).abs().max().item():.3e}"
    )

    titre("3. Paramètres d'un bloc de GPT-2 124M (C = 768)")
    C = 768
    att = count_attention_params(C)
    mlp = 8 * C * C + 5 * C
    lns = 4 * C
    tot = blk.count_block_params(C)
    b = blk.TransformerBlock(C, 12, 1024)
    print(f"  attention {att:,} ; MLP {mlp:,} ; 2 LayerNorm {lns:,} ; total {tot:,}")
    print(f"  compté sur le module réel : {sum(p.numel() for p in b.parameters()):,}")
    print(
        f"  part du MLP : {mlp / tot:.1%} ; 12 blocs : {12 * tot:,} ; en float32 : {12 * tot * 4 / 2**20:.1f} Mio"
    )

    titre(
        "4. Empiler des blocs (C = 64, h = 4, T = 32, init GPT-2) : perte = moyenne de out x R, R fixe"
    )
    for depth in (1, 4, 12, 48):
        torch.manual_seed(1)
        blocks = [blk.TransformerBlock(64, 4, 32) for _ in range(depth)]
        for bb in blocks:
            init_gpt2_(bb)
        line = []
        for mode in ("pre-norm + résidus (GPT-2)", "sans résidus", "post-norm + résidus"):
            torch.manual_seed(2)
            x0 = torch.randn(4, 32, 64, requires_grad=True)
            out = run_stack(blocks, x0, mode)
            # projection aléatoire fixe : une perte en out² serait presque constante après une LayerNorm
            R = torch.randn(out.shape, generator=torch.Generator().manual_seed(3))
            (out * R).mean().backward()
            line.append(
                f"{mode}: std sortie {out.std().item():.3f}, |grad x| {x0.grad.norm().item():.2e}"
            )
        print(f"  profondeur {depth:>2}")
        for ln_ in line:
            print(f"    {ln_}")

    if "--bench" in sys.argv:
        bench()
    return 0


def bench() -> None:
    titre("5. Banc d'essai : un bloc GPT-2 (C = 768, h = 12, B = 1, CPU, float32, forward)")
    machine = f"IA cloud Linux CPU {os.cpu_count()} vCPU, Python {platform.python_version()}"
    b = blk.TransformerBlock(768, 12, 1024).eval()
    rows = []
    with torch.no_grad():
        for T in (128, 256, 512, 1024):
            x = torch.randn(1, T, 768)
            s = chrono(lambda x=x: b(x))
            print(f"  T = {T:>4} : {s * 1e3:8.2f} ms par passe -> {T / s:>9,.0f} tokens/s")
            rows.append(
                [
                    dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M"),
                    machine,
                    1,
                    T,
                    f"{s * 1e3:.2f}",
                    f"{T / s:.0f}",
                ]
            )
    out = ROOT / "benchmarks" / "results" / "s1_5_block.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["date", "machine", "B", "T", "ms_par_passe", "tokens_par_s"])
        w.writerows(rows)
    print(f"  écrit : {out.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
