"""Régénère les tenseurs dorés et golden/SHA256SUMS.

    uv run python golden/generate.py          # écrit
    uv run python golden/generate.py --check  # vérifie que la régénération redonne les mêmes octets

Entrées tirées avec des générateurs CPU à graine fixe ; sorties calculées par PyTorch (autograd),
pas par le code de référence : les tenseurs dorés servent à juger toutes les implémentations
(Python page blanche, Rust, C, Go).
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save

HERE = Path(__file__).resolve().parent


def gen_i2() -> dict[str, bytes]:
    out = {}
    g = torch.Generator().manual_seed(1234)
    x = torch.randn(2, 3, 5, generator=g)  # (B, T, d_in)
    W = torch.randn(4, 5, generator=g)  # (d_out, d_in)
    b = torch.randn(4, generator=g)  # (d_out,)
    dy = torch.randn(2, 3, 4, generator=g)  # (B, T, d_out)
    xr, Wr, br = (t.clone().requires_grad_(True) for t in (x, W, b))
    y = F.linear(xr, Wr, br)
    y.backward(dy)
    out["I-2/linear.safetensors"] = save(
        {
            "x": x,
            "W": W,
            "b": b,
            "dy": dy,
            "y": y.detach(),
            "dx": xr.grad,
            "dW": Wr.grad,
            "db": br.grad,
        }
    )
    logits = torch.randn(8, 11, generator=g) * 4  # (N, V)
    targets = torch.randint(0, 11, (8,), generator=g)  # (N,)
    out["I-2/cross_entropy.safetensors"] = save(
        {
            "logits": logits,
            "targets": targets,
            "log_softmax": F.log_softmax(logits, dim=-1),
            "loss": F.cross_entropy(logits, targets).reshape(()),
        }
    )
    return out


GENERATORS = {"I-2": gen_i2}


def build() -> dict[str, bytes]:
    files = {}
    for gen in GENERATORS.values():
        files.update(gen())
    return files


def main() -> int:
    files = build()
    lines = ["# SHA-256  fichier (relatif à golden/). Régénérer avec golden/generate.py."]
    for name in sorted(files):
        lines.append(f"{hashlib.sha256(files[name]).hexdigest()}  {name}")
    text = "\n".join(lines) + "\n"
    if "--check" in sys.argv:
        ok = (HERE / "SHA256SUMS").read_text() == text and all(
            (HERE / n).read_bytes() == b for n, b in files.items()
        )
        print("régénération identique" if ok else "ÉCART à la régénération")
        return 0 if ok else 1
    for name, data in files.items():
        (HERE / name).parent.mkdir(parents=True, exist_ok=True)
        (HERE / name).write_bytes(data)
    (HERE / "SHA256SUMS").write_text(text)
    print(f"{len(files)} fichier(s) écrit(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
