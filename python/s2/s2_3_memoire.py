"""S2-3 : budget mémoire CALCULÉ (pas mesuré) des quatre tailles de GPT-2 face à une carte de 6 Gio.

    uv run python python/s2/s2_3_memoire.py

Poids seuls : 4 octets par paramètre en float32, 2 en bfloat16. Entraînement AdamW en float32 :
poids + gradients + deux moments = 16 octets par paramètre, SANS les activations (qui dépendent de
B et T et s'ajoutent). Une estimation pour décider, pas une mesure.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from s2.s2_3_weights import GPT2_SIZES, gpt2_config  # noqa: E402

GIB = 2**30
VRAM = 6 * GIB  # RTX 3050 6 Go


def n_params(name: str) -> int:
    c = gpt2_config(name)
    C, L = c.d_model, c.n_layers
    return c.vocab_size * C + c.context_length * C + L * (12 * C * C + 13 * C) + 2 * C


def main() -> None:
    print(
        f"{'taille':12} {'paramètres':>14} {'fp32 Gio':>9} {'bf16 Gio':>9} {'AdamW fp32 Gio':>15}  tient dans 6 Gio ? (inférence fp32 / AdamW, hors activations)"
    )
    for name in GPT2_SIZES:
        n = n_params(name)
        fp32, bf16, adam = 4 * n, 2 * n, 16 * n
        print(
            f"{name:12} {n:>14,} {fp32 / GIB:>9.2f} {bf16 / GIB:>9.2f} {adam / GIB:>15.2f}  "
            f"{'oui' if fp32 < VRAM else 'non'} / {'oui' if adam < VRAM else 'non'}"
        )


if __name__ == "__main__":
    main()
