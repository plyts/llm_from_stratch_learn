"""S2-2 — Combien des 50 257 tokens de GPT-2 notre corpus contient-il vraiment ?

    uv run python python/s2/s2_2_vocab_corpus.py

Compte les tokens distincts du corpus figé (data/corpus) et vérifie si des mots sortis
à T = 1,5 sans filtre (CAP-S2-006) y figurent. Sert à lire l'expérience 3 de S2-2.
"""

from __future__ import annotations

import sys
from pathlib import Path

import tiktoken

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from s2.s2_1_train import check_corpus  # noqa: E402

FICHIERS = ["texte.txt", "code.txt"]
MOTS = [" bipartisan", " Sanskrit", " derivative", " forward", " perte"]


def main() -> None:
    check_corpus()
    enc = tiktoken.get_encoding("gpt2")
    vus: set[int] = set()
    total = 0
    for nom in FICHIERS:
        ids = enc.encode(
            (ROOT / "data" / "corpus" / nom).read_text(encoding="utf-8"), disallowed_special=()
        )
        vus |= set(ids)
        total += len(ids)
    print(
        f"corpus : {total} tokens, dont {len(vus)} distincts sur {enc.n_vocab} ({len(vus) / enc.n_vocab:.1%})"
    )
    print(
        f"tokens du vocabulaire jamais vus à l'entraînement ni en validation : {enc.n_vocab - len(vus)}"
    )
    for mot in MOTS:
        ids = enc.encode(mot)
        present = all(i in vus for i in ids)
        print(f"  {mot!r:16} -> ids {ids} | dans le corpus : {present}")


if __name__ == "__main__":
    main()
