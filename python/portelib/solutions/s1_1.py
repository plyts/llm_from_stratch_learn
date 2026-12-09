"""Solutions de référence de la porte S1-1 (verrou d'honneur : ne pas lire avant d'avoir réussi)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from s1.s1_1_bpe import BasicTokenizer, get_stats, merge

from ..core import jeton_tuteur, toml_value
from ..gates import s1_1 as g

# Ordre des sections du guide S1-1 = ordre de la clé.
ORDER = ["E1", "E2", "E3", "E4", "E6", "E5", "E7", "E8"]

__all__ = ["BasicTokenizer", "encoder_morceau", "get_stats", "merge"]

encoder_morceau = g._exec_fn(g.ENCODEUR_CORRECT, "encoder_morceau")


def reference_answers(gate: dict[str, Any]) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    d2, d3 = ex["E2"]["donnees"], ex["E3"]["donnees"]
    inv = {txt: lettre for lettre, txt in ex["E6"]["donnees"]["etapes"].items()}
    return {
        "E1": [len(s.encode("utf-8")) for s in ex["E1"]["donnees"]["chaines"]],
        "E2": [g.apply_rounds(get_stats, merge, li, d2["tours"]) for li in d2["listes"]],
        "E3": g.train_canon(BasicTokenizer, d3["texte"], d3["fusions"]),
        "E4": [g.chunk_count(t) for t in ex["E4"]["donnees"]["textes"]],
        "E5": [g.encode_with(encoder_morceau, t) for t in ex["E5"]["donnees"]["textes"]],
        "E6": "".join(inv[s] for s in g.ENCODE_STEPS),
        "E7": jeton_tuteur(gate["porte"], "E7", ex["E7"]["donnees"]["sel_tuteur"]),
        "E8": [g.ANKI_POOL[i][1] for i in ex["E8"]["donnees"]["idx"]],
    }


def write_reference_student(gate: dict[str, Any], dest) -> None:
    dest = Path(dest)
    ref = reference_answers(gate)
    (dest / "porte_s1_1.py").write_text(
        "from portelib.solutions.s1_1 import (  # noqa: F401\n"
        "    BasicTokenizer, encoder_morceau, get_stats, merge,\n)\n",
        encoding="utf-8",
    )
    (dest / "reponses.toml").write_text(
        "\n".join(f"{k} = {toml_value(ref[k])}" for k in ("E1", "E4", "E6", "E7", "E8")) + "\n",
        encoding="utf-8",
    )
