"""Solutions de référence de la porte S2-2 (verrou d'honneur : ne pas lire avant d'avoir réussi)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from s2.s2_2_decoding import generate, top_p_filter

from ..core import jeton_tuteur, toml_value
from ..gates import s2_2 as g

# Ordre des sections du guide S2-2 = ordre de la clé.
ORDER = ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"]

__all__ = ["generate", "sample_next", "top_p_filter"]

sample_next = g._exec_fn(g.SAMPLE_CORRECT, "sample_next")


def reference_answers(gate: dict[str, Any]) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    d1, d2, d6 = ex["E1"]["donnees"], ex["E2"]["donnees"], ex["E6"]["donnees"]
    return {
        "E1": g.floor_list(g.hand_temperature(d1["logits"], d1["T"])),
        "E2": g.floor_list(g.hand_top_k(d2["logits"], d2["k"])),
        "E3": g.run_top_p(top_p_filter, ex["E3"]["donnees"]),
        "E4": g.run_sample(sample_next, ex["E4"]["donnees"]),
        "E5": g.run_generate(generate, ex["E5"]["donnees"]),
        "E6": [g.repeated_ngrams(d6["ids"], 2), g.repeated_ngrams(d6["ids"], 3)],
        "E7": jeton_tuteur(gate["porte"], "E7", ex["E7"]["donnees"]["sel_tuteur"]),
        "E8": [g.ANKI_POOL[i][1] for i in ex["E8"]["donnees"]["idx"]],
    }


def write_reference_student(gate: dict[str, Any], dest) -> None:
    dest = Path(dest)
    ref = reference_answers(gate)
    (dest / "porte_s2_2.py").write_text(
        "from portelib.solutions.s2_2 import generate, sample_next, top_p_filter  # noqa: F401\n",
        encoding="utf-8",
    )
    (dest / "reponses.toml").write_text(
        "\n".join(f"{k} = {toml_value(ref[k])}" for k in ("E1", "E2", "E6", "E7", "E8")) + "\n",
        encoding="utf-8",
    )
