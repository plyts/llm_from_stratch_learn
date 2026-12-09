"""Solutions de référence de la porte S1-6 (verrou d'honneur : ne pas lire avant d'avoir réussi)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from s1.s1_6_gpt import generate_greedy

from ..core import floor_milli, jeton_tuteur, toml_value
from ..gates import s1_6 as g

# Ordre des sections du guide S1-6 = ordre de la clé.
ORDER = ["E1", "E5", "E2", "E3", "E4", "E6", "E7", "E8"]

__all__ = ["GPTBogue", "generate_greedy"]

GPTBogue = g._exec_class(g.GPT_CORRECT, "GPTBogue")


def reference_answers(gate: dict[str, Any]) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    d1 = ex["E1"]["donnees"]
    B, T, V = d1["B"], d1["T"], d1["V"]
    d3 = ex["E3"]["donnees"]
    s0, s, k, L = d3["s0"], d3["s"], d3["k"], d3["L"]
    d4 = ex["E4"]["donnees"]
    return {
        "E1": [[B, T, V], [B, V], floor_milli(B * T * V * 4 / 2**20)],
        "E2": [
            g.count_params(c["V"], c["ctx"], c["C"], c["L"], c["lie"])
            for c in ex["E2"]["donnees"]["configs"]
        ],
        "E3": [
            floor_milli(math.sqrt(s0**2 + 2 * k * s**2)),
            floor_milli(math.sqrt(s0**2 + 2 * k * s**2 / (2 * L))),
        ],
        "E4": g.hand_generate(d4["table"], d4["debut"], d4["n"], d4["ctx"]),
        "E5": g.run_gpt(GPTBogue, ex["E5"]["donnees"]),
        "E6": g.run_generation(generate_greedy, ex["E6"]["donnees"]),
        "E7": jeton_tuteur(gate["porte"], "E7", ex["E7"]["donnees"]["sel_tuteur"]),
        "E8": [g.ANKI_POOL[i][1] for i in ex["E8"]["donnees"]["idx"]],
    }


def write_reference_student(gate: dict[str, Any], dest) -> None:
    dest = Path(dest)
    ref = reference_answers(gate)
    (dest / "porte_s1_6.py").write_text(
        "from portelib.solutions.s1_6 import GPTBogue, generate_greedy  # noqa: F401\n",
        encoding="utf-8",
    )
    (dest / "reponses.toml").write_text(
        "\n".join(f"{k} = {toml_value(ref[k])}" for k in ("E1", "E2", "E3", "E4", "E7", "E8"))
        + "\n",
        encoding="utf-8",
    )
