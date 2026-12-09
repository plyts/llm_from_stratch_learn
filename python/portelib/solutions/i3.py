"""Solutions de référence de la porte I-3 (verrou d'honneur : ne pas lire avant d'avoir réussi)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from install.i3_micrograd import MLP, Value, numerical_grad

from ..core import floor_milli, jeton_tuteur, toml_value
from ..gates import i3 as g

# Ordre des sections du guide I-3 = ordre de la clé.
ORDER = ["E1", "E2", "E5", "E6", "E3", "E4", "E7"]

__all__ = ["Value", "Valeur", "numerical_grad"]

Valeur = g._exec_class(g.VALEUR_CORRECT, "Valeur")


def reference_answers(gate: dict[str, Any]) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    shown = ex["E5"]["donnees"]["etapes"]
    inv = {txt: lettre for lettre, txt in shown.items()}
    d4 = ex["E4"]["donnees"]
    return {
        "E1": [
            g.eval_expr(c["code"], Value, c["valeurs"]) for c in ex["E1"]["donnees"]["expressions"]
        ],
        "E2": [
            floor_milli(numerical_grad(eval(c["f"], {"math": math}), c["x"]))  # noqa: S307
            for c in ex["E2"]["donnees"]["cas"]
        ],
        "E3": [g.eval_expr(c["code"], Valeur, c["valeurs"]) for c in ex["E3"]["donnees"]["cas"]],
        "E4": len(MLP(d4["nin"], d4["nouts"]).parameters()),
        "E5": "".join(inv[s] for s in g.BACKWARD_STEPS),
        "E6": jeton_tuteur(gate["porte"], "E6", ex["E6"]["donnees"]["sel_tuteur"]),
        "E7": [g.ANKI_POOL[i][1] for i in ex["E7"]["donnees"]["idx"]],
    }


def write_reference_student(gate: dict[str, Any], dest) -> None:
    dest = Path(dest)
    ref = reference_answers(gate)
    (dest / "porte_i3.py").write_text(
        "from portelib.solutions.i3 import Valeur, Value, numerical_grad  # noqa: F401\n",
        encoding="utf-8",
    )
    (dest / "reponses.toml").write_text(
        "\n".join(f"{k} = {toml_value(ref[k])}" for k in ("E4", "E5", "E6", "E7")) + "\n",
        encoding="utf-8",
    )
