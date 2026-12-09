"""Solutions de référence de la porte S2-1 (verrou d'honneur : ne pas lire avant d'avoir réussi)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from s2.s2_1_pretrain import cross_entropy, train_step

from ..core import floor_milli, jeton_tuteur, toml_value
from ..gates import s2_1 as g

# Ordre des sections du guide S2-1 = ordre de la clé.
ORDER = ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"]

__all__ = ["cross_entropy", "evaluate", "train_step"]

evaluate = g._exec_fn(g.EVAL_CORRECT, "evaluate")


def reference_answers(gate: dict[str, Any]) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    d1 = ex["E1"]["donnees"]
    loss = g.hand_loss(d1["logits"], d1["cibles"])
    d3 = ex["E3"]["donnees"]
    return {
        "E1": [floor_milli(loss), floor_milli(math.exp(loss))],
        "E2": g.run_ce(cross_entropy, ex["E2"]["donnees"]),
        "E3": g.canon(g.hand_grad_row(d3["ligne"], d3["cible"], d3["N"])),
        "E4": g.run_eval(evaluate, ex["E4"]["donnees"]),
        "E5": g.canon(g.lr_answer(ex["E5"]["donnees"])),
        "E6": g.run_steps(train_step, ex["E6"]["donnees"]),
        "E7": jeton_tuteur(gate["porte"], "E7", ex["E7"]["donnees"]["sel_tuteur"]),
        "E8": [g.ANKI_POOL[i][1] for i in ex["E8"]["donnees"]["idx"]],
    }


def write_reference_student(gate: dict[str, Any], dest) -> None:
    dest = Path(dest)
    ref = reference_answers(gate)
    (dest / "porte_s2_1.py").write_text(
        "from portelib.solutions.s2_1 import cross_entropy, evaluate, train_step  # noqa: F401\n",
        encoding="utf-8",
    )
    (dest / "reponses.toml").write_text(
        "\n".join(f"{k} = {toml_value(ref[k])}" for k in ("E1", "E3", "E5", "E7", "E8")) + "\n",
        encoding="utf-8",
    )
