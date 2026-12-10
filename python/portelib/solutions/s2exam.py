"""Solutions de référence de l'examen S2 (verrou d'honneur : ne pas lire avant d'avoir réussi)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core import floor_milli, jeton_tuteur, toml_value
from ..gates import s2_3, s2_5
from ..gates import s2exam as g

# Ordre des parties du guide d'examen = ordre de la clé.
ORDER = ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"]

__all__ = ["convert_hf", "cross_entropy", "train_step_accum"]

convert_hf = s2_3.ref_convert
cross_entropy = s2_5.ref_cross_entropy
train_step_accum = g._exec_fn(g.ACCUM_CORRECT, "train_step_accum")


def _floor_all(x):
    if isinstance(x, list):
        return [_floor_all(v) for v in x]
    return x if isinstance(x, int) else floor_milli(x)


def reference_answers(gate: dict[str, Any]) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    probs, kept = g.decode_answer(ex["E2"]["donnees"])
    return {
        "E1": [floor_milli(v) for v in g.loss_lr_answer(ex["E1"]["donnees"])],
        "E2": [[floor_milli(v) for v in probs], kept],
        "E3": s2_3.run_convert(convert_hf, ex["E3"]["donnees"]),
        "E4": _floor_all(g.classif_answer(ex["E4"]["donnees"])),
        "E5": s2_5.run_ce(cross_entropy, ex["E5"]["donnees"]),
        "E6": g.run_accum(train_step_accum, ex["E6"]["donnees"]),
        "E7": jeton_tuteur(gate["porte"], "E7", ex["E7"]["donnees"]["sel_tuteur"]),
        "E8": [g.ANKI_POOL[i][1] for i in ex["E8"]["donnees"]["idx"]],
    }


def write_reference_student(gate: dict[str, Any], dest) -> None:
    dest = Path(dest)
    ref = reference_answers(gate)
    (dest / "porte_s2exam.py").write_text(
        "from portelib.solutions.s2exam import (  # noqa: F401\n"
        "    convert_hf,\n    cross_entropy,\n    train_step_accum,\n)\n",
        encoding="utf-8",
    )
    (dest / "reponses.toml").write_text(
        "\n".join(f"{k} = {toml_value(ref[k])}" for k in ("E1", "E2", "E4", "E7", "E8")) + "\n",
        encoding="utf-8",
    )
