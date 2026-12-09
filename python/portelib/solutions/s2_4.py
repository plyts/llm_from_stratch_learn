"""Solutions de référence de la porte S2-4 (verrou d'honneur : ne pas lire avant d'avoir réussi)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core import floor_milli, jeton_tuteur, toml_value
from ..gates import s2_4 as g

# Ordre des sections du guide S2-4 = ordre de la clé.
ORDER = ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"]

__all__ = ["class_logits", "train_epoch"]

class_logits = g.ref_class_logits
train_epoch = g._exec_fn(g.TRAIN_CORRECT, "train_epoch")


def reference_answers(gate: dict[str, Any]) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    d1, d2, d3, d6 = (ex[k]["donnees"] for k in ("E1", "E2", "E3", "E6"))
    r6 = g.threshold_scores(d6["p_spam"], d6["y"], d6["seuil"])
    return {
        "E1": g.dedupe_counts(d1["lignes"])
        + g.split_counts(d1["n_ham"], d1["n_spam"], d1["fracs"]),
        "E2": g.pad_right(d2["lot_A"], d2["max_len"], d2["pad_id"])
        + g.pad_right(d2["lot_B"], d2["max_len"], d2["pad_id"]),
        "E3": g.head_counts(d3["V"], d3["ctx"], d3["C"], d3["L"], d3["n_blocs"], d3["K"]),
        "E4": g.run_class(class_logits, ex["E4"]["donnees"]),
        "E5": g.run_train(train_epoch, ex["E5"]["donnees"]),
        "E6": r6[:4] + [floor_milli(v) for v in r6[4:]],
        "E7": jeton_tuteur(gate["porte"], "E7", ex["E7"]["donnees"]["sel_tuteur"]),
        "E8": [g.ANKI_POOL[i][1] for i in ex["E8"]["donnees"]["idx"]],
    }


def write_reference_student(gate: dict[str, Any], dest) -> None:
    dest = Path(dest)
    ref = reference_answers(gate)
    (dest / "porte_s2_4.py").write_text(
        "from portelib.solutions.s2_4 import class_logits, train_epoch  # noqa: F401\n",
        encoding="utf-8",
    )
    (dest / "reponses.toml").write_text(
        "\n".join(f"{k} = {toml_value(ref[k])}" for k in ("E1", "E2", "E3", "E6", "E7", "E8"))
        + "\n",
        encoding="utf-8",
    )
