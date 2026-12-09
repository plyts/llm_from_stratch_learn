"""Solutions de référence de la porte I-2 (verrou d'honneur : ne pas lire avant d'avoir réussi)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from install.i2_pytorch import broadcast_shape, cross_entropy, linear_backward, mlp_param_formula

from ..core import jeton_tuteur, toml_value
from ..gates import i2 as g

# Ordre des sections du guide I-2 = ordre de la clé.
ORDER = ["E5", "E1", "E2", "E7", "E6", "E3", "E4", "E8"]

__all__ = ["broadcast_shape", "cross_entropy", "linear_backward", "entrainer_et_predire"]

entrainer_et_predire = g._exec_fn(g.TRAIN_CORRECT, "entrainer_et_predire")


def reference_answers(gate: dict[str, Any]) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    e2 = []
    for c in ex["E2"]["donnees"]["cas"]:
        with torch.no_grad():
            e2.append(g.linear_canon(c, *linear_backward(*g.linear_case(c))))
    e3 = []
    for c in ex["E3"]["donnees"]["cas"]:
        e3.append(g.ce_canon(c, cross_entropy(*g.ce_case(c))))
    d = ex["E4"]["donnees"]
    X, y, sondes = g.train_data(d)
    n_ok, preds = entrainer_et_predire(X, y, sondes, d["steps"], d["lr"], d["seed"])
    ns: dict[str, Any] = {"torch": torch}
    exec(ex["E5"]["donnees"]["code"], ns)  # noqa: S102 - code généré par la porte
    sizes = ex["E6"]["donnees"]["tailles"]
    return {
        "E1": g._broadcast_answers(broadcast_shape, ex["E1"]["donnees"]["paires"]),
        "E2": e2,
        "E3": e3,
        "E4": [n_ok, list(preds)],
        "E5": [list(ns[k].shape) for k in "asmpq"],
        "E6": mlp_param_formula(sizes) - sizes[-1],
        "E7": jeton_tuteur(gate["porte"], "E7", ex["E7"]["donnees"]["sel_tuteur"]),
        "E8": [g.ANKI_POOL[i][1] for i in ex["E8"]["donnees"]["idx"]],
    }


def write_reference_student(gate: dict[str, Any], dest) -> None:
    dest = Path(dest)
    ref = reference_answers(gate)
    (dest / "porte_i2.py").write_text(
        "from portelib.solutions.i2 import (  # noqa: F401\n"
        "    broadcast_shape, cross_entropy, entrainer_et_predire, linear_backward,\n)\n",
        encoding="utf-8",
    )
    (dest / "reponses.toml").write_text(
        "\n".join(f"{k} = {toml_value(ref[k])}" for k in ("E5", "E6", "E7", "E8")) + "\n",
        encoding="utf-8",
    )
