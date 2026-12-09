"""Solutions de référence de l'examen Installation (verrou d'honneur : ne pas lire avant d'avoir réussi)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from ..core import jeton_tuteur, toml_value
from ..gates import iexam as g

# Ordre des parties du guide d'examen = ordre de la clé.
ORDER = ["E1", "E4", "E2", "E3", "E5", "E8", "E6", "E7"]

__all__ = ["backward_2couches", "pas_sgd"]

backward_2couches = g._exec_fn(g.BACKWARD_CORRECT, "backward_2couches")


def pas_sgd(X, y, W1, b1, W2, b2, lr):
    grads = backward_2couches(X, y, W1, b1, W2, b2)
    return tuple(p - lr * d for p, d in zip((W1, b1, W2, b2), grads, strict=True))


def reference_answers(gate: dict[str, Any]) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    e2 = []
    for c in ex["E2"]["donnees"]["cas"]:
        X, y, *params = g.mlp_case(c)
        with torch.no_grad():
            e2.append(g.step_canon(c, pas_sgd(X, y, *params, c["lr"])))
    e3 = []
    for c in ex["E3"]["donnees"]["cas"]:
        with torch.no_grad():
            e3.append(g.grads_canon(c, backward_2couches(*g.mlp_case(c))))
    ns: dict[str, Any] = {"torch": torch}
    exec(ex["E4"]["donnees"]["code"], ns)  # noqa: S102 - code généré par la porte
    inv = {txt: lettre for lettre, txt in ex["E5"]["donnees"]["etapes"].items()}
    return {
        "E1": g.memory_answer(ex["E1"]["donnees"]["n_params"]),
        "E2": e2,
        "E3": e3,
        "E4": [list(ns[k].shape) for k in ("logits", "flat", "lp", "g", "loss")],
        "E5": "".join(inv[s] for s in g.DEBUG_STEPS),
        "E6": jeton_tuteur(gate["porte"], "E6", ex["E6"]["donnees"]["sel_tuteur"]),
        "E7": [g.ANKI_POOL[i][1] for i in ex["E7"]["donnees"]["idx"]],
        "E8": g.block_mlp_params(ex["E8"]["donnees"]["d"]),
    }


def write_reference_student(gate: dict[str, Any], dest) -> None:
    dest = Path(dest)
    ref = reference_answers(gate)
    (dest / "porte_iexam.py").write_text(
        "from portelib.solutions.iexam import backward_2couches, pas_sgd  # noqa: F401\n",
        encoding="utf-8",
    )
    (dest / "reponses.toml").write_text(
        "\n".join(f"{k} = {toml_value(ref[k])}" for k in ("E1", "E4", "E5", "E6", "E7", "E8"))
        + "\n",
        encoding="utf-8",
    )
