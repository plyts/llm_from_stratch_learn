"""Solutions de référence de la porte S1-2 (verrou d'honneur : ne pas lire avant d'avoir réussi)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from s1.s1_2_data import count_batches, count_windows, sliding_windows

from ..core import jeton_tuteur, toml_value
from ..gates import s1_2 as g

# Ordre des sections du guide S1-2 = ordre de la clé.
ORDER = ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"]

__all__ = ["FenetreDataset", "sliding_windows"]

FenetreDataset = g._exec_class(g.DATASET_CORRECT, "FenetreDataset")


def _e3(c: dict) -> list[int]:
    W = count_windows(c["n"], c["L"], c["stride"])
    nb = count_batches(W, c["B"], c["drop_last"])
    used = nb * c["B"] if c["drop_last"] else W
    return [nb, used * c["L"]]


def reference_answers(gate: dict[str, Any]) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    inv = {txt: lettre for lettre, txt in ex["E6"]["donnees"]["etapes"].items()}
    e4 = ex["E4"]["donnees"]["cas"]
    return {
        "E1": [
            g.windows_canon(sliding_windows, c["ids"], c["L"], c["stride"])
            for c in ex["E1"]["donnees"]["cas"]
        ],
        "E2": [count_windows(n, L, s) for n, L, s in ex["E2"]["donnees"]["cas"]],
        "E3": [_e3(c) for c in ex["E3"]["donnees"]["cas"]],
        "E4": [math.ceil(2 * count_windows(n, L, 1) * L * 8 / 2**20) for n, L in e4]
        + [math.ceil(e4[0][0] * 8 / 2**10)],
        "E5": [
            g.dataset_canon(FenetreDataset, c["ids"], c["L"], c["stride"])
            for c in ex["E5"]["donnees"]["cas"]
        ],
        "E6": "".join(inv[s] for s in g.PIPELINE_STEPS),
        "E7": jeton_tuteur(gate["porte"], "E7", ex["E7"]["donnees"]["sel_tuteur"]),
        "E8": [g.ANKI_POOL[i][1] for i in ex["E8"]["donnees"]["idx"]],
    }


def write_reference_student(gate: dict[str, Any], dest) -> None:
    dest = Path(dest)
    ref = reference_answers(gate)
    (dest / "porte_s1_2.py").write_text(
        "from portelib.solutions.s1_2 import FenetreDataset, sliding_windows  # noqa: F401\n",
        encoding="utf-8",
    )
    (dest / "reponses.toml").write_text(
        "\n".join(f"{k} = {toml_value(ref[k])}" for k in ("E2", "E3", "E4", "E6", "E7", "E8"))
        + "\n",
        encoding="utf-8",
    )
