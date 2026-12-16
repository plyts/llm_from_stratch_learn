"""Solutions de référence de la porte S3-4 (verrou d'honneur : ne pas lire avant d'avoir réussi)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core import jeton_tuteur, toml_value
from ..gates import s3_4 as g

# Ordre des sections du guide S3-4 = ordre de la clé (4.1 à 4.7, puis la revue).
ORDER = ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"]

__all__ = ["olmo_scores", "window_mask"]


def olmo_scores(x, wq, wk, gq, gk, n_heads, n_kv_heads, theta):
    return g.ref_scores(x, wq, wk, gq, gk, n_heads, n_kv_heads, theta)


def window_mask(q_pos, k_pos, window):
    return g.ref_mask(q_pos, k_pos, window)


def reference_answers(gate: dict[str, Any]) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    return {
        "E1": g.e1_answer(ex["E1"]["donnees"]),
        "E2": g.run_scores(olmo_scores, ex["E2"]["donnees"]),
        "E3": g.olmo_params(ex["E3"]["donnees"]),
        "E4": g.run_mask(window_mask, ex["E4"]["donnees"]),
        "E5": g.e5_answer(ex["E5"]["donnees"]),
        "E6": g.cache_answer(ex["E6"]["donnees"]),
        "E7": jeton_tuteur(gate["porte"], "E7", ex["E7"]["donnees"]["sel_tuteur"]),
        "E8": [g.ANKI_POOL[i][1] for i in ex["E8"]["donnees"]["idx"]],
    }


def write_reference_student(gate: dict[str, Any], dest) -> None:
    dest = Path(dest)
    ref = reference_answers(gate)
    (dest / "porte_s3_4.py").write_text(
        "from portelib.solutions.s3_4 import olmo_scores, window_mask  # noqa: F401\n",
        encoding="utf-8",
    )
    (dest / "reponses.toml").write_text(
        "\n".join(f"{k} = {toml_value(ref[k])}" for k in ("E1", "E3", "E5", "E6", "E7", "E8"))
        + "\n",
        encoding="utf-8",
    )
