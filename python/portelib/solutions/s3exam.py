"""Solutions de référence de l'examen S3 (verrou d'honneur : ne pas lire avant d'avoir réussi)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core import jeton_tuteur, toml_value
from ..gates import s3_2, s3_3, s3_5, s3_6, s3_8
from ..gates import s3exam as g
from .s3_2 import qk_attention
from .s3_3 import route
from .s3_6 import sink_attention
from .s3_8 import gated_delta

# Ordre des parties du guide d'examen = ordre de la clé.
ORDER = ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"]

__all__ = ["gated_delta", "qk_attention", "ring_update", "route", "sink_attention"]

ring_update = g._exec_fn(g.RING_CORRECT, "ring_update")


def reference_answers(gate: dict[str, Any]) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    return {
        "E1": g.cache_answer(ex["E1"]["donnees"]),
        "E2": s3_2.run_qk(qk_attention, ex["E2"]["donnees"]),
        "E3": s3_3.run_route(route, ex["E3"]["donnees"]),
        "E4": s3_6.run_sink(sink_attention, ex["E4"]["donnees"]),
        "E5": s3_8.run_delta(gated_delta, ex["E5"]["donnees"]),
        "E6": s3_5.run_ring(ring_update, ex["E6"]["donnees"]),
        "E7": jeton_tuteur(gate["porte"], "E7", ex["E7"]["donnees"]["sel_tuteur"]),
        "E8": [g.ANKI_POOL[i][1] for i in ex["E8"]["donnees"]["idx"]],
    }


def write_reference_student(gate: dict[str, Any], dest) -> None:
    dest = Path(dest)
    ref = reference_answers(gate)
    (dest / "porte_s3exam.py").write_text(
        "from portelib.solutions.s3exam import (  # noqa: F401\n"
        "    gated_delta,\n    qk_attention,\n    ring_update,\n    route,\n    sink_attention,\n)\n",
        encoding="utf-8",
    )
    (dest / "reponses.toml").write_text(
        "\n".join(f"{k} = {toml_value(ref[k])}" for k in ("E1", "E7", "E8")) + "\n",
        encoding="utf-8",
    )
