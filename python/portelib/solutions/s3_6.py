"""Solutions de référence de la porte S3-6 (verrou d'honneur : ne pas lire avant d'avoir réussi)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core import jeton_tuteur, toml_value
from ..gates import s3_6 as g

# Ordre des sections du guide S3-6 = ordre de la clé (4.1 à 4.7, puis la revue).
ORDER = ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"]

__all__ = ["route", "sink_attention", "swiglu_expert", "yarn"]


def sink_attention(q, k, v, sinks):
    return g.ref_sink_attention(q, k, v, sinks)


def yarn(dim, theta, factor, orig, beta_fast, beta_slow):
    return g.ref_yarn(dim, theta, factor, orig, beta_fast, beta_slow)


def route(logits, k):
    return g.ref_route(logits, k)


def swiglu_expert(x, w_gu, b_gu, w_down, b_down, alpha, limit):
    return g.ref_expert(x, w_gu, b_gu, w_down, b_down, alpha, limit)


def reference_answers(gate: dict[str, Any]) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    return {
        "E1": g.run_sink(sink_attention, ex["E1"]["donnees"]),
        "E2": g.cache_answer(ex["E2"]["donnees"]),
        "E3": g.run_yarn(yarn, ex["E3"]["donnees"]),
        "E4": g.run_route(route, ex["E4"]["donnees"]),
        "E5": g.run_expert(swiglu_expert, ex["E5"]["donnees"]),
        "E6": g.model_answer(ex["E6"]["donnees"]),
        "E7": jeton_tuteur(gate["porte"], "E7", ex["E7"]["donnees"]["sel_tuteur"]),
        "E8": [g.ANKI_POOL[i][1] for i in ex["E8"]["donnees"]["idx"]],
    }


def write_reference_student(gate: dict[str, Any], dest) -> None:
    dest = Path(dest)
    ref = reference_answers(gate)
    (dest / "porte_s3_6.py").write_text(
        "from portelib.solutions.s3_6 import route, sink_attention, swiglu_expert, yarn  # noqa: F401\n",
        encoding="utf-8",
    )
    (dest / "reponses.toml").write_text(
        "\n".join(f"{k} = {toml_value(ref[k])}" for k in ("E2", "E6", "E7", "E8")) + "\n",
        encoding="utf-8",
    )
