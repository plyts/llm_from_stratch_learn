"""Solutions de référence de la porte S3-8 (verrou d'honneur : ne pas lire avant d'avoir réussi)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core import jeton_tuteur, toml_value
from ..gates import s3_8 as g

# Ordre des sections du guide S3-8 = ordre de la clé (4.1 à 4.7, puis la revue).
ORDER = ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"]

__all__ = ["causal_conv", "gated_attention", "gated_delta", "moe_next", "ungroup_qkvz"]


def causal_conv(x, w, state):
    return g.ref_conv(x, w, state)


def gated_delta(q, k, v, gg, beta, S0):
    return g.ref_delta(q, k, v, gg, beta, S0)


def gated_attention(qg, k, v, wq, wk, rotary_dim, theta, eps):
    return g.ref_gated_attention(qg, k, v, wq, wk, rotary_dim, theta, eps)


def ungroup_qkvz(w_qkvz, w_ba, Hk, r, dk, dv):
    return g.ref_ungroup(w_qkvz, w_ba, Hk, r, dk, dv)


def moe_next(x, wr, wg, wu, wd, sg, su, sd, ws, k):
    return g.ref_moe(x, wr, wg, wu, wd, sg, su, sd, ws, k)


def reference_answers(gate: dict[str, Any]) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    return {
        "E1": g.model_answer(ex["E1"]["donnees"]),
        "E2": g.run_attn(gated_attention, ex["E2"]["donnees"]),
        "E3": g.run_conv(causal_conv, ex["E3"]["donnees"]),
        "E4": g.run_delta(gated_delta, ex["E4"]["donnees"]),
        "E5": g.run_ungroup(ungroup_qkvz, ex["E5"]["donnees"]),
        "E6": g.run_moe(moe_next, ex["E6"]["donnees"]),
        "E7": jeton_tuteur(gate["porte"], "E7", ex["E7"]["donnees"]["sel_tuteur"]),
        "E8": [g.ANKI_POOL[i][1] for i in ex["E8"]["donnees"]["idx"]],
    }


def write_reference_student(gate: dict[str, Any], dest) -> None:
    dest = Path(dest)
    ref = reference_answers(gate)
    (dest / "porte_s3_8.py").write_text(
        "from portelib.solutions.s3_8 import (  # noqa: F401\n"
        "    causal_conv,\n    gated_attention,\n    gated_delta,\n    moe_next,\n"
        "    ungroup_qkvz,\n)\n",
        encoding="utf-8",
    )
    (dest / "reponses.toml").write_text(
        "\n".join(f"{k} = {toml_value(ref[k])}" for k in ("E1", "E7", "E8")) + "\n",
        encoding="utf-8",
    )
