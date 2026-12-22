"""Solutions de référence de la porte S3-7 (verrou d'honneur : ne pas lire avant d'avoir réussi)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core import jeton_tuteur, toml_value
from ..gates import s3_7 as g

# Ordre des sections du guide S3-7 = ordre de la clé (4.1 à 4.7, puis la revue).
ORDER = ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"]

__all__ = ["fp8_block_quant", "glm_attention", "mla_yarn", "partial_rope", "route_glm"]


def partial_rope(x, rotary_dim, theta):
    return g.ref_partial_rope(x, rotary_dim, theta)


def glm_attention(q, k, v, gq, gk, rotary_dim, theta, eps):
    return g.ref_glm_attention(q, k, v, gq, gk, rotary_dim, theta, eps)


def route_glm(logits, bias, k, scaling):
    return g.ref_route(logits, bias, k, scaling)


def mla_yarn(dim, theta, factor, orig, beta_fast, beta_slow, mscale, mscale_all, qk_dim):
    return g.ref_mla_yarn(
        dim, theta, factor, orig, beta_fast, beta_slow, mscale, mscale_all, qk_dim
    )


def fp8_block_quant(w, block):
    return g.ref_fp8(w, block)


def reference_answers(gate: dict[str, Any]) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    return {
        "E1": g.model_answer(ex["E1"]["donnees"]),
        "E2": g.run_rope(partial_rope, ex["E2"]["donnees"]),
        "E3": g.run_attn(glm_attention, ex["E3"]["donnees"]),
        "E4": g.run_route(route_glm, ex["E4"]["donnees"]),
        "E5": g.run_yarn(mla_yarn, ex["E5"]["donnees"]),
        "E6": g.run_fp8(fp8_block_quant, ex["E6"]["donnees"]),
        "E7": jeton_tuteur(gate["porte"], "E7", ex["E7"]["donnees"]["sel_tuteur"]),
        "E8": [g.ANKI_POOL[i][1] for i in ex["E8"]["donnees"]["idx"]],
    }


def write_reference_student(gate: dict[str, Any], dest) -> None:
    dest = Path(dest)
    ref = reference_answers(gate)
    (dest / "porte_s3_7.py").write_text(
        "from portelib.solutions.s3_7 import (  # noqa: F401\n"
        "    fp8_block_quant,\n    glm_attention,\n    mla_yarn,\n    partial_rope,\n"
        "    route_glm,\n)\n",
        encoding="utf-8",
    )
    (dest / "reponses.toml").write_text(
        "\n".join(f"{k} = {toml_value(ref[k])}" for k in ("E1", "E7", "E8")) + "\n",
        encoding="utf-8",
    )
