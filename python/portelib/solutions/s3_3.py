"""Solutions de référence de la porte S3-3 (verrou d'honneur : ne pas lire avant d'avoir réussi)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core import jeton_tuteur, toml_value
from ..gates import s3_3 as g

# Ordre des sections du guide S3-3 = ordre de la clé (4.1 à 4.4, 4.6, 4.7, puis la revue).
ORDER = ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"]

__all__ = ["mla", "route"]


def mla(x, wq, wkv_a, gain, wkv_b, wo, n_heads, rope_dim, theta):
    return g.ref_mla(x, wq, wkv_a, gain, wkv_b, wo, n_heads, rope_dim, theta)


def route(logits, bias, top_k, n_group, topk_group, norm_topk_prob, scaling):
    return g.ref_route(logits, bias, top_k, n_group, topk_group, norm_topk_prob, scaling)


def reference_answers(gate: dict[str, Any]) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    return {
        "E1": g.e1_answer(ex["E1"]["donnees"]),
        "E2": g.run_mla(mla, ex["E2"]["donnees"]),
        "E3": g.cache_answer(ex["E3"]["donnees"]),
        "E4": g.run_route(route, ex["E4"]["donnees"]),
        "E5": g.e5_answer(ex["E5"]["donnees"]),
        "E6": g.ds_params(ex["E6"]["donnees"]),
        "E7": jeton_tuteur(gate["porte"], "E7", ex["E7"]["donnees"]["sel_tuteur"]),
        "E8": [g.ANKI_POOL[i][1] for i in ex["E8"]["donnees"]["idx"]],
    }


def write_reference_student(gate: dict[str, Any], dest) -> None:
    dest = Path(dest)
    ref = reference_answers(gate)
    (dest / "porte_s3_3.py").write_text(
        "from portelib.solutions.s3_3 import mla, route  # noqa: F401\n",
        encoding="utf-8",
    )
    (dest / "reponses.toml").write_text(
        "\n".join(f"{k} = {toml_value(ref[k])}" for k in ("E1", "E3", "E5", "E6", "E7", "E8"))
        + "\n",
        encoding="utf-8",
    )
