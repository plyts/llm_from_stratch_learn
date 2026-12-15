"""Solutions de référence de la porte S3-2 (verrou d'honneur : ne pas lire avant d'avoir réussi)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core import jeton_tuteur, toml_value
from ..gates import s3_2 as g

# Ordre des sections du guide S3-2 = ordre de la clé (4.1 à 4.5, 4.7, puis la revue).
ORDER = ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"]

__all__ = ["chat_prompt", "qk_attention"]


def qk_attention(x, wq, wk, wv, wo, gq, gk, theta):
    return g.ref_qk_attention(x, wq, wk, wv, wo, gq, gk, theta)


chat_prompt = g._exec_fn(g.CHAT_CORRECT, "chat_prompt")


def reference_answers(gate: dict[str, Any]) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    return {
        "E1": g.run_qk(qk_attention, ex["E1"]["donnees"]),
        "E2": g.e2_answer(ex["E2"]["donnees"]),
        "E3": g.qwen3_params(ex["E3"]["donnees"]),
        "E4": g.e4_answer(ex["E4"]["donnees"]),
        "E5": g.cache_answer(ex["E5"]["donnees"]),
        "E6": g.run_chat(chat_prompt, ex["E6"]["donnees"]),
        "E7": jeton_tuteur(gate["porte"], "E7", ex["E7"]["donnees"]["sel_tuteur"]),
        "E8": [g.ANKI_POOL[i][1] for i in ex["E8"]["donnees"]["idx"]],
    }


def write_reference_student(gate: dict[str, Any], dest) -> None:
    dest = Path(dest)
    ref = reference_answers(gate)
    (dest / "porte_s3_2.py").write_text(
        "from portelib.solutions.s3_2 import chat_prompt, qk_attention  # noqa: F401\n",
        encoding="utf-8",
    )
    (dest / "reponses.toml").write_text(
        "\n".join(f"{k} = {toml_value(ref[k])}" for k in ("E2", "E3", "E4", "E5", "E7", "E8"))
        + "\n",
        encoding="utf-8",
    )
