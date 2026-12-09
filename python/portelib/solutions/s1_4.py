"""Solutions de référence de la porte S1-4 (verrou d'honneur : ne pas lire avant d'avoir réussi)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
from s1.s1_4_attention import count_attention_params, scaled_dot_product_attention

from ..core import jeton_tuteur, toml_value
from ..gates import s1_4 as g

# Ordre des sections du guide S1-4 = ordre de la clé.
ORDER = ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"]

__all__ = ["AttentionBoguee", "attention_causale"]

AttentionBoguee = g._exec_class(g.ATT_CORRECT, "AttentionBoguee")


def attention_causale(q, k, v):
    return scaled_dot_product_attention(q, k, v, causal=True)[0]


def reference_answers(gate: dict[str, Any]) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    d1, d4, d6 = ex["E1"]["donnees"], ex["E4"]["donnees"], ex["E6"]["donnees"]
    B, T, C, h = d4["B"], d4["T"], d4["C"], d4["h"]
    hd = C // h
    return {
        "E1": (torch.tensor(d1["q"]) @ torch.tensor(d1["k"]).T).tolist(),
        "E2": [
            int(torch.triu(torch.ones(t, t), diagonal=1).sum()) for t in ex["E2"]["donnees"]["T"]
        ],
        "E3": g.head_canon(attention_causale, ex["E3"]["donnees"]),
        "E4": [[B, T, 3 * C], [B, h, T, hd], [B, h, T, T], [B, h, T, hd], [B, T, C]],
        "E5": g.run_module(AttentionBoguee, ex["E5"]["donnees"]),
        "E6": [count_attention_params(c) for c in d6["C"]]
        + [math.ceil(d6["B"] * d6["h"] * d6["T"] * d6["T"] * 4 / 2**20)],
        "E7": jeton_tuteur(gate["porte"], "E7", ex["E7"]["donnees"]["sel_tuteur"]),
        "E8": [g.ANKI_POOL[i][1] for i in ex["E8"]["donnees"]["idx"]],
    }


def write_reference_student(gate: dict[str, Any], dest) -> None:
    dest = Path(dest)
    ref = reference_answers(gate)
    (dest / "porte_s1_4.py").write_text(
        "from portelib.solutions.s1_4 import AttentionBoguee, attention_causale  # noqa: F401\n",
        encoding="utf-8",
    )
    (dest / "reponses.toml").write_text(
        "\n".join(f"{k} = {toml_value(ref[k])}" for k in ("E1", "E2", "E4", "E6", "E7", "E8"))
        + "\n",
        encoding="utf-8",
    )
