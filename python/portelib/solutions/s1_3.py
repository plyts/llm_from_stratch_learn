"""Solutions de référence de la porte S1-3 (verrou d'honneur : ne pas lire avant d'avoir réussi)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from s1.s1_3_embeddings import GPTEmbeddings, count_embedding_params

from ..core import jeton_tuteur, toml_value
from ..gates import s1_3 as g

# Ordre des sections du guide S1-3 = ordre de la clé.
ORDER = ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"]

__all__ = ["EmbeddingsBogue", "EmbeddingsGPT"]


class EmbeddingsGPT(GPTEmbeddings):
    def __init__(self, V, ctx, d):
        super().__init__(V, ctx, d)


EmbeddingsBogue = g._exec_class(g.EMB_CORRECT, "EmbeddingsGPT")


def _e6(idx: list[list[int]]) -> list[int]:
    m = GPTEmbeddings(10, len(idx[0]), 4)
    m(torch.tensor(idx)).sum().backward()
    gt = m.tok_emb.weight.grad
    rows = int((gt.abs().sum(dim=1) > 0).sum())
    return [rows, round(float(gt.abs().max())), round(float(m.pos_emb.weight.grad[0, 0]))]


def reference_answers(gate: dict[str, Any]) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    d1, d4 = ex["E1"]["donnees"], ex["E4"]["donnees"]
    W = torch.tensor(d1["W"])
    B, T, V, d = d4["B"], d4["T"], d4["V"], d4["d"]
    return {
        "E1": W[torch.tensor(d1["ids"])].tolist(),
        "E2": g.run_module(EmbeddingsGPT, ex["E2"]["donnees"]["cas"]),
        "E3": [count_embedding_params(*c) for c in ex["E3"]["donnees"]["cas"]],
        "E4": [[B, T], [B, T, d], [T, d], [B, T, d], [V, d]],
        "E5": g.run_module(EmbeddingsBogue, ex["E5"]["donnees"]["cas"]),
        "E6": _e6(ex["E6"]["donnees"]["idx"]),
        "E7": jeton_tuteur(gate["porte"], "E7", ex["E7"]["donnees"]["sel_tuteur"]),
        "E8": [g.ANKI_POOL[i][1] for i in ex["E8"]["donnees"]["idx"]],
    }


def write_reference_student(gate: dict[str, Any], dest) -> None:
    dest = Path(dest)
    ref = reference_answers(gate)
    (dest / "porte_s1_3.py").write_text(
        "from portelib.solutions.s1_3 import EmbeddingsBogue, EmbeddingsGPT  # noqa: F401\n",
        encoding="utf-8",
    )
    (dest / "reponses.toml").write_text(
        "\n".join(f"{k} = {toml_value(ref[k])}" for k in ("E1", "E3", "E4", "E6", "E7", "E8"))
        + "\n",
        encoding="utf-8",
    )
