"""Solutions de référence de la porte S1-5 (verrou d'honneur : ne pas lire avant d'avoir réussi)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from s1.s1_5_block import count_block_params, gelu_tanh

from ..core import jeton_tuteur, toml_value
from ..gates import s1_5 as g

# Ordre des sections du guide S1-5 = ordre de la clé.
ORDER = ["E1", "E2", "E3", "E6", "E4", "E5", "E7", "E8"]

__all__ = ["BlocBogue", "layer_norm"]

BlocBogue = g._exec_class(g.BLOC_CORRECT, "BlocBogue")


def layer_norm(x, gamma, beta, eps=1e-5):
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=False)
    return (x - mean) / torch.sqrt(var + eps) * gamma + beta


def reference_answers(gate: dict[str, Any]) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    inv = {txt: lettre for lettre, txt in ex["E6"]["donnees"]["etapes"].items()}
    x1 = torch.tensor(ex["E1"]["donnees"]["x"], dtype=torch.float64)
    one, zero = torch.ones(4, dtype=torch.float64), torch.zeros(4, dtype=torch.float64)
    x3 = torch.tensor(ex["E3"]["donnees"]["x"], dtype=torch.float64)
    return {
        "E1": g.canon(layer_norm(x1, one, zero).tolist()),
        "E2": g.ln_canon(layer_norm, ex["E2"]["donnees"]),
        "E3": g.canon(gelu_tanh(x3).tolist()),
        "E4": [count_block_params(c) for c in ex["E4"]["donnees"]["C"]],
        "E5": g.run_block(BlocBogue, ex["E5"]["donnees"]),
        "E6": "".join(inv[s] for s in g.BLOCK_STEPS),
        "E7": jeton_tuteur(gate["porte"], "E7", ex["E7"]["donnees"]["sel_tuteur"]),
        "E8": [g.ANKI_POOL[i][1] for i in ex["E8"]["donnees"]["idx"]],
    }


def write_reference_student(gate: dict[str, Any], dest) -> None:
    dest = Path(dest)
    ref = reference_answers(gate)
    (dest / "porte_s1_5.py").write_text(
        "from portelib.solutions.s1_5 import BlocBogue, layer_norm  # noqa: F401\n",
        encoding="utf-8",
    )
    (dest / "reponses.toml").write_text(
        "\n".join(f"{k} = {toml_value(ref[k])}" for k in ("E1", "E3", "E4", "E6", "E7", "E8"))
        + "\n",
        encoding="utf-8",
    )
