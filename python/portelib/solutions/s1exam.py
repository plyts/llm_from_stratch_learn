"""Solutions de référence de l'examen S1 (verrou d'honneur : ne pas lire avant d'avoir réussi)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch

from ..core import jeton_tuteur, toml_value
from ..gates import s1exam as g
from ..gates.s1_6 import canon

# Ordre des parties du guide d'examen = ordre de la clé.
ORDER = ["E1", "E4", "E2", "E3", "E5", "E6", "E7", "E8"]

__all__ = ["fenetres", "gpt_forward"]

fenetres = g._exec_fn(g.FENETRES_CORRECT, "fenetres")


def _ln(x, w, b, eps=1e-5):
    mu = x.mean(-1, keepdim=True)
    var = ((x - mu) ** 2).mean(-1, keepdim=True)
    return (x - mu) / torch.sqrt(var + eps) * w + b


def _gelu(x):
    return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))


def gpt_forward(params, idx, n_heads):
    p = params
    B, T = idx.shape
    x = p["wte.weight"][idx] + p["wpe.weight"][:T]  # (B, T, C)
    C = x.shape[-1]
    hd = C // n_heads
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    n_layers = len({k.split(".")[1] for k in p if k.startswith("h.")})
    for i in range(n_layers):
        q_ = f"h.{i}."
        a = _ln(x, p[q_ + "ln_1.weight"], p[q_ + "ln_1.bias"])
        qkv = a @ p[q_ + "attn.c_attn.weight"].T + p[q_ + "attn.c_attn.bias"]  # (B, T, 3C)
        q, k, v = (t.view(B, T, n_heads, hd).transpose(1, 2) for t in qkv.split(C, dim=-1))
        s = (q @ k.transpose(-2, -1)) / math.sqrt(hd)  # (B, h, T, T)
        w = s.masked_fill(mask, float("-inf")).softmax(-1)
        y = (w @ v).transpose(1, 2).reshape(B, T, C)
        x = x + y @ p[q_ + "attn.c_proj.weight"].T + p[q_ + "attn.c_proj.bias"]
        m = _ln(x, p[q_ + "ln_2.weight"], p[q_ + "ln_2.bias"])
        m = _gelu(m @ p[q_ + "mlp.c_fc.weight"].T + p[q_ + "mlp.c_fc.bias"])
        x = x + m @ p[q_ + "mlp.c_proj.weight"].T + p[q_ + "mlp.c_proj.bias"]
    x = _ln(x, p["ln_f.weight"], p["ln_f.bias"])
    return x @ p["wte.weight"].T  # (B, T, V), tête liée


def reference_answers(gate: dict[str, Any]) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    d2 = ex["E2"]["donnees"]
    inv = {txt: lettre for lettre, txt in ex["E6"]["donnees"]["etapes"].items()}
    return {
        "E1": g.bpe_rounds(ex["E1"]["donnees"]["texte"], 3),
        "E2": canon(g.attention_last_row(d2["q"], d2["k"], d2["v"])),
        "E3": g.run_forward(gpt_forward, ex["E3"]["donnees"]),
        "E4": g.run_fenetres(fenetres, ex["E4"]["donnees"]),
        "E5": [g.memory_answer(c) for c in ex["E5"]["donnees"]["configs"]],
        "E6": "".join(inv[s] for s in g.PIPELINE),
        "E7": jeton_tuteur(gate["porte"], "E7", ex["E7"]["donnees"]["sel_tuteur"]),
        "E8": [g.ANKI_POOL[i][1] for i in ex["E8"]["donnees"]["idx"]],
    }


def write_reference_student(gate: dict[str, Any], dest) -> None:
    dest = Path(dest)
    ref = reference_answers(gate)
    (dest / "porte_s1exam.py").write_text(
        "from portelib.solutions.s1exam import fenetres, gpt_forward  # noqa: F401\n",
        encoding="utf-8",
    )
    (dest / "reponses.toml").write_text(
        "\n".join(f"{k} = {toml_value(ref[k])}" for k in ("E1", "E2", "E5", "E6", "E7", "E8"))
        + "\n",
        encoding="utf-8",
    )
