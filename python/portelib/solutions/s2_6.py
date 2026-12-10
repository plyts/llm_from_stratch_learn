"""Solutions de référence de la porte S2-6 (verrou d'honneur : ne pas lire avant d'avoir réussi)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core import jeton_tuteur, toml_value
from ..gates import s2_6 as g

# Ordre des sections du guide S2-6 = ordre de la clé.
ORDER = ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"]

__all__ = [
    "batch_at",
    "load_checkpoint",
    "save_checkpoint",
    "scan_secrets",
    "train_resumable",
]


def save_checkpoint(path, model, opt, step, extra=None):
    g.ref_save_checkpoint(path, model, opt, step, extra)


def load_checkpoint(path, model, opt=None):
    return g.ref_load_checkpoint(path, model, opt)


train_resumable = g._train_variant(None)
batch_at = g._exec_fn(g.BATCH_CORRECT, "batch_at")
scan_secrets = g.ref_scan_secrets


def reference_answers(gate: dict[str, Any]) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    return {
        "E1": g.budget_answer(ex["E1"]["donnees"]["cas"]),
        "E2": g.run_ckpt(save_checkpoint, load_checkpoint, ex["E2"]["donnees"]),
        "E3": g.run_train(train_resumable, ex["E3"]["donnees"]),
        "E4": g.run_batch(batch_at, ex["E4"]["donnees"]),
        "E5": g.repro_plan(ex["E5"]["donnees"]),
        "E6": g.run_scan(scan_secrets, ex["E6"]["donnees"]),
        "E7": jeton_tuteur(gate["porte"], "E7", ex["E7"]["donnees"]["sel_tuteur"]),
        "E8": [g.ANKI_POOL[i][1] for i in ex["E8"]["donnees"]["idx"]],
    }


def write_reference_student(gate: dict[str, Any], dest) -> None:
    dest = Path(dest)
    ref = reference_answers(gate)
    (dest / "porte_s2_6.py").write_text(
        "from portelib.solutions.s2_6 import (  # noqa: F401\n"
        "    batch_at,\n    load_checkpoint,\n    save_checkpoint,\n"
        "    scan_secrets,\n    train_resumable,\n)\n",
        encoding="utf-8",
    )
    (dest / "reponses.toml").write_text(
        "\n".join(f"{k} = {toml_value(ref[k])}" for k in ("E1", "E5", "E7", "E8")) + "\n",
        encoding="utf-8",
    )
