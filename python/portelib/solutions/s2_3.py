"""Solutions de référence de la porte S2-3 (verrou d'honneur : ne pas lire avant d'avoir réussi)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from s2.s2_3_weights import convert_hf

from ..core import floor_milli, jeton_tuteur, toml_value
from ..gates import s2_3 as g

# Ordre des sections du guide S2-3 = ordre de la clé.
ORDER = ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"]

__all__ = ["convert_hf", "load_checked"]

load_checked = g._exec_fn(g.LOAD_CORRECT, "load_checked")


def reference_answers(gate: dict[str, Any]) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    d1, d2, d5, d6 = (ex[k]["donnees"] for k in ("E1", "E2", "E5", "E6"))
    return {
        "E1": g.file_inventory(d1["V"], d1["ctx"], d1["C"], d1["L"], d1["n_header"]),
        "E2": g.conv1d_vs_linear(d2["x"], d2["W"], d2["b"]),
        "E3": g.run_convert(convert_hf, ex["E3"]["donnees"]),
        "E4": g.run_load(load_checked, ex["E4"]["donnees"]),
        "E5": g.verify_stats(d5["ours"], d5["ref"], d5["tol"]),
        "E6": [floor_milli(v) for v in g.loss_ppl(d6["A"]) + g.loss_ppl(d6["B"])],
        "E7": jeton_tuteur(gate["porte"], "E7", ex["E7"]["donnees"]["sel_tuteur"]),
        "E8": [g.ANKI_POOL[i][1] for i in ex["E8"]["donnees"]["idx"]],
    }


def write_reference_student(gate: dict[str, Any], dest) -> None:
    dest = Path(dest)
    ref = reference_answers(gate)
    (dest / "porte_s2_3.py").write_text(
        "from portelib.solutions.s2_3 import convert_hf, load_checked  # noqa: F401\n",
        encoding="utf-8",
    )
    (dest / "reponses.toml").write_text(
        "\n".join(f"{k} = {toml_value(ref[k])}" for k in ("E1", "E2", "E5", "E6", "E7", "E8"))
        + "\n",
        encoding="utf-8",
    )
