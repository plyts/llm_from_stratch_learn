"""Solutions de référence de la porte S3-1 (verrou d'honneur : ne pas lire avant d'avoir réussi)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core import floor_milli, jeton_tuteur, toml_value
from ..gates import s3_1 as g

# Ordre des sections du guide S3-1 = ordre de la clé.
ORDER = ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"]

__all__ = ["KVCache", "gqa_attention"]

gqa_attention = g.ref_gqa
KVCache = g._exec_fn(g.CACHE_CORRECT, "KVCache")


def reference_answers(gate: dict[str, Any]) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    d1, d2, d3, d6 = (ex[k]["donnees"] for k in ("E1", "E2", "E3", "E6"))
    z = d2["llama3"]
    return {
        "E1": [floor_milli(v) for v in g.rmsnorm_answer(d1["x"], d1["w"])],
        "E2": [floor_milli(v) for v in g.rope_answer(d2["q"], d2["m"], d2["theta"])]
        + g.llama3_zones(z["d"], z["theta"], z["n_orig"], z["low"], z["high"]),
        "E3": [floor_milli(v) for v in g.swiglu_answer(d3["x"], d3["Wg"], d3["Wu"], d3["Wd"])]
        + [3 * d3["C"] * d3["H"]],
        "E4": g.run_gqa(gqa_attention, ex["E4"]["donnees"]),
        "E5": g.run_cache(KVCache, ex["E5"]["donnees"]),
        "E6": g.llama_budget(d6),
        "E7": jeton_tuteur(gate["porte"], "E7", ex["E7"]["donnees"]["sel_tuteur"]),
        "E8": [g.ANKI_POOL[i][1] for i in ex["E8"]["donnees"]["idx"]],
    }


def write_reference_student(gate: dict[str, Any], dest) -> None:
    dest = Path(dest)
    ref = reference_answers(gate)
    (dest / "porte_s3_1.py").write_text(
        "from portelib.solutions.s3_1 import KVCache, gqa_attention  # noqa: F401\n",
        encoding="utf-8",
    )
    (dest / "reponses.toml").write_text(
        "\n".join(f"{k} = {toml_value(ref[k])}" for k in ("E1", "E2", "E3", "E6", "E7", "E8"))
        + "\n",
        encoding="utf-8",
    )
