"""Solutions de référence de la porte S2-5 (verrou d'honneur : ne pas lire avant d'avoir réussi)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core import jeton_tuteur, toml_value
from ..gates import s2_5 as g

# Ordre des sections du guide S2-5 = ordre de la clé.
ORDER = ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"]

__all__ = ["cross_entropy", "evaluate_loss", "generate_ids"]

cross_entropy = g.ref_cross_entropy
evaluate_loss = g._exec_fn(g.EVAL_CORRECT, "evaluate_loss")
generate_ids = g.ref_generate_ids


def reference_answers(gate: dict[str, Any]) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    d2, d6 = ex["E2"]["donnees"], ex["E6"]["donnees"]
    exs = [(e["ids"], e["n_prompt"]) for e in d2["exemples"]]
    return {
        "E1": g.token_counts(ex["E1"]["donnees"]["exemples"]),
        "E2": g.collate_lists(exs, d2["pad_id"], d2["max_len"]),
        "E3": g.run_ce(cross_entropy, ex["E3"]["donnees"]),
        "E4": g.run_eval(evaluate_loss, ex["E4"]["donnees"]),
        "E5": g.run_gen(generate_ids, ex["E5"]["donnees"]),
        "E6": g.exact_counts(d6["sorties"], d6["taches"]),
        "E7": jeton_tuteur(gate["porte"], "E7", ex["E7"]["donnees"]["sel_tuteur"]),
        "E8": [g.ANKI_POOL[i][1] for i in ex["E8"]["donnees"]["idx"]],
    }


def write_reference_student(gate: dict[str, Any], dest) -> None:
    dest = Path(dest)
    ref = reference_answers(gate)
    (dest / "porte_s2_5.py").write_text(
        "from portelib.solutions.s2_5 import (  # noqa: F401\n"
        "    cross_entropy,\n    evaluate_loss,\n    generate_ids,\n)\n",
        encoding="utf-8",
    )
    (dest / "reponses.toml").write_text(
        "\n".join(f"{k} = {toml_value(ref[k])}" for k in ("E1", "E2", "E6", "E7", "E8")) + "\n",
        encoding="utf-8",
    )
