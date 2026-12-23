"""Solutions de référence de l'examen S4 (verrou d'honneur : ne pas lire avant d'avoir réussi).

Les réponses de référence sont celles des portes des modules (même générateur, même calcul). Le
Rust est celui des solutions des modules, repris fonction par fonction : `tests/test_portes.py`
le compile avec le harnais de l'examen et vérifie qu'il ouvre chaque fragment.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core import jeton_tuteur, toml_value
from ..gates import s4b_1 as g1
from ..gates import s4exam as g
from . import s4a_4, s4b_1, s4b_2
from .s4aexam import extrait

# Ordre des parties du guide d'examen = ordre de la clé.
ORDER = ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"]

REFERENCE_RS = (
    "//! Examen S4 : solution de référence (fonctions des solutions des modules).\n\n"
    + "use candle_core::{D, DType, Device, Result, Tensor, Var};\n\n"
    + "/// E3 : tri (logit décroissant, puis id croissant), top-k, poids f64, somme cumulée "
    + "(S4a-4).\n"
    + extrait(s4a_4.REFERENCE_RS, "pub fn sample")
    + "\n/// E4 : W est une Var ; backward rend tous les gradients, on lit celui de W (S4b-1).\n"
    + extrait(s4b_1.REFERENCE_RS, "pub fn gradient")
    + "\n/// E5 : le biais choisit (groupes, puis experts), les poids viennent de s seul (S4b-2).\n"
    + extrait(s4b_2.REFERENCE_RS, "pub fn router")
    + "\n/// E6 : les `?` qui manquaient, et la fonction juste (S4b-1).\n"
    + g1.ATTENTION_CORRECTE
)


def reference_answers(gate: dict[str, Any]) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    out: dict[str, Any] = {eid: g.reference(eid, ex[eid]["donnees"]) for eid in g.SOURCES}
    out["E7"] = jeton_tuteur(gate["porte"], "E7", ex["E7"]["donnees"]["sel_tuteur"])
    out["E8"] = [g.ANKI_POOL[i][1] for i in ex["E8"]["donnees"]["idx"]]
    return {k: out[k] for k in ORDER}


def write_reference_student(gate: dict[str, Any], dest) -> None:
    dest = Path(dest)
    ref = reference_answers(gate)
    (dest / "porte" / "src").mkdir(parents=True, exist_ok=True)
    (dest / "porte" / "Cargo.toml").write_text(g.CARGO_TOML, encoding="utf-8")
    (dest / "porte" / "src" / "lib.rs").write_text(REFERENCE_RS, encoding="utf-8")
    (dest / "reponses.toml").write_text(
        "\n".join(f"{k} = {toml_value(ref[k])}" for k in ("E1", "E2", "E7", "E8")) + "\n",
        encoding="utf-8",
    )
