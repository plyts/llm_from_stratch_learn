"""Solutions de référence de l'examen S4a (verrou d'honneur : ne pas lire avant d'avoir réussi).

Les réponses de référence sont celles des portes des modules (même générateur, même calcul). Le
Rust est celui des solutions des modules, repris fonction par fonction : `tests/test_portes.py`
le compile avec le harnais de l'examen et vérifie qu'il ouvre chaque fragment.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core import jeton_tuteur, toml_value
from ..gates import s4a_2
from ..gates import s4aexam as g
from . import s4a_1, s4a_3, s4a_4

# Ordre des parties du guide d'examen = ordre de la clé.
ORDER = ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"]


def extrait(src: str, debut: str) -> str:
    """De `debut` (avec ses attributs `#[...]`) jusqu'à l'accolade fermante en colonne 0.

    Les commentaires `///` du module sont écartés : ils portent la numérotation de sa porte.
    """
    lignes = src.splitlines(keepends=True)
    i = next(n for n, ligne in enumerate(lignes) if ligne.startswith(debut))
    while i > 0 and lignes[i - 1].startswith("#["):
        i -= 1
    fin = next(n for n in range(i, len(lignes)) if lignes[n] == "}\n")
    return "".join(lignes[i : fin + 1])


REFERENCE_RS = (
    "//! Examen S4a : solution de référence (fonctions des solutions des modules).\n\n"
    + "/// E3 : les erreurs de top_k.\n"
    + extrait(s4a_1.REFERENCE_RS, "pub enum TopKError")
    + "\n/// E3 : contrôles dans l'ordre, puis tri stable par valeur décroissante (S4a-1).\n"
    + extrait(s4a_1.REFERENCE_RS, "pub fn top_k")
    + "\n/// E4 : calcul avant dans l'ordre de la bande, backward à l'envers, += (S4a-3).\n"
    + extrait(s4a_3.REFERENCE_RS, "pub fn grad_tape")
    + "\n/// E5 : tête h = colonnes h·hd..(h+1)·hd ; scores / √hd ; i voit 0..=i (S4a-4).\n"
    + extrait(s4a_4.REFERENCE_RS, "pub fn causal_attention")
    + "\n/// E6 : `out` mutable, et k part de 0 (S4a-2).\n"
    + s4a_2.SOMME_CORRECTE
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
