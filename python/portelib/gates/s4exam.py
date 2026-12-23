"""Porte de l'examen S4 (S4-EXAM) : synthèse du scénario S4, du Rust fait main à candle.

Aucune notion nouvelle. Deux calculs à la main (la disposition d'une chaîne de vues candle, S4b-1 ;
les comptes d'un Llama ou d'un Qwen3 et de son cache KV, S4b-2), trois fonctions Rust à écrire,
chacune tirée d'un module différent (`sample` sans bibliothèque, S4a-4 ; `gradient` avec l'autograd
de candle, S4b-1 ; `router` de DeepSeek-V3, S4b-2), une fonction à corriger (`attention` en candle,
S4b-1 : une erreur que le compilateur voit, une qu'il ne voit pas), un oral, une révision J+7.
L'examen S4a a déjà repris S4a-1 à S4a-4 ; celui-ci garde un exercice fait main pour relier les
deux moitiés du scénario.

Les données de chaque exercice sont tirées par le générateur de son module, qui ne garde que des
tirages où chaque bug connu change la réponse (leçon d'ERR-0014) ; les réponses de référence sont
celles des modules. Tout le Rust tient dans une seule crate, `exercises/S4-EXAM/porte/`, qui
déclare candle 0.11.1 comme les portes de S4b. Aucun exercice ne demande de vrais poids ni un GPU.
"""

from __future__ import annotations

import random
import re
import tomllib
from pathlib import Path
from typing import Any

from ..core import ROOT, new_salt, safe_call
from . import s4a_1, s4a_2, s4a_3, s4a_4, s4b_1, s4b_2

TITRE = "Examen S4 : Rust, du tenseur fait main aux modèles en candle"
PAQUET = "porte_s4exam"
EXAM_FILE = "exercises/S4-EXAM/porte/src/lib.rs"
DEPENDANCES = s4b_1.DEPENDANCES
CANDLE = s4b_1.CANDLE

# Révision J+7 : cartes des six paquets du scénario S4 (questions en double retirées).
ANKI_POOL: list[tuple[str, Any]] = []
for _m in (s4a_1, s4a_2, s4a_3, s4a_4, s4b_1, s4b_2):
    for _q, _a in _m.ANKI_POOL:
        if _q not in {q for q, _ in ANKI_POOL}:
            ANKI_POOL.append((_q, _a))

# Exercice de l'examen -> (module, identifiant dans la porte du module).
SOURCES: dict[str, tuple[Any, str]] = {
    "E1": (s4b_1, "E1"),
    "E2": (s4b_2, "E1"),
    "E3": (s4a_4, "E5"),
    "E4": (s4b_1, "E5"),
    "E5": (s4b_2, "E5"),
    "E6": (s4b_1, "E6"),
}

PARTIES = {
    "E1": "Partie 1 : des vues candle à la main (S4b-1)",
    "E2": "Partie 2 : ce que coûtent un Llama ou un Qwen3 (S4b-2)",
    "E3": "Partie 3 : tirer un token sans bibliothèque (S4a-4)",
    "E4": "Partie 4 : l'autograd de candle (S4b-1)",
    "E5": "Partie 5 : le routeur de DeepSeek-V3 (S4b-2)",
    "E6": "Partie 6 : le compilateur comme relecteur, avec candle (S4b-1)",
}


def reference(eid: str, d: dict) -> Any:
    """Réponse de référence d'un exercice tiré d'un module : celle du module lui-même."""
    mod, mid = SOURCES[eid]
    return getattr(mod, f"e{mid[1:]}_answer")(d)


# ------------------------------------------------------------------ tirage


def _module_exercise(eid: str, rng: random.Random) -> dict[str, Any]:
    """L'exercice d'un module, tiré par le générateur du module (sous-graine du tirage)."""
    mod, mid = SOURCES[eid]
    sub = random.Random(rng.randrange(2**32))
    return next(e for e in mod.generate(sub) if e["id"] == mid)


def _dans_l_examen(eid: str, texte: str) -> str:
    """Les énoncés des modules nomment leurs fichiers et leur numéro : l'examen a les siens."""
    texte = re.sub(r"exercises/S4[ab]-[1-4]/", "exercises/S4-EXAM/", texte)
    mid = SOURCES[eid][1]
    return texte if mid == eid else texte.replace(f"`{mid} = ", f"`{eid} = ")


def generate(rng: random.Random) -> list[dict[str, Any]]:
    out = []
    for eid in SOURCES:
        e = _module_exercise(eid, rng)
        out.append(
            {
                "id": eid,
                "type": e["type"],
                "etape": PARTIES[eid],
                "titre": e["titre"],
                "enonce": _dans_l_examen(eid, e["enonce"]),
                "donnees": e["donnees"],
                "indices": [_dans_l_examen(eid, i) for i in e["indices"]],
            }
        )
    anki = rng.sample(range(len(ANKI_POOL)), 4)
    out += [
        {
            "id": "E7",
            "type": "expliquer",
            "etape": "Partie 7 : oral de synthèse",
            "titre": "Oral de synthèse",
            "enonce": (
                "Explique au tuteur (15 à 25 lignes), sans notes, le chemin de S4 : ce que tu as "
                "écrit à la main en S4a (tenseur, autograd, GPT-2), ce que candle a remplacé en "
                "S4b, et ce qui n'a pas changé : les mêmes valeurs dorées en float64 et les mêmes "
                "tests d'équivalence d'une implémentation à l'autre. Puis quatre architectures dans "
                "un même code (GPT-2, Llama 3, Qwen3, MoE de type DeepSeek-V3) : ce qui est commun, "
                "ce qui change. Avec des chiffres de tes captures (écarts, marges, vitesses, "
                "mutants), et les limites : float32 sur CPU, tolérance des vrais poids et sa "
                "raison, ce qui reste à faire sur ton GPU. Grille /20 : exactitude 8, liens entre "
                'modules 6, limites 4, clarté 2. Note ≥ 16 -> jeton `E7 = "..."`.'
            ),
            "donnees": {"sel_tuteur": new_salt(), "note_min": 16},
            "indices": [
                "Suis un seul calcul de bout en bout : l'attention, écrite en boucles en S4a-4, en "
                "vues et where_cond en S4b-1, puis avec des têtes groupées et un cache en S4b-2.",
                "Chiffres mesurés : GPT-2 124M de S4a-4 à 2,5e-6 relatif de PyTorch "
                "(CAP-S4A-018) ; invite de 32 tokens, 1965,7 ms à la main contre 161,1 ms avec "
                "candle (CAP-S4B-011) ; écart de SmolLM2 expliqué contre float64 (ERR-0053).",
                "Limites : les mesures sont celles d'un CPU partagé à 4 vCPU ; rien n'a tourné sur "
                "un GPU par l'IA ; les vrais poids sont comparés à 1e-4, les dorés à 1e-5.",
            ],
        },
        {
            "id": "E8",
            "type": "anki",
            "etape": "Révision J+7",
            "titre": "Cartes Anki J+7",
            "enonce": (
                "Au moins 7 jours après le début de S4b-1, sans notes : `E8 = [r1, r2, r3, r4]`."
            ),
            "donnees": {"cartes": [ANKI_POOL[i][0] for i in anki], "idx": anki},
            "indices": [
                "Révise les paquets companions/anki/S4a-1.csv à S4a-4.csv, S4b-1.csv et S4b-2.csv.",
                "La réponse attendue est le début du dos de la carte, avant le tiret long.",
                "Les nombres sans guillemets ni espaces, les mots entre guillemets.",
            ],
        },
    ]
    return out


# ------------------------------------------------------------------ harnais Rust


def harnais(gate: dict[str, Any]) -> str:
    """Programme Rust qui appelle les fonctions de l'élève sur les données tirées."""
    ex = {e["id"]: e["donnees"] for e in gate["exercices"]}
    d4, d6 = ex["E4"], ex["E6"]
    tab1, tab2 = s4b_1._rust_tab, s4b_2._rust_tab
    lignes = [
        "// Généré par portelib (examen S4) : ne pas modifier, il est réécrit à chaque check.",
        f"use {PAQUET}::*;",
        "use std::panic::{catch_unwind, AssertUnwindSafe};",
        "",
        "fn nombres<E>(tag: &str, f: impl FnOnce() -> Result<Vec<f32>, E>) {",
        "    match catch_unwind(AssertUnwindSafe(f)) {",
        "        Ok(Ok(v)) => {",
        '            let s: Vec<String> = v.iter().map(|x| format!("{x:?}")).collect();',
        '            println!("{tag} ok {}", s.join(" "));',
        "        }",
        '        Ok(Err(_)) => println!("{tag} erreur"),',
        '        Err(_) => println!("{tag} panique"),',
        "    }",
        "}",
        "",
        "fn main() {",
        "    std::panic::set_hook(Box::new(|_| {}));",
    ]
    for i, c in enumerate(ex["E3"]["cas"]):
        lignes.append(
            f'    nombres("E3.{i}", || Ok::<_, ()>(vec![sample(&{s4a_4._rust_tab(c["logits"])}, '
            f"{c['t']!r}, {c['k']}, {c['u']!r}) as f32]));"
        )
    lignes.append(
        f'    nombres("E4", || gradient(&{tab1(d4["x"])}, {d4["n"]}, {d4["d"]}, '
        f"&{tab1(d4['w'])}, {d4['k']}));"
    )
    for i, c in enumerate(ex["E5"]["cas"]):
        lignes.append(
            f'    nombres("E5.{i}", || Ok::<_, ()>(router(&{tab2(c["s"])}, '
            f"&{tab2(c['biais'])}, {c['groupes']}, {c['gardes']}, {c['k']}, "
            f"{s4b_2.rust_f32(c['echelle'])}).iter().flat_map(|&(e, p)| [e as f32, p]).collect()));"
        )
    lignes += [
        f'    nombres("E6", || attention(&{tab1(d6["qkv"])}, {d6["t"]}, {d6["d"]}, '
        f"{d6['n_head']}));",
        "}",
    ]
    return "\n".join(lignes) + "\n"


def lire_sorties(texte: str) -> dict[str, Any]:
    """« E3.0 ok 4.0 », « E5.1 erreur », « E6 panique » -> {tag: valeurs ou None}."""
    out: dict[str, Any] = {}
    for ligne in texte.splitlines():
        tag, _, reste = ligne.partition(" ")
        genre, _, valeurs = reste.partition(" ")
        if genre == "ok":
            try:
                out[tag] = [float(v) for v in valeurs.split()]
            except ValueError:
                out[tag] = None
        elif genre in ("erreur", "panique"):
            out[tag] = None
    return out


def answers_from_outputs(gate: dict[str, Any], sorties: dict[str, Any]) -> dict[str, Any]:
    """Mêmes formats de réponse que les portes des modules."""
    ex = {e["id"]: e["donnees"] for e in gate["exercices"]}
    out: dict[str, Any] = {}
    e3 = [sorties.get(f"E3.{i}") for i in range(len(ex["E3"]["cas"]))]
    out["E3"] = None if any(v is None or len(v) != 1 for v in e3) else [int(v[0]) for v in e3]
    for k in ("E4", "E6"):
        v = sorties.get(k)
        out[k] = None if v is None else s4b_1._reponse(v)
    parts = [
        s4b_2._routage_eleve(sorties.get(f"E5.{i}"), c["k"]) for i, c in enumerate(ex["E5"]["cas"])
    ]
    if any(p is None for p in parts):
        out["E5"] = None
    elif any(p == [s4b_2.NON_FINI] for p in parts):
        out["E5"] = [s4b_2.NON_FINI]
    else:
        out["E5"] = [x for p in parts for x in p]
    return out


# ------------------------------------------------------------------ fichiers de l'élève


CARGO_TOML = f"""[package]
name = "{PAQUET}"
version = "0.1.0"
edition = "2024"
publish = false

[dependencies]
{DEPENDANCES}
# crate autonome : pas d'espace de travail parent
[workspace]
"""

SKELETON = """//! Examen S4 : ton code. Lance `uv run python porte.py check S4-EXAM` depuis la racine.
//! Garde les noms et les signatures : la porte compile un harnais qui les appelle.
#![allow(unused_imports)]

use candle_core::{D, DType, Device, Result, Tensor, Var};

/// E3 : sans candle, comme en S4a-4.
pub fn sample(logits: &[f32], temperature: f64, top_k: usize, u: f64) -> usize {
    let _ = (logits, temperature, top_k, u);
    todo!()
}

/// E4
pub fn gradient(x: &[f32], n: usize, d: usize, w: &[f32], k: usize) -> Result<Vec<f32>> {
    let _ = (x, n, d, w, k);
    todo!()
}

/// E5
pub fn router(
    s: &[f32],
    biais: &[f32],
    groupes: usize,
    gardes: usize,
    k: usize,
    echelle: f64,
) -> Vec<(usize, f32)> {
    let _ = (s, biais, groupes, gardes, k, echelle);
    todo!()
}

/// E6 : remplace cette fonction par celle de l'énoncé, puis corrige-la.
pub fn attention(qkv: &[f32], t: usize, d: usize, n_head: usize) -> Result<Vec<f32>> {
    let _ = (qkv, t, d, n_head);
    todo!()
}
"""

ANSWERS_TEMPLATE = """# Examen S4 : réponses sans code.
# E1 = [0, 0, 0, 0, 0, 0]
# E2 = [0, 0]
# E7 = "jeton-du-tuteur"
# E8 = [0, "", 0, ""]
"""

INIT_FILES = {
    "porte/Cargo.toml": CARGO_TOML,
    "porte/src/lib.rs": SKELETON,
    "reponses.toml": ANSWERS_TEMPLATE,
}


def student_answers(gate: dict[str, Any], student_dir: Path) -> dict[str, Any]:
    from .. import rust

    ex = {e["id"]: e for e in gate["exercices"]}
    out: dict[str, Any] = {k: None for k in ex}
    src = student_dir / "porte" / "src"
    if (src / "lib.rs").exists():
        dest = ROOT / "build" / "porte" / "S4-EXAM"
        ok, sortie = rust.executer_harnais(
            src, harnais(gate), dest, PAQUET, delai=60.0, dependances=DEPENDANCES
        )
        if ok:
            out.update(answers_from_outputs(gate, lire_sorties(sortie)))
        else:
            print(f"Rust : {src.parent} ne compile pas avec le harnais de la porte.")
            print("\n".join(sortie.strip().splitlines()[-25:]))
            if "--offline" in sortie:
                print("(crates candle absentes du cache : lance une fois `cargo fetch` dans rust/)")
            print("(lance `cargo build` dans ce dossier pour voir toutes les erreurs)\n")
    toml_path = student_dir / "reponses.toml"
    if toml_path.exists():
        data = safe_call(lambda: tomllib.loads(toml_path.read_text(encoding="utf-8"))) or {}
        for k in ("E1", "E2", "E7", "E8"):
            if k in data:
                out[k] = data[k]
    return out
