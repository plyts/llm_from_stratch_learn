"""Porte de l'examen S4a (S4a-EXAM) : synthèse de S4a-1 à S4a-4. Sa clé ouvre S4b-1.

Aucune notion nouvelle. Deux calculs à la main (les strides d'une vue, S4a-2 ; les comptes d'un
GPT-2, S4a-4), trois fonctions Rust à écrire, chacune tirée d'un module différent (`top_k` de
S4a-1, `grad_tape` de S4a-3, `causal_attention` de S4a-4), une fonction à corriger (`sum_dim` de
S4a-2 : une erreur que le compilateur voit, une qu'il ne voit pas), un oral, une révision J+7.
Les données de chaque exercice sont tirées par le générateur de son module, qui ne garde que des
tirages où chaque bug connu change la réponse (leçon d'ERR-0014) ; les réponses de référence sont
celles des modules. Pour E4, l'examen exige en plus qu'un `=` au lieu de `+=` à un seul endroit
d'une opération binaire change la réponse (ERR-0050). Tout le Rust tient dans une seule crate,
`exercises/S4a-EXAM/porte/`.
Aucun exercice ne demande de vrais poids ni un GPU.
"""

from __future__ import annotations

import random
import re
import tomllib
from pathlib import Path
from typing import Any

from ..core import ROOT, new_salt, safe_call
from . import s4a_1, s4a_2, s4a_3, s4a_4

TITRE = "Examen S4a : du Rust débutant au GPT-2 sur CPU"
PAQUET = "porte_s4aexam"
EXAM_FILE = "exercises/S4a-EXAM/porte/src/lib.rs"

# Révision J+7 : cartes des quatre paquets S4a (questions en double retirées).
ANKI_POOL: list[tuple[str, Any]] = []
for _m in (s4a_1, s4a_2, s4a_3, s4a_4):
    for _q, _a in _m.ANKI_POOL:
        if _q not in {q for q, _ in ANKI_POOL}:
            ANKI_POOL.append((_q, _a))

# Exercice de l'examen -> (module, identifiant dans la porte du module).
SOURCES: dict[str, tuple[Any, str]] = {
    "E1": (s4a_2, "E1"),
    "E2": (s4a_4, "E2"),
    "E3": (s4a_1, "E4"),
    "E4": (s4a_3, "E3"),
    "E5": (s4a_4, "E4"),
    "E6": (s4a_2, "E6"),
}


def reference(eid: str, d: dict) -> Any:
    """Réponse de référence d'un exercice tiré d'un module : celle du module lui-même."""
    mod, mid = SOURCES[eid]
    return getattr(mod, f"e{mid[1:]}_answer")(d)


# ------------------------------------------------------------------ E4 : écrasements à un seul endroit

# Le générateur de S4a-3 garantit que `=` au lieu de `+=` PARTOUT change la réponse. L'examen
# exige plus : `=` à un seul endroit d'une opération binaire (8 endroits) doit la changer aussi.
# Un tel bug ne se voit que si le nœud visé a déjà reçu un gradient. Les opérations unaires (tanh,
# exp, relu) ne sont pas exigées : sur les bandes de S4a-3, aucun tirage sur 200 ne les couvre.
SITES_BINAIRES = [(k, p) for k in ("add", "sub", "mul", "div") for p in (0, 1)]


def tape_ecrase_a(cas: dict, site: tuple[str, int] | None) -> list[float]:
    """ref_tape de S4a-3, avec `=` au lieu de `+=` pour l'opérande `site` = (opération, 0 ou 1)."""
    feuilles, ops = cas["feuilles"], cas["ops"]
    nf = len(feuilles)
    vals = s4a_3.tape_forward(feuilles, ops)
    grads = [0.0] * len(vals)
    grads[-1] = 1.0
    for t in range(len(ops) - 1, -1, -1):
        kind, i, j = ops[t]
        g, x, y, s = grads[nf + t], vals[i], vals[j], vals[nf + t]
        if kind == "add":
            locales = [(i, 1.0), (j, 1.0)]
        elif kind == "sub":
            locales = [(i, 1.0), (j, -1.0)]
        elif kind == "mul":
            locales = [(i, y), (j, x)]
        elif kind == "div":
            locales = [(i, 1 / y), (j, -x / (y * y))]
        elif kind == "tanh":
            locales = [(i, 1 - s * s)]
        elif kind == "exp":
            locales = [(i, s)]
        else:
            locales = [(i, 1.0 if x > 0 else 0.0)]
        for p, (k, dl) in enumerate(locales):
            if (kind, p) == site:
                grads[k] = g * dl
            else:
                grads[k] += g * dl
    return grads[:nf]


def e4_ecrase_a(d: dict, site: tuple[str, int] | None) -> list:
    return s4a_3._reponse([x for c in d["cas"] for x in tape_ecrase_a(c, site)])


# ------------------------------------------------------------------ tirage


def _module_exercise(eid: str, rng: random.Random) -> dict[str, Any]:
    """L'exercice d'un module, tiré par le générateur du module (sous-graine du tirage)."""
    mod, mid = SOURCES[eid]
    sub = random.Random(rng.randrange(2**32))
    return next(e for e in mod.generate(sub) if e["id"] == mid)


def _dans_l_examen(enonce: str) -> str:
    """Les énoncés des modules nomment leurs fichiers : l'examen a un seul dossier."""
    return re.sub(r"exercises/S4a-[1-4]/", "exercises/S4a-EXAM/", enonce)


def generate(rng: random.Random) -> list[dict[str, Any]]:
    tires = {}
    for eid in SOURCES:
        while True:
            e = _module_exercise(eid, rng)
            if eid != "E4":
                break
            ref = reference(eid, e["donnees"])
            if all(e4_ecrase_a(e["donnees"], site) != ref for site in SITES_BINAIRES):
                break
        tires[eid] = e
    anki = rng.sample(range(len(ANKI_POOL)), 4)
    parties = {
        "E1": "Partie 1 : les strides d'une vue (S4a-2)",
        "E2": "Partie 2 : ce que coûte un GPT-2 (S4a-4)",
        "E3": "Partie 3 : Result et un type d'erreur (S4a-1)",
        "E4": "Partie 4 : backward sur une bande (S4a-3)",
        "E5": "Partie 5 : l'attention causale de GPT-2 (S4a-4)",
        "E6": "Partie 6 : le compilateur comme relecteur (S4a-2)",
    }
    out = []
    for eid, e in tires.items():
        out.append(
            {
                "id": eid,
                "type": e["type"],
                "etape": parties[eid],
                "titre": e["titre"],
                "enonce": _dans_l_examen(e["enonce"]),
                "donnees": e["donnees"],
                "indices": e["indices"],
            }
        )
    out += [
        {
            "id": "E7",
            "type": "expliquer",
            "etape": "Partie 7 : oral de synthèse",
            "titre": "Oral de synthèse",
            "enonce": (
                "Explique au tuteur (15 à 25 lignes), sans notes, le chemin de S4a : comment Rust "
                "t'a obligé à écrire ce que PyTorch cachait, du tenseur au GPT-2. Les étapes : "
                "propriété et emprunts (qui possède les données, qui les modifie), un tenseur comme "
                "stockage + forme + strides + décalage (vues sans copie, diffusion), un autograd "
                "(graphe, ordre topologique inverse, accumulation, unbroadcast), un GPT-2 lu dans "
                "son fichier (safetensors, Conv1D, cache KV, tirage reproductible). Puis les "
                "preuves : tests d'abord, valeurs dorées en float64, PyTorch et tiktoken comme "
                "oracles, marges des comparaisons, mutants ; avec des chiffres de tes captures et "
                "les limites (f32, CPU, un fil, pas d'entraînement du GPT-2 en Rust). Grille /20 : "
                "exactitude 8, liens entre modules 6, limites 4, clarté 2. "
                'Note ≥ 16 -> jeton `E7 = "..."`.'
            ),
            "donnees": {"sel_tuteur": new_salt(), "note_min": 16},
            "indices": [
                "Suis une seule donnée de bout en bout : un poids lu dans le fichier, rangé dans un "
                "Vec, vu par des strides, multiplié, dérivé, puis comparé à PyTorch.",
                "Chiffres mesurés : logits de GPT-2 124M à 2,5e-6 relatif de PyTorch, marge des "
                "argmax 0,0071, 58 mutants tués (CAP-S4A-016, CAP-S4A-018).",
                "Limites : f32 sur CPU, un seul fil ; l'autograd de S4a-3 n'entraîne pas le GPT-2 "
                "de S4a-4 ; le BPE (texte -> ids) n'est pas refait en Rust.",
            ],
        },
        {
            "id": "E8",
            "type": "anki",
            "etape": "Révision J+7",
            "titre": "Cartes Anki J+7",
            "enonce": (
                "Au moins 7 jours après le début de S4a-1, sans notes : `E8 = [r1, r2, r3, r4]`."
            ),
            "donnees": {"cartes": [ANKI_POOL[i][0] for i in anki], "idx": anki},
            "indices": [
                "Révise les paquets companions/anki/S4a-1.csv à S4a-4.csv.",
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
    lignes = [
        "// Généré par portelib (examen S4a) : ne pas modifier, il est réécrit à chaque check.",
        f"use {PAQUET}::*;",
        "use std::panic::{catch_unwind, AssertUnwindSafe};",
        "",
        "fn nombres(tag: &str, f: impl FnOnce() -> Vec<f32>) {",
        "    match catch_unwind(AssertUnwindSafe(f)) {",
        "        Ok(v) => {",
        '            let s: Vec<String> = v.iter().map(|x| format!("{x:?}")).collect();',
        '            println!("{tag} ok {}", s.join(" "));',
        "        }",
        '        Err(_) => println!("{tag} panique"),',
        "    }",
        "}",
        "",
        "fn texte(tag: &str, f: impl FnOnce() -> String) {",
        "    match catch_unwind(AssertUnwindSafe(f)) {",
        '        Ok(s) => println!("{tag} texte {s}"),',
        '        Err(_) => println!("{tag} panique"),',
        "    }",
        "}",
        "",
        "fn top(r: Result<Vec<usize>, TopKError>) -> String {",
        "    match r {",
        "        Ok(v) => {",
        "            let s: Vec<String> = v.iter().map(|i| i.to_string()).collect();",
        '            format!("ok:{}", s.join(","))',
        "        }",
        '        Err(TopKError::Empty) => "Empty".to_string(),',
        '        Err(TopKError::KTooLarge { k, n }) => format!("KTooLarge:{k}:{n}"),',
        '        Err(TopKError::NotFinite { index }) => format!("NotFinite:{index}"),',
        "    }",
        "}",
        "",
        "fn main() {",
        "    std::panic::set_hook(Box::new(|_| {}));",
    ]
    for i, c in enumerate(ex["E3"]["cas"]):
        tab = s4a_1._rust_tab(c["x"]) if c["x"] else "[0.0f32; 0]"
        lignes.append(f'    texte("E3.{i}", || top(top_k(&{tab}, {c["k"]})));')
    for i, c in enumerate(ex["E4"]["cas"]):
        lignes.append(
            f'    nombres("E4.{i}", || grad_tape(&{s4a_3._rust_tab(c["feuilles"])}, '
            f"&{s4a_3._ops_rust(c['ops'])}));"
        )
    d5, d6 = ex["E5"], ex["E6"]
    lignes += [
        f'    nombres("E5", || causal_attention(&{s4a_4._rust_tab(d5["qkv"])}, {d5["t"]}, '
        f"{d5['d']}, {d5['n_head']}));",
        f'    nombres("E6", || sum_dim(&{s4a_2._rust_tab(d6["valeurs"])}, '
        f"&{s4a_2._rust_usize(d6['forme'])}, {d6['dim']}));",
        "}",
    ]
    return "\n".join(lignes) + "\n"


def lire_sorties(texte: str) -> dict[str, Any]:
    """« E4.0 ok 1.5 -2.0 », « E3.1 texte ok:3,1 », « E6 panique » -> {tag: valeurs ou None}."""
    out: dict[str, Any] = {}
    for ligne in texte.splitlines():
        tag, _, reste = ligne.partition(" ")
        genre, _, valeurs = reste.partition(" ")
        if genre == "ok":
            out[tag] = [float(v) for v in valeurs.split()]
        elif genre == "texte":
            out[tag] = valeurs
        elif genre == "panique":
            out[tag] = None
    return out


def answers_from_outputs(gate: dict[str, Any], sorties: dict[str, Any]) -> dict[str, Any]:
    """Mêmes formats de réponse que les portes des modules."""
    ex = {e["id"]: e["donnees"] for e in gate["exercices"]}
    out: dict[str, Any] = {}
    e3 = [sorties.get(f"E3.{i}") for i in range(len(ex["E3"]["cas"]))]
    out["E3"] = None if any(v is None for v in e3) else e3
    e4 = [sorties.get(f"E4.{i}") for i in range(len(ex["E4"]["cas"]))]
    out["E4"] = None if any(v is None for v in e4) else s4a_3._reponse([x for v in e4 for x in v])
    e5 = sorties.get("E5")
    out["E5"] = None if e5 is None else s4a_4._reponse(e5)
    e6 = sorties.get("E6")
    out["E6"] = None if e6 is None else s4a_2._reponse(e6)
    return out


# ------------------------------------------------------------------ fichiers de l'élève


CARGO_TOML = f"""[package]
name = "{PAQUET}"
version = "0.1.0"
edition = "2024"
publish = false

# crate autonome : pas d'espace de travail parent
[workspace]
"""

SKELETON = """//! Examen S4a : ton code. Lance `uv run python porte.py check S4a-EXAM` depuis la racine.
//! Garde les noms et les signatures : la porte compile un harnais qui les appelle.

/// E3 : les erreurs de top_k (garde cette énumération telle quelle).
#[derive(Debug, Clone, PartialEq)]
pub enum TopKError {
    Empty,
    KTooLarge { k: usize, n: usize },
    NotFinite { index: usize },
}

/// E3
pub fn top_k(logits: &[f32], k: usize) -> Result<Vec<usize>, TopKError> {
    let _ = (logits, k);
    todo!()
}

/// E4
pub fn grad_tape(leaves: &[f32], ops: &[(&str, usize, usize)]) -> Vec<f32> {
    let _ = (leaves, ops);
    todo!()
}

/// E5
pub fn causal_attention(qkv: &[f32], t: usize, d: usize, n_head: usize) -> Vec<f32> {
    let _ = (qkv, t, d, n_head);
    todo!()
}

/// E6 : remplace cette fonction par celle de l'énoncé, puis corrige-la.
pub fn sum_dim(data: &[f32], shape: &[usize], dim: usize) -> Vec<f32> {
    let _ = (data, shape, dim);
    todo!()
}
"""

ANSWERS_TEMPLATE = """# Examen S4a : réponses sans code.
# E1 = [0, 0, 0, 0, 0]
# E2 = [0, 0, 0, 0]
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
        dest = ROOT / "build" / "porte" / "S4a-EXAM"
        ok, sortie = rust.executer_harnais(src, harnais(gate), dest, PAQUET)
        if ok:
            out.update(answers_from_outputs(gate, lire_sorties(sortie)))
        else:
            print(f"Rust : {src.parent} ne compile pas avec le harnais de la porte.")
            print("\n".join(sortie.strip().splitlines()[-25:]))
            print("(lance `cargo build` dans ce dossier pour voir toutes les erreurs)\n")
    toml_path = student_dir / "reponses.toml"
    if toml_path.exists():
        data = safe_call(lambda: tomllib.loads(toml_path.read_text(encoding="utf-8"))) or {}
        for k in ("E1", "E2", "E7", "E8"):
            if k in data:
                out[k] = data[k]
    return out
