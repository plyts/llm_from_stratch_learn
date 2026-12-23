"""Porte du bloc S4a-1 (Rust pour débutant : propriété, emprunts, traits, erreurs, tests).

Sa clé ouvre S4a-2. E1 : lire des extraits comme le compilateur (code d'erreur ou 0), vérifiés
avec le vrai rustc par tests/test_s4a_1_porte.py. E2 à E5 : du Rust écrit par l'élève dans
exercises/S4a-1/porte/src/lib.rs ; la porte compile un harnais autour (portelib.rust), lui donne
les données tirées et relit ses sorties. Les références sont calculées en Python (float64) sur des
entrées exactes en float32 ; valeurs comparées par floor(1000·x), tirages gardés loin des bords
(marge 0,02, ou 0,25 au-delà de 16 en valeur absolue, où le pas d'un float32 grandit) ; chaque bug
connu doit changer la réponse sur les données tirées (leçon d'ERR-0014). Rien ne demande de GPU.
"""

from __future__ import annotations

import math
import random
import struct
import tomllib
from pathlib import Path
from typing import Any

import torch

from ..core import ROOT, far_from_edge, floor_milli, new_salt, safe_call

TITRE = "S4a-1 Rust pour débutant : propriété, emprunts, traits, erreurs, tests"
PAQUET = "porte_s4a1"
NON_FINI = "non fini"

ANKI_POOL = [
    ("Numéro de l'erreur rustc « use of moved value » (sans le E) ?", 382),
    ("Numéro de l'erreur « cannot borrow as mutable more than once at a time » ?", 499),
    (
        "Numéro de l'erreur « cannot borrow as mutable because it is also borrowed as immutable » ?",
        502,
    ),
    ("Emprunts mutables d'une même valeur actifs en même temps, au plus ?", 1),
    ("Type du paramètre d'une fonction qui lit des f32 sans les posséder ?", "&[f32]"),
    ("Récepteur d'une méthode qui consomme la valeur (self, &self ou &mut self) ?", "self"),
    ("Partie entière de ln(f32::MAX), au-delà de laquelle exp déborde en f32 ?", 88),
    ("Opérateur qui renvoie l'erreur d'un Result à l'appelant ?", "?"),
    ("Mot-clé d'un objet trait choisi à l'exécution, dans Box<... Activation> ?", "dyn"),
    ("Commande qui compile et lance les tests d'une crate ?", "cargo test"),
    ("Dossier des tests d'intégration d'une crate ?", "tests"),
    ("Macro d'un corps pas encore écrit, qui panique à l'appel ?", "todo!"),
    ("Trait à implémenter pour afficher un type avec {} ?", "Display"),
    ("Trait standard d'un type d'erreur (std::error::...) ?", "Error"),
]


def f32(x: float) -> float:
    """La valeur float32 la plus proche de x (relue en float64, exacte)."""
    return struct.unpack("f", struct.pack("f", x))[0]


def rust_f32(x: float) -> str:
    """Littéral Rust qui redonne exactement ce float32."""
    if math.isnan(x):
        return "f32::NAN"
    if math.isinf(x):
        return "f32::INFINITY" if x > 0 else "f32::NEG_INFINITY"
    r = repr(float(x))
    return r if any(c in r for c in ".en") else r + ".0"


def _rust_tab(xs) -> str:
    return "[" + ", ".join(rust_f32(x) for x in xs) + "]"


def _marge(vals) -> bool:
    return all(math.isfinite(v) and far_from_edge(v, 0.02 if abs(v) < 16 else 0.25) for v in vals)


def _reponse(vals) -> list:
    if any(not math.isfinite(v) for v in vals):
        return [NON_FINI]
    return [floor_milli(v) for v in vals]


def _differe(ref, variantes) -> bool:
    return all(safe_call(fn) != ref for fn in variantes)


# ------------------------------------------------------------------ E1 : lire comme rustc

EXTRAITS = [
    (
        """fn total(v: Vec<f32>) -> f32 {
    v.iter().sum()
}

fn main() {
    let w = vec![1.0, 2.0];
    let s = total(w);
    println!("{s} {}", w.len());
}
""",
        382,
    ),
    (
        """fn total(v: &[f32]) -> f32 {
    v.iter().sum()
}

fn main() {
    let w = vec![1.0, 2.0];
    let s = total(&w);
    println!("{s} {}", w.len());
}
""",
        0,
    ),
    (
        """fn main() {
    let mut w = vec![1.0f32, 2.0];
    let a = &mut w;
    let b = &mut w;
    a.push(3.0);
    b.push(4.0);
}
""",
        499,
    ),
    (
        """fn main() {
    let mut w = vec![1.0f32, 2.0];
    let first = &w[0];
    w.push(3.0);
    println!("{first}");
}
""",
        502,
    ),
    (
        """fn main() {
    let mut w = vec![1.0f32, 2.0];
    let first = w[0];
    w.push(3.0);
    println!("{first}");
}
""",
        0,
    ),
    (
        """fn main() {
    let w = vec![1.0f32, 2.0];
    let copie = w.clone();
    let s: f32 = copie.into_iter().sum();
    println!("{s} {}", w.len());
}
""",
        0,
    ),
    (
        """fn longest(a: &[f32], b: &[f32]) -> &[f32] {
    if a.len() >= b.len() { a } else { b }
}

fn main() {
    println!("{:?}", longest(&[1.0], &[2.0, 3.0]));
}
""",
        106,
    ),
    (
        """fn make<'a>() -> &'a Vec<f32> {
    let v = vec![1.0f32];
    &v
}

fn main() {
    println!("{:?}", make());
}
""",
        515,
    ),
    (
        """fn main() {
    let w = vec![1.0f32, 2.0];
    w.push(3.0);
    println!("{w:?}");
}
""",
        596,
    ),
    (
        """fn main() {
    let lr = 0.001f32;
    lr = lr * 0.5;
    println!("{lr}");
}
""",
        384,
    ),
    (
        """trait Activation {
    fn apply(&self, x: f32) -> f32;
}

fn run<A: Activation>(a: &A, x: f32) -> f32 {
    a.apply(x)
}

fn main() {
    println!("{}", run(&2.0f32, 1.0));
}
""",
        277,
    ),
    (
        """fn main() {
    let noms = vec![String::from("gelu"), String::from("silu")];
    let premier = noms[0];
    println!("{premier}");
}
""",
        507,
    ),
    (
        """fn main() {
    let mut vus = 0;
    let mut compter = || vus += 1;
    compter();
    compter();
    println!("{vus}");
}
""",
        0,
    ),
    (
        """fn main() {
    let w = vec![1.0f32];
    for _ in 0..2 {
        drop(w);
    }
}
""",
        382,
    ),
    (
        """fn main() {
    let x: f32 = 1.0f64;
    println!("{x}");
}
""",
        308,
    ),
    (
        """fn moyenne(xs: &[f32]) -> Option<f32> {
    let n = xs.len();
    if n == 0 {
        return None;
    }
    Some(xs.iter().sum::<f32>() / n as f32)
}

fn main() {
    println!("{:?}", moyenne(&[]));
}
""",
        0,
    ),
    (
        """use std::num::ParseFloatError;

fn lire(s: &str) -> Result<f32, ParseFloatError> {
    let x = s.trim().parse::<f32>()?;
    Ok(x * 2.0)
}

fn main() {
    println!("{:?}", lire(" 1.5 "));
}
""",
        0,
    ),
    (
        """fn lire(s: &str) -> f32 {
    let x = s.trim().parse::<f32>()?;
    x * 2.0
}

fn main() {
    println!("{}", lire("1.5"));
}
""",
        277,
    ),
]


def gen_e1(rng: random.Random) -> list[int]:
    """Six extraits : au moins un qui compile, au moins quatre réponses différentes."""
    while True:
        idx = rng.sample(range(len(EXTRAITS)), 6)
        codes = [EXTRAITS[i][1] for i in idx]
        if 0 in codes and len(set(codes)) >= 4:
            return idx


# ------------------------------------------------------------------ E2 : log_softmax stable


def ref_log_softmax(xs, *, bug: str = "") -> list[float]:
    if not bug:  # référence en float64
        m = max(xs)
        s = sum(math.exp(x - m) for x in xs)
        return [x - m - math.log(s) for x in xs]
    t = torch.tensor(xs, dtype=torch.float32)  # les bugs en float32, comme le Rust de l'élève
    m = t.max()
    if bug == "naif":
        out = torch.log(torch.exp(t) / torch.exp(t).sum())
    elif bug == "ln_du_softmax":
        p = torch.exp(t - m)
        out = torch.log(p / p.sum())
    elif bug == "max_oublie_sur_x":
        out = t - torch.log(torch.exp(t - m).sum())
    elif bug == "signe":
        out = (t - m) + torch.log(torch.exp(t - m).sum())
    else:
        raise ValueError(bug)
    return [float(v) for v in out]


E2_BUGS = ("naif", "ln_du_softmax", "max_oublie_sur_x", "signe")


def e2_answer(d: dict, fn=ref_log_softmax, **kw) -> list:
    vals = [v for xs in d["cas"] for v in fn(xs, **kw)]
    return _reponse(vals)


def gen_e2(rng: random.Random) -> dict:
    while True:
        cas = []
        for _ in range(3):
            n = rng.randint(5, 8)
            off = rng.randint(200 * 16, 900 * 16) / 16 * rng.choice((1, -1))
            xs = [off + rng.randint(-6 * 16, 2 * 16) / 16 for _ in range(n - 1)]
            xs.append(off - rng.randint(110 * 16, 140 * 16) / 16)
            rng.shuffle(xs)
            cas.append(xs)
        d = {"cas": cas}
        ref = e2_answer(d)
        vals = [v for xs in cas for v in ref_log_softmax(xs)]
        if _marge(vals) and _differe(ref, [lambda b=b, d=d: e2_answer(d, bug=b) for b in E2_BUGS]):
            return d


# ------------------------------------------------------------------ E3 : trait Schedule


def ref_lr(s: dict, step: int, *, bug: str = "") -> float:
    base, min_lr, warmup, total = s["base"], s["min_lr"], s["warmup"], s["total"]
    if step < warmup:
        return base * (step + (0 if bug == "warmup_sans_plus_un" else 1)) / warmup
    denom = total if bug == "progression_sur_total" else total - warmup
    p = (step - warmup) / max(1, denom)
    if bug != "sans_plafond":
        p = min(p, 1.0)
    lo = 0.0 if bug == "sans_min_lr" else min_lr
    return lo + 0.5 * (base - lo) * (1 + math.cos(math.pi * p))


E3_BUGS = ("warmup_sans_plus_un", "progression_sur_total", "sans_plafond", "sans_min_lr")


def e3_values(d: dict, **kw) -> list[float]:
    # réponse en millionièmes : floor(1e6 · lr), d'où le facteur 1000 avant floor_milli
    return [1000 * ref_lr(d, t, **kw) for t in d["pas"]]


def e3_answer(d: dict, **kw) -> list:
    return _reponse(e3_values(d, **kw))


def gen_e3(rng: random.Random) -> dict:
    while True:
        warmup = rng.randint(5, 40)
        total = warmup + rng.randint(60, 400)
        base = f32(rng.uniform(3e-4, 9e-4))
        d = {
            "base": base,
            "min_lr": f32(base * rng.uniform(0.05, 0.15)),
            "warmup": warmup,
            "total": total,
        }
        milieu = sorted(rng.sample(range(warmup + 1, total), 2))
        d["pas"] = [0, warmup - 1, warmup, *milieu, total, total + rng.randint(1, 60)]
        ref = e3_answer(d)
        if _marge(e3_values(d)) and _differe(
            ref, [lambda b=b, d=d: e3_answer(d, bug=b) for b in E3_BUGS]
        ):
            return d


# ------------------------------------------------------------------ E4 : top_k et Result


def ref_top_k(xs, k: int, *, bug: str = "") -> str:
    if not xs:
        return "Empty"
    n = len(xs)

    def trop_grand():
        if k > n or (bug == "k_egal_n_refuse" and k >= n):
            return f"KTooLarge:{k}:{n}"
        return None

    def non_fini():
        for i, x in enumerate(xs):
            if math.isinf(x) or (math.isnan(x) and bug != "nan_non_vu"):
                return f"NotFinite:{i}"
        if any(math.isnan(x) for x in xs):  # NaN non vu : un tri quelconque, jamais l'erreur
            return "ok:?"
        return None

    checks = (non_fini, trop_grand) if bug == "ordre_des_controles" else (trop_grand, non_fini)
    for c in checks:
        r = c()
        if r is not None:
            return r
    if bug == "egalite_indice_haut":
        ordre = sorted(range(n), key=lambda i: (-xs[i], -i))
    elif bug == "croissant":
        ordre = sorted(range(n), key=lambda i: (xs[i], i))
    else:
        ordre = sorted(range(n), key=lambda i: (-xs[i], i))
    return "ok:" + ",".join(str(i) for i in ordre[:k])


E4_BUGS = (
    "k_egal_n_refuse",
    "nan_non_vu",
    "ordre_des_controles",
    "egalite_indice_haut",
    "croissant",
)


def e4_answer(d: dict, **kw) -> list[str]:
    return [ref_top_k(c["x"], c["k"], **kw) for c in d["cas"]]


def gen_e4(rng: random.Random) -> dict:
    def valeurs(n):
        return [rng.randint(-6, 6) / 2 for _ in range(n)]

    while True:
        n1, n2, n3 = rng.randint(6, 9), rng.randint(4, 6), rng.randint(3, 6)
        cas = [
            {"x": valeurs(n1), "k": rng.randint(2, 4)},
            {"x": valeurs(n2), "k": n2},
            {"x": valeurs(n3), "k": n3 + rng.randint(1, 3)},
            {"x": valeurs(rng.randint(4, 7)), "k": 0},
            {"x": [], "k": 0},
        ]
        for special, k_rel in (
            (math.nan, -1),
            (rng.choice((math.inf, -math.inf)), -1),
            (math.nan, 2),
        ):
            x = valeurs(rng.randint(4, 7))
            x[rng.randrange(len(x))] = special
            cas.append({"x": x, "k": max(1, len(x) + k_rel) if k_rel < 0 else len(x) + k_rel})
        rng.shuffle(cas)
        d = {"cas": cas}
        ref = e4_answer(d)
        if _differe(ref, [lambda b=b, d=d: e4_answer(d, bug=b) for b in E4_BUGS]):
            return d


# ------------------------------------------------------------------ E5 : layer_norm à corriger

LN_CORRECT = """pub fn layer_norm_rows(m: &mut Vec<f32>, cols: usize, eps: f32) {
    for row in m.chunks_mut(cols) {
        let mean = row.iter().sum::<f32>() / cols as f32;
        let var = row.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / cols as f32;
        for x in row.iter_mut() {
            *x = (*x - mean) / (var + eps).sqrt();
        }
    }
}
"""

# L'erreur que voit le compilateur (E0499 : m emprunté deux fois) est toujours là ; une seconde,
# qu'il ne voit pas, est tirée parmi celles-ci.
LN_VISIBLE = ("        for x in row.iter_mut() {\n", "        for x in m.iter_mut() {\n")
LN_CACHES = {
    "variance_n_moins_1": (
        ".sum::<f32>() / cols as f32;\n        for",
        ".sum::<f32>() / (cols - 1) as f32;\n        for",
    ),
    "variance_sans_centrer": (
        "row.iter().map(|x| (x - mean) * (x - mean))",
        "row.iter().map(|x| x * x)",
    ),
    "eps_hors_racine": ("(*x - mean) / (var + eps).sqrt()", "(*x - mean) / (var.sqrt() + eps)"),
}


def ref_layer_norm(d: dict, *, bug: str = "") -> list[float]:
    cols, eps, out = d["cols"], d["eps"], []
    m = d["m"]
    lignes = [m] if bug == "matrice_entiere" else [m[i : i + cols] for i in range(0, len(m), cols)]
    for row in lignes:
        n = len(row)
        mean = sum(row) / n
        if bug == "variance_sans_centrer":
            var = sum(x * x for x in row) / n
        else:
            var = sum((x - mean) ** 2 for x in row) / (n - 1 if bug == "variance_n_moins_1" else n)
        if bug == "eps_hors_racine":
            out += [(x - mean) / (math.sqrt(var) + eps) for x in row]
        else:
            out += [(x - mean) / math.sqrt(var + eps) for x in row]
    return out


def e5_answer(d: dict, **kw) -> list:
    return _reponse(ref_layer_norm(d, **kw))


def gen_e5(rng: random.Random) -> tuple[dict, str, str]:
    while True:
        rows, cols = rng.randint(2, 4), rng.randint(3, 6)
        d = {
            "cols": cols,
            "eps": f32(rng.choice((0.01, 0.05, 0.1, 0.25))),
            "m": [rng.randint(-48, 48) / 16 for _ in range(rows * cols)],
        }
        ref = e5_answer(d)
        bugs = [*LN_CACHES, "matrice_entiere"]
        if _marge(ref_layer_norm(d)) and _differe(
            ref, [lambda b=b, d=d: e5_answer(d, bug=b) for b in bugs]
        ):
            cache = rng.choice(sorted(LN_CACHES))
            code = LN_CORRECT.replace(*LN_VISIBLE).replace(*LN_CACHES[cache])
            return d, cache, code


# ------------------------------------------------------------------ harnais Rust


def harnais(gate: dict[str, Any]) -> str:
    """Programme Rust qui appelle les fonctions de l'élève sur les données tirées."""
    ex = {e["id"]: e["donnees"] for e in gate["exercices"]}
    lignes = [
        "// Généré par portelib (porte S4a-1) : ne pas modifier, il est réécrit à chaque check.",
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
    for i, xs in enumerate(ex["E2"]["cas"]):
        lignes.append(f'    nombres("E2.{i}", || log_softmax(&{_rust_tab(xs)}));')
    s = ex["E3"]
    pas = ", ".join(f"{t}usize" for t in s["pas"])
    lignes += [
        '    nombres("E3", || {',
        "        let s: Box<dyn Schedule> = Box::new(WarmupCosine {",
        f"            base: {rust_f32(s['base'])},",
        f"            min_lr: {rust_f32(s['min_lr'])},",
        f"            warmup: {s['warmup']},",
        f"            total: {s['total']},",
        "        });",
        f"        [{pas}].iter().map(|&t| s.lr(t)).collect()",
        "    });",
    ]
    for i, c in enumerate(ex["E4"]["cas"]):
        tab = _rust_tab(c["x"]) if c["x"] else "[0.0f32; 0]"
        lignes.append(f'    texte("E4.{i}", || top(top_k(&{tab}, {c["k"]})));')
    d5 = ex["E5"]
    lignes += [
        '    nombres("E5", || {',
        f"        let mut m = vec!{_rust_tab(d5['m'])};",
        f"        layer_norm_rows(&mut m, {d5['cols']}, {rust_f32(d5['eps'])});",
        "        m",
        "    });",
        "}",
    ]
    return "\n".join(lignes) + "\n"


def lire_sorties(texte: str) -> dict[str, Any]:
    """« E2.0 ok 1.5 -2.0 », « E4.1 texte ok:3,1 », « E3 panique » -> {tag: valeurs ou None}."""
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
    ex = {e["id"]: e["donnees"] for e in gate["exercices"]}
    out: dict[str, Any] = {}
    e2 = [sorties.get(f"E2.{i}") for i in range(len(ex["E2"]["cas"]))]
    out["E2"] = None if any(v is None for v in e2) else _reponse([x for v in e2 for x in v])
    e3 = sorties.get("E3")
    out["E3"] = None if e3 is None else _reponse([1000 * v for v in e3])
    e4 = [sorties.get(f"E4.{i}") for i in range(len(ex["E4"]["cas"]))]
    out["E4"] = None if any(v is None for v in e4) else e4
    e5 = sorties.get("E5")
    out["E5"] = None if e5 is None else _reponse(e5)
    return out


# ------------------------------------------------------------------ porte


def generate(rng: random.Random) -> list[dict[str, Any]]:
    e1 = gen_e1(rng)
    d2, d3, d4 = gen_e2(rng), gen_e3(rng), gen_e4(rng)
    d5, _cache, code5 = gen_e5(rng)
    anki = rng.sample(range(len(ANKI_POOL)), 4)
    fichier = "`exercises/S4a-1/porte/src/lib.rs`"
    return [
        {
            "id": "E1",
            "type": "calcul",
            "etape": "Lire comme le compilateur",
            "titre": "Six extraits, six verdicts",
            "enonce": (
                "Pour chaque extrait (édition 2024), donne le numéro de la PREMIÈRE erreur que "
                "rustc affiche, sans le E (E0382 -> 382), ou 0 si l'extrait compile. Raisonne "
                "d'abord sans compilateur, puis vérifie avec `rustc --edition 2024 extrait.rs`. "
                "`E1 = [n1, n2, n3, n4, n5, n6]` dans `exercises/S4a-1/reponses.toml`.\n\n"
                + "\n".join(
                    f"Extrait {j + 1} :\n```rust\n{EXTRAITS[i][0]}```" for j, i in enumerate(e1)
                )
            ),
            "donnees": {"idx": e1},
            "indices": [
                "Un Vec passé par valeur est déplacé : l'appelant ne peut plus s'en servir.",
                "Un emprunt dure jusqu'à sa dernière utilisation, pas jusqu'à la fin du bloc.",
                "Copier un f32 n'emprunte rien ; prendre &w[0] emprunte tout le vecteur.",
            ],
        },
        {
            "id": "E2",
            "type": "code",
            "etape": "Emprunts : une tranche lue, un Vec rendu",
            "titre": "log_softmax",
            "enonce": (
                f"Dans {fichier}, écris `pub fn log_softmax(xs: &[f32]) -> Vec<f32>` : "
                "xᵢ − max − ln Σ exp(xⱼ − max), en float32. La porte l'appelle sur trois vecteurs "
                "cachés dont les valeurs dépassent 200 en valeur absolue, et dont un élément est à "
                "plus de 110 sous le maximum. Elle compare floor(1000·y) à la référence."
            ),
            "donnees": d2,
            "indices": [
                "exp(800) déborde en f32 (au-delà de 88,7) : retire le maximum avant exp.",
                "ln(softmax) ne marche pas : exp(−120) vaut 0 en f32, et ln 0 = −∞.",
                "Le maximum se retire aussi de xᵢ, pas seulement dans la somme.",
            ],
        },
        {
            "id": "E3",
            "type": "code",
            "etape": "Traits : une interface, un calendrier",
            "titre": "Schedule pour WarmupCosine",
            "enonce": (
                f"Dans {fichier}, garde le trait `Schedule` et la structure `WarmupCosine` du "
                "squelette et écris `impl Schedule for WarmupCosine`. Pas `step` (à partir de 0) : "
                "pendant la chauffe (step < warmup), lr = base · (step + 1) / warmup ; ensuite "
                "p = (step − warmup) / (total − warmup), plafonné à 1, et "
                "lr = min_lr + ½ (base − min_lr)(1 + cos(π p)). La porte l'appelle à travers un "
                "`Box<dyn Schedule>` sur des pas cachés (début, fin de chauffe, milieu, total, "
                "au-delà) et compare floor(10⁶ · lr)."
            ),
            "donnees": d3,
            "indices": [
                "Au pas 0, lr n'est pas nul : la chauffe atteint base au pas warmup − 1.",
                "La progression se compte depuis la fin de la chauffe, sur total − warmup pas.",
                "Après total, lr reste à min_lr : plafonne p à 1.",
            ],
        },
        {
            "id": "E4",
            "type": "code",
            "etape": "Erreurs : Result et un type d'erreur",
            "titre": "top_k",
            "enonce": (
                f"Dans {fichier}, écris `pub fn top_k(logits: &[f32], k: usize) -> "
                "Result<Vec<usize>, TopKError>` avec l'énumération `TopKError` du squelette. "
                "Contrôles dans cet ordre : entrée vide -> `Empty` ; k > n -> `KTooLarge { k, n }` "
                "(k = n et k = 0 sont permis) ; premier élément NaN ou infini -> "
                "`NotFinite { index }`. Sinon : les indices des k plus grandes valeurs, de la plus "
                "grande à la plus petite, l'indice le plus petit d'abord en cas d'égalité. La "
                "porte l'appelle sur huit cas cachés."
            ),
            "donnees": d4,
            "indices": [
                "NaN n'est égal à rien, même pas à lui-même : utilise x.is_finite().",
                "Un tri stable par valeur décroissante garde l'ordre des indices en cas d'égalité.",
                "k > n est contrôlé avant les valeurs : un cas a les deux défauts à la fois.",
            ],
        },
        {
            "id": "E5",
            "type": "bug",
            "etape": "Le vérificateur d'emprunts comme relecteur",
            "titre": "layer_norm_rows à corriger",
            "enonce": (
                f"Copie cette fonction dans {fichier} (à la place du `todo!()`). Elle contient "
                "deux erreurs : une que le compilateur voit, une qu'il ne voit pas. Corrige les "
                "deux : chaque ligne de `cols` nombres doit être normalisée par sa moyenne et sa "
                "variance (divisée par cols), avec eps sous la racine, comme `nn.LayerNorm` sans "
                "gain ni biais. La porte l'appelle sur une matrice cachée.\n\n```rust\n"
                + code5
                + "```"
            ),
            "donnees": {"code_bogue": code5, **d5},
            "indices": [
                "Lis l'erreur de cargo : quelle valeur est empruntée deux fois en mutable ?",
                "Une fois compilé, compare avec `torch.nn.functional.layer_norm` sur une ligne.",
                "La variance de LayerNorm divise par cols (biaisée), centrée sur la moyenne.",
            ],
        },
        {
            "id": "E6",
            "type": "expliquer",
            "etape": "Propriété, emprunts, traits, erreurs : pourquoi",
            "titre": "Explication notée",
            "enonce": (
                "Explique au tuteur (10 à 20 lignes) les quatre idées du module, chacune sur un "
                "exemple de calcul numérique : la propriété et le déplacement (pourquoi un Vec "
                "passé par valeur n'est plus utilisable), les emprunts (&[f32] contre &mut [f32], "
                "une seule écriture à la fois, et ce que cela évite), les traits (générique contre "
                "dyn : qui choisit la fonction, à la compilation ou à l'exécution), et Result "
                "contre panique (quand chacun ; ce que fait `?`). Grille /20 : exactitude 8, "
                'pourquoi 6, limites 4, clarté 2. Note ≥ 16 -> jeton `E6 = "..."`.'
            ),
            "donnees": {"sel_tuteur": new_salt(), "note_min": 16},
            "indices": [
                "CAP-S4A-002 : l'erreur E0382 telle que rustc l'affiche, puis le correctif par emprunt.",
                "Un trait générique est monomorphisé : une copie de la fonction par type.",
                "Une panique arrête le fil d'exécution ; un Result laisse l'appelant décider.",
            ],
        },
        {
            "id": "E7",
            "type": "anki",
            "etape": "Révision J+1",
            "titre": "Cartes Anki J+1",
            "enonce": "Au moins un jour après le début de S4a-1, sans notes : `E7 = [r1, r2, r3, r4]`.",
            "donnees": {"cartes": [ANKI_POOL[i][0] for i in anki], "idx": anki},
            "indices": [
                "Révise companions/anki/S4a-1.csv.",
                "La réponse attendue est le début du dos de la carte, avant le tiret long.",
                "Les nombres sans guillemets ni espaces, les mots entre guillemets.",
            ],
        },
    ]


CARGO_TOML = f"""[package]
name = "{PAQUET}"
version = "0.1.0"
edition = "2024"
publish = false

# crate autonome : pas d'espace de travail parent
[workspace]
"""

SKELETON = """//! Porte S4a-1 : ton code. Lance `uv run python porte.py check S4a-1` depuis la racine.
//! Garde les noms et les signatures : la porte compile un harnais qui les appelle.

/// E2
pub fn log_softmax(xs: &[f32]) -> Vec<f32> {
    let _ = xs;
    todo!()
}

/// E3
pub trait Schedule {
    fn lr(&self, step: usize) -> f32;
}

pub struct WarmupCosine {
    pub base: f32,
    pub min_lr: f32,
    pub warmup: usize,
    pub total: usize,
}

impl Schedule for WarmupCosine {
    fn lr(&self, step: usize) -> f32 {
        let _ = step;
        todo!()
    }
}

/// E4
#[derive(Debug, Clone, PartialEq)]
pub enum TopKError {
    Empty,
    KTooLarge { k: usize, n: usize },
    NotFinite { index: usize },
}

pub fn top_k(logits: &[f32], k: usize) -> Result<Vec<usize>, TopKError> {
    let _ = (logits, k);
    todo!()
}

/// E5 : remplace cette fonction par celle de l'énoncé, puis corrige-la.
pub fn layer_norm_rows(m: &mut Vec<f32>, cols: usize, eps: f32) {
    let _ = (m, cols, eps);
    todo!()
}
"""

ANSWERS_TEMPLATE = """# Porte S4a-1 : réponses sans code.
# E1 = [0, 0, 0, 0, 0, 0]
# E6 = "jeton-du-tuteur"
# E7 = [0, "", 0, ""]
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
        dest = ROOT / "build" / "porte" / "S4a-1"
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
        for k in ("E1", "E6", "E7"):
            if k in data:
                out[k] = data[k]
    return out
