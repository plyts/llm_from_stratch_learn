"""Porte du bloc S4a-3 (autograd fait main : graphe, ordre topologique, accumulation, diffusion).

Sa clé ouvre S4a-4. E1, E2 : calculer à la main (gradients d'une expression en deux points, gradient
ramené à une forme diffusée), références Python vérifiées contre PyTorch par
tests/test_s4a_3_porte.py. E3 à E6 : du Rust écrit par l'élève dans exercises/S4a-3/porte/src/lib.rs ;
la porte compile un harnais autour (portelib.rust), lui donne les données tirées et relit ses sorties.

E1 et E2 sont en entiers : réponses exactes. E4 prend des multiples de 1/8 : produits et sommes
exacts en float32, quel que soit l'ordre. E3, E5 et E6 passent par tanh, exp, des divisions ou trois
pas de descente : floor(1000·x), tirages gardés loin d'un bord (marge 0,1 pour E3, 0,05 pour E6,
0,02 pour E5 dont les valeurs comparées restent dans [−1, 1] ou petites), comme S4a-1. Chaque bug
connu doit changer la réponse sur les données tirées (leçon d'ERR-0014). Rien ne demande de GPU.
"""

from __future__ import annotations

import itertools
import math
import random
import tomllib
from pathlib import Path
from typing import Any

from ..core import ROOT, far_from_edge, floor_milli, new_salt, safe_call

TITRE = "S4a-3 Autograd fait main : graphe, ordre topologique, accumulation, diffusion"
PAQUET = "porte_s4a3"
NON_FINI = "non fini"

ANKI_POOL = [
    ("Dérivée de tanh écrite avec t = tanh(x) : 1 − t à quelle puissance ?", 2),
    ("Gradient de x pour y = x · x, en x = 3 ?", 6),
    ("Dérivée de relu en 0, dans PyTorch ?", 0),
    ("Gradient de départ de backward (la perte par rapport à elle-même) ?", 1),
    ("dy/dx pour y = x + x + x ?", 3),
    ("Somme d'une ligne du gradient de l'entropie croisée par rapport aux logits ?", 0),
    ("Éléments du gradient de b, de forme [3], dans x [2, 3] + b ?", 3),
    ("Pour C = A @ B, dL/dA = G @ ? (B ou BT)", "BT"),
    ("Backward parcourt l'ordre topologique : direct ou inverse ?", "inverse"),
    ("Nœuds qui gardent leur .grad dans PyTorch : feuilles ou intérieurs ?", "feuilles"),
    ("Méthode à appeler avant chaque backward d'une boucle d'entraînement ?", "zero_grad"),
    ("Type Rust d'un nœud partagé et modifiable, sans fils : Rc<?>", "RefCell"),
    ("Opération qui somme un gradient sur les dimensions diffusées ?", "unbroadcast"),
    ("Gradient de exp(x) : on réutilise l'entrée ou la sortie ?", "sortie"),
]


def rust_f32(x: float) -> str:
    """Littéral Rust d'un multiple de 1/8 (exact en float32)."""
    r = repr(float(x))
    return r if any(c in r for c in ".en") else r + ".0"


def _rust_tab(xs) -> str:
    return "[" + ", ".join(rust_f32(x) for x in xs) + "]"


def _rust_usize(xs) -> str:
    return "[" + ", ".join(str(int(x)) for x in xs) + "]"


def _reponse(vals) -> list:
    if any(not math.isfinite(v) for v in vals):
        return [NON_FINI]
    return [floor_milli(v) for v in vals]


def _differe(ref, variantes) -> bool:
    return all(safe_call(fn) != ref for fn in variantes)


def _huitiemes(rng: random.Random, n: int, borne: int = 16) -> list[float]:
    return [rng.randint(-borne, borne) / 8 for _ in range(n)]


# ------------------------------------------------------------------ E1 : gradients à la main

E1_BUGS = ("auto_produit", "derivee_partielle_seule", "relu_toujours_passe", "signe_soustraction")


def e1_point(a: int, b: int, c: int, *, bug: str = "") -> list[int]:
    """u = a·b + c ; v = relu(u) ; f = v·v·a + v·b − b·c : [f, df/da, df/db, df/dc]."""
    u = a * b + c
    v = max(u, 0)
    f = v * v * a + v * b - b * c
    dv = (v if bug == "auto_produit" else 2 * v) * a + b
    du = dv if (u > 0 or bug == "relu_toujours_passe") else 0
    s = 1 if bug == "signe_soustraction" else -1  # dérivée de −b·c par rapport à b (et à c)
    if bug == "derivee_partielle_seule":  # seuls les usages visibles dans f, pas le chemin par u
        return [f, v * v, v + s * c, s * b]
    return [f, du * b + v * v, du * a + v + s * c, du + s * b]


def e1_answer(d: dict, **kw) -> list[int]:
    return [x for p in d["points"] for x in e1_point(*p, **kw)]


def gen_e1(rng: random.Random) -> dict:
    valeurs = [x for x in range(-3, 4) if x]
    while True:
        p1 = [rng.choice(valeurs) for _ in range(3)]
        p2 = [rng.choice(valeurs) for _ in range(3)]
        if not (p1[0] * p1[1] + p1[2] > 0 and p2[0] * p2[1] + p2[2] < 0):
            continue
        d = {"points": [p1, p2]}
        ref = e1_answer(d)
        if _differe(ref, [lambda b=b, d=d: e1_answer(d, bug=b) for b in E1_BUGS]):
            return d


# ------------------------------------------------------------------ E2 : unbroadcast à la main

E2_BUGS = ("max", "premiere_tranche", "aligne_a_gauche")


def ref_unbroadcast(g: list[int], forme: list[int], cible: list[int], *, bug: str = "") -> Any:
    """Somme le gradient g (forme `forme`, ligne par ligne) pour revenir à la forme `cible`."""
    nd, nc = len(forme), len(cible)
    if bug == "aligne_a_gauche":
        garde = list(range(nc))  # dimensions de g comparées à la cible, par la gauche
        if any(cible[k] not in (1, forme[k]) for k in garde):
            return "erreur"
    else:
        garde = list(range(nd - nc, nd))
    out: dict[tuple, list[int]] = {}
    for idx in itertools.product(*(range(t) for t in forme)):
        cle = tuple(idx[gk] if cible[k] == forme[gk] else 0 for k, gk in enumerate(garde))
        replie = [idx[gk] for k, gk in enumerate(garde) if cible[k] != forme[gk]]
        replie += [idx[j] for j in range(nd) if j not in garde]
        if bug == "premiere_tranche" and any(replie):
            continue
        v = g[sum(i * math.prod(forme[j + 1 :]) for j, i in enumerate(idx))]
        out.setdefault(cle, []).append(v)
    agrege = max if bug == "max" else sum
    return [agrege(out[k]) for k in sorted(out)]


def e2_answer(d: dict, **kw) -> list:
    return [ref_unbroadcast(d["g"], d["forme"], c, **kw) for c in d["cibles"]]


def _imbrique(vals: list[int], forme: list[int]) -> Any:
    if not forme:
        return vals[0]
    pas = len(vals) // forme[0]
    return [_imbrique(vals[i * pas : (i + 1) * pas], forme[1:]) for i in range(forme[0])]


def gen_e2(rng: random.Random) -> dict:
    while True:
        p, q, r = rng.sample([2, 3, 4], 3)
        candidates = [[r], [q, 1], [1, r], [q, r], [p, 1, r], [p, q, 1], [1, q, 1], [1, 1, r], []]
        cibles = rng.sample(candidates, 4)
        if not any(len(c) < 3 for c in cibles) or not any(len(c) == 3 for c in cibles):
            continue
        d = {
            "forme": [p, q, r],
            "g": [rng.randint(-5, 5) for _ in range(p * q * r)],
            "cibles": cibles,
        }
        ref = e2_answer(d)
        if _differe(ref, [lambda b=b, d=d: e2_answer(d, bug=b) for b in E2_BUGS]):
            return d


# ------------------------------------------------------------------ E3 : backward sur une bande

E3_UNAIRES = ("tanh", "exp", "relu")
E3_BUGS = ("ecrase", "ordre_direct", "tanh_1_moins_t", "div_signe")


def tape_forward(feuilles: list[float], ops: list[list]) -> list[float]:
    vals = list(feuilles)
    for kind, i, j in ops:
        x, y = vals[i], vals[j]
        if kind == "add":
            vals.append(x + y)
        elif kind == "sub":
            vals.append(x - y)
        elif kind == "mul":
            vals.append(x * y)
        elif kind == "div":
            vals.append(x / y)
        elif kind == "tanh":
            vals.append(math.tanh(x))
        elif kind == "exp":
            vals.append(math.exp(x))
        else:
            vals.append(max(x, 0.0))
    return vals


def ref_tape(cas: dict, *, bug: str = "") -> list[float]:
    """Gradients du dernier nœud par rapport aux feuilles (nœuds 0..L-1, puis un par opération)."""
    feuilles, ops = cas["feuilles"], cas["ops"]
    nf = len(feuilles)
    vals = tape_forward(feuilles, ops)
    grads = [0.0] * len(vals)
    grads[-1] = 1.0
    ordre = range(len(ops)) if bug == "ordre_direct" else range(len(ops) - 1, -1, -1)
    for t in ordre:
        kind, i, j = ops[t]
        g, x, y, s = grads[nf + t], vals[i], vals[j], vals[nf + t]
        if kind == "add":
            locales = [(i, 1.0), (j, 1.0)]
        elif kind == "sub":
            locales = [(i, 1.0), (j, -1.0)]
        elif kind == "mul":
            locales = [(i, y), (j, x)]
        elif kind == "div":
            locales = [(i, 1 / y), (j, (1 if bug == "div_signe" else -1) * x / (y * y))]
        elif kind == "tanh":
            locales = [(i, 1 - s if bug == "tanh_1_moins_t" else 1 - s * s)]
        elif kind == "exp":
            locales = [(i, s)]
        else:
            locales = [(i, 1.0 if x > 0 else 0.0)]
        for k, dl in locales:
            if bug == "ecrase":
                grads[k] = g * dl
            else:
                grads[k] += g * dl
    return grads[:nf]


def e3_answer(d: dict, **kw) -> list:
    return _reponse([x for c in d["cas"] for x in ref_tape(c, **kw)])


def _bande(rng: random.Random) -> dict | None:
    nf = 3
    feuilles = [v for v in _huitiemes(rng, nf) if abs(v) >= 0.25]
    if len(feuilles) < nf:
        return None
    ops: list[list] = []
    poids = {"add": 2, "sub": 2, "mul": 3, "div": 2, "tanh": 2, "exp": 1, "relu": 1}
    for _ in range(8):
        kind = rng.choices(list(poids), list(poids.values()))[0]
        n = nf + len(ops)
        # opérandes : souvent les nœuds récents, parfois deux fois le même (x·x)
        i = rng.choice(range(max(0, n - 4), n)) if rng.random() < 0.7 else rng.randrange(n)
        j = i if kind in E3_UNAIRES or rng.random() < 0.15 else rng.randrange(n)
        ops.append([kind, i, j])
        vals = safe_call(lambda: tape_forward(feuilles, ops))
        if vals is None:
            return None
        x, y = vals[i], vals[j]
        if (
            abs(vals[-1]) > 8
            or (kind == "exp" and x > 2.5)
            or (kind == "div" and abs(y) < 0.25)
            or (kind == "relu" and abs(x) < 0.05)
        ):
            return None
    return {"feuilles": feuilles, "ops": ops}


def gen_e3(rng: random.Random) -> dict:
    cas: list[dict] = []
    while len(cas) < 3:
        c = _bande(rng)
        if c is None:
            continue
        grads = ref_tape(c)
        if all(0.05 <= abs(x) <= 20 and far_from_edge(x, 0.1) for x in grads):
            cas.append(c)
        if len(cas) == 3:
            d = {"cas": cas}
            ref = e3_answer(d)
            if not _differe(ref, [lambda b=b, d=d: e3_answer(d, bug=b) for b in E3_BUGS]):
                cas = []
    return {"cas": cas}


# ------------------------------------------------------------------ E4 : gradient d'un produit par lots

E4_BUGS = ("b_mal_lu", "a_mal_lu", "da_transpose", "db_premier_lot")


def ref_matmul_backward(d: dict, *, bug: str = "") -> list[float]:
    """C = A @ B avec A [nb, m, k] et B [k, n] partagé : dA = G Bᵀ, dB = Σ_lots Aᵀ G."""
    nb, m, k, n = d["dims"]
    a, b, g = d["a"], d["b"], d["g"]
    da = [0.0] * (nb * m * k)
    db = [0.0] * (k * n)
    for t, i, p in itertools.product(range(nb), range(m), range(k)):
        dst = t * m * k + (p * m + i if bug == "da_transpose" else i * k + p)
        da[dst] = sum(
            g[(t * m + i) * n + j] * (b[j * k + p] if bug == "b_mal_lu" else b[p * n + j])
            for j in range(n)
        )
    lots = 1 if bug == "db_premier_lot" else nb
    for t, p, j in itertools.product(range(lots), range(k), range(n)):
        db[p * n + j] += sum(
            (a[t * m * k + p * m + i] if bug == "a_mal_lu" else a[(t * m + i) * k + p])
            * g[(t * m + i) * n + j]
            for i in range(m)
        )
    return da + db


def e4_answer(d: dict, **kw) -> list:
    return _reponse(ref_matmul_backward(d, **kw))


def gen_e4(rng: random.Random) -> dict:
    while True:
        nb = rng.choice((2, 3))
        m, k, n = rng.sample([2, 3, 4], 3)
        d = {
            "dims": [nb, m, k, n],
            "a": _huitiemes(rng, nb * m * k),
            "b": _huitiemes(rng, k * n),
            "g": _huitiemes(rng, nb * m * n),
        }
        ref = e4_answer(d)
        if _differe(ref, [lambda b=b, d=d: e4_answer(d, bug=b) for b in E4_BUGS]):
            return d


# ------------------------------------------------------------------ E5 : entropie croisée et son gradient

E5_BUGS = ("max_oublie", "pas_divise_par_n", "un_chaud_oublie", "perte_sans_lse")
EXP_MAX_F32 = 88.72  # au-delà, exp déborde en float32 (f32::MAX ≈ 3,4e38 ≈ e^88,72)


def ref_cross_entropy(d: dict, *, bug: str = "") -> list[float]:
    """[perte moyenne, puis N × gradient] : N × dL/dx = softmax − un-chaud, dans [−1, 1]."""
    n, c, x, cibles = d["n"], d["c"], d["logits"], d["cibles"]
    perte, grad = 0.0, []
    for i in range(n):
        ligne = x[i * c : (i + 1) * c]
        m = 0.0 if bug == "max_oublie" else max(ligne)
        if any(v - m > EXP_MAX_F32 for v in ligne):
            return [math.inf]  # ce que donnerait le même calcul en float32
        e = [math.exp(v - m) for v in ligne]
        s = sum(e)
        t = cibles[i]
        perte -= ligne[t] - m - (0.0 if bug == "perte_sans_lse" else math.log(s))
        p = [v / s for v in e]
        if bug != "un_chaud_oublie":
            p[t] -= 1.0
        grad += [v * (n if bug == "pas_divise_par_n" else 1) for v in p]
    return [perte / n, *grad]


def e5_answer(d: dict, **kw) -> list:
    return _reponse(ref_cross_entropy(d, **kw))


def gen_e5(rng: random.Random) -> dict:
    n, c = 4, 5
    while True:
        grandes = set(rng.sample(range(n), 2))
        logits = []
        for i in range(n):
            base = rng.randint(100, 150) if i in grandes else 0
            logits += [base + v for v in _huitiemes(rng, c, 24)]
        d = {"n": n, "c": c, "logits": logits, "cibles": [rng.randrange(c) for _ in range(n)]}
        vals = ref_cross_entropy(d)
        if not all(far_from_edge(v) for v in vals):
            continue
        ref = e5_answer(d)
        if _differe(ref, [lambda b=b, d=d: e5_answer(d, bug=b) for b in E5_BUGS]):
            return d


# ------------------------------------------------------------------ E6 : descente de gradient à corriger

SGD_CORRECT = """pub fn train_linear(xs: &[f32], ys: &[f32], w0: f32, b0: f32, lr: f32, steps: usize) -> (f32, f32) {
    let n = xs.len() as f32;
    let mut w = w0;
    let mut b = b0;
    for _ in 0..steps {
        let mut dw = 0.0f32;
        let mut db = 0.0f32;
        for (x, y) in xs.iter().zip(ys) {
            let r = w * x + b - y;
            dw += 2.0 * r * x / n;
            db += 2.0 * r / n;
        }
        w -= lr * dw;
        b -= lr * db;
    }
    (w, b)
}
"""

# L'erreur que voit le compilateur (E0384 : `w` affecté deux fois sans être `mut`) est toujours là ;
# une seconde, qu'il ne voit pas, est tirée parmi celles-ci.
SGD_VISIBLE = ("    let mut w = w0;", "    let w = w0;")
SGD_CACHES = {
    "zero_grad_oublie": (
        "    for _ in 0..steps {\n        let mut dw = 0.0f32;\n        let mut db = 0.0f32;\n",
        "    let mut dw = 0.0f32;\n    let mut db = 0.0f32;\n    for _ in 0..steps {\n",
    ),
    "montee_de_gradient": (
        "        w -= lr * dw;\n        b -= lr * db;",
        "        w += lr * dw;\n        b += lr * db;",
    ),
    "facteur_2_oublie": ("dw += 2.0 * r * x / n;", "dw += r * x / n;"),
}


def ref_train(d: dict, *, bug: str = "") -> list[float]:
    xs, ys, lr = d["xs"], d["ys"], d["lr"]
    w, b, n = d["w0"], d["b0"], len(xs)
    dw = db = 0.0
    for _ in range(d["pas"]):
        if bug != "zero_grad_oublie":
            dw = db = 0.0
        for x, y in zip(xs, ys, strict=True):
            r = w * x + b - y
            dw += (1 if bug == "facteur_2_oublie" else 2) * r * x / n
            db += 2 * r / n
        sens = 1 if bug == "montee_de_gradient" else -1
        w += sens * lr * dw
        b += sens * lr * db
    return [w, b]


def e6_answer(d: dict, **kw) -> list:
    return _reponse(ref_train(d, **kw))


def gen_e6(rng: random.Random) -> tuple[dict, str, str]:
    while True:
        d = {
            "xs": _huitiemes(rng, 4),
            "ys": _huitiemes(rng, 4, 24),
            "w0": rng.randint(-8, 8) / 8,
            "b0": rng.randint(-8, 8) / 8,
            "lr": 0.125,
            "pas": 3,
        }
        if not all(far_from_edge(v, 0.05) and abs(v) < 10 for v in ref_train(d)):
            continue
        ref = e6_answer(d)
        if _differe(ref, [lambda b=b, d=d: e6_answer(d, bug=b) for b in SGD_CACHES]):
            cache = rng.choice(sorted(SGD_CACHES))
            code = SGD_CORRECT.replace(*SGD_VISIBLE).replace(*SGD_CACHES[cache])
            return d, cache, code


# ------------------------------------------------------------------ harnais Rust


def _ops_rust(ops) -> str:
    return "[" + ", ".join(f'("{k}", {i}, {j})' for k, i, j in ops) + "]"


def harnais(gate: dict[str, Any]) -> str:
    """Programme Rust qui appelle les fonctions de l'élève sur les données tirées."""
    ex = {e["id"]: e["donnees"] for e in gate["exercices"]}
    lignes = [
        "// Généré par portelib (porte S4a-3) : ne pas modifier, il est réécrit à chaque check.",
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
        "fn main() {",
        "    std::panic::set_hook(Box::new(|_| {}));",
    ]
    for i, c in enumerate(ex["E3"]["cas"]):
        lignes.append(
            f'    nombres("E3.{i}", || grad_tape(&{_rust_tab(c["feuilles"])}, '
            f"&{_ops_rust(c['ops'])}));"
        )
    d4, d5, d6 = ex["E4"], ex["E5"], ex["E6"]
    lignes += [
        '    nombres("E4", || {',
        f"        let (da, db) = matmul_backward(&{_rust_tab(d4['a'])}, &{_rust_tab(d4['b'])}, "
        f"&{_rust_tab(d4['g'])}, {_rust_usize(d4['dims'])});",
        "        [da, db].concat()",
        "    });",
        '    nombres("E5", || {',
        f"        let (perte, g) = cross_entropy(&{_rust_tab(d5['logits'])}, {d5['n']}, "
        f"{d5['c']}, &{_rust_usize(d5['cibles'])});",
        "        let mut v = vec![perte];",
        f"        v.extend(g.iter().map(|x| x * {d5['n']}.0));",
        "        v",
        "    });",
        '    nombres("E6", || {',
        f"        let (w, b) = train_linear(&{_rust_tab(d6['xs'])}, &{_rust_tab(d6['ys'])}, "
        f"{rust_f32(d6['w0'])}, {rust_f32(d6['b0'])}, {rust_f32(d6['lr'])}, {d6['pas']});",
        "        vec![w, b]",
        "    });",
        "}",
    ]
    return "\n".join(lignes) + "\n"


def lire_sorties(texte: str) -> dict[str, Any]:
    """« E3.0 ok 1.5 -2.0 », « E6 panique » -> {tag: valeurs ou None}."""
    out: dict[str, Any] = {}
    for ligne in texte.splitlines():
        tag, _, reste = ligne.partition(" ")
        genre, _, valeurs = reste.partition(" ")
        if genre == "ok":
            out[tag] = [float(v) for v in valeurs.split()]
        elif genre == "panique":
            out[tag] = None
    return out


def answers_from_outputs(gate: dict[str, Any], sorties: dict[str, Any]) -> dict[str, Any]:
    ex = {e["id"]: e["donnees"] for e in gate["exercices"]}
    vs = [sorties.get(f"E3.{i}") for i in range(len(ex["E3"]["cas"]))]
    out: dict[str, Any] = {
        "E3": None if any(v is None for v in vs) else _reponse([x for v in vs for x in v])
    }
    for k in ("E4", "E5", "E6"):
        v = sorties.get(k)
        out[k] = None if v is None else _reponse(v)
    return out


# ------------------------------------------------------------------ porte


def _bande_texte(c: dict) -> str:
    return f"feuilles {c['feuilles']}, opérations {[tuple(o) for o in c['ops']]}"


def generate(rng: random.Random) -> list[dict[str, Any]]:
    d1, d2, d3, d4, d5 = gen_e1(rng), gen_e2(rng), gen_e3(rng), gen_e4(rng), gen_e5(rng)
    d6, _cache, code6 = gen_e6(rng)
    anki = rng.sample(range(len(ANKI_POOL)), 4)
    fichier = "`exercises/S4a-3/porte/src/lib.rs`"
    reponses = "`exercises/S4a-3/reponses.toml`"
    (a1, b1, c1), (a2, b2, c2) = d1["points"]
    cibles = "\n".join(f"{j + 1}. {c}" for j, c in enumerate(d2["cibles"]))
    return [
        {
            "id": "E1",
            "type": "calcul",
            "etape": "Backward à la main : chaîne, accumulation, relu",
            "titre": "Une expression, deux points",
            "enonce": (
                "```text\nu = a·b + c\nv = relu(u)\nf = v·v·a + v·b − b·c\n```\n\n"
                f"Sans exécuter de code, donne f et ses trois dérivées en (a, b, c) = "
                f"({a1}, {b1}, {c1}), puis en ({a2}, {b2}, {c2}). Toutes les valeurs sont "
                "entières. Vérifie ensuite avec tes `Value` ou avec PyTorch "
                "(`requires_grad=True`, `backward()`). "
                f"`E1 = [f, df/da, df/db, df/dc, f, df/da, df/db, df/dc]` (premier point, puis "
                f"second) dans {reponses}."
            ),
            "donnees": d1,
            "indices": [
                "a sert deux fois (dans u et dans v·v·a), b trois fois, c deux fois : additionne les chemins.",
                "d(v·v)/dv = 2v, pas v : les deux facteurs dépendent de v.",
                "Au second point u < 0 : relu bloque le gradient, df/du = 0, mais v·b compte encore.",
            ],
        },
        {
            "id": "E2",
            "type": "calcul",
            "etape": "Diffusion : ramener un gradient à sa forme",
            "titre": "unbroadcast à la main",
            "enonce": (
                f"Un gradient G de forme {d2['forme']} arrive sur un tenseur qui avait été "
                "diffusé. Pour chacune de ces formes d'origine, donne le gradient ramené à cette "
                "forme (comme `unbroadcast`, ou `G.sum_to_size(forme)` dans PyTorch), ses "
                "valeurs rangées ligne par ligne :\n\n"
                + cibles
                + f"\n\nG = {_imbrique(d2['g'], d2['forme'])}\n\n"
                f"`E2 = [[...], [...], [...], [...]]` dans {reponses} (une liste d'entiers par "
                "forme, `[s]` pour la forme `[]`)."
            ),
            "donnees": d2,
            "indices": [
                "Aligne la forme d'origine à droite sur celle de G : les dimensions en trop à gauche se somment.",
                "Une dimension de taille 1 dans la forme d'origine, plus grande dans G : on la somme et on la garde (taille 1).",
                "Un gradient se somme, il ne se prend pas au maximum ni à la première tranche.",
            ],
        },
        {
            "id": "E3",
            "type": "code",
            "etape": "Ordre topologique et accumulation",
            "titre": "grad_tape",
            "enonce": (
                f"Dans {fichier}, écris `pub fn grad_tape(leaves: &[f32], ops: &[(&str, usize, "
                "usize)]) -> Vec<f32>`. La bande décrit un calcul : les nœuds 0 à L−1 sont les "
                "feuilles, puis l'opération t crée le nœud L + t à partir des nœuds i et j "
                '(`"add"`, `"sub"`, `"mul"`, `"div"` ; pour `"tanh"`, `"exp"`, `"relu"`, j = i '
                "et ne sert pas). Rends le gradient du dernier nœud par rapport à chaque feuille, "
                "en float32. La porte l'appelle sur trois bandes cachées où des nœuds servent "
                "plusieurs fois (parfois x·x)."
            ),
            "donnees": d3,
            "indices": [
                "La bande est déjà dans l'ordre topologique : le calcul avant la lit dans l'ordre, backward à l'envers.",
                "grads[i] += …, jamais = : un nœud qui sert deux fois reçoit deux contributions (x·x aussi).",
                "tanh : 1 − t² avec t la sortie ; division x / y : −x / y² pour y ; relu : 0 si x ≤ 0.",
            ],
        },
        {
            "id": "E4",
            "type": "code",
            "etape": "Gradient d'un produit par lots",
            "titre": "matmul_backward",
            "enonce": (
                f"Dans {fichier}, écris `pub fn matmul_backward(a: &[f32], b: &[f32], g: &[f32], "
                "dims: [usize; 4]) -> (Vec<f32>, Vec<f32>)` pour C = A @ B, avec dims = [nb, m, k, "
                "n], A de forme [nb, m, k], B de forme [k, n] partagé par les lots (diffusé), et "
                "G = dL/dC de forme [nb, m, n], tous contigus. Rends (dL/dA, dL/dB), de mêmes "
                "formes que A et B. La porte l'appelle sur des matrices cachées non carrées."
            ),
            "donnees": d4,
            "indices": [
                "dA = G Bᵀ : dA[t][i][p] = Σⱼ G[t][i][j] · B[p][j], et B[p][j] est en p·n + j.",
                "dB = Aᵀ G : dB[p][j] = Σᵢ A[t][i][p] · G[t][i][j], avec A[t][i][p] en (t·m + i)·k + p.",
                "B a servi à tous les lots : son gradient est la somme sur les lots (unbroadcast).",
            ],
        },
        {
            "id": "E5",
            "type": "code",
            "etape": "log_softmax et entropie croisée",
            "titre": "cross_entropy",
            "enonce": (
                f"Dans {fichier}, écris `pub fn cross_entropy(logits: &[f32], n: usize, c: usize, "
                "targets: &[usize]) -> (f32, Vec<f32>)` : pour des logits [n, c] contigus, la "
                "perte moyenne −(1/n) Σᵢ log softmax(xᵢ)[tᵢ] et son gradient par rapport aux "
                "logits, de forme [n, c] (comme `F.cross_entropy` puis `backward`), en float32. "
                "La porte l'appelle sur des logits cachés dont deux lignes valent plus de 100. "
                "Elle compare floor(1000·x) de la perte et de n × gradient."
            ),
            "donnees": d5,
            "indices": [
                "exp(100) déborde en f32 : retire le maximum de chaque ligne avant exp.",
                "log softmax(x)[t] = x[t] − max − ln Σ exp(x − max).",
                "Gradient : (softmax − un-chaud de la cible) / n ; chaque ligne somme à 0.",
            ],
        },
        {
            "id": "E6",
            "type": "bug",
            "etape": "Le compilateur comme relecteur, et ce qu'il ne voit pas",
            "titre": "train_linear à corriger",
            "enonce": (
                f"Copie cette fonction dans {fichier} (à la place du `todo!()`). Elle doit "
                "entraîner y ≈ w·x + b par descente de gradient sur l'erreur quadratique moyenne "
                "(1/n) Σ (w·x + b − y)², `steps` pas de taux `lr`, et rendre (w, b). Elle contient "
                "deux erreurs : une que le compilateur voit, une qu'il ne voit pas. Corrige les "
                "deux. La porte l'appelle sur des données cachées.\n\n```rust\n" + code6 + "```"
            ),
            "donnees": {"code_bogue": code6, **d6},
            "indices": [
                "Lis l'erreur de cargo : quelle variable est modifiée sans être mutable ?",
                "Une fois compilé, refais deux pas à la main (ou avec torch.optim.SGD) sur deux points.",
                "d/dw de (w·x + b − y)² vaut 2(w·x + b − y)·x ; descendre, c'est retirer lr × gradient ; et un gradient se remet à zéro à chaque pas.",
            ],
        },
        {
            "id": "E7",
            "type": "expliquer",
            "etape": "Graphe, ordre, accumulation, diffusion : pourquoi",
            "titre": "Explication notée",
            "enonce": (
                "Explique au tuteur (10 à 20 lignes), sur un exemple de calcul : ce que construit "
                "le calcul avant ; pourquoi backward parcourt l'ordre topologique à l'envers ; "
                "pourquoi les gradients s'additionnent (variable réutilisée, x·x) et pourquoi il "
                "faut zero_grad entre deux pas ; pourquoi seules les feuilles gardent leur "
                "gradient ; et ce que fait unbroadcast, y compris dans le produit par lots. "
                "Grille /20 : exactitude 8, pourquoi 6, limites 4, clarté 2. "
                'Note ≥ 16 -> jeton `E7 = "..."`.'
            ),
            "donnees": {"sel_tuteur": new_salt(), "note_min": 16},
            "indices": [
                "CAP-S4A-013 : le contrôle par différences finies, et l'écart à PyTorch.",
                "Règle de dérivation en chaîne : dL/dx = Σ sur les usages de x de dL/dsortie × dsortie/dx.",
                "Un nœud n'est traité qu'une fois tous ses usages traités : c'est l'ordre topologique inverse.",
            ],
        },
        {
            "id": "E8",
            "type": "anki",
            "etape": "Révision J+1",
            "titre": "Cartes Anki J+1",
            "enonce": "Au moins un jour après le début de S4a-3, sans notes : `E8 = [r1, r2, r3, r4]`.",
            "donnees": {"cartes": [ANKI_POOL[i][0] for i in anki], "idx": anki},
            "indices": [
                "Révise companions/anki/S4a-3.csv.",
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

SKELETON = """//! Porte S4a-3 : ton code. Lance `uv run python porte.py check S4a-3` depuis la racine.
//! Garde les noms et les signatures : la porte compile un harnais qui les appelle.

/// E3
pub fn grad_tape(leaves: &[f32], ops: &[(&str, usize, usize)]) -> Vec<f32> {
    let _ = (leaves, ops);
    todo!()
}

/// E4
pub fn matmul_backward(a: &[f32], b: &[f32], g: &[f32], dims: [usize; 4]) -> (Vec<f32>, Vec<f32>) {
    let _ = (a, b, g, dims);
    todo!()
}

/// E5
pub fn cross_entropy(logits: &[f32], n: usize, c: usize, targets: &[usize]) -> (f32, Vec<f32>) {
    let _ = (logits, n, c, targets);
    todo!()
}

/// E6 : remplace cette fonction par celle de l'énoncé, puis corrige-la.
pub fn train_linear(xs: &[f32], ys: &[f32], w0: f32, b0: f32, lr: f32, steps: usize) -> (f32, f32) {
    let _ = (xs, ys, w0, b0, lr, steps);
    todo!()
}
"""

ANSWERS_TEMPLATE = """# Porte S4a-3 : réponses sans code.
# E1 = [0, 0, 0, 0, 0, 0, 0, 0]
# E2 = [[0], [0], [0], [0]]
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
        dest = ROOT / "build" / "porte" / "S4a-3"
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
