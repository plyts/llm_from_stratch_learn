"""Porte du bloc S4a-2 (tenseur fait main : stockage, strides, vues, diffusion, produit matriciel).

Sa clé ouvre S4a-3. E1, E2 : calculer à la main (strides d'une chaîne de vues, formes diffusées),
références Python vérifiées contre PyTorch par tests/test_s4a_2_porte.py. E3 à E6 : du Rust écrit
par l'élève dans exercises/S4a-2/porte/src/lib.rs ; la porte compile un harnais autour
(portelib.rust), lui donne les données tirées et relit ses sorties.

Les entrées de E3, E5 et E6 sont des multiples de 1/8 ou 1/16, petits : relire, multiplier et
sommer y est exact en float32 quel que soit l'ordre des opérations, donc ces réponses se comparent
sans marge. Le softmax de E4 ne l'est pas : floor(1000·p), tirages gardés à plus de 0,02 d'un bord,
comme S4a-1. Chaque bug connu doit changer la réponse sur les données tirées (leçon d'ERR-0014).
Rien ne demande de GPU.
"""

from __future__ import annotations

import itertools
import math
import random
import tomllib
from pathlib import Path
from typing import Any

import torch

from ..core import ROOT, far_from_edge, floor_milli, new_salt, safe_call

TITRE = "S4a-2 Tenseur fait main : stockage, strides, vues, diffusion, produit matriciel"
PAQUET = "porte_s4a2"
NON_FINI = "non fini"

ANKI_POOL = [
    ("Stride de la dernière dimension d'un tenseur contigu ?", 1),
    ("Stride d'une dimension répétée par expand (diffusion) ?", 0),
    ("Premier stride d'un tenseur contigu de forme [2, 3, 4] ?", 12),
    ("Décalage de narrow(0, 2, 1) sur un tenseur contigu de forme [4, 5] ?", 10),
    ("Nombre d'éléments de la forme diffusée de [3, 1, 4] et [2, 1] ?", 24),
    ("Taille d'une dimension qui se diffuse vers n'importe quelle autre ?", 1),
    ("Rang du produit [2, 1, 3, 4] @ [5, 4, 2] ?", 4),
    ("Opérations flottantes d'un produit n × n : coefficient de n³ ?", 2),
    ("Les formes se diffusent alignées par la gauche ou par la droite ?", "droite"),
    ("Méthode qui change la forme sans copie et refuse un tenseur non contigu ?", "view"),
    ("Méthode qui change la forme en copiant seulement si besoin ?", "reshape"),
    ("Méthode qui rend un tenseur rangé ligne par ligne, en copiant si besoin ?", "contiguous"),
    ("Type Rust du stockage partagé entre un tenseur et ses vues, sans fils ?", "Rc"),
    ("Ordre de boucles du produit dont la boucle intérieure lit une ligne de B ?", "i-k-j"),
]


def rust_f32(x: float) -> str:
    """Littéral Rust d'un multiple de 1/16 (exact en float32)."""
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


def _huitiemes(rng: random.Random, n: int) -> list[float]:
    return [rng.randint(-16, 16) / 8 for _ in range(n)]


def contiguous_strides(shape) -> list[int]:
    out, pas = [0] * len(shape), 1
    for k in reversed(range(len(shape))):
        out[k] = pas
        pas *= max(shape[k], 1)
    return out


def indices(shape):
    """Les n-uplets d'indices de shape, ligne par ligne (la dernière dimension varie le plus vite)."""
    return itertools.product(*[range(d) for d in shape])


# ------------------------------------------------------------------ E1 : strides d'une chaîne de vues


def appliquer_vues(shape, vues, *, bug: str = "") -> tuple[list[int], list[int], int]:
    """Forme, strides et décalage après une chaîne de vues sur un tenseur contigu."""
    if bug == "strides_gauche_droite":
        st, pas = [], 1
        for d in shape:
            st.append(pas)
            pas *= d
    else:
        st = contiguous_strides(shape)
    sh, off = list(shape), 0
    for v in vues:
        if v[0] == "transpose":
            _, a, b = v
            sh[a], sh[b] = sh[b], sh[a]
            if bug != "strides_non_echanges":
                st[a], st[b] = st[b], st[a]
        elif v[0] == "narrow":
            _, dim, start, n = v
            sh[dim] = n
            if bug != "narrow_sans_decalage":
                off += start * st[dim]
        elif v[0] == "permute":
            ordre = v[1]
            sh = [sh[i] for i in ordre]
            if bug != "strides_non_permutes":
                st = [st[i] for i in ordre]
        else:
            raise ValueError(v)
    return sh, st, off


def e1_answer(d: dict, **kw) -> list[int]:
    _, st, off = appliquer_vues(d["forme"], d["vues"], **kw)
    return [*st, off, off + sum(i * s for i, s in zip(d["indice"], st, strict=True))]


E1_BUGS = (
    "strides_gauche_droite",
    "strides_non_echanges",
    "narrow_sans_decalage",
    "strides_non_permutes",
)


def vues_rust(vues) -> str:
    morceaux = []
    for v in vues:
        if v[0] == "transpose":
            morceaux.append(f"transpose({v[1]}, {v[2]})?")
        elif v[0] == "narrow":
            morceaux.append(f"narrow({v[1]}, {v[2]}, {v[3]})?")
        else:
            morceaux.append(f"permute(&{_rust_usize(v[1])})?")
    return "a." + ".".join(morceaux)


def gen_e1(rng: random.Random) -> dict:
    while True:
        forme = rng.sample(range(3, 7), 3)
        sh, vues = list(forme), []
        for genre in rng.sample(["transpose", "narrow", "permute"], 3):
            if genre == "transpose":
                a, b = sorted(rng.sample(range(3), 2))
                vues.append(["transpose", a, b])
                sh[a], sh[b] = sh[b], sh[a]
            elif genre == "narrow":
                dim = rng.randrange(3)
                start = rng.randint(1, sh[dim] - 1)
                n = rng.randint(1, sh[dim] - start)
                vues.append(["narrow", dim, start, n])
                sh[dim] = n
            else:
                ordre = rng.choice([p for p in itertools.permutations(range(3)) if p != (0, 1, 2)])
                vues.append(["permute", list(ordre)])
                sh = [sh[i] for i in ordre]
        d = {"forme": forme, "vues": vues, "indice": [rng.randrange(x) for x in sh]}
        ref = e1_answer(d)
        if _differe(ref, [lambda b=b, d=d: e1_answer(d, bug=b) for b in E1_BUGS]):
            return d


# ------------------------------------------------------------------ E2 : formes diffusées


def ref_broadcast(a, b, *, bug: str = "") -> str:
    n = max(len(a), len(b))
    if bug == "aligne_a_gauche":
        a2, b2 = list(a) + [1] * (n - len(a)), list(b) + [1] * (n - len(b))
    else:
        a2, b2 = [1] * (n - len(a)) + list(a), [1] * (n - len(b)) + list(b)
    out = []
    for x, y in zip(a2, b2, strict=True):
        if x == y:
            out.append(x)
        elif x == 1 and bug != "un_a_gauche_oublie":
            out.append(y)
        elif y == 1:
            out.append(x)
        elif bug == "plus_grand_gagne":
            out.append(max(x, y))
        else:
            return "erreur"
    return "x".join(str(v) for v in out)


E2_BUGS = ("aligne_a_gauche", "un_a_gauche_oublie", "plus_grand_gagne")


def e2_answer(d: dict, **kw) -> list[str]:
    return [ref_broadcast(a, b, **kw) for a, b in d["paires"]]


def gen_e2(rng: random.Random) -> dict:
    while True:
        paires = []
        for j in range(5):
            r = rng.randint(2, 4)
            t = [rng.randint(2, 5) for _ in range(r)]
            a = [1 if rng.random() < 0.35 else x for x in t]
            b = [1 if rng.random() < 0.35 else x for x in t]
            if rng.random() < 0.6:
                coupe = rng.randint(1, r - 1)
                a, b = (a[coupe:], b) if rng.random() < 0.5 else (a, b[coupe:])
            if j < 2:  # deux paires candidates à l'erreur : une taille différente, aucune à 1
                k = rng.randint(1, min(len(a), len(b)))
                x, y = rng.sample(range(2, 6), 2)
                a[-k], b[-k] = x, y
            paires.append([a, b])
        rng.shuffle(paires)
        d = {"paires": paires}
        ref = e2_answer(d)
        rangs_differents = sum(len(a) != len(b) for a, b in paires)
        if (
            1 <= ref.count("erreur") <= 2
            and rangs_differents >= 2
            and _differe(ref, [lambda b=b, d=d: e2_answer(d, bug=b) for b in E2_BUGS])
        ):
            return d


# ------------------------------------------------------------------ E3 : relire une vue (gather)


def ref_gather(data, cas: dict, *, bug: str = "") -> list[float]:
    shape, strides, off = cas["forme"], cas["strides"], cas["decalage"]
    if bug == "strides_ignores":
        strides = contiguous_strides(shape)
    if bug == "decalage_oublie":
        off = 0
    if bug == "premiere_dim_rapide":
        tous = [tuple(reversed(t)) for t in indices(list(reversed(shape)))]
    else:
        tous = list(indices(shape))
    return [data[off + sum(i * s for i, s in zip(idx, strides, strict=True))] for idx in tous]


E3_BUGS = ("strides_ignores", "decalage_oublie", "premiere_dim_rapide")


def e3_answer(d: dict, **kw) -> list:
    return _reponse([v for c in d["cas"] for v in ref_gather(d["data"], c, **kw)])


def gen_e3(rng: random.Random) -> dict:
    while True:
        data = _huitiemes(rng, 36)  # assez pour la plus grande base, 3 × 3 × 4
        r, c = rng.sample(range(2, 6), 2)
        transposee = {"forme": [c, r], "strides": [1, c], "decalage": 0}
        p, q, s = rng.randint(2, 3), rng.randint(2, 3), rng.randint(3, 4)
        start = rng.randint(1, s - 1)
        vues = [["transpose", 1, 2], ["narrow", 1, start, rng.randint(1, s - start)]]
        sh, st, off = appliquer_vues([p, q, s], vues)
        tranche = {"forme": sh, "strides": st, "decalage": off}
        n = rng.randint(3, 5)
        etendue = {
            "forme": [rng.randint(2, 4), n],
            "strides": [0, 1],
            "decalage": rng.randint(1, 36 - n),
        }
        cas = [transposee, tranche, etendue]
        rng.shuffle(cas)
        d = {"data": data, "cas": cas}
        ref = e3_answer(d)
        if _differe(ref, [lambda b=b, d=d: e3_answer(d, bug=b) for b in E3_BUGS]):
            return d


# ------------------------------------------------------------------ E4 : softmax sur une dimension


def ref_softmax_dim(cas: dict, *, bug: str = "") -> list[float]:
    shape, dim = cas["forme"], cas["dim"]
    if not bug:  # référence en float64
        t = torch.tensor(cas["valeurs"], dtype=torch.float64).reshape(shape)
        return [float(v) for v in torch.softmax(t, dim).flatten()]
    t = torch.tensor(cas["valeurs"], dtype=torch.float32).reshape(shape)  # bugs en float32
    if bug == "max_oublie":
        e = torch.exp(t)
        out = e / e.sum(dim, keepdim=True)
    elif bug == "max_global":
        e = torch.exp(t - t.max())
        out = e / e.sum(dim, keepdim=True)
    elif bug == "derniere_dim":
        e = torch.exp(t - t.amax(-1, keepdim=True))
        out = e / e.sum(-1, keepdim=True)
    elif bug == "somme_totale":
        e = torch.exp(t - t.amax(dim, keepdim=True))
        out = e / e.sum()
    else:
        raise ValueError(bug)
    return [float(v) for v in out.flatten()]


E4_BUGS = ("max_oublie", "max_global", "derniere_dim", "somme_totale")


def e4_answer(d: dict, **kw) -> list:
    return _reponse([v for c in d["cas"] for v in ref_softmax_dim(c, **kw)])


def _cas_softmax(rng: random.Random, dim: int) -> dict:
    forme = [rng.randint(2, 4) for _ in range(3)]
    cles = sorted({tuple(i for k, i in enumerate(idx) if k != dim) for idx in indices(forme)})
    haut = rng.randint(200 * 16, 320 * 16) / 16
    decal = {c: rng.randint(0, 320 * 16) / 16 for c in cles}
    a, b = rng.sample(cles, 2)
    decal[a], decal[b] = haut, haut - rng.randint(125 * 16, 200 * 16) / 16
    valeurs = []
    for idx in indices(forme):
        cle = tuple(i for k, i in enumerate(idx) if k != dim)
        valeurs.append(min(max(decal[cle], 0.0), 320.0) + rng.randint(-48, 48) / 16)
    return {"forme": forme, "dim": dim, "valeurs": valeurs}


def gen_e4(rng: random.Random) -> dict:
    while True:
        d = {"cas": [_cas_softmax(rng, 0), _cas_softmax(rng, 1)]}
        vals = [v for c in d["cas"] for v in ref_softmax_dim(c)]
        ref = e4_answer(d)
        if all(far_from_edge(v) for v in vals) and _differe(
            ref, [lambda b=b, d=d: e4_answer(d, bug=b) for b in E4_BUGS]
        ):
            return d


# ------------------------------------------------------------------ E5 : produit matriciel diffusé


def _lot(la, lb, *, bug: str = ""):
    if bug == "lots_non_diffuses":  # lots identiques exigés
        return (list(la), list(la), list(lb)) if list(la) == list(lb) else None
    r = max(len(la), len(lb))
    if bug == "lots_alignes_a_gauche":
        a2, b2 = list(la) + [1] * (r - len(la)), list(lb) + [1] * (r - len(lb))
    else:
        a2, b2 = [1] * (r - len(la)) + list(la), [1] * (r - len(lb)) + list(lb)
    out = []
    for x, y in zip(a2, b2, strict=True):
        if x == y or y == 1:
            out.append(x)
        elif x == 1:
            out.append(y)
        else:
            return None
    return out, a2, b2


def ref_matmul(cas: dict, *, bug: str = "") -> Any:
    a, ash, b, bsh = cas["a"], cas["a_forme"], cas["b"], cas["b_forme"]
    if len(ash) < 2 or len(bsh) < 2 or ash[-1] != bsh[-2]:
        return "impossible"
    m, k, n = ash[-2], ash[-1], bsh[-1]
    la, lb = ash[:-2], bsh[:-2]
    r = _lot(la, lb, bug=bug)
    if r is None:
        return "impossible"
    lot, a2, b2 = r

    def base(tailles, idx, bloc):
        pos, acc = 0, bloc
        for t, i in reversed(list(zip(tailles, idx, strict=True))):
            pos += (0 if t == 1 else i) * acc
            acc *= t
        return pos

    out = []
    for idx in indices(lot):
        ba, bb = base(a2, idx, m * k), base(b2, idx, k * n)
        if bug == "sortie_transposee":  # C rangé colonne par colonne
            ordre = [(i, j) for j in range(n) for i in range(m)]
        else:
            ordre = [(i, j) for i in range(m) for j in range(n)]
        for i, j in ordre:
            if bug == "b_lu_en_colonnes":
                out.append(sum(a[ba + i * k + p] * b[bb + j * k + p] for p in range(k)))
            else:
                out.append(sum(a[ba + i * k + p] * b[bb + p * n + j] for p in range(k)))
    return [[*lot, m, n], _reponse(out)]


E5_BUGS = ("lots_non_diffuses", "lots_alignes_a_gauche", "b_lu_en_colonnes", "sortie_transposee")


def e5_answer(d: dict, **kw) -> list:
    return [ref_matmul(c, **kw) for c in d["cas"]]


def gen_e5(rng: random.Random) -> dict:
    def cas(ash, bsh):
        na, nb = math.prod(ash), math.prod(bsh)
        return {"a": _huitiemes(rng, na), "a_forme": ash, "b": _huitiemes(rng, nb), "b_forme": bsh}

    while True:
        m, n = rng.sample(range(2, 5), 2)
        k = rng.randint(2, 4)
        b1, b2 = rng.randint(2, 3), rng.randint(2, 3)
        lot = rng.randint(2, 3)
        d = {
            "cas": [
                cas([m, k], [k, n]),
                cas([b1, 1, m, k], [b2, k, n]),
                cas([m, k], [k + 1, n]),
                cas([lot, m, k], [lot + 1, k, n]),
            ]
        }
        rng.shuffle(d["cas"])
        ref = e5_answer(d)
        if _differe(ref, [lambda b=b, d=d: e5_answer(d, bug=b) for b in E5_BUGS]):
            return d


# ------------------------------------------------------------------ E6 : sum_dim à corriger

SOMME_CORRECTE = """pub fn sum_dim(data: &[f32], shape: &[usize], dim: usize) -> Vec<f32> {
    let outer: usize = shape[..dim].iter().product();
    let n = shape[dim];
    let inner: usize = shape[dim + 1..].iter().product();
    let mut out = vec![0.0f32; outer * inner];
    for o in 0..outer {
        for k in 0..n {
            for i in 0..inner {
                out[o * inner + i] += data[(o * n + k) * inner + i];
            }
        }
    }
    out
}
"""

# L'erreur que voit le compilateur (E0596 : `out` modifié sans être déclaré `mut`) est toujours là ;
# une seconde, qu'il ne voit pas, est tirée parmi celles-ci.
SOMME_VISIBLE = ("    let mut out = vec!", "    let out = vec!")
SOMME_CACHES = {
    "pas_echanges": ("data[(o * n + k) * inner + i]", "data[o * n * inner + k + i * n]"),
    "sortie_transposee": ("out[o * inner + i] +=", "out[o + i * outer] +="),
    "premiere_tranche_oubliee": ("for k in 0..n {", "for k in 1..n {"),
}


def ref_sum_dim(d: dict, *, bug: str = "") -> list[float]:
    shape, dim, data = d["forme"], d["dim"], d["valeurs"]
    outer, n, inner = math.prod(shape[:dim]), shape[dim], math.prod(shape[dim + 1 :])
    out = [0.0] * (outer * inner)
    for o in range(outer):
        for k in range(1 if bug == "premiere_tranche_oubliee" else 0, n):
            for i in range(inner):
                src = (
                    o * n * inner + k + i * n if bug == "pas_echanges" else (o * n + k) * inner + i
                )
                dst = o + i * outer if bug == "sortie_transposee" else o * inner + i
                out[dst] += data[src]
    return out


def e6_answer(d: dict, **kw) -> list:
    return _reponse(ref_sum_dim(d, **kw))


def gen_e6(rng: random.Random) -> tuple[dict, str, str]:
    while True:
        forme = [rng.randint(2, 4) for _ in range(rng.choice((3, 4)))]
        d = {
            "forme": forme,
            "dim": rng.randint(1, len(forme) - 2),
            "valeurs": [rng.randint(-48, 48) / 16 for _ in range(math.prod(forme))],
        }
        ref = e6_answer(d)
        if _differe(ref, [lambda b=b, d=d: e6_answer(d, bug=b) for b in SOMME_CACHES]):
            cache = rng.choice(sorted(SOMME_CACHES))
            code = SOMME_CORRECTE.replace(*SOMME_VISIBLE).replace(*SOMME_CACHES[cache])
            return d, cache, code


# ------------------------------------------------------------------ harnais Rust


def harnais(gate: dict[str, Any]) -> str:
    """Programme Rust qui appelle les fonctions de l'élève sur les données tirées."""
    ex = {e["id"]: e["donnees"] for e in gate["exercices"]}
    lignes = [
        "// Généré par portelib (porte S4a-2) : ne pas modifier, il est réécrit à chaque check.",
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
        "fn produit(r: Option<(Vec<usize>, Vec<f32>)>) -> String {",
        "    match r {",
        '        None => "impossible".to_string(),',
        "        Some((forme, v)) => {",
        "            let f: Vec<String> = forme.iter().map(|d| d.to_string()).collect();",
        '            let s: Vec<String> = v.iter().map(|x| format!("{x:?}")).collect();',
        '            format!("{}|{}", f.join(","), s.join(" "))',
        "        }",
        "    }",
        "}",
        "",
        "fn main() {",
        "    std::panic::set_hook(Box::new(|_| {}));",
        f"    let data = vec!{_rust_tab(ex['E3']['data'])};",
    ]
    for i, c in enumerate(ex["E3"]["cas"]):
        lignes.append(
            f'    nombres("E3.{i}", || gather(&data, &{_rust_usize(c["forme"])}, '
            f"&{_rust_usize(c['strides'])}, {c['decalage']}));"
        )
    for i, c in enumerate(ex["E4"]["cas"]):
        lignes.append(
            f'    nombres("E4.{i}", || softmax_dim(&{_rust_tab(c["valeurs"])}, '
            f"&{_rust_usize(c['forme'])}, {c['dim']}));"
        )
    for i, c in enumerate(ex["E5"]["cas"]):
        lignes.append(
            f'    texte("E5.{i}", || produit(matmul_broadcast(&{_rust_tab(c["a"])}, '
            f"&{_rust_usize(c['a_forme'])}, &{_rust_tab(c['b'])}, &{_rust_usize(c['b_forme'])})));"
        )
    d6 = ex["E6"]
    lignes += [
        f'    nombres("E6", || sum_dim(&{_rust_tab(d6["valeurs"])}, '
        f"&{_rust_usize(d6['forme'])}, {d6['dim']}));",
        "}",
    ]
    return "\n".join(lignes) + "\n"


def lire_sorties(texte: str) -> dict[str, Any]:
    """« E3.0 ok 1.5 -2.0 », « E5.1 texte 2,3|0.25 1.0 », « E6 panique » -> {tag: valeurs ou None}."""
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


def _lire_produit(s: str | None) -> Any:
    if s is None:
        return None
    if s == "impossible":
        return s
    forme, sep, vals = s.partition("|")
    if not sep:
        return None
    try:
        return [[int(x) for x in forme.split(",") if x], _reponse([float(v) for v in vals.split()])]
    except ValueError:
        return None


def answers_from_outputs(gate: dict[str, Any], sorties: dict[str, Any]) -> dict[str, Any]:
    ex = {e["id"]: e["donnees"] for e in gate["exercices"]}
    out: dict[str, Any] = {}
    for k in ("E3", "E4"):
        vs = [sorties.get(f"{k}.{i}") for i in range(len(ex[k]["cas"]))]
        out[k] = None if any(v is None for v in vs) else _reponse([x for v in vs for x in v])
    e5 = [_lire_produit(sorties.get(f"E5.{i}")) for i in range(len(ex["E5"]["cas"]))]
    out["E5"] = None if any(v is None for v in e5) else e5
    e6 = sorties.get("E6")
    out["E6"] = None if e6 is None else _reponse(e6)
    return out


# ------------------------------------------------------------------ porte


def generate(rng: random.Random) -> list[dict[str, Any]]:
    d1, d2, d3, d4, d5 = gen_e1(rng), gen_e2(rng), gen_e3(rng), gen_e4(rng), gen_e5(rng)
    d6, _cache, code6 = gen_e6(rng)
    anki = rng.sample(range(len(ANKI_POOL)), 4)
    fichier = "`exercises/S4a-2/porte/src/lib.rs`"
    reponses = "`exercises/S4a-2/reponses.toml`"
    a, b, c = d1["forme"]
    paires = "\n".join(f"{j + 1}. {list(x)} et {list(y)}" for j, (x, y) in enumerate(d2["paires"]))
    return [
        {
            "id": "E1",
            "type": "calcul",
            "etape": "Strides : une vue à la main",
            "titre": "Trois vues, une position",
            "enonce": (
                f"`a` est contigu, de forme [{a}, {b}, {c}], décalage 0 "
                f"(`Tensor::from_vec(data, &[{a}, {b}, {c}])`). Sans exécuter de code, donne "
                f"les strides et le décalage de\n\n```rust\nlet v = {vues_rust(d1['vues'])};\n```\n\n"
                f"puis la position dans le stockage (l'indice dans `data`) de l'élément "
                f"v{d1['indice']}. Vérifie ensuite avec ton tenseur ou avec PyTorch "
                "(`stride()`, `storage_offset()`). "
                f"`E1 = [stride0, stride1, stride2, décalage, position]` dans {reponses}."
            ),
            "donnees": d1,
            "indices": [
                "Strides contigus : le dernier vaut 1, chacun est le produit des tailles à sa droite.",
                "transpose et permute réordonnent les strides avec les tailles ; narrow avance le décalage de start × stride.",
                "Position = décalage + Σ indice × stride, avec les strides de la vue finale.",
            ],
        },
        {
            "id": "E2",
            "type": "calcul",
            "etape": "Diffusion : formes à la main",
            "titre": "Cinq paires de formes",
            "enonce": (
                "Pour chaque paire, donne la forme diffusée écrite avec des x "
                '(`"3x2x4"`), ou `"erreur"` si les formes ne se diffusent pas :\n\n'
                + paires
                + f'\n\n`E2 = ["...", "...", "...", "...", "..."]` dans {reponses}. '
                "Vérifie avec `torch.broadcast_shapes`."
            ),
            "donnees": d2,
            "indices": [
                "Aligne les formes à droite ; il manque des tailles à gauche ? elles valent 1.",
                "Deux tailles se diffusent si elles sont égales ou si l'une vaut 1.",
                "Deux tailles différentes et toutes deux plus grandes que 1 : erreur, pas le maximum.",
            ],
        },
        {
            "id": "E3",
            "type": "code",
            "etape": "Stockage : relire une vue",
            "titre": "gather",
            "enonce": (
                f"Dans {fichier}, écris `pub fn gather(data: &[f32], shape: &[usize], "
                "strides: &[usize], offset: usize) -> Vec<f32>` : les éléments de la vue "
                "(shape, strides, offset) sur le stockage `data`, ligne par ligne (la dernière "
                "dimension varie le plus vite). La porte l'appelle sur trois vues cachées d'un "
                "même stockage : une transposée, une tranche avec décalage, une expansion avec "
                "un stride nul."
            ),
            "donnees": d3,
            "indices": [
                "Parcours les indices comme un compteur kilométrique : la dernière dimension d'abord.",
                "La position d'un élément commence au décalage, pas à 0.",
                "Un stride nul relit la même valeur : rien de spécial à faire, la formule suffit.",
            ],
        },
        {
            "id": "E4",
            "type": "code",
            "etape": "Réductions et diffusion : softmax sur une dimension",
            "titre": "softmax_dim",
            "enonce": (
                f"Dans {fichier}, écris `pub fn softmax_dim(data: &[f32], shape: &[usize], "
                "dim: usize) -> Vec<f32>` pour un tenseur contigu : le softmax de chaque fibre "
                "le long de `dim` (comme `torch.softmax(t, dim)`), en float32, résultat de même "
                "forme. La porte l'appelle sur deux tenseurs cachés de rang 3 (dim 0, puis "
                "dim 1) dont certaines fibres valent plus de 200 et d'autres 125 de moins que "
                "le maximum global. Elle compare floor(1000·p)."
            ),
            "donnees": d4,
            "indices": [
                "Un tenseur contigu se lit comme [outer, n, inner] autour de dim.",
                "exp(200) déborde en f32 : retire le maximum de chaque fibre.",
                "Le maximum global ne suffit pas : exp(−120) vaut 0 en f32, et 0/0 donne NaN.",
            ],
        },
        {
            "id": "E5",
            "type": "code",
            "etape": "Produit matriciel : lots diffusés",
            "titre": "matmul_broadcast",
            "enonce": (
                f"Dans {fichier}, écris `pub fn matmul_broadcast(a: &[f32], a_shape: &[usize], "
                "b: &[f32], b_shape: &[usize]) -> Option<(Vec<usize>, Vec<f32>)>` pour deux "
                "tenseurs contigus d'au moins deux dimensions : produit sur les deux dernières, "
                "dimensions de lot diffusées comme `torch.matmul` ([2, 1, m, k] @ [3, k, n] -> "
                "[2, 3, m, n]). `None` si le produit est impossible (dimension intérieure ou lots "
                "incompatibles). La porte l'appelle sur quatre paires cachées."
            ),
            "donnees": d5,
            "indices": [
                "Les lots se diffusent comme des formes : alignés à droite, une taille 1 se répète.",
                "Une dimension de lot diffusée a un pas nul dans le facteur qui a la taille 1.",
                "C[i][j] = Σₚ A[i][p] · B[p][j] : B se lit par colonne, au pas n.",
            ],
        },
        {
            "id": "E6",
            "type": "bug",
            "etape": "Le compilateur comme relecteur, et ce qu'il ne voit pas",
            "titre": "sum_dim à corriger",
            "enonce": (
                f"Copie cette fonction dans {fichier} (à la place du `todo!()`). Elle contient "
                "deux erreurs : une que le compilateur voit, une qu'il ne voit pas. Corrige les "
                "deux : `sum_dim` doit sommer un tenseur contigu le long de `dim` et rendre le "
                "résultat rangé ligne par ligne, de forme `shape` sans `dim` (comme "
                "`t.sum(dim)`). La porte l'appelle sur un tenseur caché.\n\n```rust\n"
                + code6
                + "```"
            ),
            "donnees": {"code_bogue": code6, **d6},
            "indices": [
                "Lis l'erreur de cargo : quelle variable est modifiée sans être mutable ?",
                "Une fois compilé, compare avec `t.sum(dim)` dans PyTorch sur un petit tenseur.",
                "Élément (o, k, i) d'un tenseur [outer, n, inner] : position (o·n + k)·inner + i ; sortie (o, i) : o·inner + i.",
            ],
        },
        {
            "id": "E7",
            "type": "expliquer",
            "etape": "Stockage, vues, diffusion, produit : pourquoi",
            "titre": "Explication notée",
            "enonce": (
                "Explique au tuteur (10 à 20 lignes), sur des exemples de tenseurs : la "
                "position d'un élément (stockage, strides, décalage) ; pourquoi transpose, "
                "narrow et expand ne copient rien, et quand contiguous ou reshape copient ; la "
                "règle de diffusion (alignement à droite, taille 1, stride 0) ; et pourquoi "
                "l'ordre des boucles du produit matriciel change la vitesse sans changer le "
                "résultat. Grille /20 : exactitude 8, pourquoi 6, limites 4, clarté 2. "
                'Note ≥ 16 -> jeton `E7 = "..."`.'
            ),
            "donnees": {"sel_tuteur": new_salt(), "note_min": 16},
            "indices": [
                "CAP-S4A-009 : les strides de aᵀ, le temps d'une vue contre celui d'une copie.",
                "Une vue ne change que (forme, strides, décalage) ; le stockage est partagé (Rc).",
                "La mémoire se lit par lignes de cache : un pas de 1 réutilise chaque ligne chargée.",
            ],
        },
        {
            "id": "E8",
            "type": "anki",
            "etape": "Révision J+1",
            "titre": "Cartes Anki J+1",
            "enonce": "Au moins un jour après le début de S4a-2, sans notes : `E8 = [r1, r2, r3, r4]`.",
            "donnees": {"cartes": [ANKI_POOL[i][0] for i in anki], "idx": anki},
            "indices": [
                "Révise companions/anki/S4a-2.csv.",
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

SKELETON = """//! Porte S4a-2 : ton code. Lance `uv run python porte.py check S4a-2` depuis la racine.
//! Garde les noms et les signatures : la porte compile un harnais qui les appelle.

/// E3
pub fn gather(data: &[f32], shape: &[usize], strides: &[usize], offset: usize) -> Vec<f32> {
    let _ = (data, shape, strides, offset);
    todo!()
}

/// E4
pub fn softmax_dim(data: &[f32], shape: &[usize], dim: usize) -> Vec<f32> {
    let _ = (data, shape, dim);
    todo!()
}

/// E5
pub fn matmul_broadcast(
    a: &[f32],
    a_shape: &[usize],
    b: &[f32],
    b_shape: &[usize],
) -> Option<(Vec<usize>, Vec<f32>)> {
    let _ = (a, a_shape, b, b_shape);
    todo!()
}

/// E6 : remplace cette fonction par celle de l'énoncé, puis corrige-la.
pub fn sum_dim(data: &[f32], shape: &[usize], dim: usize) -> Vec<f32> {
    let _ = (data, shape, dim);
    todo!()
}
"""

ANSWERS_TEMPLATE = """# Porte S4a-2 : réponses sans code.
# E1 = [0, 0, 0, 0, 0]
# E2 = ["", "", "", "", ""]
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
        dest = ROOT / "build" / "porte" / "S4a-2"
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
