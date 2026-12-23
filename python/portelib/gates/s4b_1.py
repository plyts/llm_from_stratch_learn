"""Porte du bloc S4b-1 (candle : prise en main sur CPU ; CUDA lancé par l'élève).

Sa clé ouvre S4b-2. E1, E2 : calculer à la main (disposition d'une chaîne de vues candle, budget
mémoire d'un GPT-2), références Python vérifiées contre candle et contre le GPTModel de S1-6 par
tests/test_s4b_1_porte.py. E3 à E6 : du Rust écrit par l'élève avec candle dans
exercises/S4b-1/porte/src/lib.rs ; la porte compile un harnais autour (portelib.rust, avec les
dépendances candle figées par rust/Cargo.lock), lui donne les données tirées et relit ses sorties.

E3 compare des arrondis exacts (motifs binaires des float32 rendus). E4, E5 et E6 calculent en
float32 : floor(1000·x), tirages gardés à plus de 0,02 d'un bord. Chaque bug connu doit changer la
réponse sur les données tirées (leçon d'ERR-0014). La porte tourne sur CPU : rien ne demande de GPU.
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

TITRE = "S4b-1 candle : prise en main sur CPU, puis CUDA (lancé par l'élève)"
PAQUET = "porte_s4b1"
NON_FINI = "non fini"
CANDLE = "0.11.1"
DEPENDANCES = f'candle-core = "={CANDLE}"\ncandle-nn = "={CANDLE}"\n'

ANKI_POOL = [
    ("Octets d'un élément bf16 ?", 2),
    ("Bits de mantisse explicites du bf16 ?", 7),
    ("Bits de mantisse explicites du f16 ?", 10),
    ("Bits d'exposant du bf16, comme le f32 ?", 8),
    ("Plus grande valeur finie du f16 ?", 65504),
    ("Méthode candle du produit matriciel qui diffuse les dimensions de lot ?", "broadcast_matmul"),
    ("Méthode candle qui rend un tenseur contigu, en copiant si besoin ?", "contiguous"),
    ("Type candle d'un tenseur dont on veut le gradient ?", "Var"),
    ("Méthode d'un scalaire candle qui calcule tous les gradients ?", "backward"),
    ("Première dimension du poids de candle_nn::Linear : entrée ou sortie ?", "sortie"),
    ("Fonctionnalité cargo de s4b1 qui compile candle avec CUDA ?", "cuda"),
    (
        "Variable d'environnement qui fixe le nombre de fils de candle sur CPU ?",
        "RAYON_NUM_THREADS",
    ),
    ("Décalage de narrow(1, 2, 3) sur un tenseur contigu de forme [4, 5] ?", 2),
    ("narrow(0, 1, 2) sur un tenseur contigu : résultat contigu (oui ou non) ?", "oui"),
    ("Opérateur Rust qui propage l'erreur d'une opération candle ?", "?"),
]


def _reponse(vals) -> list:
    if any(not math.isfinite(v) for v in vals):
        return [NON_FINI]
    return [floor_milli(v) for v in vals]


def _differe(ref, variantes) -> bool:
    return all(safe_call(fn) != ref for fn in variantes)


def _loin_des_bords(vals) -> bool:
    return all(far_from_edge(v) for v in vals)


def _huitiemes(rng: random.Random, n: int, borne: int = 16) -> list[float]:
    return [rng.randint(-borne, borne) / 8 for _ in range(n)]


def rust_f32(x: float) -> str:
    r = repr(float(x))
    if r == "inf":
        return "f32::INFINITY"
    if r == "-inf":
        return "f32::NEG_INFINITY"
    return r if any(c in r for c in ".en") else r + ".0"


def _rust_tab(xs) -> str:
    return "[" + ", ".join(rust_f32(x) for x in xs) + "]"


def _rust_u32(xs) -> str:
    return "[" + ", ".join(f"{int(x)}u32" for x in xs) + "]"


# ------------------------------------------------------------------ E1 : disposition candle


def strides_contigus(forme) -> list[int]:
    out, acc = [], 1
    for t in reversed(forme):
        out.append(acc)
        acc *= t
    return out[::-1]


def est_contigu(forme, strides) -> bool:
    """La règle de candle (Shape::is_contiguous) : les dimensions de taille 1 sont ignorées."""
    acc = 1
    for t, s in zip(reversed(forme), reversed(strides), strict=True):
        if t > 1 and s != acc:
            return False
        acc *= t
    return True


def appliquer_vues(forme, vues) -> tuple[list[int], list[int], int]:
    forme, strides, decalage = list(forme), strides_contigus(forme), 0
    for v in vues:
        if v[0] == "transpose":
            _, i, j = v
            forme[i], forme[j] = forme[j], forme[i]
            strides[i], strides[j] = strides[j], strides[i]
        elif v[0] == "narrow":
            _, dim, debut, longueur = v
            decalage += debut * strides[dim]
            forme[dim] = longueur
        else:
            ordre = v[1]
            forme, strides = [forme[k] for k in ordre], [strides[k] for k in ordre]
    return forme, strides, decalage


def e1_answer(d: dict) -> list[int]:
    forme, strides, decalage = appliquer_vues(d["forme"], d["vues"])
    position = decalage + sum(i * s for i, s in zip(d["indice"], strides, strict=True))
    return [*strides, decalage, int(est_contigu(forme, strides)), position]


def vues_rust(vues) -> str:
    morceaux = ["t"]
    for v in vues:
        if v[0] == "transpose":
            morceaux.append(f".transpose({v[1]}, {v[2]})?")
        elif v[0] == "narrow":
            morceaux.append(f".narrow({v[1]}, {v[2]}, {v[3]})?")
        else:
            morceaux.append(f".permute(({', '.join(str(k) for k in v[1])}))?")
    return "".join(morceaux)


def gen_e1(rng: random.Random) -> dict:
    forme = [2, 2, 2]
    while max(forme) < 3:  # narrow demande une dimension d'au moins 3
        forme = [rng.randint(2, 5) for _ in range(3)]
    vues: list[list] = []
    courante = list(forme)
    genres = ["transpose", "narrow", "permute"]
    rng.shuffle(genres)
    for g in genres:
        if g == "transpose":
            i, j = rng.sample(range(3), 2)
            vues.append(["transpose", i, j])
        elif g == "narrow":
            dim = rng.choice([k for k in range(3) if courante[k] >= 3])
            longueur = rng.randint(2, courante[dim] - 1)
            debut = rng.randint(1, courante[dim] - longueur)
            vues.append(["narrow", dim, debut, longueur])
        else:
            ordre = list(range(3))
            while ordre == [0, 1, 2]:
                rng.shuffle(ordre)
            vues.append(["permute", ordre])
        courante, _, _ = appliquer_vues(forme, vues)
    indice = [rng.randrange(t) for t in courante]
    return {"forme": forme, "vues": vues, "indice": indice}


# ------------------------------------------------------------------ E2 : budget mémoire


def n_params_gpt2(c: dict) -> int:
    """wte + wpe + L blocs (12 d² + 13 d) + ln_f ; tête liée à wte, masques non comptés."""
    v, ctx, d, n = c["vocab"], c["ctx"], c["d"], c["n_layer"]
    return v * d + ctx * d + n * (12 * d * d + 13 * d) + 2 * d


def e2_answer(d: dict) -> list[int]:
    c = d["config"]
    cache = 2 * c["n_layer"] * d["lots"] * d["tokens"] * c["d"] * 2
    return [n_params_gpt2(c), 2 * n_params_gpt2(c), cache]


def gen_e2(rng: random.Random) -> dict:
    d = rng.choice([384, 512, 640, 768, 1024])
    ctx = rng.choice([512, 1024, 2048])
    config = {
        "vocab": rng.choice([32000, 49152, 50257, 151936]),
        "ctx": ctx,
        "d": d,
        "n_head": rng.choice([h for h in (4, 6, 8, 12, 16) if d % h == 0]),
        "n_layer": rng.randint(4, 24),
    }
    return {"config": config, "lots": rng.choice([1, 2, 4, 8]), "tokens": rng.choice([256, ctx])}


# ------------------------------------------------------------------ E3 : bf16 et f16 avec candle


def bits_f32(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _vers(x: float, dtype: torch.dtype, *, bug: str) -> float:
    t = torch.tensor([x], dtype=torch.float32)
    if bug == "tronque" and dtype == torch.bfloat16:
        return struct.unpack("<f", struct.pack("<I", bits_f32(x) & 0xFFFF0000))[0]
    if bug == "sature" and dtype == torch.float16:
        t = t.clamp(-65504.0, 65504.0)
    if bug == "inverses":
        dtype = torch.float16 if dtype == torch.bfloat16 else torch.bfloat16
    return float(t.to(dtype).to(torch.float32)[0])


def ref_arrondis(xs, *, bug: str = "") -> list[float]:
    if bug == "f16_partout":
        return [_vers(x, torch.float16, bug="") for x in xs] * 2
    return [_vers(x, torch.bfloat16, bug=bug) for x in xs] + [
        _vers(x, torch.float16, bug=bug) for x in xs
    ]


BUGS_E3 = ("tronque", "sature", "inverses", "f16_partout")


def e3_answer(d: dict, **kw) -> list[int]:
    return [bits_f32(v) for v in ref_arrondis(d["valeurs"], **kw)]


def gen_e3(rng: random.Random) -> dict:
    while True:
        e = rng.randint(-3, 5)
        m = rng.randrange(0, 128, 2) + 1  # impair : l'égalité part vers le pair au-dessus
        egalite_bf16 = (1 + (m + 0.5) / 128) * 2.0**e
        m16 = rng.randrange(1024)
        egalite_f16 = -(1 + (m16 + 0.5) / 1024) * 2.0 ** rng.randint(-4, 4)
        valeurs = [
            egalite_bf16,
            egalite_f16,
            float(rng.randint(65536, 200000)) + 0.5,  # au-delà de 65504 : inf en f16
            rng.randint(1, 60) * 1e-7,  # sous-normal en f16
            1e-8 * rng.randint(1, 2),  # plus petit que la moitié du plus petit sous-normal f16
            *[round(rng.gauss(0, 30), 6) for _ in range(3)],
        ]
        valeurs = [f32(v) for v in valeurs]
        rng.shuffle(valeurs)
        d = {"valeurs": valeurs}
        ref = e3_answer(d)
        if _differe(ref, [lambda b=b, d=d: e3_answer(d, bug=b) for b in BUGS_E3]):
            return d


# ------------------------------------------------------------------ E4 : entropie croisée


def ref_entropie(cas: dict, *, bug: str = "") -> float:
    n, c, x, y = cas["n"], cas["c"], cas["logits"], cas["cibles"]
    lignes = [x[i * c : (i + 1) * c] for i in range(n)]
    if bug == "sur_le_lot":
        colonnes = [[lignes[i][j] for i in range(n)] for j in range(c)]
        lse_col = [
            max(col) + math.log(sum(math.exp(v - max(col)) for v in col)) for col in colonnes
        ]
        pertes = [-(lignes[i][y[i]] - lse_col[y[i]]) for i in range(n)]
    else:
        pertes = []
        for i, ligne in enumerate(lignes):
            if bug == "sans_maximum":
                try:
                    lse = math.log(sum(math.exp(v) for v in ligne))
                except OverflowError:
                    return math.inf
            else:
                mx = max(ligne)
                lse = mx + math.log(sum(math.exp(v - mx) for v in ligne))
            cible = y[i] + 1 if bug == "cible_decalee" else y[i]
            pertes.append(lse - ligne[cible % c])
    total = sum(pertes)
    if bug == "signe":
        total = -total
    return total if bug == "somme" else total / n


BUGS_E4 = ("sans_maximum", "somme", "signe", "sur_le_lot", "cible_decalee")


def e4_answer(d: dict, **kw) -> list:
    return _reponse([ref_entropie(c, **kw) for c in d["cas"]])


def _cas_entropie(rng: random.Random, decale: bool) -> dict:
    n, c = rng.randint(3, 5), rng.randint(4, 7)
    logits = _huitiemes(rng, n * c, 32)
    if decale:
        for i in range(n):
            base = rng.choice([1000.0, -1000.0, 0.0])
            for j in range(c):
                logits[i * c + j] += base
    return {"n": n, "c": c, "logits": logits, "cibles": [rng.randrange(c) for _ in range(n)]}


def gen_e4(rng: random.Random) -> dict:
    while True:
        d = {"cas": [_cas_entropie(rng, False), _cas_entropie(rng, True)]}
        vals = [ref_entropie(c) for c in d["cas"]]
        if not _loin_des_bords(vals) or any(abs(r["logits"][0]) < 500 for r in d["cas"][1:]):
            continue
        ref = e4_answer(d)
        if _differe(ref, [lambda b=b, d=d: e4_answer(d, bug=b) for b in BUGS_E4]):
            return d


# ------------------------------------------------------------------ E5 : gradient avec Var


def ref_gradient(d: dict, *, bug: str = "") -> list[float]:
    """dL/dW pour L = moyenne(tanh(x @ W)²), x [n, d], W [d, k], rangé ligne par ligne."""
    n, dd, k, x, w = d["n"], d["d"], d["k"], d["x"], d["w"]
    z = [[sum(x[i * dd + p] * w[p * k + j] for p in range(dd)) for j in range(k)] for i in range(n)]
    echelle = 1.0 if bug == "somme" else 1.0 / (n * k)
    g = [[0.0] * k for _ in range(n)]
    for i in range(n):
        for j in range(k):
            th = math.tanh(z[i][j])
            if bug == "sans_carre":
                g[i][j] = (1 - th * th) * echelle
            elif bug == "sans_tanh":
                g[i][j] = 2 * z[i][j] * echelle
            else:
                g[i][j] = 2 * th * (1 - th * th) * echelle
    if bug == "par_rapport_a_x":
        return [sum(g[i][j] * w[p * k + j] for j in range(k)) for i in range(n) for p in range(dd)]
    return [sum(x[i * dd + p] * g[i][j] for i in range(n)) for p in range(dd) for j in range(k)]


BUGS_E5 = ("somme", "sans_carre", "sans_tanh", "par_rapport_a_x")


def e5_answer(d: dict, **kw) -> list:
    return _reponse(ref_gradient(d, **kw))


def gen_e5(rng: random.Random) -> dict:
    while True:
        n, dd, k = rng.randint(3, 4), rng.randint(3, 4), rng.randint(2, 3)
        d = {"n": n, "d": dd, "k": k, "x": _huitiemes(rng, n * dd, 8), "w": _huitiemes(rng, dd * k)}
        if not _loin_des_bords(ref_gradient(d)):
            continue
        ref = e5_answer(d)
        if _differe(ref, [lambda b=b, d=d: e5_answer(d, bug=b) for b in BUGS_E5]):
            return d


# ------------------------------------------------------------------ E6 : attention à corriger

ATTENTION_CORRECTE = """pub fn attention(qkv: &[f32], t: usize, d: usize, n_head: usize) -> Result<Vec<f32>> {
    let dev = Device::Cpu;
    let qkv = Tensor::from_slice(qkv, (t, 3 * d), &dev)?;
    let hd = d / n_head;
    let tetes = |k: usize| -> Result<Tensor> {
        qkv.narrow(1, k * d, d)?
            .reshape((t, n_head, hd))?
            .transpose(0, 1)?
            .contiguous()
    };
    let (q, k, v) = (tetes(0)?, tetes(1)?, tetes(2)?);
    let scores = (q.matmul(&k.t()?)? / (hd as f64).sqrt())?;
    let masque: Vec<u8> = (0..t)
        .flat_map(|i| (0..t).map(move |j| u8::from(j <= i)))
        .collect();
    let masque = Tensor::from_vec(masque, (t, t), &dev)?.broadcast_as(scores.shape())?;
    let moins_inf = Tensor::new(f32::NEG_INFINITY, &dev)?.broadcast_as(scores.shape())?;
    let poids = candle_nn::ops::softmax(&masque.where_cond(&scores, &moins_inf)?, D::Minus1)?;
    poids
        .matmul(&v)?
        .transpose(0, 1)?
        .reshape((t, d))?
        .flatten_all()?
        .to_vec1::<f32>()
}
"""

# L'erreur que voit le compilateur (les têtes restent des `Result`, faute de `?` : E0599 pour
# `matmul` appelé dessus, E0308 pour `&v` passé à la place d'un `&Tensor`) est toujours là ; une
# seconde, qu'il ne voit pas, est tirée parmi celles-ci.
ATTENTION_VISIBLE = (
    "let (q, k, v) = (tetes(0)?, tetes(1)?, tetes(2)?);",
    "let (q, k, v) = (tetes(0), tetes(1), tetes(2));",
)
ATTENTION_CACHES = {
    "echelle_d": ("/ (hd as f64).sqrt())?;", "/ (d as f64).sqrt())?;"),
    "masque_inverse": ("u8::from(j <= i)", "u8::from(j >= i)"),
    "softmax_sur_les_requetes": ("&moins_inf)?, D::Minus1)?;", "&moins_inf)?, 1)?;"),
    "tetes_sans_transpose": (
        ".reshape((t, n_head, hd))?\n            .transpose(0, 1)?\n",
        ".reshape((n_head, t, hd))?\n",
    ),
}


def ref_attention(d: dict, *, bug: str = "") -> list[float]:
    t, dm, h, qkv = d["t"], d["d"], d["n_head"], d["qkv"]
    hd = dm // h

    def tetes(k: int) -> list[list[list[float]]]:
        bloc = [qkv[i * 3 * dm + k * dm : i * 3 * dm + (k + 1) * dm] for i in range(t)]
        plat = [v for ligne in bloc for v in ligne]
        if bug == "tetes_sans_transpose":  # [t, d] relu comme [h, t, hd]
            return [
                [plat[(a * t + i) * hd : (a * t + i + 1) * hd] for i in range(t)] for a in range(h)
            ]
        return [[bloc[i][a * hd : (a + 1) * hd] for i in range(t)] for a in range(h)]

    q, k, v = tetes(0), tetes(1), tetes(2)
    echelle = math.sqrt(dm if bug == "echelle_d" else hd)
    sortie = [[0.0] * dm for _ in range(t)]
    for a in range(h):
        s = [
            [sum(x * y for x, y in zip(q[a][i], k[a][j], strict=True)) / echelle for j in range(t)]
            for i in range(t)
        ]
        permis = [
            [(j >= i) if bug == "masque_inverse" else (j <= i) for j in range(t)] for i in range(t)
        ]
        p = [[0.0] * t for _ in range(t)]
        if bug == "softmax_sur_les_requetes":
            for j in range(t):
                col = [s[i][j] for i in range(t) if permis[i][j]]
                mx = max(col)
                z = sum(math.exp(c - mx) for c in col)
                for i in range(t):
                    p[i][j] = math.exp(s[i][j] - mx) / z if permis[i][j] else 0.0
        else:
            for i in range(t):
                lig = [s[i][j] for j in range(t) if permis[i][j]]
                mx = max(lig)
                z = sum(math.exp(c - mx) for c in lig)
                for j in range(t):
                    p[i][j] = math.exp(s[i][j] - mx) / z if permis[i][j] else 0.0
        for i in range(t):
            for c in range(hd):
                sortie[i][a * hd + c] = sum(p[i][j] * v[a][j][c] for j in range(t))
    return [x for ligne in sortie for x in ligne]


def e6_answer(d: dict, **kw) -> list:
    return _reponse(ref_attention(d, **kw))


def gen_e6(rng: random.Random) -> tuple[dict, str, str]:
    while True:
        h = rng.choice([2, 3])
        hd = rng.choice([2, 3])
        t = rng.randint(3, 5)
        d = {"t": t, "d": h * hd, "n_head": h, "qkv": _huitiemes(rng, t * 3 * h * hd)}
        # La ligne 0 ne voit qu'elle-même : sa sortie vaut v[0], des huitièmes exacts en float32
        # (poids 1 et 0 exacts), donc floor(1000·y) y est stable sans marge. Les autres lignes
        # mélangent : marge de 0,02.
        if not _loin_des_bords(ref_attention(d)[d["d"] :]):
            continue
        ref = e6_answer(d)
        if _differe(ref, [lambda b=b, d=d: e6_answer(d, bug=b) for b in ATTENTION_CACHES]):
            cache = rng.choice(sorted(ATTENTION_CACHES))
            code = ATTENTION_CORRECTE.replace(*ATTENTION_VISIBLE).replace(*ATTENTION_CACHES[cache])
            return d, cache, code


# ------------------------------------------------------------------ harnais Rust


def harnais(gate: dict[str, Any]) -> str:
    """Programme Rust qui appelle les fonctions de l'élève sur les données tirées."""
    ex = {e["id"]: e["donnees"] for e in gate["exercices"]}
    lignes = [
        "// Généré par portelib (porte S4b-1) : ne pas modifier, il est réécrit à chaque check.",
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
        f'    nombres("E3", || arrondis(&{_rust_tab(ex["E3"]["valeurs"])}));',
    ]
    for i, c in enumerate(ex["E4"]["cas"]):
        lignes.append(
            f'    nombres("E4.{i}", || entropie_croisee(&{_rust_tab(c["logits"])}, {c["n"]}, '
            f"{c['c']}, &{_rust_u32(c['cibles'])}).map(|x| vec![x]));"
        )
    d5, d6 = ex["E5"], ex["E6"]
    lignes += [
        f'    nombres("E5", || gradient(&{_rust_tab(d5["x"])}, {d5["n"]}, {d5["d"]}, '
        f"&{_rust_tab(d5['w'])}, {d5['k']}));",
        f'    nombres("E6", || attention(&{_rust_tab(d6["qkv"])}, {d6["t"]}, {d6["d"]}, '
        f"{d6['n_head']}));",
        "}",
    ]
    return "\n".join(lignes) + "\n"


def lire_sorties(texte: str) -> dict[str, Any]:
    """« E3 ok 1.5 inf », « E5 erreur », « E6 panique » -> {tag: valeurs ou None}."""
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
    ex = {e["id"]: e["donnees"] for e in gate["exercices"]}
    out: dict[str, Any] = {}
    e3 = sorties.get("E3")
    out["E3"] = None if e3 is None else [bits_f32(v) for v in e3]
    e4 = [sorties.get(f"E4.{i}") for i in range(len(ex["E4"]["cas"]))]
    out["E4"] = None if any(v is None for v in e4) else _reponse([x for v in e4 for x in v])
    for k in ("E5", "E6"):
        v = sorties.get(k)
        out[k] = None if v is None else _reponse(v)
    return out


# ------------------------------------------------------------------ porte


def generate(rng: random.Random) -> list[dict[str, Any]]:
    d1, d2, d3, d4, d5 = gen_e1(rng), gen_e2(rng), gen_e3(rng), gen_e4(rng), gen_e5(rng)
    d6, _cache, code6 = gen_e6(rng)
    anki = rng.sample(range(len(ANKI_POOL)), 4)
    fichier = "`exercises/S4b-1/porte/src/lib.rs`"
    reponses = "`exercises/S4b-1/reponses.toml`"
    a, b, c = d1["forme"]
    cfg = d2["config"]
    return [
        {
            "id": "E1",
            "type": "calcul",
            "etape": "Vues candle : forme, strides, décalage, contiguïté",
            "titre": "Trois vues candle",
            "enonce": (
                f"`t` est contigu, de forme [{a}, {b}, {c}] "
                f"(`Tensor::arange(0f32, {a * b * c}.0, &dev)?.reshape(({a}, {b}, {c}))?`). "
                f"Sans exécuter de code, donne pour\n\n```rust\nlet v = {vues_rust(d1['vues'])};\n```"
                "\n\nses strides, son décalage (`v.layout().start_offset()`), 1 si "
                "`v.is_contiguous()` vaut vrai et 0 sinon, puis la position dans le stockage de "
                f"l'élément v{d1['indice']}. Vérifie ensuite avec candle (`v.stride()`, "
                "`v.layout()`, `v.is_contiguous()`). "
                f"`E1 = [stride0, stride1, stride2, décalage, contigu, position]` dans {reponses}."
            ),
            "donnees": d1,
            "indices": [
                "Comme en S4a-2 : transpose et permute réordonnent les strides avec les tailles ; narrow avance le décalage de début × stride.",
                "candle ignore les dimensions de taille 1 et le décalage pour dire « contigu » : seuls comptent les strides des autres dimensions.",
                "La position vaut le décalage plus la somme des indices multipliés par les strides de la vue finale ; arange la rend lisible : v.i(...) vaut la position.",
            ],
        },
        {
            "id": "E2",
            "type": "calcul",
            "etape": "Mémoire : paramètres, bf16, cache KV",
            "titre": "Budget mémoire d'un GPT-2",
            "enonce": (
                f"Un modèle d'architecture GPT-2 (celle de S1-6 et de S4a-4 : biais partout, "
                f"LayerNorm avec gain et biais, MLP 4d, tête de sortie liée à wte) a vocab = "
                f"{cfg['vocab']}, ctx = {cfg['ctx']}, d = {cfg['d']}, {cfg['n_head']} têtes, "
                f"{cfg['n_layer']} blocs. Donne son nombre de paramètres (les masques "
                "`attn.bias` n'en sont pas), les octets de ses poids en bf16, et les octets du "
                f"cache KV en f16 pour {d2['lots']} séquence(s) de {d2['tokens']} tokens (K et V, "
                f"tous les blocs). `E2 = [paramètres, octets_poids_bf16, octets_cache_kv]` dans "
                f"{reponses}."
            ),
            "donnees": d2,
            "indices": [
                "Un bloc : ln_1 et ln_2 (2d chacune), c_attn (d·3d + 3d), c_proj (d·d + d), c_fc (d·4d + 4d), c_proj du MLP (4d·d + d).",
                "Ajoute wte (vocab·d), wpe (ctx·d) et ln_f (2d) ; la tête liée ne compte pas une seconde fois. Vérifie avec n_params sur GPT-2 124M : 124 439 808.",
                "Cache : 2 (K et V) × blocs × séquences × tokens × d × 2 octets.",
            ],
        },
        {
            "id": "E3",
            "type": "code",
            "etape": "Formats : bf16 et f16",
            "titre": "arrondis",
            "enonce": (
                f"Dans {fichier}, écris `pub fn arrondis(xs: &[f32]) -> Result<Vec<f32>>` avec "
                "candle : les valeurs arrondies en bf16 puis relues en f32, suivies des mêmes "
                "valeurs arrondies en f16 puis relues en f32 (2n nombres). La porte l'appelle "
                "sur huit valeurs cachées, dont des égalités parfaites entre deux voisins, une "
                "valeur au-delà du plus grand f16 et deux valeurs minuscules. Elle compare les "
                "motifs binaires exacts."
            ),
            "donnees": d3,
            "indices": [
                "Tensor::from_slice, puis to_dtype(DType::BF16)?.to_dtype(DType::F32)?, puis to_vec1.",
                "Pas d'arrondi à la main : candle (crate half) arrondit au plus proche, égalités vers le pair.",
                "Au-delà de 65504, le f16 donne l'infini, pas 65504 ; le bf16 garde l'exposant du f32 et ne déborde pas.",
            ],
        },
        {
            "id": "E4",
            "type": "code",
            "etape": "Opérations : log-softmax et entropie croisée",
            "titre": "entropie_croisee",
            "enonce": (
                f"Dans {fichier}, écris `pub fn entropie_croisee(logits: &[f32], n: usize, "
                "c: usize, cibles: &[u32]) -> Result<f32>` avec les opérations de candle : "
                "l'entropie croisée moyenne de logits [n, c] rangés ligne par ligne, cibles de "
                "longueur n (comme `F.cross_entropy`). La porte l'appelle sur deux lots "
                "cachés ; dans le second, des lignes sont décalées de ±1000. Elle compare "
                "floor(1000·perte)."
            ),
            "donnees": d4,
            "indices": [
                "log_softmax : z = x − max(x) sur la ligne (max_keepdim), puis z − ln Σ exp(z).",
                "gather(&cibles.unsqueeze(1)?, 1) prend la log-probabilité de la bonne classe ; neg puis mean_all.",
                "exp(1000) déborde en f32 : sans le maximum, la perte devient inf ou NaN.",
            ],
        },
        {
            "id": "E5",
            "type": "code",
            "etape": "Autograd candle : Var et backward",
            "titre": "gradient",
            "enonce": (
                f"Dans {fichier}, écris `pub fn gradient(x: &[f32], n: usize, d: usize, "
                "w: &[f32], k: usize) -> Result<Vec<f32>>` avec l'autograd de candle : le "
                "gradient de L = moyenne(tanh(x @ W)²) par rapport à W, x de forme [n, d], W de "
                "forme [d, k], rendu ligne par ligne. La porte compare floor(1000·g)."
            ),
            "donnees": d5,
            "indices": [
                "W devient une Var (Var::from_slice) ; x reste un Tensor.",
                "perte.backward()? rend un GradStore ; grads.get(&w) donne le gradient (Option).",
                "Vérifie une valeur avec S4a-3 : dL/dz = 2 tanh(z)(1 − tanh²(z)) / (n·k), puis dW = xᵀ · dL/dz.",
            ],
        },
        {
            "id": "E6",
            "type": "bug",
            "etape": "Attention causale en candle : le compilateur et ce qu'il ne voit pas",
            "titre": "attention à corriger",
            "enonce": (
                f"Copie cette fonction dans {fichier} (à la place du `todo!()`). Elle contient "
                "deux erreurs : une que le compilateur voit, une qu'il ne voit pas. Corrige les "
                "deux : `attention` doit rendre l'attention causale multi-têtes de GPT-2 (avant "
                "c_proj) pour qkv [t, 3d] rangé ligne par ligne (q, puis k, puis v), sortie "
                "[t, d] ligne par ligne. La porte l'appelle sur un qkv caché et compare "
                "floor(1000·y).\n\n```rust\n" + code6 + "```"
            ),
            "donnees": {"code_bogue": code6, **d6},
            "indices": [
                "Lis l'erreur de cargo : sur quel type la méthode est-elle appelée ? Que fait `?` à un Result ?",
                "Une fois compilé, compare avec attention_causale de rust/s4b-1-candle (ou le MultiHeadAttention de S1-4) sur un petit qkv.",
                "Chaque tête : q·kᵀ / √(taille d'une tête), masque j ≤ i, softmax sur la dernière dimension (les clés).",
            ],
        },
        {
            "id": "E7",
            "type": "expliquer",
            "etape": "candle, formats et appareils : pourquoi",
            "titre": "Explication notée",
            "enonce": (
                "Explique au tuteur (10 à 20 lignes), sur des exemples : ce que candle fait à ta "
                "place par rapport à S4a (stockage, vues, produit, autograd) et ce qui reste à "
                "toi ; pourquoi `?` partout ; bf16 contre f16 (bits, plage, précision) et "
                "l'écart mesuré sur un produit (CAP-S4B-004) ; comment choisir l'appareil "
                "(cpu, cuda, auto) et ce qui change sur ta RTX 3050 6 Go (mémoire, compilation "
                "avec CUDA). Grille /20 : exactitude 8, pourquoi 6, limites 4, clarté 2. "
                'Note ≥ 16 -> jeton `E7 = "..."`.'
            ),
            "donnees": {"sel_tuteur": new_salt(), "note_min": 16},
            "indices": [
                "CAP-S4B-004 : candle contre la boucle i-k-j et contre le tenseur de S4a-2, et l'écart bf16 / f16 sur un même produit.",
                "bf16 : 8 bits d'exposant (la plage du f32), 7 de mantisse ; f16 : 5 et 10.",
                "La feature `cuda` se compile chez toi (CUDA Toolkit, nvcc) ; l'IA ne l'a ni compilée ni lancée.",
            ],
        },
        {
            "id": "E8",
            "type": "anki",
            "etape": "Révision J+1",
            "titre": "Cartes Anki J+1",
            "enonce": "Au moins un jour après le début de S4b-1, sans notes : `E8 = [r1, r2, r3, r4]`.",
            "donnees": {"cartes": [ANKI_POOL[i][0] for i in anki], "idx": anki},
            "indices": [
                "Révise companions/anki/S4b-1.csv.",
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

[dependencies]
{DEPENDANCES}
# crate autonome : pas d'espace de travail parent
[workspace]
"""

SKELETON = """//! Porte S4b-1 : ton code. Lance `uv run python porte.py check S4b-1` depuis la racine.
//! Garde les noms et les signatures : la porte compile un harnais qui les appelle.
#![allow(unused_imports)]

use candle_core::{D, DType, Device, Result, Tensor, Var};

/// E3
pub fn arrondis(xs: &[f32]) -> Result<Vec<f32>> {
    let _ = xs;
    todo!()
}

/// E4
pub fn entropie_croisee(logits: &[f32], n: usize, c: usize, cibles: &[u32]) -> Result<f32> {
    let _ = (logits, n, c, cibles);
    todo!()
}

/// E5
pub fn gradient(x: &[f32], n: usize, d: usize, w: &[f32], k: usize) -> Result<Vec<f32>> {
    let _ = (x, n, d, w, k);
    todo!()
}

/// E6 : remplace cette fonction par celle de l'énoncé, puis corrige-la.
pub fn attention(qkv: &[f32], t: usize, d: usize, n_head: usize) -> Result<Vec<f32>> {
    let _ = (qkv, t, d, n_head);
    todo!()
}
"""

ANSWERS_TEMPLATE = """# Porte S4b-1 : réponses sans code.
# E1 = [0, 0, 0, 0, 0, 0]
# E2 = [0, 0, 0]
# E7 = "jeton-du-tuteur"
# E8 = [0, 0, 0, ""]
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
        dest = ROOT / "build" / "porte" / "S4b-1"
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
