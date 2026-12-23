"""Porte du bloc S4b-2 (GPT-2, Llama 3, Qwen3 et MoE de type DeepSeek-V3 en candle).

Sa clé ouvre la suite de S4. E1, E2 : calculer à la main (paramètres et cache KV d'un Llama ou d'un
Qwen3, comptes d'un bloc MoE et du cache MLA), références Python vérifiées contre les fonctions de
S3-1, S3-2 et S3-3 par tests/test_s4b_2_porte.py. E3 à E6 : du Rust écrit par l'élève avec candle
dans exercises/S4b-2/porte/src/lib.rs ; la porte compile un harnais autour (portelib.rust, avec les
dépendances candle figées par rust/Cargo.lock), lui donne les données tirées et relit ses sorties.

E3, E4 et E6 calculent en float32 : floor(1000·x), tirages gardés à plus de 0,02 d'un bord. E5
(routeur) rend des indices d'experts, puis des poids comparés de la même façon ; chaque choix garde
une marge de plus de 1e-3. Chaque bug connu doit changer la réponse sur les données tirées (leçon
d'ERR-0014 et d'ERR-0054). La porte tourne sur CPU : rien ne demande de GPU.
"""

from __future__ import annotations

import math
import random
import tomllib
from pathlib import Path
from typing import Any

from ..core import ROOT, far_from_edge, floor_milli, new_salt, safe_call

TITRE = "S4b-2 GPT-2, Llama 3, Qwen3 et MoE en candle"
PAQUET = "porte_s4b2"
NON_FINI = "non fini"
CANDLE = "0.11.1"
DEPENDANCES = f'candle-core = "={CANDLE}"\ncandle-nn = "={CANDLE}"\n'
EPS = 1e-5  # RMSNorm de E6

ANKI_POOL = [
    ("Facteur de division des basses fréquences de RoPE dans Llama 3.1 8B ?", 8),
    ("Contexte d'origine de la mise à l'échelle llama3 de Llama 3.1 ?", 8192),
    ("Têtes kv de SmolLM2-135M ?", 3),
    ("head_dim de Qwen3-0.6B ?", 128),
    ("Dans Qwen3, la QK-norm se fait avant ou après RoPE ?", "avant"),
    (
        "RoPE de Llama : la coordonnée i tourne avec i + d/2 (« moities ») ou i + 1 (« paires ») ?",
        "moities",
    ),
    ("Experts choisis par token dans DeepSeek-V3 (top-k) ?", 8),
    ("Experts routés par bloc MoE dans DeepSeek-V3 ?", 256),
    ("Score d'un groupe du routeur de DeepSeek-V3 : somme de ses combien meilleurs experts ?", 2),
    ("Le biais de correction de DeepSeek-V3 entre-t-il dans les poids (oui ou non) ?", "non"),
    ("Fonction appliquée aux scores du routeur de DeepSeek-V3 ?", "sigmoid"),
    ("Octets du cache KV par token de SmolLM2-135M en float32 ?", 46080),
    (
        "Méthode candle qui ajoute des lignes à des indices donnés (sorties des experts) ?",
        "index_add",
    ),
    ("Méthode candle qui choisit entre deux tenseurs selon un masque ?", "where_cond"),
    ("Fonction candle qui colle des tenseurs le long d'une dimension (cache KV) ?", "cat"),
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
    return r if any(c in r for c in ".en") else r + ".0"


def _rust_tab(xs) -> str:
    return "[" + ", ".join(rust_f32(x) for x in xs) + "]"


def _f32(x: float) -> float:
    import struct

    return struct.unpack("<f", struct.pack("<f", x))[0]


# ------------------------------------------------------------------ E1 : Llama et Qwen3


def n_params_llama(c: dict) -> int:
    """Llama 3 (qk_norm faux) ou Qwen3 (qk_norm vrai) : projections sans biais, SwiGLU, RMSNorm."""
    d, hd, h, kv, hid = c["d"], c["head_dim"], c["n_head"], c["n_kv"], c["hidden"]
    bloc = 2 * d * h * hd + 2 * d * kv * hd + 3 * d * hid + 2 * d + (2 * hd if c["qk_norm"] else 0)
    tete = 0 if c["liee"] else c["vocab"] * d
    return c["vocab"] * d + c["n_layer"] * bloc + d + tete


def e1_answer(d: dict) -> list[int]:
    c = d["config"]
    cache = 2 * c["n_layer"] * c["n_kv"] * c["head_dim"] * d["tokens"] * 2
    return [n_params_llama(c), cache]


def gen_e1(rng: random.Random) -> dict:
    d = rng.choice([256, 384, 512, 576, 768, 1024])
    n_head = rng.choice([h for h in (4, 6, 8, 9, 12, 16) if d % h == 0])
    n_kv = rng.choice([k for k in (1, 2, 3, 4) if n_head % k == 0 and k < n_head])
    qk_norm = rng.random() < 0.5
    head_dim = rng.choice([64, 128]) if qk_norm else d // n_head
    return {
        "config": {
            "vocab": 64 * rng.randint(200, 2400),
            "d": d,
            "n_layer": rng.randint(4, 32),
            "n_head": n_head,
            "n_kv": n_kv,
            "head_dim": head_dim,
            "hidden": 64 * rng.randint(d // 32, d // 16),
            "liee": rng.random() < 0.5,
            "qk_norm": qk_norm,
        },
        "tokens": rng.choice([512, 1024, 2048, 4096]),
    }


# ------------------------------------------------------------------ E2 : MoE et MLA


def e2_answer(d: dict) -> list[int]:
    c = d["config"]
    e, s, k, dm, hm = c["experts"], c["partages"], c["k"], c["d"], c["hidden_expert"]
    routeur = e * dm
    total = routeur + (e + s) * 3 * dm * hm
    actifs = routeur + (k + s) * 3 * dm * hm
    mla = c["kv_rang"] + c["rope"]
    mha = c["n_head"] * (c["nope"] + c["rope"] + c["v"])
    return [total, actifs, mla, mha]


def gen_e2(rng: random.Random) -> dict:
    groupes = rng.choice([4, 8])
    return {
        "config": {
            "d": rng.choice([512, 1024, 2048, 4096]),
            "n_head": rng.choice([8, 16, 32]),
            "kv_rang": rng.choice([128, 256, 512]),
            "nope": rng.choice([32, 64, 128]),
            "rope": rng.choice([16, 32, 64]),
            "v": rng.choice([32, 64, 128]),
            "hidden_expert": rng.choice([256, 512, 1024, 2048]),
            "experts": groupes * rng.choice([2, 4, 8]),
            "partages": rng.choice([1, 2]),
            "k": rng.choice([2, 4, 6, 8]),
            "groupes": groupes,
        }
    }


# ------------------------------------------------------------------ E3 : RoPE de Llama 3.1


def frequences(d: dict, *, bug: str = "") -> list[float]:
    dim, theta = d["dim"], d["theta"]
    facteur, bas, haut, contexte = d["reglages"]
    out = []
    for i in range(dim // 2):
        f = theta ** (-2 * i / dim)
        if bug == "sans_mise_a_l_echelle":
            out.append(f)
            continue
        onde = 2 * math.pi / f
        if onde < contexte / haut:
            out.append(f)
        elif onde > contexte / bas:
            out.append(f / facteur)
        else:
            s = (contexte / onde - bas) / (haut - bas)
            out.append(f if bug == "lissage_sans_facteur" else (1 - s) * f / facteur + s * f)
    return out


def ref_rope(d: dict, *, bug: str = "") -> list[float]:
    h, t, dim, x = d["h"], d["t"], d["dim"], d["x"]
    fr = frequences(d, bug=bug)
    debut = 0 if bug == "positions_depuis_0" else d["debut"]
    out = []
    for a in range(h):
        for p in range(t):
            v = x[(a * t + p) * dim : (a * t + p + 1) * dim]
            r = [0.0] * dim
            for i, f in enumerate(fr):
                ang = (debut + p) * f
                c, s = math.cos(ang), math.sin(ang)
                if bug == "signe_sinus":
                    s = -s
                u, w = (2 * i, 2 * i + 1) if bug == "par_paires" else (i, i + dim // 2)
                r[u] = v[u] * c - v[w] * s
                r[w] = v[u] * s + v[w] * c
            out += r
    return out


BUGS_E3 = (
    "sans_mise_a_l_echelle",
    "lissage_sans_facteur",
    "par_paires",
    "positions_depuis_0",
    "signe_sinus",
)


def e3_answer(d: dict, **kw) -> list:
    return _reponse(ref_rope(d, **kw))


def gen_e3(rng: random.Random) -> dict:
    while True:
        h, t = rng.choice([1, 2]), rng.choice([2, 3])
        d = {
            "h": h,
            "t": t,
            "dim": 8,
            "debut": rng.randint(10, 50),
            "theta": 10000.0,
            # contexte de 64 ou 128 : une des quatre fréquences tombe dans la bande lissée
            "reglages": [rng.choice([4.0, 8.0]), 1.0, 4.0, rng.choice([64.0, 128.0])],
            "x": _huitiemes(rng, h * t * 8),
        }
        if not _loin_des_bords(ref_rope(d)):
            continue
        ref = e3_answer(d)
        if _differe(ref, [lambda b=b, d=d: e3_answer(d, bug=b) for b in BUGS_E3]):
            return d


# ------------------------------------------------------------------ E4 : attention groupée


def ref_gqa(d: dict, *, bug: str = "") -> list[float]:
    hq, tq, hkv, tk, dk = d["hq"], d["tq"], d["hkv"], d["tk"], d["d"]
    q, k, v = d["q"], d["k"], d["v"]
    g = hq // hkv
    echelle = 1.0 if bug == "sans_echelle" else math.sqrt(dk)
    out = []
    for i in range(hq):
        j_kv = i % hkv if bug == "tetes_kv_en_alternance" else i // g
        for a in range(tq):
            pos = a if bug == "masque_au_debut" else tk - tq + a
            if bug == "sans_masque":
                pos = tk - 1
            qa = q[(i * tq + a) * dk : (i * tq + a + 1) * dk]
            sc = []
            for j in range(pos + 1):
                kj = k[(j_kv * tk + j) * dk : (j_kv * tk + j + 1) * dk]
                sc.append(sum(x * y for x, y in zip(qa, kj, strict=True)) / echelle)
            m = max(sc)
            e = [math.exp(s - m) for s in sc]
            z = sum(e)
            for c in range(dk):
                out.append(sum(e[j] / z * v[(j_kv * tk + j) * dk + c] for j in range(pos + 1)))
    return out


BUGS_E4 = ("tetes_kv_en_alternance", "masque_au_debut", "sans_masque", "sans_echelle")


def e4_answer(d: dict, **kw) -> list:
    return _reponse(ref_gqa(d, **kw))


def gen_e4(rng: random.Random) -> dict:
    while True:
        hkv, g = 2, rng.choice([2, 3])
        tq, tk, dk = rng.choice([2, 3]), rng.choice([4, 5]), rng.choice([2, 3])
        d = {
            "hq": hkv * g,
            "tq": tq,
            "hkv": hkv,
            "tk": tk,
            "d": dk,
            "q": _huitiemes(rng, hkv * g * tq * dk),
            "k": _huitiemes(rng, hkv * tk * dk),
            "v": _huitiemes(rng, hkv * tk * dk),
        }
        if not _loin_des_bords(ref_gqa(d)):
            continue
        ref = e4_answer(d)
        if _differe(ref, [lambda b=b, d=d: e4_answer(d, bug=b) for b in BUGS_E4]):
            return d


# ------------------------------------------------------------------ E5 : routeur de DeepSeek-V3


def router(c: dict, *, bug: str = "") -> tuple[list[int], list[float]]:
    """(experts du plus haut s + biais au plus bas, poids) ; s et biais en float32 exacts."""
    s, biais = c["s"], c["biais"]
    e, groupes, gardes, k, echelle = len(s), c["groupes"], c["gardes"], c["k"], c["echelle"]
    ch = list(s) if bug == "choix_sans_biais" else [a + b for a, b in zip(s, biais, strict=True)]
    par = e // groupes

    def note(v: list[float]) -> float:
        v = sorted(v, reverse=True)
        if bug == "groupe_meilleur_seul":
            return v[0]
        if bug == "groupe_somme_de_tous":
            return sum(v)
        return sum(v[:2])

    notes = [note(ch[g * par : (g + 1) * par]) for g in range(groupes)]
    ordre = sorted(range(groupes), key=lambda g: (-notes[g], g))
    permis = [x for x in range(e) if bug == "sans_groupes" or x // par in ordre[:gardes]]
    choisis = sorted(permis, key=lambda x: (-ch[x], x))[:k]
    base = ch if bug == "poids_avec_biais" else s
    total = sum(base[x] for x in choisis)
    mult = 1.0 if bug == "sans_echelle" else echelle
    return choisis, [base[x] / total * mult for x in choisis]


BUGS_E5 = (
    "choix_sans_biais",
    "groupe_meilleur_seul",
    "groupe_somme_de_tous",
    "sans_groupes",
    "poids_avec_biais",
    "sans_echelle",
)


def _marges_routeur(c: dict) -> bool:
    """Chaque choix (groupes gardés, puis experts) est à plus de 1e-3 du suivant."""
    s, biais = c["s"], c["biais"]
    ch = [a + b for a, b in zip(s, biais, strict=True)]
    par = len(s) // c["groupes"]
    notes = sorted(
        (sum(sorted(ch[g * par : (g + 1) * par], reverse=True)[:2]) for g in range(c["groupes"])),
        reverse=True,
    )
    if c["gardes"] < c["groupes"] and notes[c["gardes"] - 1] - notes[c["gardes"]] <= 1e-3:
        return False
    seuil = notes[c["gardes"] - 1]
    gardes = {
        g for g in range(c["groupes"]) if sum(sorted(ch[g * par : (g + 1) * par])[-2:]) >= seuil
    }
    permis = sorted((ch[x] for x in range(len(s)) if x // par in gardes), reverse=True)
    k = c["k"]
    return len(permis) <= k or permis[k - 1] - permis[k] > 1e-3


def e5_answer(d: dict, **kw) -> list:
    out: list = []
    for c in d["cas"]:
        experts, poids = router(c, **kw)
        if any(not math.isfinite(p) for p in poids):
            return [NON_FINI]
        out += experts + [floor_milli(p) for p in poids]
    return out


CAS_E5 = [(8, 4, 2, 3, 2.5), (12, 3, 1, 2, 1.5), (16, 4, 2, 4, 1.0)]


def gen_e5(rng: random.Random) -> dict:
    while True:
        cas = []
        for e, groupes, gardes, k, echelle in CAS_E5:
            while True:
                c = {
                    "s": [_f32(1 / (1 + math.exp(-rng.gauss(0, 1.5)))) for _ in range(e)],
                    "biais": [_f32(rng.gauss(0, 0.1)) for _ in range(e)],
                    "groupes": groupes,
                    "gardes": gardes,
                    "k": k,
                    "echelle": echelle,
                }
                if _marges_routeur(c) and _loin_des_bords(router(c)[1]):
                    break
            cas.append(c)
        d = {"cas": cas}
        ref = e5_answer(d)
        if _differe(ref, [lambda b=b, d=d: e5_answer(d, bug=b) for b in BUGS_E5]):
            return d


# ------------------------------------------------------------------ E6 : MLP de Llama à corriger

MLP_CORRECT = """pub fn bloc_mlp(
    x: &[f32],
    t: usize,
    d: usize,
    gain: &[f32],
    gate: &[f32],
    up: &[f32],
    down: &[f32],
    h: usize,
) -> Result<Vec<f32>> {
    let dev = Device::Cpu;
    let x = Tensor::from_slice(x, (t, d), &dev)?;
    let gain = Tensor::from_slice(gain, d, &dev)?;
    let wg = Tensor::from_slice(gate, (h, d), &dev)?;
    let wu = Tensor::from_slice(up, (h, d), &dev)?;
    let wd = Tensor::from_slice(down, (d, h), &dev)?;
    let ms = x.sqr()?.mean_keepdim(D::Minus1)?;
    let z = x.broadcast_div(&(ms + 1e-5)?.sqrt()?)?.broadcast_mul(&gain)?;
    let a = z.matmul(&wg.t()?)?;
    let u = z.matmul(&wu.t()?)?;
    let y = (a.silu()? * u)?.matmul(&wd.t()?)?;
    (x + y)?.flatten_all()?.to_vec1::<f32>()
}
"""

# L'erreur que voit le compilateur (wd reste un `Result`, faute de `?` : E0599 pour `t` appelé
# dessus) est toujours là ; une seconde, qu'il ne voit pas, est tirée parmi celles-ci.
MLP_VISIBLE = (
    "let wd = Tensor::from_slice(down, (d, h), &dev)?;",
    "let wd = Tensor::from_slice(down, (d, h), &dev);",
)
MLP_CACHES = {
    "gelu": ("(a.silu()? * u)?", "(a.gelu()? * u)?"),
    "moyenne_sur_t": ("x.sqr()?.mean_keepdim(D::Minus1)?", "x.sqr()?.mean_keepdim(0)?"),
    "sans_racine": ("&(ms + 1e-5)?.sqrt()?", "&(ms + 1e-5)?"),
    "gate_et_up_echanges": ("(a.silu()? * u)?", "(u.silu()? * a)?"),
    "sans_residu": ("(x + y)?.flatten_all()?", "y.flatten_all()?"),
}


def _gelu_tanh(v: float) -> float:
    return 0.5 * v * (1 + math.tanh(math.sqrt(2 / math.pi) * (v + 0.044715 * v**3)))


def ref_mlp(d: dict, *, bug: str = "") -> list[float]:
    t, dm, h = d["t"], d["d"], d["h"]
    x = [d["x"][i * dm : (i + 1) * dm] for i in range(t)]
    wg = [d["gate"][r * dm : (r + 1) * dm] for r in range(h)]
    wu = [d["up"][r * dm : (r + 1) * dm] for r in range(h)]
    wd = [d["down"][r * h : (r + 1) * h] for r in range(dm)]
    if bug == "moyenne_sur_t":
        ms_col = [sum(x[i][c] ** 2 for i in range(t)) / t for c in range(dm)]
    out = []
    for i in range(t):
        if bug == "moyenne_sur_t":
            ms = ms_col
        else:
            ms = [sum(v * v for v in x[i]) / dm] * dm
        z = []
        for c in range(dm):
            r = ms[c] + EPS if bug == "sans_racine" else math.sqrt(ms[c] + EPS)
            z.append(x[i][c] / r * d["gain"][c])
        a = [sum(p * q for p, q in zip(z, wg[r], strict=True)) for r in range(h)]
        u = [sum(p * q for p, q in zip(z, wu[r], strict=True)) for r in range(h)]
        if bug == "gate_et_up_echanges":
            a, u = u, a
        act = [_gelu_tanh(v) if bug == "gelu" else v / (1 + math.exp(-v)) for v in a]
        m = [p * q for p, q in zip(act, u, strict=True)]
        y = [sum(p * q for p, q in zip(m, wd[c], strict=True)) for c in range(dm)]
        out += y if bug == "sans_residu" else [p + q for p, q in zip(x[i], y, strict=True)]
    return out


def e6_answer(d: dict, **kw) -> list:
    return _reponse(ref_mlp(d, **kw))


def gen_e6(rng: random.Random) -> tuple[dict, str, str]:
    while True:
        t, dm, h = rng.choice([2, 3]), 4, 6
        d = {
            "t": t,
            "d": dm,
            "h": h,
            "x": _huitiemes(rng, t * dm),
            "gain": [rng.randint(4, 12) / 8 for _ in range(dm)],
            "gate": _huitiemes(rng, h * dm, 8),
            "up": _huitiemes(rng, h * dm, 8),
            "down": _huitiemes(rng, dm * h, 8),
        }
        if not _loin_des_bords(ref_mlp(d)):
            continue
        ref = e6_answer(d)
        if _differe(ref, [lambda b=b, d=d: e6_answer(d, bug=b) for b in MLP_CACHES]):
            cache = rng.choice(sorted(MLP_CACHES))
            code = MLP_CORRECT.replace(*MLP_VISIBLE).replace(*MLP_CACHES[cache])
            return d, cache, code


# ------------------------------------------------------------------ harnais Rust


def harnais(gate: dict[str, Any]) -> str:
    """Programme Rust qui appelle les fonctions de l'élève sur les données tirées."""
    ex = {e["id"]: e["donnees"] for e in gate["exercices"]}
    d3, d4, d6 = ex["E3"], ex["E4"], ex["E6"]
    reg = ", ".join(rust_f32(v) for v in d3["reglages"])
    lignes = [
        "// Généré par portelib (porte S4b-2) : ne pas modifier, il est réécrit à chaque check.",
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
        f'    nombres("E3", || rope_llama3(&{_rust_tab(d3["x"])}, {d3["h"]}, {d3["t"]}, '
        f"{d3['dim']}, {d3['debut']}, {rust_f32(d3['theta'])}, [{reg}]));",
        f'    nombres("E4", || attention_gqa(&{_rust_tab(d4["q"])}, {d4["hq"]}, {d4["tq"]}, '
        f"&{_rust_tab(d4['k'])}, &{_rust_tab(d4['v'])}, {d4['hkv']}, {d4['tk']}, {d4['d']}));",
    ]
    for i, c in enumerate(ex["E5"]["cas"]):
        lignes.append(
            f'    nombres("E5.{i}", || Ok::<_, ()>(router(&{_rust_tab(c["s"])}, '
            f"&{_rust_tab(c['biais'])}, {c['groupes']}, {c['gardes']}, {c['k']}, "
            f"{rust_f32(c['echelle'])}).iter().flat_map(|&(e, p)| [e as f32, p]).collect()));"
        )
    lignes += [
        f'    nombres("E6", || bloc_mlp(&{_rust_tab(d6["x"])}, {d6["t"]}, {d6["d"]}, '
        f"&{_rust_tab(d6['gain'])}, &{_rust_tab(d6['gate'])}, &{_rust_tab(d6['up'])}, "
        f"&{_rust_tab(d6['down'])}, {d6['h']}));",
        "}",
    ]
    return "\n".join(lignes) + "\n"


def lire_sorties(texte: str) -> dict[str, Any]:
    """« E3 ok 1.5 -0.25 », « E5.0 erreur », « E6 panique » -> {tag: valeurs ou None}."""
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


def _routage_eleve(v: list[float] | None, k: int) -> list | None:
    """[e0, p0, e1, p1, …] rendu par l'élève -> [e0, e1, …, floor(1000·p0), …]."""
    if v is None or len(v) != 2 * k:
        return None
    experts, poids = v[0::2], v[1::2]
    if any(not math.isfinite(p) for p in poids):
        return [NON_FINI]
    if any(e != int(e) or e < 0 for e in experts):
        return None
    return [int(e) for e in experts] + [floor_milli(p) for p in poids]


def answers_from_outputs(gate: dict[str, Any], sorties: dict[str, Any]) -> dict[str, Any]:
    ex = {e["id"]: e["donnees"] for e in gate["exercices"]}
    out: dict[str, Any] = {}
    for k in ("E3", "E4", "E6"):
        v = sorties.get(k)
        out[k] = None if v is None else _reponse(v)
    parts = [_routage_eleve(sorties.get(f"E5.{i}"), c["k"]) for i, c in enumerate(ex["E5"]["cas"])]
    if any(p is None for p in parts):
        out["E5"] = None
    elif any(p == [NON_FINI] for p in parts):
        out["E5"] = [NON_FINI]
    else:
        out["E5"] = [x for p in parts for x in p]
    return out


# ------------------------------------------------------------------ porte


def generate(rng: random.Random) -> list[dict[str, Any]]:
    d1, d2, d3, d4, d5 = gen_e1(rng), gen_e2(rng), gen_e3(rng), gen_e4(rng), gen_e5(rng)
    d6, _cache, code6 = gen_e6(rng)
    anki = rng.sample(range(len(ANKI_POOL)), 4)
    fichier = "`exercises/S4b-2/porte/src/lib.rs`"
    reponses = "`exercises/S4b-2/reponses.toml`"
    c1, c2 = d1["config"], d2["config"]
    genre = "Qwen3 (QK-norm : un gain de head_dim pour q, un pour k, dans chaque bloc)"
    if not c1["qk_norm"]:
        genre = "Llama 3 (pas de QK-norm)"
    facteur, bas, haut, contexte = d3["reglages"]
    return [
        {
            "id": "E1",
            "type": "calcul",
            "etape": "Llama 3 et Qwen3 : paramètres et cache KV",
            "titre": "Compter un Llama ou un Qwen3",
            "enonce": (
                f"Un modèle d'architecture {genre} a vocab = {c1['vocab']}, d = {c1['d']}, "
                f"{c1['n_layer']} blocs, {c1['n_head']} têtes de requête de head_dim = "
                f"{c1['head_dim']}, {c1['n_kv']} têtes kv, hidden = {c1['hidden']} (SwiGLU), "
                f"tête de sortie {'liée aux plongements' if c1['liee'] else 'séparée'}. Aucune "
                "projection n'a de biais ; chaque bloc a deux RMSNorm (gain seul), plus une "
                "norme finale. Donne son nombre de paramètres, puis les octets du cache KV en "
                f"bf16 pour une séquence de {d1['tokens']} tokens (K et V, tous les blocs). "
                f"`E1 = [paramètres, octets_cache_kv]` dans {reponses}."
            ),
            "donnees": d1,
            "indices": [
                "Un bloc : q_proj d × têtes·head_dim, k_proj et v_proj d × kv·head_dim, o_proj têtes·head_dim × d ; puis gate, up, down : 3·d·hidden.",
                "Ajoute les deux RMSNorm du bloc (2d), la norme finale (d), les plongements (vocab·d) et la tête seulement si elle n'est pas liée. Vérifie sur SmolLM2-135M : 134 515 008 ; Qwen3-0.6B : 596 049 920.",
                "Cache : 2 (K et V) × blocs × têtes kv × head_dim × tokens × 2 octets ; les têtes de requête n'y sont pas.",
            ],
        },
        {
            "id": "E2",
            "type": "calcul",
            "etape": "MoE et MLA : ce qui travaille, ce qui reste en mémoire",
            "titre": "Compter un bloc de type DeepSeek-V3",
            "enonce": (
                f"Un bloc MoE de type DeepSeek-V3 a d = {c2['d']}, {c2['experts']} experts "
                f"routés en {c2['groupes']} groupes, {c2['partages']} expert(s) partagé(s), "
                f"{c2['k']} experts choisis par token ; chaque expert est un SwiGLU sans biais "
                f"de largeur {c2['hidden_expert']}. Le routeur est une matrice experts × d (son "
                "biais de correction ne compte pas). Son attention MLA a "
                f"{c2['n_head']} têtes, un latent kv de {c2['kv_rang']} nombres, des parties "
                f"de clé de {c2['nope']} (sans rotation) et {c2['rope']} (tournée, partagée par "
                f"les têtes), des valeurs de {c2['v']}. Donne : les paramètres du MLP du bloc "
                "(routeur et tous les experts), ceux qui travaillent pour un token (routeur "
                "entier, experts choisis et partagés), les nombres gardés par token dans le "
                "cache MLA du bloc, puis ceux d'une attention classique aux mêmes têtes (k et v "
                f"de chaque tête). `E2 = [paramètres, actifs, cache_mla, cache_mha]` dans "
                f"{reponses}."
            ),
            "donnees": d2,
            "indices": [
                "Un expert : gate, up et down, 3·d·largeur. Routeur : experts·d.",
                "Le routeur calcule le score de tous les experts : il compte en entier dans les actifs ; les experts routés non choisis, non.",
                "MLA garde le latent et la clé tournée partagée : kv_rang + rope par token et par bloc. Une attention classique garde, par tête, k (nope + rope) et v.",
            ],
        },
        {
            "id": "E3",
            "type": "code",
            "etape": "RoPE de Llama 3.1 : fréquences mises à l'échelle, rotation par moitiés",
            "titre": "rope_llama3",
            "enonce": (
                f"Dans {fichier}, écris `pub fn rope_llama3(x: &[f32], h: usize, t: usize, "
                "dim: usize, debut: usize, theta: f64, reglages: [f64; 4]) -> Result<Vec<f32>>` "
                "avec candle : x de forme [h, t, dim] rangé ligne par ligne, positions debut à "
                "debut + t − 1, rotation de Llama (la coordonnée i tourne avec i + dim/2), "
                "fréquences theta^(−2i/dim) mises à l'échelle comme Llama 3.1 avec reglages = "
                "[facteur, bas, haut, contexte d'origine]. La porte l'appelle avec theta = "
                f"{d3['theta']:.0f}, facteur = {facteur:.0f}, bas = {bas:.0f}, haut = "
                f"{haut:.0f}, contexte = {contexte:.0f}, sur un x caché, et compare "
                "floor(1000·y)."
            ),
            "donnees": d3,
            "indices": [
                "Longueur d'onde λ = 2π / f : gardée si λ < contexte / haut, divisée par facteur si λ > contexte / bas, sinon s = (contexte / λ − bas) / (haut − bas) et f' = (1 − s)·f / facteur + s·f.",
                "Calcule les angles (debut + p)·f' en f64, puis des tables cos et sin [t, dim/2] ; narrow coupe x en deux moitiés, cat les recolle.",
                "Avec un contexte de 64 ou 128 et dim = 8, une fréquence tombe dans la bande lissée : vérifie-la contre frequences_llama3 de rust/s4b-2-modeles.",
            ],
        },
        {
            "id": "E4",
            "type": "code",
            "etape": "Attention groupée (GQA) avec un cache : requêtes en fin de suite",
            "titre": "attention_gqa",
            "enonce": (
                f"Dans {fichier}, écris `pub fn attention_gqa(q: &[f32], hq: usize, tq: usize, "
                "k: &[f32], v: &[f32], hkv: usize, tk: usize, d: usize) -> Result<Vec<f32>>` "
                "avec candle : q [hq, tq, d], k et v [hkv, tk, d], rangés ligne par ligne. Les "
                "tq requêtes sont les dernières positions de la suite (la requête a est à la "
                "position tk − tq + a, comme après un cache KV) et voient les clés 0 à cette "
                "position ; la tête de requête i lit la tête kv i / (hq / hkv) ; échelle "
                "1/√d. Sortie [hq, tq, d]. La porte compare floor(1000·y)."
            ),
            "donnees": d4,
            "indices": [
                "Répète chaque tête kv hq / hkv fois à la suite : unsqueeze(1), broadcast_as((hkv, g, tk, d)), reshape((hq, tk, d)).",
                "Masque [tq, tk] : 1 si j ≤ tk − tq + a ; where_cond avec −∞, puis softmax sur la dernière dimension.",
                "Avec tq = tk, c'est l'attention causale de S4b-1 ; avec hkv = hq, celle de GPT-2.",
            ],
        },
        {
            "id": "E5",
            "type": "code",
            "etape": "Routeur de DeepSeek-V3 : groupes, biais, poids",
            "titre": "router",
            "enonce": (
                f"Dans {fichier}, écris `pub fn router(s: &[f32], biais: &[f32], groupes: "
                "usize, gardes: usize, k: usize, echelle: f64) -> Vec<(usize, f32)>` : s sont "
                "les scores (déjà passés par la sigmoïde), biais le biais de correction, qui "
                "sert seulement à choisir. Un groupe vaut la somme de ses deux meilleurs s + "
                "biais ; on garde les `gardes` meilleurs groupes, puis les k meilleurs experts "
                "permis selon s + biais. Poids : s / Σ s des choisis × echelle. Rends (expert, "
                "poids) du plus haut s + biais au plus bas. La porte l'appelle sur trois cas "
                "cachés (8, 12 et 16 experts) et compare les experts, puis floor(1000·poids)."
            ),
            "donnees": d5,
            "indices": [
                "Calcule ch = s + biais en f64 ; trie les groupes par la somme de leurs deux meilleurs ch.",
                "Les poids prennent s, pas ch : le biais équilibre la charge sans changer la contribution d'un expert.",
                "Le cas à 12 experts a des groupes de 4 : « meilleur seul », « deux meilleurs » et « somme de tous » n'y gardent pas le même groupe (ERR-0054).",
            ],
        },
        {
            "id": "E6",
            "type": "bug",
            "etape": "MLP de Llama en candle : RMSNorm, SwiGLU, résidu",
            "titre": "bloc_mlp à corriger",
            "enonce": (
                f"Copie cette fonction dans {fichier} (à la place du `todo!()`). Elle contient "
                "deux erreurs : une que le compilateur voit, une qu'il ne voit pas. Corrige les "
                "deux : `bloc_mlp` doit rendre x + down(silu(gate(z)) · up(z)), z = "
                "RMSNorm(x) × gain (epsilon 1e-5), x de forme [t, d], poids gate et up "
                "[h, d], down [d, h] (rangés comme nn.Linear), sortie [t, d] ligne par ligne. "
                "La porte l'appelle sur des données cachées et compare floor(1000·y)."
                "\n\n```rust\n" + code6 + "```"
            ),
            "donnees": {"code_bogue": code6, **d6},
            "indices": [
                "Lis l'erreur de cargo : sur quel type la méthode est-elle appelée ?",
                "Une fois compilé, compare avec commun::rms_norm et commun::swiglu de rust/s4b-2-modeles sur un petit x.",
                "RMSNorm : racine de la moyenne des carrés de chaque ligne (dernière dimension) ; SwiGLU : silu sur gate, puis produit avec up ; puis le résidu.",
            ],
        },
        {
            "id": "E7",
            "type": "expliquer",
            "etape": "Quatre architectures, un même code : pourquoi",
            "titre": "Explication notée",
            "enonce": (
                "Explique au tuteur (10 à 20 lignes), sur des exemples : ce que GPT-2, Llama 3, "
                "Qwen3 et le MoE de DeepSeek-V3 partagent dans rust/s4b-2-modeles (trait "
                "Modele, cache, attention groupée) et ce qui les sépare (normes, RoPE et sa mise "
                "à l'échelle, QK-norm, MLA, routeur) ; pourquoi les mêmes tenseurs dorés servent "
                "de juge ; pourquoi l'écart de SmolLM2 à transformers dépasse 1e-5 × max|logit| "
                "(ERR-0053, CAP-S4B-010) sans être une erreur ; ce que le cache KV change "
                "(CAP-S4B-011) et ce qu'il coûte en mémoire sur ta RTX 3050 6 Go. Grille /20 : "
                'exactitude 8, pourquoi 6, limites 4, clarté 2. Note ≥ 16 -> jeton `E7 = "..."`.'
            ),
            "donnees": {"sel_tuteur": new_salt(), "note_min": 16},
            "indices": [
                "CAP-S4B-010 : les écarts mesurés aux oracles sur les trois vrais modèles, et l'enquête bloc par bloc d'ERR-0053.",
                "CAP-S4B-011 : tokens par seconde avec et sans cache, octets du cache par token.",
                "La mesure sur GPU (feature cuda) est à faire chez toi : l'IA ne l'a ni compilée ni lancée.",
            ],
        },
        {
            "id": "E8",
            "type": "anki",
            "etape": "Révision J+1",
            "titre": "Cartes Anki J+1",
            "enonce": "Au moins un jour après le début de S4b-2, sans notes : `E8 = [r1, r2, r3, r4]`.",
            "donnees": {"cartes": [ANKI_POOL[i][0] for i in anki], "idx": anki},
            "indices": [
                "Révise companions/anki/S4b-2.csv.",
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

SKELETON = """//! Porte S4b-2 : ton code. Lance `uv run python porte.py check S4b-2` depuis la racine.
//! Garde les noms et les signatures : la porte compile un harnais qui les appelle.
#![allow(unused_imports)]

use candle_core::{D, DType, Device, Result, Tensor};

/// E3
pub fn rope_llama3(
    x: &[f32],
    h: usize,
    t: usize,
    dim: usize,
    debut: usize,
    theta: f64,
    reglages: [f64; 4],
) -> Result<Vec<f32>> {
    let _ = (x, h, t, dim, debut, theta, reglages);
    todo!()
}

/// E4
#[allow(clippy::too_many_arguments)]
pub fn attention_gqa(
    q: &[f32],
    hq: usize,
    tq: usize,
    k: &[f32],
    v: &[f32],
    hkv: usize,
    tk: usize,
    d: usize,
) -> Result<Vec<f32>> {
    let _ = (q, hq, tq, k, v, hkv, tk, d);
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
#[allow(clippy::too_many_arguments)]
pub fn bloc_mlp(
    x: &[f32],
    t: usize,
    d: usize,
    gain: &[f32],
    gate: &[f32],
    up: &[f32],
    down: &[f32],
    h: usize,
) -> Result<Vec<f32>> {
    let _ = (x, t, d, gain, gate, up, down, h);
    todo!()
}
"""

ANSWERS_TEMPLATE = """# Porte S4b-2 : réponses sans code.
# E1 = [0, 0]
# E2 = [0, 0, 0, 0]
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
        dest = ROOT / "build" / "porte" / "S4b-2"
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
