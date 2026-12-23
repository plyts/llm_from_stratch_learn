"""Porte du bloc S4a-4 (petit GPT-2 CPU en Rust : safetensors, calcul avant, cache KV, tirage).

Sa clé ouvre l'examen S4a. E1, E2 : calculer à la main (un en-tête safetensors octet par octet,
les comptes d'un GPT-2 : paramètres, cache KV, positions calculées), références Python vérifiées
contre la bibliothèque safetensors et contre transformers par tests/test_s4a_4_porte.py. E3 à E6 :
du Rust écrit par l'élève dans exercises/S4a-4/porte/src/lib.rs ; la porte compile un harnais
autour (portelib.rust), lui donne les données tirées et relit ses sorties.

E1, E2 et E5 sont en entiers : réponses exactes. E3 prend des multiples de 1/8 : produits et sommes
exacts en float32, quel que soit l'ordre. E4 et E6 passent par exp, des racines et des divisions :
floor(1000·x), tirages gardés à 0,05 d'un bord, comme S4a-3. E5 garde chaque tirage loin d'une
frontière de la somme cumulée. Chaque bug connu doit changer la réponse sur les données tirées
(leçon d'ERR-0014). Rien ne demande de GPU.
"""

from __future__ import annotations

import json
import math
import random
import tomllib
from pathlib import Path
from typing import Any

from ..core import ROOT, far_from_edge, floor_milli, new_salt, safe_call

TITRE = "S4a-4 Petit GPT-2 CPU en Rust : safetensors, calcul avant, cache KV, tirage"
PAQUET = "porte_s4a4"
NON_FINI = "non fini"

ANKI_POOL = [
    ("Nombre d'octets qui donnent la longueur de l'en-tête d'un safetensors ?", 8),
    ("Cette longueur est écrite en little-endian ou en big-endian ?", "little"),
    ("data_offsets compte depuis le début du fichier ou des données ?", "données"),
    ("Octets par élément d'un tenseur F16 ?", 2),
    (
        "Dans une couche Conv1D de GPT-2, la première dimension de W est l'entrée ou la sortie ?",
        "entrée",
    ),
    ("Forme de h.0.mlp.c_fc.weight dans GPT-2 124M : [768, ?]", 3072),
    ("Paramètres d'un bloc de GPT-2 de largeur d : 12·d² + ?·d", 13),
    ("Octets du cache KV par position pour GPT-2 124M en f32 ?", 73728),
    ("Positions calculées avec cache pour 12 tokens après une invite de 5 ?", 16),
    ("Racine de quel nombre divise les scores d'attention de GPT-2 124M ?", 64),
    ("Id de <|endoftext|> dans le vocabulaire de GPT-2 ?", 50256),
    ("Caractère de vocab.json pour l'octet de l'espace ?", "Ġ"),
    ("À logits égaux, argmax rend le plus petit ou le plus grand id ?", "petit"),
    ("Top-k = 1 revient à quel décodage ?", "glouton"),
]


def rust_f32(x: float) -> str:
    """Littéral Rust d'un multiple de 1/8 (exact en float32)."""
    r = repr(float(x))
    return r if any(c in r for c in ".en") else r + ".0"


def _rust_tab(xs) -> str:
    return "[" + ", ".join(rust_f32(x) for x in xs) + "]"


def _reponse(vals) -> list:
    if any(not math.isfinite(v) for v in vals):
        return [NON_FINI]
    return [floor_milli(v) for v in vals]


def _differe(ref, variantes) -> bool:
    return all(safe_call(fn) != ref for fn in variantes)


def _huitiemes(rng: random.Random, n: int, borne: int = 16) -> list[float]:
    return [rng.randint(-borne, borne) / 8 for _ in range(n)]


# ------------------------------------------------------------------ E1 : un en-tête à la main

TAILLE = {"F32": 4, "F16": 2}
E1_BUGS = ("grand_boutiste", "sans_8_octets", "depuis_le_fichier", "f16_sur_4_octets")


def entete_safetensors(tenseurs: list[tuple[str, str, list[int]]], ordre: list[int]) -> dict:
    """Un fichier safetensors sans les données : les 8 octets de longueur et l'en-tête JSON.

    `ordre` dit dans quel ordre les tenseurs se suivent dans les données. L'en-tête est complété
    d'espaces jusqu'à un multiple de 8 octets, comme le fait la bibliothèque safetensors.
    """
    decalages, pos = {}, 0
    for i in ordre:
        nom, dtype, forme = tenseurs[i]
        n = TAILLE[dtype] * math.prod(forme)
        decalages[nom] = [pos, pos + n]
        pos += n
    entete: dict[str, Any] = {"__metadata__": {"format": "pt"}}
    for nom, dtype, forme in tenseurs:
        entete[nom] = {"dtype": dtype, "shape": forme, "data_offsets": decalages[nom]}
    texte = json.dumps(entete, separators=(",", ":"))
    texte += " " * (-len(texte) % 8)
    n = len(texte.encode())
    return {
        "octets_longueur": " ".join(f"{b:02x}" for b in n.to_bytes(8, "little")),
        "entete": texte,
        "donnees": pos,
    }


def e1_answer(d: dict, *, bug: str = "") -> list[int]:
    octets = bytes.fromhex(d["octets_longueur"].replace(" ", ""))
    n = int.from_bytes(octets, "big" if bug == "grand_boutiste" else "little")
    entete = json.loads(d["entete"])
    debut = {"sans_8_octets": n, "depuis_le_fichier": 0}.get(bug, 8 + n)

    def octets_de(nom: str) -> int:
        t = entete[nom]
        taille = 4 if bug == "f16_sur_4_octets" else TAILLE[t["dtype"]]
        return taille * math.prod(t["shape"])

    x, y = entete[d["x"]], entete[d["y"]]
    total = sum(octets_de(k) for k in entete if k != "__metadata__")
    return [n, debut + x["data_offsets"][0], debut + y["data_offsets"][1], octets_de(d["f16"]),
            8 + n + total]  # fmt: skip


def gen_e1(rng: random.Random) -> dict:
    while True:
        c, ctx = rng.choice([8, 12, 16, 24]), rng.choice([16, 32, 64])
        tenseurs = [
            ("wpe.weight", "F32", [ctx, c]),
            ("h.0.ln_1.weight", "F16", [c]),
            ("h.0.attn.c_attn.weight", "F32", [c, 3 * c]),
            ("h.0.attn.c_attn.bias", "F32", [3 * c]),
        ]
        ordre = rng.sample(range(len(tenseurs)), len(tenseurs))
        d = entete_safetensors(tenseurs, ordre)
        noms = [t[0] for t in tenseurs]
        # x : un tenseur qui ne commence pas les données ; y : un autre
        d["x"] = rng.choice([noms[i] for i in ordre[1:]])
        d["y"] = rng.choice([n for n in noms if n != d["x"]])
        d["f16"] = "h.0.ln_1.weight"
        ref = e1_answer(d)
        if _differe(ref, [lambda b=b, d=d: e1_answer(d, bug=b) for b in E1_BUGS]):
            return d


# ------------------------------------------------------------------ E2 : les comptes d'un GPT-2

E2_BUGS = ("tete_separee", "masques_comptes", "sans_biais", "cache_sans_facteur_2",
           "dernier_token_en_cache", "sans_cache_un_pas_de_trop")  # fmt: skip


def comptes_gpt2(cfg: dict, *, bug: str = "") -> list[int]:
    """[paramètres, positions dans le cache, octets du cache en f32, positions calculées sans cache].

    Paramètres : wte, wpe, chaque bloc (deux LayerNorm, c_attn, c_proj, c_fc, c_proj du MLP), ln_f ;
    la tête réutilise wte ; les masques h.{i}.attn.bias ne sont pas des paramètres. Le cache après
    generate(invite de P tokens, N nouveaux) : le dernier token choisi ne repasse pas dans le modèle.
    """
    v, ctx, d, nl = cfg["vocab"], cfg["ctx"], cfg["d"], cfg["n_layer"]
    p, n = cfg["invite"], cfg["nouveaux"]
    biais = 3 * d + d + 4 * d + d  # c_attn, c_proj, c_fc, c_proj du MLP
    normes = 2 * 2 * d  # ln_1 et ln_2 : un poids et un biais de d nombres chacune
    par_bloc = 12 * d * d + (0 if bug == "sans_biais" else biais) + normes
    params = v * d + ctx * d + nl * par_bloc + 2 * d
    if bug == "tete_separee":
        params += v * d
    if bug == "masques_comptes":
        params += nl * ctx * ctx
    positions = p + n - (0 if bug == "dernier_token_en_cache" else 1)
    octets = (1 if bug == "cache_sans_facteur_2" else 2) * nl * d * 4 * positions
    pas = n + (1 if bug == "sans_cache_un_pas_de_trop" else 0)
    sans_cache = sum(p + s for s in range(pas))
    return [params, positions, octets, sans_cache]


def e2_answer(d: dict, **kw) -> list[int]:
    return comptes_gpt2(d, **kw)


def gen_e2(rng: random.Random) -> dict:
    while True:
        n_head = rng.choice([4, 8, 12, 16])
        d = {
            "vocab": rng.randint(1000, 60000),
            "ctx": rng.choice([256, 512, 1024, 2048]),
            "d": n_head * rng.choice([32, 64]),
            "n_head": n_head,
            "n_layer": rng.randint(2, 24),
            "invite": rng.randint(3, 30),
            "nouveaux": rng.randint(5, 40),
        }
        ref = e2_answer(d)
        if _differe(ref, [lambda b=b, d=d: e2_answer(d, bug=b) for b in E2_BUGS]):
            return d


# ------------------------------------------------------------------ E3 : Conv1D (x · W + b)

E3_BUGS = ("w_transposee", "sans_biais", "x_par_colonnes")


def ref_conv1d(d: dict, *, bug: str = "") -> list[float]:
    x, w, b = d["x"], d["w"], d["b"]
    t, n_in, n_out = d["t"], d["n_in"], len(d["b"])
    y = []
    for i in range(t):
        for j in range(n_out):
            s = 0.0 if bug == "sans_biais" else b[j]
            for k in range(n_in):
                xik = x[k * t + i] if bug == "x_par_colonnes" else x[i * n_in + k]
                wkj = w[j * n_in + k] if bug == "w_transposee" else w[k * n_out + j]
                s += xik * wkj
            y.append(s)
    return y


def e3_answer(d: dict, **kw) -> list:
    return _reponse(ref_conv1d(d, **kw))


def gen_e3(rng: random.Random) -> dict:
    while True:
        t, n_in, n_out = 3, rng.choice([4, 5]), rng.choice([6, 7])
        d = {
            "t": t,
            "n_in": n_in,
            "x": _huitiemes(rng, t * n_in),
            "w": _huitiemes(rng, n_in * n_out),
            "b": _huitiemes(rng, n_out),
        }
        ref = e3_answer(d)
        if _differe(ref, [lambda b=b, d=d: e3_answer(d, bug=b) for b in E3_BUGS]):
            return d


# ------------------------------------------------------------------ E4 : attention causale

E4_BUGS = ("sans_masque", "echelle_d", "sans_echelle", "tetes_melangees", "q_et_k_inverses")


def ref_attention(d: dict, *, bug: str = "") -> list[float]:
    qkv, t, dm, nh = d["qkv"], d["t"], d["d"], d["n_head"]
    hd = dm // nh
    q = [qkv[i * 3 * dm : i * 3 * dm + dm] for i in range(t)]
    k = [qkv[i * 3 * dm + dm : i * 3 * dm + 2 * dm] for i in range(t)]
    v = [qkv[i * 3 * dm + 2 * dm : (i + 1) * 3 * dm] for i in range(t)]
    if bug == "q_et_k_inverses":
        q, k = k, q
    echelle = {"echelle_d": 1 / math.sqrt(dm), "sans_echelle": 1.0}.get(bug, 1 / math.sqrt(hd))
    out = [0.0] * (t * dm)
    for h in range(nh):
        tr = slice(0, dm) if bug == "tetes_melangees" else slice(h * hd, (h + 1) * hd)
        for i in range(t):
            visibles = t if bug == "sans_masque" else i + 1
            s = [sum(a * b for a, b in zip(q[i][tr], k[j][tr], strict=True)) * echelle
                 for j in range(visibles)]  # fmt: skip
            m = max(s)
            e = [math.exp(x - m) for x in s]
            z = sum(e)
            for c in range(h * hd, (h + 1) * hd):
                out[i * dm + c] = sum(e[j] / z * v[j][c] for j in range(visibles))
    return out


def e4_answer(d: dict, **kw) -> list:
    return _reponse(ref_attention(d, **kw))


def gen_e4(rng: random.Random) -> dict:
    while True:
        t, dm = 4, 6
        d = {"t": t, "d": dm, "n_head": rng.choice([2, 3]), "qkv": _huitiemes(rng, t * 3 * dm)}
        sortie = ref_attention(d)
        # la ligne 0 ne voit qu'elle-même : softmax d'un seul score = 1, elle vaut v₀ exactement,
        # en f32 aussi ; les autres passent par exp et des divisions, d'où la marge
        assert sortie[:dm] == d["qkv"][2 * dm : 3 * dm]
        if not all(far_from_edge(x, 0.05) for x in sortie[dm:]):
            continue
        ref = e4_answer(d)
        if _differe(ref, [lambda b=b, d=d: e4_answer(d, bug=b) for b in E4_BUGS]):
            return d


# ------------------------------------------------------------------ E5 : la règle de tirage

E5_BUGS = ("egalite_grand_id", "top_k_ignore", "temperature_multipliee", "temperature_ignoree",
           "toujours_argmax")  # fmt: skip


def ref_sample(c: dict, *, bug: str = "", marges: list | None = None) -> int:
    """Ids triés par logit décroissant (à égalité, le plus petit d'abord), top_k premiers gardés ;
    poids exp((logit − max) / T) en f64 ; cible u × somme ; premier id dont la somme cumulée dépasse
    la cible. `marges` reçoit l'écart relatif de la cible à la frontière la plus proche."""
    lg, t, k, u = c["logits"], c["t"], c["k"], c["u"]
    # clé croissante : logit décroissant, puis id croissant (le bug inverse l'ordre des ex aequo)
    signe = -1 if bug == "egalite_grand_id" else 1
    ordre = sorted(range(len(lg)), key=lambda i: (-lg[i], signe * i))
    if bug == "toujours_argmax":
        return ordre[0]
    if bug != "top_k_ignore":
        ordre = ordre[:k]
    m = lg[ordre[0]]
    t_eff = {"temperature_multipliee": 1 / t, "temperature_ignoree": 1.0}.get(bug, t)
    w = [math.exp((lg[i] - m) / t_eff) for i in ordre]
    total = sum(w)
    cible, cumul = u * total, 0.0
    choix = None
    for i, wi in zip(ordre, w, strict=True):
        cumul += wi
        if marges is not None:
            marges.append(abs(cible - cumul) / total)
        if choix is None and cible < cumul:
            choix = i
    return ordre[-1] if choix is None else choix


def e5_answer(d: dict, **kw) -> list[int]:
    return [ref_sample(c, **kw) for c in d["cas"]]


def gen_e5(rng: random.Random) -> dict:
    while True:
        cas = []
        for _ in range(6):
            n = rng.randint(6, 9)
            lg = [rng.randint(-12, 12) / 8 for _ in range(n)]
            for _ in range(2):  # des ex aequo, parfois au sommet
                lg[rng.randrange(n)] = lg[rng.randrange(n)]
            cas.append(
                {
                    "logits": lg,
                    "t": rng.choice([0.5, 0.75, 1.25, 2.0]),
                    "k": rng.randint(2, n - 2),
                    "u": rng.randint(1, 999) / 1000,
                }
            )
        d = {"cas": cas}
        marges: list[float] = []
        for c in cas:
            ref_sample(c, marges=marges)
        if min(marges) < 1e-4:
            continue
        ref = e5_answer(d)
        if _differe(ref, [lambda b=b, d=d: e5_answer(d, bug=b) for b in E5_BUGS]):
            return d


# ------------------------------------------------------------------ E6 : bug à corriger

LN_CORRECT = """pub fn layer_norm(x: &[f32], w: &[f32], b: &[f32]) -> Vec<f32> {
    let d = w.len();
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks_exact(d) {
        let mean = row.iter().sum::<f32>() / d as f32;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
        let inv = 1.0 / (var + 1e-5).sqrt();
        for i in 0..d {
            out.push((row[i] - mean) * inv * w[i] + b[i]);
        }
    }
    out
}
"""
# l'erreur que le compilateur voit : un Vec non mutable dans lequel on pousse (E0596)
LN_VISIBLE = (
    "    let mut out = Vec::with_capacity(x.len());",
    "    let out = Vec::with_capacity(x.len());",
)
LN_CACHES = {
    "variance_non_biaisee": (
        ".sum::<f32>() / d as f32;\n        let inv",
        ".sum::<f32>() / (d - 1) as f32;\n        let inv",
    ),
    "epsilon_hors_de_la_racine": (
        "let inv = 1.0 / (var + 1e-5).sqrt();",
        "let inv = 1.0 / (var.sqrt() + 1e-5);",
    ),
    "variance_non_centree": ("map(|v| (v - mean) * (v - mean))", "map(|v| v * v)"),
    "biais_oublie": ("(row[i] - mean) * inv * w[i] + b[i]", "(row[i] - mean) * inv * w[i]"),
}


def ref_layer_norm(d: dict, *, bug: str = "") -> list[float]:
    x, w, b = d["x"], d["w"], d["b"]
    n = len(w)
    out = []
    for r in range(len(x) // n):
        row = x[r * n : (r + 1) * n]
        mean = sum(row) / n
        if bug == "variance_non_centree":
            var = sum(v * v for v in row) / n
        else:
            var = sum((v - mean) ** 2 for v in row) / (
                n - 1 if bug == "variance_non_biaisee" else n
            )
        if bug == "epsilon_hors_de_la_racine":
            inv = 1 / (math.sqrt(var) + 1e-5)
        else:
            inv = 1 / math.sqrt(var + 1e-5)
        biais = [0.0] * n if bug == "biais_oublie" else b
        out += [(row[i] - mean) * inv * w[i] + biais[i] for i in range(n)]
    return out


def e6_answer(d: dict, **kw) -> list:
    return _reponse(ref_layer_norm(d, **kw))


def gen_e6(rng: random.Random) -> tuple[dict, str, str]:
    while True:
        n = 4  # moyenne de multiples de 1/64 divisée par 4 : exacte en f32
        # une ligne étalée, puis une ligne presque constante (multiples de 1/64 autour d'une
        # valeur) : là, epsilon pèse autant que la variance
        base = rng.randint(-16, 16) / 8
        presque = [base + rng.randint(-2, 2) / 64 for _ in range(n)]
        if len(set(presque)) < 2:
            continue
        d = {
            "x": _huitiemes(rng, n) + presque,
            "w": _huitiemes(rng, n),
            "b": _huitiemes(rng, n),
        }
        if not all(far_from_edge(v, 0.05) and abs(v) < 50 for v in ref_layer_norm(d)):
            continue
        ref = e6_answer(d)
        if _differe(ref, [lambda b=b, d=d: e6_answer(d, bug=b) for b in LN_CACHES]):
            cache = rng.choice(sorted(LN_CACHES))
            code = LN_CORRECT.replace(*LN_VISIBLE).replace(*LN_CACHES[cache])
            return d, cache, code


# ------------------------------------------------------------------ harnais Rust


def harnais(gate: dict[str, Any]) -> str:
    """Programme Rust qui appelle les fonctions de l'élève sur les données tirées."""
    ex = {e["id"]: e["donnees"] for e in gate["exercices"]}
    d3, d4, d5, d6 = ex["E3"], ex["E4"], ex["E5"], ex["E6"]
    lignes = [
        "// Généré par portelib (porte S4a-4) : ne pas modifier, il est réécrit à chaque check.",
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
        f'    nombres("E3", || conv1d(&{_rust_tab(d3["x"])}, &{_rust_tab(d3["w"])}, '
        f"&{_rust_tab(d3['b'])}, {d3['n_in']}));",
        f'    nombres("E4", || causal_attention(&{_rust_tab(d4["qkv"])}, {d4["t"]}, {d4["d"]}, '
        f"{d4['n_head']}));",
    ]
    for i, c in enumerate(d5["cas"]):
        lignes.append(
            f'    nombres("E5.{i}", || vec![sample(&{_rust_tab(c["logits"])}, {c["t"]!r}, '
            f"{c['k']}, {c['u']!r}) as f32]);"
        )
    lignes += [
        f'    nombres("E6", || layer_norm(&{_rust_tab(d6["x"])}, &{_rust_tab(d6["w"])}, '
        f"&{_rust_tab(d6['b'])}));",
        "}",
    ]
    return "\n".join(lignes) + "\n"


def lire_sorties(texte: str) -> dict[str, Any]:
    """« E3 ok 1.5 -2.0 », « E6 panique » -> {tag: valeurs ou None}."""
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
    out: dict[str, Any] = {}
    for k in ("E3", "E4", "E6"):
        v = sorties.get(k)
        out[k] = None if v is None else _reponse(v)
    vs = [sorties.get(f"E5.{i}") for i in range(len(ex["E5"]["cas"]))]
    out["E5"] = None if any(v is None for v in vs) else [int(v[0]) for v in vs]
    return out


# ------------------------------------------------------------------ porte


def _cas_texte(c: dict) -> str:
    return f"logits {c['logits']}, température {c['t']}, top-k {c['k']}, u = {c['u']}"


def generate(rng: random.Random) -> list[dict[str, Any]]:
    d1, d2, d3, d4, d5 = gen_e1(rng), gen_e2(rng), gen_e3(rng), gen_e4(rng), gen_e5(rng)
    d6, _cache, code6 = gen_e6(rng)
    anki = rng.sample(range(len(ANKI_POOL)), 4)
    fichier = "`exercises/S4a-4/porte/src/lib.rs`"
    reponses = "`exercises/S4a-4/reponses.toml`"
    cfg = ", ".join(f"{k} = {d2[k]}" for k in ("vocab", "ctx", "d", "n_head", "n_layer"))
    cas5 = "\n".join(f"{j + 1}. {_cas_texte(c)}" for j, c in enumerate(d5["cas"]))
    return [
        {
            "id": "E1",
            "type": "calcul",
            "etape": "Le format safetensors, octet par octet",
            "titre": "Un en-tête lu à la main",
            "enonce": (
                "Début d'un fichier safetensors. Ses 8 premiers octets, en hexadécimal :\n\n"
                f"```text\n{d1['octets_longueur']}\n```\n\npuis l'en-tête JSON (les espaces de fin "
                f"en font partie) :\n\n```json\n{d1['entete']}\n```\n\nSans exécuter de code, "
                f"donne : la longueur n de l'en-tête ; la position dans le fichier (en octets, "
                f"depuis le premier octet du fichier) du premier octet de `{d1['x']}` ; la "
                f"position juste après le dernier octet de `{d1['y']}` ; le nombre d'octets de "
                f"`{d1['f16']}` ; la taille du fichier entier. "
                f"`E1 = [n, debut, fin, octets, taille]` dans {reponses}. Vérifie ensuite avec ton "
                "lecteur ou la bibliothèque Python safetensors sur un fichier que tu écris."
            ),
            "donnees": d1,
            "indices": [
                "Les 8 octets sont un entier non signé little-endian : l'octet de poids faible vient en premier.",
                "data_offsets compte depuis le début des données, qui commencent après les 8 octets et les n octets d'en-tête.",
                "F16 : 2 octets par élément, F32 : 4. La taille du fichier : 8 + n + toutes les données.",
            ],
        },
        {
            "id": "E2",
            "type": "calcul",
            "etape": "Ce que coûte un GPT-2 : paramètres, cache KV, calculs",
            "titre": "Les comptes d'un GPT-2",
            "enonce": (
                f"Un GPT-2 au format d'OpenAI : {cfg} (la tête réutilise wte). On génère "
                f"{d2['nouveaux']} tokens après une invite de {d2['invite']} tokens, comme "
                "`generate` de S4a-4 (le dernier token choisi ne repasse pas dans le modèle). "
                "Donne : le nombre de paramètres (les masques `h.{i}.attn.bias` n'en sont pas) ; "
                "le nombre de positions dans le cache KV à la fin ; la taille du cache en octets, "
                "en f32 ; le nombre de positions calculées si l'on refait tout le calcul avant à "
                "chaque pas, sans cache. "
                f"`E2 = [parametres, positions, octets, positions_sans_cache]` dans {reponses}."
            ),
            "donnees": d2,
            "indices": [
                "Un bloc : deux LayerNorm (2d chacune), c_attn d·3d + 3d, c_proj d² + d, c_fc d·4d + 4d, c_proj du MLP 4d·d + d.",
                "Le cache garde k ET v, pour chaque bloc, chaque position, d nombres de 4 octets.",
                "Sans cache, le pas s (à partir de 0) refait les invite + s positions déjà là.",
            ],
        },
        {
            "id": "E3",
            "type": "code",
            "etape": "Une couche Conv1D, au rangement du fichier",
            "titre": "conv1d",
            "enonce": (
                f"Dans {fichier}, écris `pub fn conv1d(x: &[f32], w: &[f32], b: &[f32], n_in: "
                "usize) -> Vec<f32>` : y = x · W + b pour x de forme [t, n_in], W rangée comme "
                "dans le fichier de GPT-2, de forme (n_in, n_out), et b de longueur n_out ; tout "
                "est contigu, ligne par ligne. La porte l'appelle sur des matrices cachées non "
                "carrées."
            ),
            "donnees": d3,
            "indices": [
                "n_out = b.len() ; t = x.len() / n_in.",
                "y[i][j] = b[j] + Σₖ x[i][k] · W[k][j], et W[k][j] est en k·n_out + j : pas de transposition.",
                "Pour lire W dans l'ordre de la mémoire : pour chaque k, ajoute x[i][k] fois la ligne k de W.",
            ],
        },
        {
            "id": "E4",
            "type": "code",
            "etape": "Attention causale à plusieurs têtes",
            "titre": "causal_attention",
            "enonce": (
                f"Dans {fichier}, écris `pub fn causal_attention(qkv: &[f32], t: usize, d: usize, "
                "n_head: usize) -> Vec<f32>` : qkv est la sortie de c_attn, de forme [t, 3d] (q, "
                "puis k, puis v sur chaque ligne). Rends l'attention causale à n_head têtes, de "
                "forme [t, d], avant la projection c_proj, en float32. La porte compare "
                "floor(1000·x)."
            ),
            "donnees": d4,
            "indices": [
                "La tête h prend les colonnes h·hd à (h+1)·hd de q, k et v, avec hd = d / n_head.",
                "Scores divisés par √hd, pas par √d ; la position i ne voit que les positions 0 à i.",
                "Softmax de chaque ligne de scores (retire le maximum), puis somme pondérée des v.",
            ],
        },
        {
            "id": "E5",
            "type": "code",
            "etape": "Tirer le token suivant : température et top-k",
            "titre": "sample",
            "enonce": (
                f"Dans {fichier}, écris `pub fn sample(logits: &[f32], temperature: f64, top_k: "
                "usize, u: f64) -> usize`, la règle du `Sampler` de S4a-4 avec u donné : ids "
                "triés par logit décroissant (à égalité, le plus petit id d'abord), les top_k "
                "premiers gardés ; poids exp((logit − max) / température) en f64 ; on rend le "
                "premier id, dans cet ordre, dont la somme cumulée des poids dépasse u × la somme. "
                "La porte l'appelle sur six cas cachés, du genre de ceux-ci :\n\n" + cas5
            ),
            "donnees": d5,
            "indices": [
                "Trie des indices, pas des logits : sort_by avec total_cmp, puis then(a.cmp(&b)) pour les ex aequo.",
                "Diviser par la température : T < 1 creuse les écarts, T > 1 les aplatit.",
                "Les poids n'ont pas besoin d'être normalisés : compare u × somme à la somme cumulée.",
            ],
        },
        {
            "id": "E6",
            "type": "bug",
            "etape": "Le compilateur comme relecteur, et ce qu'il ne voit pas",
            "titre": "layer_norm à corriger",
            "enonce": (
                f"Copie cette fonction dans {fichier} (à la place du `todo!()`). Elle doit "
                "calculer la LayerNorm de GPT-2 sur chaque ligne de x : (x − moyenne) / "
                "√(variance + 1e-5) · w + b, la variance divisée par d. Elle contient deux "
                "erreurs : une que le compilateur voit, une qu'il ne voit pas. Corrige les deux. "
                "La porte l'appelle sur des données cachées, dont une ligne presque constante."
                "\n\n```rust\n" + code6 + "```"
            ),
            "donnees": {"code_bogue": code6, **d6},
            "indices": [
                "Lis l'erreur de cargo : dans quoi pousse-t-on sans l'avoir déclaré mutable ?",
                "Une fois compilé, compare à torch.nn.functional.layer_norm sur une ligne presque constante : c'est là qu'epsilon compte.",
                "Variance biaisée (divisée par d), centrée sur la moyenne ; epsilon sous la racine ; le biais b à la fin.",
            ],
        },
        {
            "id": "E7",
            "type": "expliquer",
            "etape": "Du fichier au texte : pourquoi",
            "titre": "Explication notée",
            "enonce": (
                "Explique au tuteur (10 à 20 lignes), sur le vrai GPT-2 124M : comment le lecteur "
                "safetensors trouve un tenseur sans charger tout le fichier ; pourquoi les "
                "couches Conv1D se lisent sans transposer ; d'où viennent les 124 439 808 "
                "paramètres et pourquoi les masques n'en sont pas ; ce que garde le cache KV, ce "
                "qu'il économise et ce qu'il coûte en mémoire ; pourquoi la même graine redonne "
                "le même texte, et ce que montrent les comparaisons à PyTorch et à tiktoken. "
                "Grille /20 : exactitude 8, pourquoi 6, limites 4, clarté 2. "
                'Note ≥ 16 -> jeton `E7 = "..."`.'
            ),
            "donnees": {"sel_tuteur": new_salt(), "note_min": 16},
            "indices": [
                "CAP-S4A-017 : l'en-tête, la mémoire, les positions calculées avec et sans cache.",
                "tests/test_s4a_4_poids.py : écart aux logits de PyTorch, suites gloutonnes, 50 257 tokens.",
                "Le cache n'enlève pas l'attention sur toutes les positions passées : il évite de refaire k et v.",
            ],
        },
        {
            "id": "E8",
            "type": "anki",
            "etape": "Révision J+1",
            "titre": "Cartes Anki J+1",
            "enonce": "Au moins un jour après le début de S4a-4, sans notes : `E8 = [r1, r2, r3, r4]`.",
            "donnees": {"cartes": [ANKI_POOL[i][0] for i in anki], "idx": anki},
            "indices": [
                "Révise companions/anki/S4a-4.csv.",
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

SKELETON = """//! Porte S4a-4 : ton code. Lance `uv run python porte.py check S4a-4` depuis la racine.
//! Garde les noms et les signatures : la porte compile un harnais qui les appelle.

/// E3
pub fn conv1d(x: &[f32], w: &[f32], b: &[f32], n_in: usize) -> Vec<f32> {
    let _ = (x, w, b, n_in);
    todo!()
}

/// E4
pub fn causal_attention(qkv: &[f32], t: usize, d: usize, n_head: usize) -> Vec<f32> {
    let _ = (qkv, t, d, n_head);
    todo!()
}

/// E5
pub fn sample(logits: &[f32], temperature: f64, top_k: usize, u: f64) -> usize {
    let _ = (logits, temperature, top_k, u);
    todo!()
}

/// E6 : remplace cette fonction par celle de l'énoncé, puis corrige-la.
pub fn layer_norm(x: &[f32], w: &[f32], b: &[f32]) -> Vec<f32> {
    let _ = (x, w, b);
    todo!()
}
"""

ANSWERS_TEMPLATE = """# Porte S4a-4 : réponses sans code.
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
        dest = ROOT / "build" / "porte" / "S4a-4"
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
