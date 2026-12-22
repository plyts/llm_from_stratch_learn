"""Porte du bloc S3-7 (GLM-4.5 et Kimi K2 : comptes et fichier, RoPE partiel, attention GLM,
routeur à un groupe, YaRN de MLA, FP8 e4m3 par blocs).

Sa clé ouvre S3-8. Réponses entières quand c'est possible ; valeurs réelles comparées par
floor(1000·x), tirages gardés seulement loin des bords (marge 0,02) ; chaque bug connu doit changer
la réponse sur les données tirées (leçon d'ERR-0014). Aucun exercice ne demande de vrais poids.
"""

from __future__ import annotations

import math
import random
import tomllib
from pathlib import Path
from typing import Any

import torch

from ..core import far_from_edge, floor_milli, load_student_module, new_salt, safe_call

TITRE = "S3-7 GLM-4.5 et Kimi K2 : RoPE partiel, routeur à un groupe, YaRN de MLA, FP8"

ANKI_POOL = [
    ("Experts routés par bloc MoE dans GLM-4.5-Air ?", 128),
    ("Experts routés par bloc MoE dans Kimi K2 ?", 384),
    ("Experts choisis par jeton dans Kimi K2 ?", 8),
    ("Têtes d'attention de Kimi K2 ?", 64),
    ("Coordonnées qui tournent dans une tête de 128 de GLM-4.5 ?", 64),
    ("Blocs denses au début de Kimi K2 ?", 1),
    ("n_group de GLM-4.5 et de Kimi K2 ?", 1),
    ("Facteur YaRN de Kimi K2 ?", 32),
    ("Côté d'un bloc d'échelle FP8 dans le fichier de Kimi K2, en poids ?", 128),
    ("Plus grande valeur finie du format e4m3fn ?", 448),
    ("Paramètres de Kimi K2, en milliards (arrondi à l'unité) ?", 1026),
    ("Paramètres actifs par jeton de GLM-4.5-Air, en millions (arrondi à l'unité) ?", 12803),
    ("GLM-4.5-Air a-t-il la QK-norm ? (oui/non)", "non"),
]


def _far(vals: list[float]) -> bool:
    return all(math.isfinite(v) and far_from_edge(v) for v in vals)


def _bugs_all_differ(ref, variants) -> bool:
    return all(safe_call(fn) != ref for fn in variants)


def _milli(t) -> list[int]:
    return [floor_milli(float(v)) for v in torch.as_tensor(t).reshape(-1)]


# ------------------------------------------------------------------ E1 : comptes et fichier


def model_answer(e: dict) -> list[int]:
    """[paramètres, actifs par jeton, nombres du fichier] d'un modèle de type GLM-4.5."""
    V, C, L, h, kv, hd, F, Fm, E, k, dense = (
        e[x] for x in ("V", "C", "L", "h", "kv", "hd", "F", "Fm", "E", "k", "dense")
    )
    attn = 2 * C * h * hd + 2 * C * kv * hd + h * hd + 2 * kv * hd + (2 * hd if e["qk_norm"] else 0)
    moe = E * 3 * C * Fm + 3 * C * Fm + E * C
    total = 2 * V * C + C + L * (attn + 2 * C) + dense * 3 * C * F + (L - dense) * moe
    active = total - V * C - (L - dense) * (E - k) * 3 * C * Fm
    mtp = attn + 2 * C + moe + E + 2 * V * C + 2 * C * C + 3 * C
    return [total, active, total + (L - dense) * E + mtp]


# ------------------------------------------------------------------ E2 : RoPE partiel


def ref_partial_rope(x, rotary_dim, theta, *, bug: str = "") -> torch.Tensor:
    """x (T, d) : une tête aux positions 0 .. T − 1. Les rotary_dim premières coordonnées tournent
    (convention « moitiés » : la coordonnée i avec i + rotary_dim/2, angle t · θ^(−2i/rotary_dim)) ;
    les suivantes ne bougent pas."""
    T, d = x.shape
    rd = d if bug == "fin_tourne" else rotary_dim
    denom = d if bug == "frequences_sur_d" else rd
    inv = theta ** (-torch.arange(0, rd, 2, dtype=torch.float64) / denom)
    ang = torch.arange(T, dtype=torch.float64)[:, None] * inv[None, :]
    cos, sin = ang.cos(), ang.sin()
    if bug == "sens_inverse":
        sin = -sin
    out = x.clone()
    if bug == "paires_voisines":
        a, b = x[:, 0:rd:2], x[:, 1:rd:2]
        out[:, 0:rd:2], out[:, 1:rd:2] = a * cos - b * sin, b * cos + a * sin
    else:
        a, b = x[:, : rd // 2], x[:, rd // 2 : rd]
        out[:, : rd // 2], out[:, rd // 2 : rd] = a * cos - b * sin, b * cos + a * sin
    return out


ROPE_BUGS = ["fin_tourne", "frequences_sur_d", "sens_inverse", "paires_voisines"]


def rope_tensor(d: dict) -> torch.Tensor:
    g = torch.Generator().manual_seed(d["seed"])
    return torch.randn(d["T"], d["d"], generator=g, dtype=torch.float64) * 1.5


def run_rope(fn, d: dict) -> list[int]:
    with torch.no_grad():
        out = torch.as_tensor(fn(rope_tensor(d), d["rotary_dim"], d["theta"]))
    if tuple(out.shape) != (d["T"], d["d"]):
        raise ValueError("forme attendue : (T, d)")
    return _milli(out)


# ------------------------------------------------------------------ E3 : attention GLM


def _rms(z, g, eps):
    return z / torch.sqrt((z * z).mean(-1, keepdim=True) + eps) * g


def ref_glm_attention(q, k, v, gq, gk, rotary_dim, theta, eps, *, bug: str = ""):
    """q (h, T, d), k et v (kv, T, d), gq et gk (d,) ; QK-norm par tête PUIS RoPE partiel ; la
    tête i lit la tête kv i // (h / kv) ; scores × d^(−1/2), causal ; sortie (h, T, d)."""
    h, T, d = q.shape
    kv = k.shape[0]

    def rope(z):
        return torch.stack([ref_partial_rope(z[i], rotary_dim, theta) for i in range(z.shape[0])])

    if bug == "norme_apres_rope":
        q, k = _rms(rope(q), gq, eps), _rms(rope(k), gk, eps)
    elif bug == "sans_qk_norm":
        q, k = rope(q), rope(k)
    else:
        q, k = rope(_rms(q, gq, eps)), rope(_rms(k, gk, eps))
    scale = (rotary_dim if bug == "echelle_rotary_dim" else d) ** -0.5
    out = torch.empty(h, T, d, dtype=torch.float64)
    mask = torch.ones(T, T, dtype=torch.bool).tril()
    for i in range(h):
        j = i % kv if bug == "kv_entrelacees" else i // (h // kv)
        sc = (q[i] @ k[j].T * scale).masked_fill(~mask, float("-inf"))
        out[i] = sc.softmax(-1) @ v[j]
    return out


ATTN_BUGS = ["norme_apres_rope", "sans_qk_norm", "echelle_rotary_dim", "kv_entrelacees"]


def attn_tensors(d: dict) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(d["seed"])
    h, kv, T, hd = d["h"], d["kv"], d["T"], d["d"]
    return (
        torch.randn(h, T, hd, generator=g, dtype=torch.float64) * 1.5,
        torch.randn(kv, T, hd, generator=g, dtype=torch.float64) * 1.5,
        torch.randn(kv, T, hd, generator=g, dtype=torch.float64),
        1 + torch.rand(hd, generator=g, dtype=torch.float64),
        1 + torch.rand(hd, generator=g, dtype=torch.float64),
    )


def run_attn(fn, d: dict) -> list[int]:
    ts = attn_tensors(d)
    with torch.no_grad():
        out = torch.as_tensor(fn(*(t.clone() for t in ts), d["rotary_dim"], d["theta"], d["eps"]))
    if tuple(out.shape) != (d["h"], d["T"], d["d"]):
        raise ValueError("forme attendue : (h, T, d)")
    return _milli(out)


# ------------------------------------------------------------------ E4 : routeur à un groupe


def ref_route(logits, bias, k, scaling, *, bug: str = ""):
    """logits (N, E), bias (E,) -> idx (N, k) par score biaisé décroissant, w (N, k) : sigmoïdes
    SANS biais des experts choisis, renormalisées, × scaling."""
    s = logits.softmax(-1) if bug == "softmax" else logits.sigmoid()
    choice = s if bug == "choix_sans_biais" else s + bias
    idx = choice.topk(k, dim=-1).indices
    w = (s + bias if bug == "poids_avec_biais" else s).gather(1, idx)
    w = w / w.sum(-1, keepdim=True)
    return idx, w if bug == "sans_echelle" else w * scaling


ROUTE_BUGS = ["softmax", "choix_sans_biais", "poids_avec_biais", "sans_echelle"]


def route_tensors(d: dict) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(d["seed"])
    logits = torch.randn(d["N"], d["E"], generator=g, dtype=torch.float64) * 1.5
    bias = torch.rand(d["E"], generator=g, dtype=torch.float64) * 0.6 - 0.3
    return logits, bias


def run_route(fn, d: dict) -> list[int]:
    lg, b = route_tensors(d)
    idx, w = fn(lg.clone(), b.clone(), d["k"], d["scaling"])
    idx, w = torch.as_tensor(idx), torch.as_tensor(w)
    if tuple(idx.shape) != (d["N"], d["k"]) or tuple(w.shape) != (d["N"], d["k"]):
        raise ValueError("formes attendues : (N, k)")
    return [int(i) for i in idx.reshape(-1)] + _milli(w)


# ------------------------------------------------------------------ E5 : YaRN de MLA


def _mscale(factor, m):
    return 1.0 if factor <= 1 else 0.1 * m * math.log(factor) + 1


def ref_mla_yarn(
    dim, theta, factor, orig, beta_fast, beta_slow, mscale, mscale_all, qk_dim, *, bug=""
):
    """(inv (dim/2,) float64, facteur de cos et sin, échelle du softmax), comme transformers pour
    DeepSeek-V3 et Kimi K2 : bornes floor / ceil (troncature), facteur = mscale(f, m) /
    mscale(f, m_all), échelle = qk_dim^(−1/2) · mscale(f, m_all)²."""
    pos = theta ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim)
    keep_f, div_f = 1 / pos, 1 / (factor * pos)

    def cdim(rot):
        return dim * math.log(orig / (rot * 2 * math.pi)) / (2 * math.log(theta))

    lo, hi = cdim(beta_fast), cdim(beta_slow)
    if bug != "sans_troncature":
        lo, hi = math.floor(lo), math.ceil(hi)
    lo, hi = max(lo, 0), min(hi, dim - 1)
    if lo == hi:
        hi += 0.001
    ramp = ((torch.arange(dim // 2, dtype=torch.float64) - lo) / (hi - lo)).clamp(0, 1)
    keep = ramp if bug == "rampe_inversee" else 1 - ramp
    inv = div_f * (1 - keep) + keep_f * keep
    af = (
        _mscale(factor, mscale)
        if bug == "af_mscale"
        else _mscale(factor, mscale) / _mscale(factor, mscale_all)
    )
    ms = _mscale(factor, mscale_all)
    scale = qk_dim**-0.5 * (ms if bug == "mscale_pas_au_carre" else ms * ms)
    return inv, af, scale


YARN_BUGS = ["sans_troncature", "rampe_inversee", "af_mscale", "mscale_pas_au_carre"]
YARN_ARGS = (
    "dim",
    "theta",
    "factor",
    "orig",
    "beta_fast",
    "beta_slow",
    "mscale",
    "mscale_all",
    "qk_dim",
)


def run_yarn(fn, d: dict) -> list[int]:
    inv, af, scale = fn(*(d[a] for a in YARN_ARGS))
    inv = torch.as_tensor(inv, dtype=torch.float64).reshape(-1)
    if inv.numel() != d["dim"] // 2:
        raise ValueError("dim/2 fréquences attendues")
    return [floor_milli(2 * math.pi / float(f)) for f in inv] + [
        floor_milli(float(af)),
        floor_milli(1 / float(scale)),
    ]


# ------------------------------------------------------------------ E6 : FP8 par blocs

E4M3_MAX = 448.0


def ref_fp8(w, block, *, bug: str = ""):
    """w (R, K) float64 -> (q (R, K) : valeurs des codes e4m3, s (ceil(R/b), ceil(K/b))) avec
    s = max |w| du bloc / 448 et q = w / s arrondi au plus proche e4m3."""
    R, K = w.shape
    nr, nc = math.ceil(R / block), math.ceil(K / block)
    top = 240.0 if bug == "echelle_240" else E4M3_MAX
    a = w if bug == "sans_abs" else w.abs()
    s = torch.empty(nr, nc, dtype=torch.float64)
    for i in range(nr):
        for j in range(nc):
            blk = a[i * block : (i + 1) * block, j * block : (j + 1) * block]
            if bug == "lignes_seulement":
                blk = a[i * block : (i + 1) * block, :]
            s[i, j] = (a.max() if bug == "bloc_unique" else blk.max()) / top
    full = s.repeat_interleave(block, 0)[:R].repeat_interleave(block, 1)[:, :K]
    return (w / full).to(torch.float8_e4m3fn).double(), s


FP8_BUGS = ["sans_abs", "echelle_240", "bloc_unique", "lignes_seulement"]


def fp8_tensor(d: dict) -> torch.Tensor:
    g = torch.Generator().manual_seed(d["seed"])
    w = torch.randn(d["R"], d["K"], generator=g, dtype=torch.float64) * 2
    return w * torch.logspace(-2, 0, d["K"], dtype=torch.float64)  # blocs d'amplitudes différentes


def run_fp8(fn, d: dict) -> list[int]:
    q, s = fn(fp8_tensor(d), d["block"])
    q, s = torch.as_tensor(q, dtype=torch.float64), torch.as_tensor(s, dtype=torch.float64)
    nr, nc = math.ceil(d["R"] / d["block"]), math.ceil(d["K"] / d["block"])
    if tuple(q.shape) != (d["R"], d["K"]) or tuple(s.shape) != (nr, nc):
        raise ValueError("formes attendues : (R, K) et (ceil(R/b), ceil(K/b))")
    return [int(round(float(v) * 512)) for v in q.reshape(-1)] + [
        floor_milli(1e3 * float(x)) for x in s.reshape(-1)
    ]


def _fp8_stable(d: dict) -> bool:
    """Chaque w / s loin d'un milieu entre deux codes e4m3 (arrondi stable) ; échelles loin des
    bords de floor."""
    w = fp8_tensor(d)
    _, s = ref_fp8(w, d["block"])
    full = s.repeat_interleave(d["block"], 0)[: d["R"]].repeat_interleave(d["block"], 1)[
        :, : d["K"]
    ]
    r = w / full
    lo = (r * (1 - 1e-6)).to(torch.float8_e4m3fn).double()
    hi = (r * (1 + 1e-6)).to(torch.float8_e4m3fn).double()
    return torch.equal(lo, hi) and _far([1e3 * float(x) for x in s.reshape(-1)])


# ------------------------------------------------------------------- génération


def generate(rng: random.Random) -> list[dict[str, Any]]:
    e1 = {
        "V": rng.choice([151552, 163840]),
        "C": rng.choice([2048, 4096, 5120]),
        "L": rng.choice([24, 46, 61]),
        "h": rng.choice([32, 64, 96]),
        "kv": rng.choice([4, 8]),
        "hd": 128,
        "F": rng.choice([8192, 10944, 12288]),
        "Fm": rng.choice([1024, 1408, 1536]),
        "E": rng.choice([64, 128, 160]),
        "k": rng.choice([4, 8]),
        "dense": rng.choice([1, 3]),
        "qk_norm": rng.choice([True, False]),
    }

    while True:
        d2 = {
            "seed": rng.randint(1, 10**6),
            "T": rng.choice([4, 5]),
            "d": rng.choice([8, 12]),
            "theta": rng.choice([100.0, 1000.0, 10000.0]),
        }
        d2["rotary_dim"] = d2["d"] // 2
        raw = ref_partial_rope(rope_tensor(d2), d2["rotary_dim"], d2["theta"]).reshape(-1).tolist()
        if not _far(raw):
            continue
        ref = run_rope(ref_partial_rope, d2)
        if _bugs_all_differ(
            ref,
            [
                lambda b=b, d2=d2: run_rope(lambda *a, b=b: ref_partial_rope(*a, bug=b), d2)
                for b in ROPE_BUGS
            ],
        ):
            break

    while True:
        d3 = {
            "seed": rng.randint(1, 10**6),
            "h": 4,
            "kv": 2,
            "T": rng.choice([3, 4]),
            "d": 8,
            "rotary_dim": 4,
            "theta": rng.choice([100.0, 1000.0]),
            "eps": 1e-6,
        }
        with torch.no_grad():
            raw = ref_glm_attention(*attn_tensors(d3), 4, d3["theta"], 1e-6).reshape(-1).tolist()
        if not _far(raw):
            continue
        ref = run_attn(ref_glm_attention, d3)
        if _bugs_all_differ(
            ref,
            [
                lambda b=b, d3=d3: run_attn(lambda *a, b=b: ref_glm_attention(*a, bug=b), d3)
                for b in ATTN_BUGS
            ],
        ):
            break

    while True:
        d4 = {
            "seed": rng.randint(1, 10**6),
            "N": 5,
            "E": rng.choice([6, 8]),
            "k": rng.choice([2, 3]),
            "scaling": rng.choice([1.0, 2.5, 2.827]),
        }
        lg, b = route_tensors(d4)
        srt = (lg.sigmoid() + b).sort(dim=-1, descending=True).values[:, : d4["k"] + 1]
        if float((srt[:, :-1] - srt[:, 1:]).min()) < 0.01:
            continue  # ordre des k choisis et frontière du choix sans égalité, même approchée
        _, w = ref_route(lg, b, d4["k"], d4["scaling"])
        if not _far(w.reshape(-1).tolist()):
            continue
        ref = run_route(ref_route, d4)
        if _bugs_all_differ(
            ref,
            [
                lambda b_=b_, d4=d4: run_route(lambda *a, b_=b_: ref_route(*a, bug=b_), d4)
                for b_ in ROUTE_BUGS
            ],
        ):
            break

    while True:
        d5 = {
            "dim": rng.choice([16, 32]),
            "theta": rng.choice([10000.0, 50000.0]),
            "factor": rng.choice([4.0, 8.0, 32.0, 40.0]),
            "orig": rng.choice([512, 1024, 4096]),
            "beta_fast": rng.choice([1.0, 32.0]),
            "beta_slow": 1.0,
            "mscale": rng.choice([1.0, 0.707]),
            "mscale_all": 1.0,
        }
        d5["qk_dim"] = d5["dim"] + rng.choice([32, 64, 128])
        inv, af, scale = ref_mla_yarn(*(d5[name] for name in YARN_ARGS))
        pos = d5["theta"] ** (torch.arange(0, d5["dim"], 2, dtype=torch.float64) / d5["dim"])
        kept = (inv * pos - 1).abs() < 1e-12
        div = (inv * pos * d5["factor"] - 1).abs() < 1e-12
        if not kept.any() or not div.any():
            continue  # il faut des paires gardées ET divisées
        if not _far([2 * math.pi / float(f) for f in inv] + [af, 1 / scale]):
            continue
        ref = run_yarn(ref_mla_yarn, d5)
        if _bugs_all_differ(
            ref,
            [
                lambda b=b, d5=d5: run_yarn(lambda *a, b=b: ref_mla_yarn(*a, bug=b), d5)
                for b in YARN_BUGS
            ],
        ):
            break

    while True:
        d6 = {"seed": rng.randint(1, 10**6), "R": 6, "K": 10, "block": 4}
        if not _fp8_stable(d6):
            continue
        ref = run_fp8(ref_fp8, d6)
        if _bugs_all_differ(
            ref,
            [lambda b=b, d6=d6: run_fp8(lambda *a, b=b: ref_fp8(*a, bug=b), d6) for b in FP8_BUGS],
        ):
            break

    anki = rng.sample(range(len(ANKI_POOL)), 4)
    return [
        {
            "id": "E1",
            "type": "calcul",
            "etape": "Configurations et fichier",
            "titre": "Paramètres, actifs, nombres du fichier",
            "enonce": (
                "Un modèle de type GLM-4.5 : V jetons, dimension C, L blocs dont les `dense` "
                "premiers ont un MLP SwiGLU de largeur F (3 matrices C × F) et les autres un MoE. "
                "Attention : h têtes q et kv têtes k, v de taille hd, biais sur q, k, v (pas sur "
                "o), et, si qk_norm, une RMSNorm de hd gains pour q et une pour k. Deux RMSNorm de "
                "C gains par bloc, une finale ; embedding et tête de sortie non liés. MoE : E "
                "experts SwiGLU de largeur Fm, un expert partagé de largeur Fm, un routeur E × C "
                "et un biais de correction de E nombres (un tampon : PAS un paramètre, mais rangé "
                "dans le fichier) ; k experts routés par jeton. Le fichier contient aussi UNE "
                "couche MTP : un bloc MoE complet (attention, deux normes, MoE, biais de "
                "correction), une copie de l'embedding et de la tête (2 · V · C), eh_proj "
                "(2C -> C, sans biais) et trois normes de C gains. Donne le nombre de paramètres "
                "(sans MTP ni biais de correction), les paramètres actifs par jeton (sans "
                "l'embedding ni les E − k experts routés non choisis), et les nombres rangés dans "
                "le fichier. `E1 = [total, actifs, nombres_du_fichier]`."
            ),
            "donnees": e1,
            "indices": [
                "Attention : 2 · C · h · hd (q et o) + 2 · C · kv · hd (k et v) + les biais.",
                "Le fichier = total + biais de correction des L − dense blocs MoE + la couche MTP.",
                "Vérifie ta formule sur GLM-4.5-Air : total_size de l'index = 110 468 824 832.",
            ],
        },
        {
            "id": "E2",
            "type": "code",
            "etape": "RoPE partiel",
            "titre": "partial_rope",
            "enonce": (
                "Dans `exercises/S3-7/porte_s3_7.py`, écris `partial_rope(x, rotary_dim, theta)` : "
                "x de forme (T, d) en float64, une tête aux positions 0 .. T − 1. Seules les "
                "rotary_dim premières coordonnées tournent, avec la convention « moitiés » de S3-1 "
                "À L'INTÉRIEUR de cette tranche : la coordonnée i (i < rotary_dim/2) tourne avec "
                "i + rotary_dim/2, d'un angle t · theta^(−2i/rotary_dim). Les d − rotary_dim "
                "dernières coordonnées sont rendues sans changement. Sortie (T, d)."
            ),
            "donnees": d2,
            "indices": [
                "Les fréquences se répartissent sur rotary_dim, pas sur d.",
                "(a, b) -> (a cos − b sin, b cos + a sin) ; à la position 0, rien ne bouge.",
                "x[:, rotary_dim:] ressort tel quel : ces coordonnées ne portent aucune position.",
            ],
        },
        {
            "id": "E3",
            "type": "code",
            "etape": "L'attention de GLM",
            "titre": "glm_attention",
            "enonce": (
                "Dans le même fichier, écris `glm_attention(q, k, v, gq, gk, rotary_dim, theta, "
                "eps)` : q (h, T, d), k et v (kv, T, d), gq et gk (d,), en float64 (projections et "
                "biais déjà appliqués). Pour chaque tête, RMSNorm sur ses d nombres "
                "(x / sqrt(moyenne(x²) + eps) · g, gq pour q, gk pour k), PUIS RoPE partiel "
                "(E2, positions 0 .. T − 1). La tête q numéro i lit la tête kv numéro "
                "i // (h / kv). Scores q·kᵀ × d^(−1/2), masque causal, softmax, × v. "
                "Sortie (h, T, d)."
            ),
            "donnees": d3,
            "indices": [
                "La norme d'abord : la rotation ne change pas la norme, mais le gain g, si.",
                "Têtes groupées : les têtes q 0 et 1 lisent la tête kv 0 quand h = 4 et kv = 2.",
                "L'échelle porte sur toute la tête (d), pas sur la partie qui tourne.",
            ],
        },
        {
            "id": "E4",
            "type": "code",
            "etape": "Le routeur à un seul groupe",
            "titre": "route_glm",
            "enonce": (
                "Dans le même fichier, écris `route_glm(logits, bias, k, scaling)` : logits (N, E) "
                "et bias (E,) en float64. s = sigmoïde(logits). Choisis pour chaque ligne les k "
                "experts aux plus grands s + bias, dans l'ordre décroissant de s + bias ; leurs "
                "poids sont leurs s (SANS le biais), divisés par leur somme, puis × scaling. "
                "Rends (idx (N, k), w (N, k))."
            ),
            "donnees": d4,
            "indices": [
                "Un seul groupe : pas de choix de groupes, un top-k ordinaire (S3-3 avec n_group = 1).",
                "Le biais choisit, il ne pèse pas.",
                "Après normalisation et échelle, chaque ligne de w somme à scaling.",
            ],
        },
        {
            "id": "E5",
            "type": "code",
            "etape": "YaRN de MLA",
            "titre": "mla_yarn",
            "enonce": (
                "Dans le même fichier, écris `mla_yarn(dim, theta, factor, orig, beta_fast, "
                "beta_slow, mscale, mscale_all, qk_dim)` qui rend (inv, af, scale). Fréquence de "
                "base de la paire i : theta^(−2i/dim). Indice réel de la paire qui fait r tours en "
                "orig positions : dim · ln(orig / (2π r)) / (2 ln theta). low = floor(cet indice "
                "pour r = beta_fast), high = ceil(pour r = beta_slow), puis low = max(low, 0), "
                "high = min(high, dim − 1), et high += 0,001 si low = high. Rampe : "
                "clamp((i − low) / (high − low), 0, 1) ; inv = base / factor × rampe + base × "
                "(1 − rampe). Avec m(f, x) = 0,1 · x · ln(f) + 1 : af = m(factor, mscale) / "
                "m(factor, mscale_all) ; scale = qk_dim^(−1/2) · m(factor, mscale_all)²."
            ),
            "donnees": d5,
            "indices": [
                "beta_fast = beta_slow = 1 : floor et ceil d'un même nombre, la rampe devient une marche.",
                "MLA porte l'allongement sur le softmax, au carré : q et k en portent chacun un.",
                "La porte compare 2π / inv, af et 1 / scale, en floor(1000·x).",
            ],
        },
        {
            "id": "E6",
            "type": "code",
            "etape": "FP8 e4m3 par blocs",
            "titre": "fp8_block_quant",
            "enonce": (
                "Dans le même fichier, écris `fp8_block_quant(w, block)` : w (R, K) en float64. "
                "Découpe w en blocs de block × block (les derniers peuvent être plus petits). "
                "Échelle d'un bloc : max |w| du bloc / 448. Code de chaque poids : w / échelle de "
                "son bloc, arrondi au plus proche nombre e4m3 (`.to(torch.float8_e4m3fn)` le fait). "
                "Rends (q, s) : q (R, K), les VALEURS des codes en float64 ; s (ceil(R / block), "
                "ceil(K / block))."
            ),
            "donnees": d6,
            "indices": [
                "Le plus grand poids de chaque bloc devient ±448 : tout l'intervalle sert.",
                "Une échelle par bloc, pas par ligne ni pour tout le tenseur.",
                "La porte compare 512 · q (des entiers) et floor(10^6 · s).",
            ],
        },
        {
            "id": "E7",
            "type": "expliquer",
            "etape": "Deux diffs de config.json",
            "titre": "Explication notée",
            "enonce": (
                "Explique au tuteur (10 à 20 lignes) ce que GLM-4.5 et Kimi K2 changent aux "
                "modules S3-1 et S3-3, et pourquoi lire une architecture comme un diff de "
                "config.json : RoPE partiel (qu'apporte la moitié qui ne tourne pas ?), têtes q "
                "plus larges que le flux, biais q k v et QK-norm, routeur à un seul groupe et "
                "biais de correction (qui choisit, qui pèse), YaRN de MLA (marche, mscale²), "
                "FP8 par blocs (ce que coûtent les échelles, ce que le fichier garde d'inutile). "
                "Appuie-toi sur CAP-S3-027 (vrais fichiers). "
                "Grille /20 : exactitude 8, pourquoi 6, limites 4, clarté 2. "
                'Note ≥ 16 -> jeton `E7 = "..."`.'
            ),
            "donnees": {"sel_tuteur": new_salt(), "note_min": 16},
            "indices": [
                "CAP-S3-027 section 2 : les trois fichiers ont exactement le total_size de leur "
                "index ; Kimi K2 en garde 50,1 % de ce que coûterait le bfloat16.",
                "Section 6 : sur 200 jetons, 1 expert de GLM-4.5-Air n'est jamais choisi, 83 de "
                "Kimi K2.",
                "Section 8 : ré-encoder les vrais poids FP8 redonne le fichier octet pour octet.",
            ],
        },
        {
            "id": "E8",
            "type": "anki",
            "etape": "Révision J+1",
            "titre": "Cartes Anki J+1",
            "enonce": "Au moins un jour après le début de S3-7, sans notes : `E8 = [r1, r2, r3, r4]`.",
            "donnees": {"cartes": [ANKI_POOL[i][0] for i in anki], "idx": anki},
            "indices": [
                "Révise companions/anki/S3-7.csv.",
                "La réponse attendue est le début du dos de la carte, avant le tiret long.",
                "Les nombres sans guillemets ni espaces, les mots entre guillemets.",
            ],
        },
    ]


SKELETON = '''"""Porte S3-7 : ton code. Lance `uv run python porte.py check S3-7`."""

import torch  # noqa: F401


def partial_rope(x, rotary_dim, theta):
    """E2 : RoPE sur les rotary_dim premières coordonnées d'une tête (T, d), positions 0 .. T − 1."""
    raise NotImplementedError


def glm_attention(q, k, v, gq, gk, rotary_dim, theta, eps):
    """E3 : QK-norm par tête puis RoPE partiel, têtes groupées, causal ; sortie (h, T, d)."""
    raise NotImplementedError


def route_glm(logits, bias, k, scaling):
    """E4 : (idx (N, k), w (N, k)) : le biais choisit, les sigmoïdes sans biais pèsent."""
    raise NotImplementedError


def mla_yarn(dim, theta, factor, orig, beta_fast, beta_slow, mscale, mscale_all, qk_dim):
    """E5 : (inv (dim/2,) float64, af, scale) de YaRN pour MLA, bornes floor / ceil."""
    raise NotImplementedError


def fp8_block_quant(w, block):
    """E6 : (q (R, K) valeurs e4m3 en float64, s (ceil(R/block), ceil(K/block)))."""
    raise NotImplementedError
'''

ANSWERS_TEMPLATE = """# Porte S3-7 : réponses sans code.
# E1 = [0, 0, 0]
# E7 = "jeton-du-tuteur"
# E8 = [0, 0, "", 0]
"""


def student_answers(gate: dict[str, Any], student_dir: Path) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    out: dict[str, Any] = {k: None for k in ex}
    code = student_dir / "porte_s3_7.py"
    if code.exists():
        mod = safe_call(lambda: load_student_module(code, "eleve_porte_s3_7"))
        if mod is not None:
            for ex_id, name, run in (
                ("E2", "partial_rope", run_rope),
                ("E3", "glm_attention", run_attn),
                ("E4", "route_glm", run_route),
                ("E5", "mla_yarn", run_yarn),
                ("E6", "fp8_block_quant", run_fp8),
            ):
                if hasattr(mod, name):
                    fn = getattr(mod, name)
                    out[ex_id] = safe_call(
                        lambda fn=fn, run=run, ex_id=ex_id: run(fn, ex[ex_id]["donnees"])
                    )
    toml_path = student_dir / "reponses.toml"
    if toml_path.exists():
        data = safe_call(lambda: tomllib.loads(toml_path.read_text(encoding="utf-8"))) or {}
        for k in ("E1", "E7", "E8"):
            if k in data:
                out[k] = data[k]
    return out
