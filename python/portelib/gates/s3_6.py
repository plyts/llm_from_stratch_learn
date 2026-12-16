"""Porte du bloc S3-6 (GPT-OSS : attention à puits, une couche glissante pour une globale, YaRN,
routeur top-k et perte d'équilibrage, experts SwiGLU bornés, MXFP4).

Sa clé ouvre S3-7. Réponses entières quand c'est possible ; valeurs réelles comparées par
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

TITRE = "S3-6 GPT-OSS : puits d'attention, glissante/globale, YaRN, routeur top-k, MXFP4"

ANKI_POOL = [
    ("Experts par couche dans gpt-oss-20b ?", 32),
    ("Experts choisis par jeton dans gpt-oss-20b ?", 4),
    ("Fenêtre des couches glissantes de gpt-oss-20b, en jetons ?", 128),
    ("Facteur YaRN de gpt-oss-20b ?", 32),
    ("original_max_position_embeddings de gpt-oss-20b ?", 4096),
    ("Nombres qui partagent un exposant dans un bloc MXFP4 ?", 32),
    ("Puits appris par tête d'attention dans gpt-oss ?", 1),
    ("Paramètres de gpt-oss-20b, en millions (arrondi à l'unité) ?", 20915),
    ("Paramètres actifs par jeton de gpt-oss-20b, en millions (arrondi à l'unité) ?", 4187),
    ("swiglu_limit de gpt-oss-20b ?", 7),
    (
        "Le softmax des poids du routeur de gpt-oss porte sur les k choisis ou sur tous ? (k/tous)",
        "k",
    ),
    ("Couche 0 de gpt-oss-20b : glissante ou globale ? (glissante/globale)", "glissante"),
]


def _far(vals: list[float]) -> bool:
    return all(math.isfinite(v) and far_from_edge(v) for v in vals)


def _bugs_all_differ(ref, variants) -> bool:
    return all(safe_call(fn) != ref for fn in variants)


def _milli(t) -> list[int]:
    return [floor_milli(float(v)) for v in torch.as_tensor(t).reshape(-1)]


# ------------------------------------------------------------------ E1 : attention à puits


def ref_sink_attention(q, k, v, sinks, *, bug: str = "") -> torch.Tensor:
    """q, k, v (h, T, d), sinks (h,) ; causal ; scores × d^(−1/2) ; une colonne « puits » par tête
    dans le softmax, jetée ensuite (elle n'apporte aucune valeur). Sortie (h, T, d)."""
    h, T, d = q.shape
    sc = q @ k.transpose(-2, -1)
    if bug != "sans_echelle":
        sc = sc * d**-0.5
    if bug != "non_causal":
        sc = sc.masked_fill(~torch.ones(T, T, dtype=torch.bool).tril(), float("-inf"))
    if bug == "sans_puits":
        p = sc.softmax(-1)
    else:
        s = sinks[:1].expand(h) if bug == "puits_partage" else sinks
        col = s.reshape(h, 1, 1).expand(h, T, 1)
        p = torch.cat([sc, col], dim=-1).softmax(-1)[..., :-1]
    return p @ v


SINK_BUGS = ["sans_puits", "puits_partage", "sans_echelle", "non_causal"]


def sink_tensors(d: dict) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(d["seed"])
    h, T, hd = d["h"], d["T"], d["d"]
    q = torch.randn(h, T, hd, generator=g, dtype=torch.float64) * 1.5
    k = torch.randn(h, T, hd, generator=g, dtype=torch.float64) * 1.5
    v = torch.randn(h, T, hd, generator=g, dtype=torch.float64)
    sinks = torch.rand(h, generator=g, dtype=torch.float64) * 3 - 1
    return q, k, v, sinks


def run_sink(fn, d: dict) -> list[int]:
    q, k, v, s = sink_tensors(d)
    with torch.no_grad():
        out = torch.as_tensor(fn(q.clone(), k.clone(), v.clone(), s.clone()))
    if tuple(out.shape) != (d["h"], d["T"], d["d"]):
        raise ValueError("forme attendue : (h, T, d)")
    return _milli(out)


# ------------------------------------------------------------------ E2 : une glissante, une globale


def cache_answer(e: dict) -> list[int]:
    """[glissantes, octets alterné, octets tout global, floor(1000 · rapport)], bfloat16 ; la couche
    0 glisse ; une couche glissante garde W − 1 cases (anneau), une globale les T jetons."""
    L, T, W = e["L"], e["T"], e["W"]
    S = (L + 1) // 2
    per_token = 2 * e["b"] * e["kv"] * e["hd"] * 2
    alt = per_token * (S * (W - 1) + (L - S) * T)
    full = per_token * L * T
    return [S, alt, full, math.floor(1000 * alt / full)]


# ------------------------------------------------------------------ E3 : YaRN


def ref_yarn(dim, theta, factor, orig, beta_fast, beta_slow, *, bug: str = ""):
    """(inv (dim/2,) float64, facteur d'attention) : YaRN sans troncature (truncate = false, comme
    gpt-oss), bornes de la rampe limitées à [0, dim − 1] comme dans transformers."""
    pos = theta ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim)
    extra, inter = 1 / pos, 1 / (factor * pos)

    def cdim(rot):
        return dim * math.log(orig / (rot * 2 * math.pi)) / (2 * math.log(theta))

    lo, hi = cdim(beta_fast), cdim(beta_slow)
    if bug == "betas_echanges":
        lo, hi = hi, lo
    if bug == "tronque":
        lo, hi = math.floor(lo), math.ceil(hi)
    lo, hi = max(lo, 0), min(hi, dim - 1)
    if lo == hi:
        hi += 0.001
    ramp = ((torch.arange(dim // 2, dtype=torch.float64) - lo) / (hi - lo)).clamp(0, 1)
    keep = ramp if bug == "rampe_inversee" else 1 - ramp
    inv = inter * (1 - keep) + extra * keep
    af = (math.log(factor) if bug == "af_sans_0_1" else 0.1 * math.log(factor)) + 1
    return inv, af


YARN_BUGS = ["betas_echanges", "tronque", "rampe_inversee", "af_sans_0_1"]


def run_yarn(fn, d: dict) -> list[int]:
    inv, af = fn(d["dim"], d["theta"], d["factor"], d["orig"], d["beta_fast"], d["beta_slow"])
    inv = torch.as_tensor(inv, dtype=torch.float64).reshape(-1)
    if inv.numel() != d["dim"] // 2:
        raise ValueError("dim/2 fréquences attendues")
    return [floor_milli(2 * math.pi / float(f)) for f in inv] + [floor_milli(float(af))]


def _yarn_ramp(d: dict) -> torch.Tensor:
    """Part « gardée » de chaque paire (1 : extrapolation, 0 : divisée par le facteur)."""
    inv, _ = ref_yarn(d["dim"], d["theta"], d["factor"], d["orig"], d["beta_fast"], d["beta_slow"])
    pos = d["theta"] ** (torch.arange(0, d["dim"], 2, dtype=torch.float64) / d["dim"])
    return (inv * pos * d["factor"] - 1) / (d["factor"] - 1)


# ------------------------------------------------------------------ E4 : routeur et équilibrage


def ref_route(logits: torch.Tensor, k: int, *, bug: str = ""):
    """logits (N, E), biais compris -> (indices (N, k) dans l'ordre décroissant, poids (N, k),
    perte E · Σ f_i · P_i). f_i : choix de l'expert i / N ; P_i : softmax sur tous, moyenne."""
    N, E = logits.shape
    top, idx = logits.topk(k, dim=-1)
    if bug == "softmax_tous":
        w = logits.softmax(-1).gather(-1, idx)
    elif bug == "sigmoide":
        s = top.sigmoid()
        w = s / s.sum(-1, keepdim=True)
    else:
        w = top.softmax(-1)
    f = torch.bincount(idx.reshape(-1), minlength=E).double() / (N * k if bug == "f_sur_k" else N)
    loss = (f * logits.softmax(-1).mean(0)).sum() * (1 if bug == "perte_sans_E" else E)
    return idx, w, float(loss)


ROUTE_BUGS = ["softmax_tous", "sigmoide", "f_sur_k", "perte_sans_E"]


def route_logits(d: dict) -> torch.Tensor:
    g = torch.Generator().manual_seed(d["seed"])
    return torch.randn(d["N"], d["E"], generator=g, dtype=torch.float64) * 1.5


def run_route(fn, d: dict) -> list[int]:
    idx, w, loss = fn(route_logits(d), d["k"])
    idx, w = torch.as_tensor(idx), torch.as_tensor(w)
    if tuple(idx.shape) != (d["N"], d["k"]) or tuple(w.shape) != (d["N"], d["k"]):
        raise ValueError("formes attendues : (N, k)")
    return [int(i) for i in idx.reshape(-1)] + _milli(w) + [floor_milli(float(loss))]


# ------------------------------------------------------------------ E5 : SwiGLU borné


def ref_expert(x, w_gu, b_gu, w_down, b_down, alpha, limit, *, bug: str = ""):
    """x (T, C), w_gu (C, 2H), b_gu (2H,), w_down (H, C), b_down (C,) -> (T, C).
    Colonnes paires de x·w_gu + b_gu : porte g ; impaires : u. g ≤ limit ; |u| ≤ limit ;
    (u + 1) · g · σ(alpha · g), puis · w_down + b_down."""
    gu = x @ w_gu + b_gu
    g, u = gu.chunk(2, dim=-1) if bug == "moities" else (gu[:, 0::2], gu[:, 1::2])
    g = g.clamp(-limit, limit) if bug == "porte_2_cotes" else g.clamp(max=limit)
    if bug != "up_non_borne":
        u = u.clamp(-limit, limit)
    a = 1.0 if bug == "sans_alpha" else alpha
    glu = g * torch.sigmoid(a * g)
    out = (u if bug == "sans_plus_un" else u + 1) * glu
    return out @ w_down + b_down


EXPERT_BUGS = ["moities", "porte_2_cotes", "up_non_borne", "sans_alpha", "sans_plus_un"]


def expert_tensors(d: dict) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(d["seed"])
    T, C, H = d["T"], d["C"], d["H"]
    return (
        torch.randn(T, C, generator=g, dtype=torch.float64) * 1.5,
        torch.randn(C, 2 * H, generator=g, dtype=torch.float64),
        torch.randn(2 * H, generator=g, dtype=torch.float64) * 0.5,
        torch.randn(H, C, generator=g, dtype=torch.float64) * 0.5,
        torch.randn(C, generator=g, dtype=torch.float64) * 0.5,
    )


def run_expert(fn, d: dict) -> list[int]:
    ts = expert_tensors(d)
    with torch.no_grad():
        out = torch.as_tensor(fn(*(t.clone() for t in ts), d["alpha"], d["limit"]))
    if tuple(out.shape) != (d["T"], d["C"]):
        raise ValueError("forme attendue : (T, C)")
    return _milli(out)


# ------------------------------------------------------------------ E6 : MXFP4 et le modèle


def model_answer(e: dict) -> list[int]:
    """[paramètres, actifs par jeton, octets du fichier] d'un modèle de type gpt-oss."""
    V, C, L, h, kv, hd, H, E, k = (e[x] for x in ("V", "C", "L", "h", "kv", "hd", "H", "E", "k"))
    attn = C * h * hd + 2 * C * kv * hd + h * hd * C + (h * hd + 2 * kv * hd + C) + h
    per_expert = C * 2 * H + 2 * H + H * C + C
    layer = 2 * C + attn + E * C + E + E * per_expert
    total = 2 * V * C + C + L * layer
    active = total - L * (E - k) * per_expert
    mats = L * E * 3 * C * H
    return [total, active, 2 * (total - mats) + mats // 2 + mats // 32]


# ------------------------------------------------------------------- génération


def generate(rng: random.Random) -> list[dict[str, Any]]:
    while True:
        d1 = {
            "seed": rng.randint(1, 10**6),
            "h": rng.choice([2, 3]),
            "T": rng.choice([3, 4]),
            "d": rng.choice([2, 4]),
        }
        with torch.no_grad():
            raw = ref_sink_attention(*sink_tensors(d1)).reshape(-1).tolist()
        if not _far(raw):
            continue
        ref = run_sink(ref_sink_attention, d1)
        if _bugs_all_differ(
            ref,
            [
                lambda b=b, d1=d1: run_sink(lambda *a, b=b: ref_sink_attention(*a, bug=b), d1)
                for b in SINK_BUGS
            ],
        ):
            break

    while True:
        e2 = {
            "L": rng.choice([24, 25, 36, 37]),
            "kv": rng.choice([4, 8]),
            "hd": rng.choice([64, 128]),
            "W": rng.choice([128, 256, 512]),
            "T": rng.choice([8192, 32768, 131072]),
            "b": rng.choice([1, 2]),
        }
        _, alt, full, _ = cache_answer(e2)
        if far_from_edge(alt / full):
            break

    while True:
        d3 = {
            "dim": rng.choice([16, 32]),
            "theta": rng.choice([10000.0, 50000.0, 150000.0]),
            "factor": rng.choice([4.0, 8.0, 16.0, 32.0]),
            "orig": rng.choice([512, 1024, 2048, 4096]),
            "beta_fast": 32.0,
            "beta_slow": 1.0,
        }
        keep = _yarn_ramp(d3)
        on_ramp = int(((keep > 1e-9) & (keep < 1 - 1e-9)).sum())
        if on_ramp < 2 or keep.max() < 1 - 1e-9 or keep.min() > 1e-9:
            continue  # il faut des paires gardées, divisées ET sur la rampe
        inv, af = ref_yarn(d3["dim"], d3["theta"], d3["factor"], d3["orig"], 32.0, 1.0)
        if not _far([2 * math.pi / float(f) for f in inv] + [af]):
            continue
        ref = run_yarn(ref_yarn, d3)
        if _bugs_all_differ(
            ref,
            [
                lambda b=b, d3=d3: run_yarn(lambda *a, b=b: ref_yarn(*a, bug=b), d3)
                for b in YARN_BUGS
            ],
        ):
            break

    while True:
        d4 = {"seed": rng.randint(1, 10**6), "N": 5, "E": rng.choice([4, 5, 6])}
        d4["k"] = rng.choice([2, 3])
        lg = route_logits(d4)
        srt = lg.sort(dim=-1, descending=True).values
        if (srt[:, :-1] - srt[:, 1:]).min() < 0.05:  # aucune égalité, même approchée
            continue
        _, w, loss = ref_route(lg, d4["k"])
        if not _far(w.reshape(-1).tolist() + [loss]):
            continue
        ref = run_route(ref_route, d4)
        if _bugs_all_differ(
            ref,
            [
                lambda b=b, d4=d4: run_route(lambda *a, b=b: ref_route(*a, bug=b), d4)
                for b in ROUTE_BUGS
            ],
        ):
            break

    while True:
        d5 = {
            "seed": rng.randint(1, 10**6),
            "T": 3,
            "C": 4,
            "H": 3,
            "alpha": 1.702,
            "limit": rng.choice([1.0, 1.5, 2.0]),
        }
        ts = expert_tensors(d5)
        with torch.no_grad():
            raw = ref_expert(*ts, d5["alpha"], d5["limit"]).reshape(-1).tolist()
        if not _far(raw):
            continue
        ref = run_expert(ref_expert, d5)
        if _bugs_all_differ(
            ref,
            [
                lambda b=b, d5=d5: run_expert(lambda *a, b=b: ref_expert(*a, bug=b), d5)
                for b in EXPERT_BUGS
            ],
        ):
            break

    e6 = {
        "V": rng.choice([131072, 201088]),
        "C": rng.choice([2048, 2880, 4096]),
        "L": rng.choice([24, 36]),
        "h": rng.choice([32, 64]),
        "kv": rng.choice([4, 8]),
        "hd": 64,
        "H": rng.choice([1024, 2048, 2880]),
        "E": rng.choice([32, 64, 128]),
        "k": rng.choice([2, 4, 8]),
    }

    anki = rng.sample(range(len(ANKI_POOL)), 4)
    return [
        {
            "id": "E1",
            "type": "code",
            "etape": "L'attention à puits",
            "titre": "sink_attention",
            "enonce": (
                "Dans `exercises/S3-6/porte_s3_6.py`, écris `sink_attention(q, k, v, sinks)` : "
                "q, k, v de forme (h, T, d), sinks de forme (h,), en float64 ; chaque tête est "
                "déjà séparée (pas de têtes groupées). Scores q·kᵀ × d^(−1/2), masque causal ; "
                "ajoute à chaque ligne de la tête i une colonne de plus, de valeur sinks[i] ; "
                "softmax sur la ligne ainsi allongée ; jette la colonne du puits ; multiplie par "
                "v. Sortie (h, T, d)."
            ),
            "donnees": d1,
            "indices": [
                "Une ligne de poids ne somme plus à 1 : le puits garde exp(s) / (exp(s) + Σ exp).",
                "Le puits n'a pas de valeur : jeter sa colonne revient à lui donner un vecteur nul.",
                "Une case masquée vaut −∞ avant le softmax ; le puits, lui, n'est jamais masqué.",
            ],
        },
        {
            "id": "E2",
            "type": "calcul",
            "etape": "Une glissante, une globale",
            "titre": "Mémoire du cache en alternance",
            "enonce": (
                "Un modèle de L couches au motif de gpt-oss : la couche numéro i (à partir de 0) "
                "glisse si i est pair, elle est globale sinon. Les couches glissantes ont une "
                "fenêtre de W clés et un cache circulaire ; kv têtes de clés/valeurs de taille "
                "hd ; bfloat16 (2 octets) ; lot de b séquences ; T jetons déjà vus (T > W). Donne "
                "le nombre de couches glissantes, la taille du cache, celle qu'il aurait si toutes "
                "les couches étaient globales, puis floor(1000 · rapport). "
                "`E2 = [glissantes, octets_alterne, octets_tout_global, rapport]`."
            ),
            "donnees": e2,
            "indices": [
                "25 couches : les glissantes sont 0, 2, …, 24, soit 13.",
                "Une couche glissante garde W − 1 cases (S3-5) ; une globale, les T jetons.",
                "Par couche et par jeton : 2 (k et v) × b × kv × hd × 2 octets.",
            ],
        },
        {
            "id": "E3",
            "type": "code",
            "etape": "YaRN",
            "titre": "yarn",
            "enonce": (
                "Dans le même fichier, écris `yarn(dim, theta, factor, orig, beta_fast, "
                "beta_slow)` qui rend (inv, af) : inv, tenseur float64 de dim/2 fréquences, et af, "
                "le facteur d'attention. Fréquence de base de la paire i : theta^(−2i/dim). "
                "Indice réel de la paire qui fait r tours en orig positions : "
                "dim · ln(orig / (2π r)) / (2 ln theta). low = cet indice pour r = beta_fast, "
                "high pour r = beta_slow, SANS arrondi (truncate = false), puis low = max(low, 0) "
                "et high = min(high, dim − 1). Rampe : clamp((i − low) / (high − low), 0, 1). "
                "inv = base / factor × rampe + base × (1 − rampe). af = 0,1 · ln(factor) + 1."
            ),
            "donnees": d3,
            "indices": [
                "Une paire qui fait beaucoup de tours a tout vu pendant l'entraînement : gardée.",
                "Une paire qui n'a jamais bouclé est divisée par le facteur, comme une interpolation.",
                "Ici, la porte compare 2π / inv (des longueurs d'onde) et af, en floor(1000·x).",
            ],
        },
        {
            "id": "E4",
            "type": "code",
            "etape": "Le routeur top-k et l'équilibrage",
            "titre": "route",
            "enonce": (
                "Dans le même fichier, écris `route(logits, k)` : logits (N, E) en float64, biais "
                "du routeur déjà ajouté. Rends (idx, w, perte) : idx (N, k), les k experts aux "
                "plus grands logits, dans l'ordre décroissant ; w (N, k), un softmax sur ces k "
                "logits SEULS ; perte = E · Σ_i f_i · P_i, où f_i = (nombre de fois où l'expert i "
                "est choisi) / N et P_i = moyenne sur les N lignes du softmax sur TOUS les experts."
            ),
            "donnees": d4,
            "indices": [
                "torch.topk rend déjà les k plus grands dans l'ordre décroissant.",
                "Le softmax sur les k choisis = le softmax sur tous, restreint aux k, renormalisé.",
                "Σ f_i = k ; si P est uniforme, la perte vaut k quel que soit le routage.",
            ],
        },
        {
            "id": "E5",
            "type": "code",
            "etape": "Experts SwiGLU bornés",
            "titre": "swiglu_expert",
            "enonce": (
                "Dans le même fichier, écris `swiglu_expert(x, w_gu, b_gu, w_down, b_down, alpha, "
                "limit)` : x (T, C), w_gu (C, 2H), b_gu (2H,), w_down (H, C), b_down (C,), en "
                "float64. gu = x·w_gu + b_gu ; colonnes PAIRES : la porte g, colonnes IMPAIRES : "
                "u. g est bornée en haut seulement (g ≤ limit), u des deux côtés (|u| ≤ limit). "
                "Sortie (T, C) = ((u + 1) · g · σ(alpha · g))·w_down + b_down."
            ),
            "donnees": d5,
            "indices": [
                "gu[:, 0::2] et gu[:, 1::2] : porte et up sont entrelacées, pas en deux moitiés.",
                "Une porte très négative donne déjà g · σ(alpha · g) ≈ 0 : inutile de la borner.",
                "« + 1 » : quand u ≈ 0, la porte passe quand même.",
            ],
        },
        {
            "id": "E6",
            "type": "calcul",
            "etape": "MXFP4 : 4,25 bits par poids",
            "titre": "Paramètres, actifs, octets du fichier",
            "enonce": (
                "Un modèle de type gpt-oss : V jetons, dimension C, L blocs ; attention à h têtes "
                "de requêtes et kv têtes de clés/valeurs de taille hd, AVEC biais sur q, k, v et "
                "o, et un puits par tête ; deux RMSNorm de C gains par bloc, une finale ; un "
                "routeur linéaire avec biais (E sorties) ; E experts par couche, chacun avec "
                "gate_up (C × 2H, biais 2H) et down (H × C, biais C) ; k experts par jeton ; tête "
                "de sortie non liée. Dans le fichier, les matrices des experts sont en MXFP4 "
                "(4 bits par nombre, plus un octet d'exposant par bloc de 32), tout le reste en "
                "bfloat16 (biais des experts compris). Donne le nombre de paramètres, le nombre "
                "de paramètres actifs par jeton (les E − k experts non choisis en moins) et les "
                "octets du fichier. `E6 = [total, actifs, octets]`."
            ),
            "donnees": e6,
            "indices": [
                "Un expert : C · 2H + 2H + H · C + C paramètres.",
                "Seules les matrices d'experts (L · E · 3 · C · H nombres) passent en MXFP4.",
                "Un bloc de 32 nombres : 16 octets de codes + 1 octet d'exposant = 4,25 bits.",
            ],
        },
        {
            "id": "E7",
            "type": "expliquer",
            "etape": "gpt-oss-20b, blocs 0 et 1",
            "titre": "Explication notée",
            "enonce": (
                "Explique au tuteur (10 à 20 lignes) ce que gpt-oss change au Llama de S3-1 et au "
                "MoE de S3-3, et pourquoi : biais d'attention et puits par tête (que fait une tête "
                "« vide » ?), alternance glissante / globale et cache, YaRN (gardées, divisées, "
                "rampe, facteur d'attention), routeur top-k avec softmax sur k et perte "
                "d'équilibrage, SwiGLU borné et entrelacé, MXFP4 (ce qui est quantifié, ce qui ne "
                "l'est pas). Appuie-toi sur CAP-S3-023 (vrais blocs 0 et 1). "
                "Grille /20 : exactitude 8, pourquoi 6, limites 4, clarté 2. "
                'Note ≥ 16 -> jeton `E7 = "..."`.'
            ),
            "donnees": {"sel_tuteur": new_salt(), "note_min": 16},
            "indices": [
                "CAP-S3-023 section 6 : le puits absorbe 0,643 de l'attention dans la couche 0, "
                "0,323 dans la couche 1.",
                "Section 5 : décoder puis ré-encoder les 64 matrices d'experts du bloc 0 redonne "
                "le fichier octet pour octet.",
                "Section 1 : 20,9 milliards de paramètres, 4,19 milliards actifs, 13,8 Go de "
                "fichier.",
            ],
        },
        {
            "id": "E8",
            "type": "anki",
            "etape": "Révision J+1",
            "titre": "Cartes Anki J+1",
            "enonce": "Au moins un jour après le début de S3-6, sans notes : `E8 = [r1, r2, r3, r4]`.",
            "donnees": {"cartes": [ANKI_POOL[i][0] for i in anki], "idx": anki},
            "indices": [
                "Révise companions/anki/S3-6.csv.",
                "La réponse attendue est le début du dos de la carte, avant le tiret long.",
                "Les nombres sans guillemets ni espaces, les mots entre guillemets.",
            ],
        },
    ]


SKELETON = '''"""Porte S3-6 : ton code. Lance `uv run python porte.py check S3-6`."""

import torch  # noqa: F401


def sink_attention(q, k, v, sinks):
    """E1 : attention causale à puits, une tête par tranche ; q, k, v (h, T, d), sinks (h,)."""
    raise NotImplementedError


def yarn(dim, theta, factor, orig, beta_fast, beta_slow):
    """E3 : (inv (dim/2,) float64, af) de YaRN, sans troncature."""
    raise NotImplementedError


def route(logits, k):
    """E4 : (idx (N, k), w (N, k), perte) : top-k, softmax sur les k, perte d'équilibrage."""
    raise NotImplementedError


def swiglu_expert(x, w_gu, b_gu, w_down, b_down, alpha, limit):
    """E5 : un expert de gpt-oss (porte et up entrelacées, bornées), sortie (T, C)."""
    raise NotImplementedError
'''

ANSWERS_TEMPLATE = """# Porte S3-6 : réponses sans code.
# E2 = [0, 0, 0, 0]
# E6 = [0, 0, 0]
# E7 = "jeton-du-tuteur"
# E8 = [0, 0, "", 0]
"""


def student_answers(gate: dict[str, Any], student_dir: Path) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    out: dict[str, Any] = {k: None for k in ex}
    code = student_dir / "porte_s3_6.py"
    if code.exists():
        mod = safe_call(lambda: load_student_module(code, "eleve_porte_s3_6"))
        if mod is not None:
            if hasattr(mod, "sink_attention"):
                out["E1"] = safe_call(lambda: run_sink(mod.sink_attention, ex["E1"]["donnees"]))
            if hasattr(mod, "yarn"):
                out["E3"] = safe_call(lambda: run_yarn(mod.yarn, ex["E3"]["donnees"]))
            if hasattr(mod, "route"):
                out["E4"] = safe_call(lambda: run_route(mod.route, ex["E4"]["donnees"]))
            if hasattr(mod, "swiglu_expert"):
                out["E5"] = safe_call(lambda: run_expert(mod.swiglu_expert, ex["E5"]["donnees"]))
    toml_path = student_dir / "reponses.toml"
    if toml_path.exists():
        data = safe_call(lambda: tomllib.loads(toml_path.read_text(encoding="utf-8"))) or {}
        for k in ("E2", "E6", "E7", "E8"):
            if k in data:
                out[k] = data[k]
    return out
