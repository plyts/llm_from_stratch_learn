"""Porte du bloc S3-5 (Mistral et Gemma 3 : fenêtre partout, cache circulaire, normes sandwich,
gain 1 + w, √d et GeGLU, attention de Gemma 3, cinq couches locales pour une globale).

Sa clé ouvre S3-6. Réponses entières quand c'est possible ; valeurs réelles comparées par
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

TITRE = "S3-5 Mistral et Gemma 3 : cache circulaire, normes sandwich, GeGLU, local/global 5:1"
EPS = 1e-6

ANKI_POOL = [
    ("Largeur de la fenêtre glissante de Mistral-7B-v0.1, en jetons ?", 4096),
    ("Cases de l'anneau d'une couche glissante de fenêtre 4096 ?", 4095),
    ("Champ réceptif de Mistral 7B (32 couches, W = 4096), en positions ?", 131040),
    ("Têtes de clés/valeurs de Mistral-7B-v0.1 (32 têtes de requêtes) ?", 8),
    ("Paramètres de Mistral-7B-v0.1, en millions (arrondi à l'unité) ?", 7242),
    ("Couches locales pour une globale dans le motif de Gemma3TextConfig ?", 5),
    ("Valeur initiale de w dans une RMSNorm de Gemma (gain 1 + w) ?", 0),
    ("RMSNorm de largeur d_model dans un bloc de Gemma 3 ?", 4),
    ("rope_theta des couches locales de Gemma 3 (transformers) ?", 10000),
    (
        "Gemma3Attention (transformers 5.27) applique-t-elle attn_logit_softcapping ? (oui/non)",
        "non",
    ),
]


def _far(vals: list[float]) -> bool:
    return all(math.isfinite(v) and far_from_edge(v) for v in vals)


def _bugs_all_differ(ref, variants) -> bool:
    return all(safe_call(fn) != ref for fn in variants)


# ------------------------------------------------------------------ E1 : Mistral à la main


def mistral_answer(e: dict) -> list[int]:
    """[total, par bloc, champ réceptif] d'un modèle de type Mistral (Llama + fenêtre partout)."""
    C, h, kv, H = e["C"], e["h"], e["kv"], e["H"]
    hd = C // h
    block = 2 * C * h * hd + 2 * C * kv * hd + 3 * C * H + 2 * C
    head = 0 if e["liee"] else e["V"] * C
    return [e["V"] * C + e["L"] * block + C + head, block, e["L"] * (e["W"] - 1)]


# ------------------------------------------------------------------ E2 : l'anneau


def ref_ring(buf: list[int], positions: list[int], *, bug: str = "") -> list[int]:
    """Une couche glissante : buf (W − 1 cases, −1 = vide) modifié en place ; rend ce que voit le pas.

    Lire d'abord (cases pleines dans l'ordre des cases, puis le morceau), écrire ensuite : la
    position p dans la case p mod (W − 1), seulement les W − 1 dernières positions du morceau.
    """
    cap = len(buf)

    def write():
        keep = positions[:cap] if bug == "premiers" else positions[max(0, len(positions) - cap) :]
        for p in keep:
            buf[p % cap] = p

    if bug == "ecrire_avant":
        write()
    seen = list(buf) if bug == "cases_vides" else [p for p in buf if p >= 0]
    if bug == "ordre_chrono":
        seen = sorted(seen)
    visible = seen + list(positions)
    if bug != "ecrire_avant":
        write()
    return visible


RING_BUGS = ["ecrire_avant", "cases_vides", "premiers", "ordre_chrono"]


def run_ring(fn, d: dict) -> list:
    buf = [-1] * d["cap"]
    out, t = [], 0
    for n in d["morceaux"]:
        vis = fn(buf, list(range(t, t + n)))
        out.append([int(v) for v in vis])
        t += n
    return [out, [int(v) for v in buf]]


# ------------------------------------------------------------------ E3 : le bloc sandwich


def gnorm(v: list[float], w: list[float], eps: float = EPS, gain_w: bool = False) -> list[float]:
    inv = 1.0 / math.sqrt(sum(x * x for x in v) / len(v) + eps)
    return [(wi if gain_w else 1 + wi) * x * inv for wi, x in zip(w, v, strict=True)]


def matvec(A: list[list[float]], x: list[float]) -> list[float]:
    return [sum(a * b for a, b in zip(row, x, strict=True)) for row in A]


def add(a: list[float], b: list[float]) -> list[float]:
    return [x + y for x, y in zip(a, b, strict=True)]


def sandwich_vec(d: dict, kind: str = "gemma") -> list[float]:
    """Un jeton ; branches linéaires A (attention) et M (MLP) ; quatre normes (gains 1 + w).

    gemma : h = x + N2(A·N1(x)) ; y = h + N4(M·N3(h)). pre_seule (Llama) : sans N2 ni N4.
    post_seule (OLMo 2) : sans N1 ni N3. post_addition : N2 et N4 après l'addition.
    gain_w : gains w au lieu de 1 + w.
    """
    x, A, M, w1, w2, w3, w4 = (d[k] for k in ("x", "A", "M", "w1", "w2", "w3", "w4"))
    gw = kind == "gain_w"

    def n(v, w):
        return gnorm(v, w, gain_w=gw)

    if kind == "pre_seule":
        h = add(x, matvec(A, n(x, w1)))
        return add(h, matvec(M, n(h, w3)))
    if kind == "post_seule":
        h = add(x, n(matvec(A, x), w2))
        return add(h, n(matvec(M, h), w4))
    if kind == "post_addition":
        h = n(add(x, matvec(A, n(x, w1))), w2)
        return n(add(h, matvec(M, n(h, w3))), w4)
    h = add(x, n(matvec(A, n(x, w1)), w2))
    return add(h, n(matvec(M, n(h, w3)), w4))


SANDWICH_BUGS = ["pre_seule", "post_seule", "post_addition", "gain_w"]


def e3_answer(d: dict) -> list[int]:
    return [floor_milli(v) for v in sandwich_vec(d)]


# ------------------------------------------------------------------ E4 : GeGLU


def gelu_tanh(t: torch.Tensor) -> torch.Tensor:
    return 0.5 * t * (1 + torch.tanh(math.sqrt(2 / math.pi) * (t + 0.044715 * t**3)))


def ref_geglu(x, w_gate, w_up, w_down, *, bug: str = "") -> torch.Tensor:
    """down(gelu_tanh(x·gateᵀ) ⊙ x·upᵀ) ; x (T, C), gate et up (H, C), down (C, H)."""
    a, u = x @ w_gate.T, x @ w_up.T
    if bug == "echange":
        a, u = u, a
    if bug == "gelu_exacte":
        act = torch.nn.functional.gelu(a)
    elif bug == "silu":
        act = torch.nn.functional.silu(a)
    else:
        act = gelu_tanh(a)
    return (act * u) @ w_down.T


GEGLU_BUGS = ["echange", "gelu_exacte", "silu"]


def geglu_tensors(d: dict) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(d["seed"])
    T, C, H = d["T"], d["C"], d["H"]
    x = torch.randn(T, C, generator=g, dtype=torch.float64) * 1.5
    return (
        x,
        torch.randn(H, C, generator=g, dtype=torch.float64),
        torch.randn(H, C, generator=g, dtype=torch.float64),
        torch.randn(C, H, generator=g, dtype=torch.float64),
    )


def run_geglu(fn, d: dict) -> list[int]:
    x, wg, wu, wd = geglu_tensors(d)
    with torch.no_grad():
        out = torch.as_tensor(fn(x.clone(), wg.clone(), wu.clone(), wd.clone()))
    if tuple(out.shape) != (d["T"], d["C"]):
        raise ValueError("forme attendue : (T, C)")
    return [floor_milli(float(v)) for v in out.reshape(-1)]


# ------------------------------------------------------------------ E5 : scores de Gemma 3


def score_tensors(d: dict) -> tuple[torch.Tensor, ...]:
    """x (1, T, C), wq (h·hd, C), wk (kv·hd, C), wq_norm et wk_norm (hd,) : les w des gains 1 + w."""
    g = torch.Generator().manual_seed(d["seed"])
    C, h, kv, hd, T = d["C"], d["h"], d["kv"], d["hd"], d["T"]
    x = torch.randn(1, T, C, generator=g, dtype=torch.float64)
    wq = torch.randn(h * hd, C, generator=g, dtype=torch.float64) * 0.5
    wk = torch.randn(kv * hd, C, generator=g, dtype=torch.float64) * 0.5
    gq = torch.rand(hd, generator=g, dtype=torch.float64) - 0.5
    gk = torch.rand(hd, generator=g, dtype=torch.float64) - 0.5
    return x, wq, wk, gq, gk


def _rope(t: torch.Tensor, theta: float) -> torch.Tensor:
    """t (têtes, T, d) tourné aux positions 0 .. T − 1, par moitiés (i avec i + d/2)."""
    T, d = t.shape[-2], t.shape[-1]
    inv = 1.0 / theta ** (torch.arange(0, d, 2, dtype=t.dtype) / d)
    ang = torch.arange(T, dtype=t.dtype)[:, None] * inv[None, :]
    cos, sin = ang.cos(), ang.sin()
    a, b = t[..., : d // 2], t[..., d // 2 :]
    return torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)


def ref_scores(x, wq, wk, gq, gk, n_heads, n_kv_heads, qpas, theta, *, bug: str = ""):
    """Scores (h, T, T) d'une couche Gemma 3, sans masque : découpage en têtes, RMSNorm par tête
    (gains 1 + w partagés par les têtes, eps 1e-6), RoPE par moitiés, tête i de q face à la tête
    i // (h / kv) de k, échelle query_pre_attn_scalar^(−1/2)."""
    T = x.shape[1]
    hd = wq.shape[0] // n_heads
    q = (x[0] @ wq.T).view(T, n_heads, hd).transpose(0, 1)  # (h, T, hd)
    k = (x[0] @ wk.T).view(T, n_kv_heads, hd).transpose(0, 1)

    def norm(t, w):
        gain = w if bug == "gain_w" else 1 + w
        if bug == "largeur":  # OLMo : une moyenne des carrés sur toutes les têtes d'un jeton
            u = t.transpose(0, 1).reshape(T, -1)
            u = u * torch.rsqrt(u.pow(2).mean(-1, keepdim=True) + EPS)
            return u.view(T, t.shape[0], hd).transpose(0, 1) * gain
        return t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + EPS) * gain

    if bug == "apres_rope":
        q, k = norm(_rope(q, theta), gq), norm(_rope(k, theta), gk)
    else:
        q = _rope(norm(q, gq), theta)
        k = _rope(k if bug == "sans_norme_k" else norm(k, gk), theta)
    rep = n_heads // n_kv_heads
    which = [i % n_kv_heads if bug == "groupes_entrelaces" else i // rep for i in range(n_heads)]
    sc = q @ k[which].transpose(-2, -1)
    return sc * (hd if bug == "echelle_hd" else qpas) ** -0.5


SCORE_BUGS = ["gain_w", "largeur", "apres_rope", "sans_norme_k", "groupes_entrelaces", "echelle_hd"]


def run_scores(fn, d: dict) -> list[int]:
    x, wq, wk, gq, gk = score_tensors(d)
    with torch.no_grad():
        out = fn(
            x.clone(), wq.clone(), wk.clone(), gq.clone(), gk.clone(),
            d["h"], d["kv"], d["qpas"], d["theta"],
        )  # fmt: skip
    out = torch.as_tensor(out)
    if tuple(out.shape) != (d["h"], d["T"], d["T"]):
        raise ValueError("forme attendue : (n_heads, T, T)")
    return [floor_milli(float(v)) for v in out.reshape(-1)]


# ------------------------------------------------------------------ E6 : local / global


def cache_answer(e: dict) -> list[int]:
    """[globales, octets anneau 5:1, octets tout global, floor(1000 · rapport)], bfloat16."""
    L, T, W = e["L"], e["T"], e["W"]
    G = sum(1 for i in range(L) if (i + 1) % 6 == 0)
    per_token = 2 * e["b"] * e["kv"] * e["hd"] * 2
    ring = per_token * (G * T + (L - G) * (W - 1))
    full = per_token * L * T
    return [G, ring, full, math.floor(1000 * ring / full)]


# ------------------------------------------------------------------- génération


def generate(rng: random.Random) -> list[dict[str, Any]]:
    h1 = rng.choice([8, 16, 32])
    e1 = {
        "V": rng.choice([32000, 32768, 131072]),
        "C": h1 * rng.choice([64, 128]),
        "L": rng.choice([24, 32, 40, 56]),
        "h": h1,
        "kv": rng.choice([h1 // 4, h1 // 8]),
        "H": rng.choice([8192, 14336, 16384]),
        "W": rng.choice([2048, 4096, 8192]),
        "liee": rng.choice([True, False]),
    }

    while True:
        cap = rng.randint(3, 5)
        d2 = {"cap": cap, "morceaux": [2, 1, cap + rng.randint(1, 3), 1, 1, rng.randint(2, 3)]}
        ref = run_ring(ref_ring, d2)
        if _bugs_all_differ(
            ref,
            [
                lambda b=b, d2=d2: run_ring(lambda *a, b=b: ref_ring(*a, bug=b), d2)
                for b in RING_BUGS
            ],
        ):
            break

    ws = [-0.5, -0.25, 0.25, 0.5, 1.0]
    while True:
        d3 = {
            "x": [rng.randint(-3, 3) for _ in range(4)],
            "A": [[rng.randint(-2, 2) for _ in range(4)] for _ in range(4)],
            "M": [[rng.randint(-2, 2) for _ in range(4)] for _ in range(4)],
            **{f"w{i}": [rng.choice(ws) for _ in range(4)] for i in range(1, 5)},
        }
        if sum(v != 0 for v in d3["x"]) < 3:
            continue
        if sum(v * v for v in matvec(d3["A"], d3["x"])) < 4:  # branche presque nulle
            continue
        h = sandwich_vec({**d3, "M": [[0] * 4] * 4})
        if sum(v * v for v in matvec(d3["M"], h)) < 4:
            continue
        if not _far(sandwich_vec(d3)):
            continue
        ref = e3_answer(d3)
        if all([floor_milli(v) for v in sandwich_vec(d3, k)] != ref for k in SANDWICH_BUGS):
            break

    while True:
        d4 = {"seed": rng.randint(1, 10**6), "T": 3, "C": 4, "H": rng.choice([6, 8])}
        x, wg, wu, wd = geglu_tensors(d4)
        if not _far(ref_geglu(x, wg, wu, wd).reshape(-1).tolist()):
            continue
        ref = run_geglu(ref_geglu, d4)
        if _bugs_all_differ(
            ref,
            [
                lambda b=b, d4=d4: run_geglu(lambda *a, b=b: ref_geglu(*a, bug=b), d4)
                for b in GEGLU_BUGS
            ],
        ):
            break

    while True:
        hd = rng.choice([4, 6, 8])
        d5 = {
            "seed": rng.randint(1, 10**6),
            "C": 8,
            "h": 4,
            "kv": 2,
            "hd": hd,
            "T": rng.choice([3, 4]),
            "qpas": rng.choice([v for v in (3, 5, 12, 16) if v != hd]),
            "theta": rng.choice([100.0, 10000.0]),
        }
        with torch.no_grad():
            raw = ref_scores(
                *score_tensors(d5), d5["h"], d5["kv"], d5["qpas"], d5["theta"]
            ).reshape(-1)
        if not _far(raw.tolist()):
            continue
        ref = run_scores(ref_scores, d5)
        if _bugs_all_differ(
            ref,
            [
                lambda b=b, d5=d5: run_scores(lambda *a, b=b: ref_scores(*a, bug=b), d5)
                for b in SCORE_BUGS
            ],
        ):
            break

    while True:
        e6 = {
            "L": rng.choice([26, 34, 46, 48, 62]),
            "kv": rng.choice([1, 4, 8, 16]),
            "hd": rng.choice([128, 256]),
            "W": rng.choice([512, 1024, 4096]),
            "T": rng.choice([8192, 32768, 131072]),
            "b": rng.choice([1, 2]),
        }
        _, ring, full, _ = cache_answer(e6)
        if far_from_edge(ring / full):  # rapport loin d'un millième entier
            break

    anki = rng.sample(range(len(ANKI_POOL)), 4)
    return [
        {
            "id": "E1",
            "type": "calcul",
            "etape": "Mistral : la fenêtre partout",
            "titre": "Un modèle de type Mistral à la main",
            "enonce": (
                "Un modèle de type Mistral : le Llama de S3-1 (V jetons, dimension C, L blocs, h "
                "têtes de requêtes et kv têtes de clés/valeurs de taille hd = C / h, SwiGLU de "
                "largeur H, aucun biais, deux RMSNorm de C gains par bloc, une RMSNorm finale, "
                "tête de sortie sauf si liee = true), avec une fenêtre glissante de W clés sur "
                "TOUTES les couches. Donne le nombre total de paramètres, celui d'un bloc, puis le "
                "champ réceptif de la dernière couche en positions. "
                "`E1 = [total, par_bloc, champ_receptif]`."
            ),
            "donnees": e1,
            "indices": [
                "q et o : C × h·hd chacune ; k et v : C × kv·hd chacune.",
                "La fenêtre n'ajoute aucun paramètre : seul le masque change.",
                "Chaque couche recule d'au plus W − 1 positions ; Mistral 7B : 32 × 4 095.",
            ],
        },
        {
            "id": "E2",
            "type": "code",
            "etape": "Le cache circulaire",
            "titre": "ring_update",
            "enonce": (
                "Dans `exercises/S3-5/porte_s3_5.py`, écris `ring_update(buf, positions)` pour "
                "UNE couche glissante, sans tenseurs : buf est une liste Python de W − 1 cases "
                "(−1 = case vide) que tu modifies EN PLACE ; positions est la liste des positions "
                "absolues du morceau (consécutives, croissantes). Rends ce que voit ce pas : les "
                "positions des cases pleines dans l'ordre des cases, puis celles du morceau. "
                "Ensuite seulement, écris : la position p va dans la case p mod (W − 1), et seules "
                "les W − 1 dernières positions du morceau restent."
            ),
            "donnees": d2,
            "indices": [
                "Lis d'abord, écris ensuite : le morceau voit tout le passé gardé, puis lui-même.",
                "Une case à −1 n'a jamais été écrite : ne la rends pas.",
                "Morceau plus long que l'anneau : seules ses W − 1 dernières positions restent.",
            ],
        },
        {
            "id": "E3",
            "type": "calcul",
            "etape": "RMSNorm (1 + w) et normes sandwich",
            "titre": "Un bloc Gemma 3 à la main",
            "enonce": (
                "Un seul jeton x (dimension 4) ; la branche d'attention est réduite à une matrice "
                "A, la branche MLP à une matrice M. RMSNorm de Gemma : N(v, w) = (1 + w) ⊙ v / "
                "√(moyenne(v²) + 1e-6). Bloc sandwich : h = x + N(A·N(x, w1), w2), puis "
                "sortie = h + N(M·N(h, w3), w4). Donne les 4 coordonnées de la sortie en "
                "floor(1000·x). `E3 = [y0, y1, y2, y3]`."
            ),
            "donnees": d3,
            "indices": [
                "Quatre normes : avant ET après chaque branche ; le flux x n'est jamais normé.",
                "Le gain est 1 + w : w = −0,5 divise par deux, w = 1 double.",
                "La deuxième branche lit h, après la première addition.",
            ],
        },
        {
            "id": "E4",
            "type": "code",
            "etape": "√d et GeGLU",
            "titre": "geglu",
            "enonce": (
                "Dans le même fichier, écris `geglu(x, w_gate, w_up, w_down)` : x (T, C), w_gate "
                "et w_up (H, C), w_down (C, H), en float64. Sortie (T, C) = (gelu(x·w_gateᵀ) ⊙ "
                "x·w_upᵀ)·w_downᵀ, avec la GELU approchée par tanh : gelu(a) = 0,5·a·(1 + "
                "tanh(√(2/π)·(a + 0,044715·a³)))."
            ),
            "donnees": d4,
            "indices": [
                "La GELU s'applique à la branche gate, pas à up.",
                'torch.nn.functional.gelu(a, approximate="tanh") calcule la même chose.',
                "La GELU exacte (avec erf) diffère de moins de 5e-4 : assez pour changer floor.",
            ],
        },
        {
            "id": "E5",
            "type": "code",
            "etape": "L'attention de Gemma 3",
            "titre": "gemma_scores",
            "enonce": (
                "Dans le même fichier, écris `gemma_scores(x, wq, wk, gq, gk, n_heads, "
                "n_kv_heads, qpas, theta)` : x (1, T, C) ; wq (h·hd, C) ; wk (kv·hd, C) ; gq et "
                "gk (hd,) les paramètres w de q_norm et k_norm (gain 1 + w), en float64. Comme "
                "Gemma 3 : q = x·wqᵀ et k = x·wkᵀ, découpés en têtes de hd ; RMSNorm TÊTE PAR "
                "TÊTE (moyenne des carrés sur hd valeurs, eps = 1e-6, mêmes gains pour toutes les "
                "têtes) ; puis RoPE par moitiés (la coordonnée i tourne avec i + hd/2, fréquences "
                "theta^(−2i/hd), positions 0 .. T − 1) ; la tête i de q face à la tête "
                "i // (h / kv) de k ; scores q·kᵀ × qpas^(−1/2) (pas hd^(−1/2)), SANS masque. "
                "Sortie (n_heads, T, T)."
            ),
            "donnees": d5,
            "indices": [
                "Norme d'abord, RoPE ensuite, comme dans Qwen3 (S3-2) — mais gain 1 + w.",
                "L'échelle vient de query_pre_attn_scalar, découplée de head_dim.",
                "Têtes 0 et 1 de q -> tête 0 de k ; têtes 2 et 3 -> tête 1 (h = 4, kv = 2).",
            ],
        },
        {
            "id": "E6",
            "type": "calcul",
            "etape": "Cinq locales pour une globale",
            "titre": "Mémoire du cache au motif 5:1",
            "enonce": (
                "Un modèle de L couches au motif de Gemma 3 : la couche numéro i (à partir de 0) "
                "est globale si (i + 1) est un multiple de 6, locale sinon. Les locales ont une "
                "fenêtre de W clés et un cache circulaire ; kv têtes de clés/valeurs de taille hd ; "
                "bfloat16 (2 octets) ; lot de b séquences ; T jetons déjà vus (T > W). Donne le "
                "nombre de couches globales, la taille du cache, celle qu'il aurait si toutes les "
                "couches étaient globales, puis floor(1000 · rapport). "
                "`E6 = [globales, octets_5_1, octets_tout_global, rapport]`."
            ),
            "donnees": e6,
            "indices": [
                "26 couches : les globales sont les numéros 5, 11, 17 et 23.",
                "Une couche locale garde W − 1 cases ; une globale, les T jetons.",
                "Par couche et par jeton : 2 (k et v) × b × kv × hd × 2 octets.",
            ],
        },
        {
            "id": "E7",
            "type": "expliquer",
            "etape": "Les modèles complets",
            "titre": "Explication notée",
            "enonce": (
                "Explique au tuteur (10 à 20 lignes) ce que Mistral change au Llama de S3-1, puis "
                "ce que Gemma 3 change, et pourquoi : fenêtre sur toutes les couches et champ "
                "réceptif, cache circulaire (ce qu'il apporte, ce qu'il n'apporte pas), normes "
                "sandwich, gain 1 + w, embedding × √d arrondi au type des poids, GeGLU, QK-norm "
                "par tête et query_pre_attn_scalar, motif 5:1 avec deux RoPE, plafond des logits "
                "finaux (et pourquoi on refuse attn_logit_softcapping). Appuie-toi sur CAP-S3-019. "
                "Grille /20 : exactitude 8, pourquoi 6, limites 4, clarté 2. "
                'Note ≥ 16 -> jeton `E7 = "..."`.'
            ),
            "donnees": {"sel_tuteur": new_salt(), "note_min": 16},
            "indices": [
                "CAP-S3-019 section 3 : Mistral mini, un jeton à distance 10 ne change rien (0).",
                "Section 5 : Gemma3TextConfig() à 131 072 jetons, 2,34 Gio au motif 5:1, 13,00 tout "
                "global.",
                "Section 8 : l'anneau ne décode pas plus vite ici ; il écrit en place, une fois "
                "alloué.",
            ],
        },
        {
            "id": "E8",
            "type": "anki",
            "etape": "Révision J+1",
            "titre": "Cartes Anki J+1",
            "enonce": "Au moins un jour après le début de S3-5, sans notes : `E8 = [r1, r2, r3, r4]`.",
            "donnees": {"cartes": [ANKI_POOL[i][0] for i in anki], "idx": anki},
            "indices": [
                "Révise companions/anki/S3-5.csv.",
                "La réponse attendue est le début du dos de la carte, avant le tiret long.",
                "Les nombres sans guillemets ni espaces, les mots entre guillemets.",
            ],
        },
    ]


SKELETON = '''"""Porte S3-5 : ton code. Lance `uv run python porte.py check S3-5`."""

import torch  # noqa: F401


def ring_update(buf, positions):
    """E2 : une couche glissante ; buf (W - 1 cases, -1 = vide) modifié en place ; rend ce que
    voit le pas (cases pleines dans l'ordre des cases, puis le morceau)."""
    raise NotImplementedError


def geglu(x, w_gate, w_up, w_down):
    """E4 : (gelu_tanh(x @ w_gate.T) * (x @ w_up.T)) @ w_down.T, sortie (T, C)."""
    raise NotImplementedError


def gemma_scores(x, wq, wk, gq, gk, n_heads, n_kv_heads, qpas, theta):
    """E5 : scores (n_heads, T, T) d'une couche Gemma 3 (QK-norm par tête, gain 1 + w), sans masque."""
    raise NotImplementedError
'''

ANSWERS_TEMPLATE = """# Porte S3-5 : réponses sans code.
# E1 = [0, 0, 0]
# E3 = [0, 0, 0, 0]
# E6 = [0, 0, 0, 0]
# E7 = "jeton-du-tuteur"
# E8 = [0, 0, "", 0]
"""


def student_answers(gate: dict[str, Any], student_dir: Path) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    out: dict[str, Any] = {k: None for k in ex}
    code = student_dir / "porte_s3_5.py"
    if code.exists():
        mod = safe_call(lambda: load_student_module(code, "eleve_porte_s3_5"))
        if mod is not None:
            if hasattr(mod, "ring_update"):
                out["E2"] = safe_call(lambda: run_ring(mod.ring_update, ex["E2"]["donnees"]))
            if hasattr(mod, "geglu"):
                out["E4"] = safe_call(lambda: run_geglu(mod.geglu, ex["E4"]["donnees"]))
            if hasattr(mod, "gemma_scores"):
                out["E5"] = safe_call(lambda: run_scores(mod.gemma_scores, ex["E5"]["donnees"]))
    toml_path = student_dir / "reponses.toml"
    if toml_path.exists():
        data = safe_call(lambda: tomllib.loads(toml_path.read_text(encoding="utf-8"))) or {}
        for k in ("E1", "E3", "E6", "E7", "E8"):
            if k in data:
                out[k] = data[k]
    return out
