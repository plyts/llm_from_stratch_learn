"""Porte du bloc S3-4 (OLMo 2 → OLMo 3 : normes à la sortie des branches, QK-norm sur la largeur,
fenêtre glissante, cache à fenêtre).

Sa clé ouvre S3-5. Réponses entières quand c'est possible ; valeurs réelles comparées par
floor(1000·x), tirages gardés seulement loin des bords (marge 0,02) ; chaque bug connu doit changer
la réponse sur les données tirées (leçon d'ERR-0014). Aucun exercice ne demande les vrais poids.
"""

from __future__ import annotations

import math
import random
import tomllib
from pathlib import Path
from typing import Any

import torch

from ..core import far_from_edge, floor_milli, load_student_module, new_salt, safe_call

TITRE = "S3-4 OLMo 2 → OLMo 3 : normes à la sortie, QK-norm sur la largeur, fenêtre glissante"
EPS = 1e-6

ANKI_POOL = [
    ("Couches (blocs) d'OLMo-2-0425-1B ?", 16),
    ("Têtes de clés/valeurs d'OLMo-2-0425-1B (16 têtes de requêtes) ?", 16),
    ("Largeur de la fenêtre glissante d'OLMo 3 7B, en jetons ?", 4096),
    ("Couches glissantes pour une couche globale dans le motif d'OLMo 3 ?", 3),
    ("Jetons gardés en cache par une couche glissante de fenêtre 4096 ?", 4095),
    ("Nombre de gains de q_norm dans un bloc d'OLMo-2-0425-1B (16 têtes de 128) ?", 2048),
    ("OLMo 2 a-t-il une RMSNorm à l'entrée de ses branches ? (oui/non)", "non"),
    ("rope_theta d'OLMo-2-0425-1B ?", 500000),
    ("Couches globales dans OLMo 3 7B (32 couches) ?", 8),
    ("Paramètres d'OLMo-2-0425-1B, en millions (arrondi à l'unité) ?", 1485),
]


def _far(vals: list[float]) -> bool:
    return all(math.isfinite(v) and far_from_edge(v) for v in vals)


def _bugs_all_differ(ref, variants) -> bool:
    return all(safe_call(fn) != ref for fn in variants)


# ------------------------------------------------------------------ E1 : le bloc OLMo 2 à la main


def rms_norm(v: list[float], g: list[float], eps: float = EPS) -> list[float]:
    inv = 1.0 / math.sqrt(sum(x * x for x in v) / len(v) + eps)
    return [gi * x * inv for gi, x in zip(g, v, strict=True)]


def matvec(A: list[list[float]], x: list[float]) -> list[float]:
    return [sum(a * b for a, b in zip(row, x, strict=True)) for row in A]


def add(a: list[float], b: list[float]) -> list[float]:
    return [x + y for x, y in zip(a, b, strict=True)]


def block_vec(d: dict, kind: str = "olmo") -> list[float]:
    """Un jeton, branches linéaires A (attention) et M (MLP), gains g1, g2.

    olmo : h = x + N1(Ax) ; sortie = h + N2(Mh). pre (Llama) : x + A·N1(x), puis h + M·N2(h).
    post (Transformer d'origine) : N1(x + Ax), puis N2(h + Mh). sans_n2 : MLP sans norme de sortie.
    """
    x, A, M, g1, g2 = d["x"], d["A"], d["M"], d["g1"], d["g2"]
    if kind == "pre":
        h = add(x, matvec(A, rms_norm(x, g1)))
        return add(h, matvec(M, rms_norm(h, g2)))
    if kind == "post":
        h = rms_norm(add(x, matvec(A, x)), g1)
        return rms_norm(add(h, matvec(M, h)), g2)
    h = add(x, rms_norm(matvec(A, x), g1))
    if kind == "sans_n2":
        return add(h, matvec(M, h))
    return add(h, rms_norm(matvec(M, h), g2))


BLOCK_BUGS = ["pre", "post", "sans_n2"]


def e1_answer(d: dict) -> list[int]:
    return [floor_milli(v) for v in block_vec(d)]


# ------------------------------------------------------------------ E2 : scores avec QK-norm


def score_tensors(d: dict) -> tuple[torch.Tensor, ...]:
    """x (1, T, C), wq (h·hd, C), wk (kv·hd, C), gq (h·hd,), gk (kv·hd,)."""
    g = torch.Generator().manual_seed(d["seed"])
    C, h, kv, hd, T = d["C"], d["h"], d["kv"], d["hd"], d["T"]
    x = torch.randn(1, T, C, generator=g)
    wq = torch.randn(h * hd, C, generator=g) * 0.5
    wk = torch.randn(kv * hd, C, generator=g) * 0.5
    gq = 0.5 + 1.5 * torch.rand(h * hd, generator=g)
    gk = 0.5 + 1.5 * torch.rand(kv * hd, generator=g)
    return x, wq, wk, gq, gk


def _rope(t: torch.Tensor, theta: float, pairs: bool = False) -> torch.Tensor:
    """t (heads, T, d) tourné aux positions 0 .. T − 1 ; moitiés (i, i + d/2), ou paires voisines."""
    T, d = t.shape[-2], t.shape[-1]
    inv = 1.0 / theta ** (torch.arange(0, d, 2, dtype=t.dtype) / d)
    ang = torch.arange(T, dtype=t.dtype)[:, None] * inv[None, :]
    cos, sin = ang.cos(), ang.sin()
    a, b = (t[..., 0::2], t[..., 1::2]) if pairs else (t[..., : d // 2], t[..., d // 2 :])
    ra, rb = a * cos - b * sin, a * sin + b * cos
    if pairs:
        return torch.stack([ra, rb], dim=-1).flatten(-2)
    return torch.cat([ra, rb], dim=-1)


def ref_scores(x, wq, wk, gq, gk, n_heads, n_kv_heads, theta, *, bug: str = ""):
    """Scores (h, T, T) d'une couche OLMo, sans masque : QK-norm sur toute la largeur de q (et de
    k), découpage en têtes, RoPE par moitiés, tête i de q face à la tête i // (h / kv) de k,
    échelle 1/√hd."""
    T = x.shape[1]
    hd = wq.shape[0] // n_heads
    q, k = x[0] @ wq.T, x[0] @ wk.T  # (T, h·hd), (T, kv·hd)

    def norm(t, g, heads):
        if bug == "par_tete":
            u = t.view(T, heads, hd)
            u = u * torch.rsqrt(u.pow(2).mean(-1, keepdim=True) + EPS)
            return u.reshape(T, heads * hd) * g
        return t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + EPS) * g

    def heads_of(t, heads):
        return t.view(T, heads, hd).transpose(0, 1)

    pairs = bug == "paires"
    if bug == "norme_apres_rope":
        q = _rope(heads_of(q, n_heads), theta).transpose(0, 1).reshape(T, -1)
        k = _rope(heads_of(k, n_kv_heads), theta).transpose(0, 1).reshape(T, -1)
        q, k = (
            heads_of(norm(q, gq, n_heads), n_heads),
            heads_of(norm(k, gk, n_kv_heads), n_kv_heads),
        )
    else:
        q = norm(q, gq, n_heads)
        if bug != "sans_norme_k":
            k = norm(k, gk, n_kv_heads)
        q = _rope(heads_of(q, n_heads), theta, pairs)
        k = _rope(heads_of(k, n_kv_heads), theta, pairs)
    rep = n_heads // n_kv_heads
    which = [i % n_kv_heads if bug == "groupes_entrelaces" else i // rep for i in range(n_heads)]
    sc = q @ k[which].transpose(-2, -1)
    return sc if bug == "sans_echelle" else sc * hd**-0.5


SCORE_BUGS = [
    "par_tete",
    "norme_apres_rope",
    "sans_norme_k",
    "paires",
    "groupes_entrelaces",
    "sans_echelle",
]


def run_scores(fn, d: dict) -> list[int]:
    x, wq, wk, gq, gk = score_tensors(d)
    with torch.no_grad():
        out = fn(
            x.clone(), wq.clone(), wk.clone(), gq.clone(), gk.clone(),
            d["h"], d["kv"], d["theta"],
        )  # fmt: skip
    out = torch.as_tensor(out)
    if tuple(out.shape) != (d["h"], d["T"], d["T"]):
        raise ValueError("forme attendue : (n_heads, T, T)")
    return [floor_milli(float(v)) for v in out.reshape(-1)]


# ------------------------------------------------------------------ E3 : paramètres


def olmo_params(e: dict) -> list[int]:
    """[total, par bloc] d'un modèle de type OLMo 2 (aucun biais, QK-norm sur la largeur)."""
    C, h, kv, H = e["C"], e["h"], e["kv"], e["H"]
    hd = C // h
    block = 2 * C * h * hd + 2 * C * kv * hd + h * hd + kv * hd + 3 * C * H + 2 * C
    head = 0 if e["liee"] else e["V"] * C
    return [e["V"] * C + e["L"] * block + C + head, block]


# ------------------------------------------------------------------ E4 : masque de fenêtre


def ref_mask(q_pos: torch.Tensor, k_pos: torch.Tensor, window, *, bug: str = "") -> torch.Tensor:
    diff = q_pos[:, None] - k_pos[None, :]
    ok = torch.ones_like(diff, dtype=torch.bool) if bug == "non_causal" else diff >= 0
    if window is not None and bug != "sans_fenetre":
        if bug == "une_de_trop":
            ok &= diff <= window
        elif bug == "une_de_moins":
            ok &= diff < window - 1
        else:
            ok &= diff < window
    return ok


MASK_BUGS = ["non_causal", "sans_fenetre", "une_de_trop", "une_de_moins"]


def run_mask(fn, d: dict) -> list[list[list[int]]]:
    out = []
    for c in d["cas"]:
        q, k = torch.tensor(c["q"]), torch.tensor(c["k"])
        m = torch.as_tensor(fn(q.clone(), k.clone(), c["W"]))
        if tuple(m.shape) != (len(c["q"]), len(c["k"])):
            raise ValueError("forme attendue : (len(q_pos), len(k_pos))")
        out.append([[int(bool(v)) for v in row] for row in m.tolist()])
    return out


# ------------------------------------------------------------------ E5 : champ réceptif


def e5_answer(d: dict) -> list[int]:
    reach = d["L"] * (d["W"] - 1)
    return [reach, max(0, d["t1"] - reach), max(0, d["t2"] - reach), d["L2"] // 4]


# ------------------------------------------------------------------ E6 : cache à fenêtre


def cache_answer(e: dict) -> list[int]:
    """[octets avec fenêtre, octets tout global, floor(1000 · rapport)], bfloat16."""
    per_token = 2 * e["b"] * e["kv"] * e["hd"] * 2
    G, L, T, W = e["G"], e["L"], e["T"], e["W"]
    win = per_token * (G * T + (L - G) * min(T, W - 1))
    full = per_token * L * T
    return [win, full, math.floor(1000 * win / full)]


# ------------------------------------------------------------------- génération


def generate(rng: random.Random) -> list[dict[str, Any]]:
    while True:
        d1 = {
            "x": [rng.randint(-3, 3) for _ in range(4)],
            "A": [[rng.randint(-2, 2) for _ in range(4)] for _ in range(4)],
            "M": [[rng.randint(-2, 2) for _ in range(4)] for _ in range(4)],
            "g1": [rng.choice([0.5, 1.0, 1.5, 2.0]) for _ in range(4)],
            "g2": [rng.choice([0.5, 1.0, 1.5, 2.0]) for _ in range(4)],
        }
        if sum(v != 0 for v in d1["x"]) < 3:
            continue
        ax = matvec(d1["A"], d1["x"])
        if sum(v * v for v in ax) < 4:  # branche presque nulle : eps compterait
            continue
        h = add(d1["x"], rms_norm(ax, d1["g1"]))
        if sum(v * v for v in matvec(d1["M"], h)) < 4:
            continue
        if not _far(block_vec(d1)):
            continue
        ref = e1_answer(d1)
        if all([floor_milli(v) for v in block_vec(d1, k)] != ref for k in BLOCK_BUGS):
            break

    while True:
        d2 = {
            "seed": rng.randint(1, 10**6),
            "C": 8,
            "h": 4,
            "kv": 2,
            "hd": rng.choice([4, 6]),  # hd = 2 : moitiés et paires voisines confondues
            "T": rng.choice([3, 4]),
            "theta": rng.choice([100.0, 10000.0]),
        }
        with torch.no_grad():
            raw = ref_scores(*score_tensors(d2), d2["h"], d2["kv"], d2["theta"]).reshape(-1)
        if not _far(raw.tolist()):
            continue
        ref = run_scores(ref_scores, d2)
        if _bugs_all_differ(
            ref,
            [
                lambda b=b, d2=d2: run_scores(lambda *a, b=b: ref_scores(*a, bug=b), d2)
                for b in SCORE_BUGS
            ],
        ):
            break

    h3 = rng.choice([8, 16, 32])
    e3 = {
        "V": rng.choice([50304, 100352, 100278]),
        "C": h3 * rng.choice([64, 128]),
        "L": rng.choice([12, 16, 24, 32]),
        "h": h3,
        "kv": rng.choice([h3, h3 // 4]),
        "H": rng.choice([5504, 8192, 11008]),
        "liee": rng.choice([True, False]),
    }

    while True:
        W = rng.randint(2, 4)
        T = rng.randint(W + 2, 7)
        p = rng.randint(10, 40)
        d4 = {
            "cas": [
                {"q": list(range(T)), "k": list(range(T)), "W": W},  # préremplissage
                {"q": [p], "k": list(range(p - W + 1, p + 1)), "W": W},  # un pas, cache plein
                {"q": [p, p + 1, p + 2], "k": list(range(p - W + 1, p + 3)), "W": W},  # morceau
                {"q": [p, p + 1], "k": list(range(p - 3, p + 2)), "W": None},  # couche globale
            ]
        }
        ref = run_mask(ref_mask, d4)
        if _bugs_all_differ(
            ref,
            [
                lambda b=b, d4=d4: run_mask(lambda *a, b=b: ref_mask(*a, bug=b), d4)
                for b in MASK_BUGS
            ],
        ):
            break

    L5, W5 = rng.randint(3, 12), rng.choice([64, 128, 256, 512, 1024])
    reach = L5 * (W5 - 1)
    d5 = {
        "L": L5,
        "W": W5,
        "t1": reach + rng.randint(10, 5000),
        "t2": rng.randint(1, reach - 1),
        "L2": rng.choice([16, 24, 32, 48, 64]),
    }

    while True:
        e6 = {
            "L": rng.choice([16, 24, 32, 48]),
            "kv": rng.choice([4, 8, 32]),
            "hd": rng.choice([64, 128]),
            "W": rng.choice([512, 1024, 4096]),
            "T": rng.choice([8192, 16384, 32768, 65536]),
            "b": rng.choice([1, 2, 4]),
        }
        e6["G"] = e6["L"] // 4
        win, full, _ = cache_answer(e6)
        if far_from_edge(win / full):  # rapport loin d'un millième entier
            break

    anki = rng.sample(range(len(ANKI_POOL)), 4)
    return [
        {
            "id": "E1",
            "type": "calcul",
            "etape": "Normes à la sortie des branches",
            "titre": "Un bloc OLMo 2 à la main",
            "enonce": (
                "Un seul jeton x (dimension 4). Avec un seul jeton, la branche d'attention se "
                "réduit à une matrice : on la note A ; la branche MLP est remplacée par une "
                "matrice M. RMSNorm : N(v) = g ⊙ v / √(moyenne(v²) + 1e-6). Bloc OLMo 2 : "
                "h = x + N1(A·x), puis sortie = h + N2(M·h), avec les gains g1 et g2. Donne les "
                "4 coordonnées de la sortie en floor(1000·x). `E1 = [y0, y1, y2, y3]`."
            ),
            "donnees": d1,
            "indices": [
                "La norme s'applique à la SORTIE de la branche (A·x), pas à son entrée x.",
                "x n'est jamais normé : il passe tel quel dans l'addition.",
                "La deuxième branche lit h (après la première addition), pas x.",
            ],
        },
        {
            "id": "E2",
            "type": "code",
            "etape": "QK-norm sur toute la largeur",
            "titre": "olmo_scores",
            "enonce": (
                "Dans `exercises/S3-4/porte_s3_4.py`, écris `olmo_scores(x, wq, wk, gq, gk, "
                "n_heads, n_kv_heads, theta)` : x (1, T, C) ; wq (h·hd, C) ; wk (kv·hd, C) ; gq "
                "(h·hd,) et gk (kv·hd,) les gains de q_norm et k_norm. Comme OLMo 2 : q = x·wqᵀ et "
                "k = x·wkᵀ, puis une RMSNorm sur TOUTE la largeur (h·hd pour q, kv·hd pour k, "
                "eps = 1e-6) ; ensuite seulement, découpage en têtes de hd ; RoPE par moitiés "
                "(la coordonnée i tourne avec i + hd/2, fréquences theta^(−2i/hd), positions "
                "0 .. T − 1) ; la tête i de q face à la tête i // (h / kv) de k ; scores "
                "q·kᵀ × hd^(−1/2), SANS masque. Sortie (n_heads, T, T)."
            ),
            "donnees": d2,
            "indices": [
                "La moyenne des carrés porte sur h·hd valeurs à la fois, pas sur hd.",
                "Norme d'abord, RoPE ensuite : les gains multiplient des coordonnées non tournées.",
                "Têtes 0 et 1 de q -> tête 0 de k ; têtes 2 et 3 -> tête 1 (h = 4, kv = 2).",
            ],
        },
        {
            "id": "E3",
            "type": "calcul",
            "etape": "Le modèle OLMo 2",
            "titre": "Paramètres d'un modèle de type OLMo 2",
            "enonce": (
                "V jetons, dimension C, L blocs, h têtes de requêtes et kv têtes de clés/valeurs "
                "de taille hd = C / h, SwiGLU de largeur H, aucun biais. Par bloc : q, k, v, o ; "
                "q_norm (h·hd gains) et k_norm (kv·hd gains) ; SwiGLU (3 matrices) ; deux RMSNorm "
                "de sortie de C gains. Plus l'embedding, une RMSNorm finale, et la tête de sortie "
                "sauf si elle est liée (liee = true). `E3 = [total, par_bloc]`."
            ),
            "donnees": e3,
            "indices": [
                "q et o : C × h·hd chacune ; k et v : C × kv·hd chacune.",
                "Pas de RMSNorm d'entrée : deux normes de C par bloc, pas plus.",
                "OLMo-2-0425-1B : 67 117 056 par bloc et 1 484 916 736 au total (tête non liée).",
            ],
        },
        {
            "id": "E4",
            "type": "code",
            "etape": "Fenêtre glissante",
            "titre": "window_mask",
            "enonce": (
                "Dans le même fichier, écris `window_mask(q_pos, k_pos, window)` : q_pos (T,) et "
                "k_pos (S,) des positions ABSOLUES (entiers), window un entier W ou None. Rends un "
                "tenseur booléen (T, S), True quand la requête voit la clé : causal (k ≤ q) et, si "
                "W n'est pas None, q − k < W (W clés au plus, la requête comprise). Les cas tirés "
                "comprennent des clés venues d'un cache qui a oublié les plus anciennes."
            ),
            "donnees": d4,
            "indices": [
                "W = 3 : la requête 5 voit les clés 3, 4 et 5 ; pas la 2.",
                "Une différence q − k négative veut dire une clé du futur : masquée.",
                "window = None : une couche globale, seulement causale.",
            ],
        },
        {
            "id": "E5",
            "type": "calcul",
            "etape": "Types de couches et champ réceptif",
            "titre": "Jusqu'où remonte une pile de couches glissantes",
            "enonce": (
                "Une pile de L couches toutes glissantes, fenêtre W. 1) Combien de positions en "
                "arrière la dernière couche peut-elle atteindre ? 2) et 3) Quelle est la première "
                "position du texte qui peut influencer les logits de la position t1, puis t2 (0 si "
                "tout le début compte) ? 4) Combien de couches globales dans le motif d'OLMo 3 "
                "(trois glissantes, puis une globale) pour L2 couches ? "
                "`E5 = [recul, premiere_t1, premiere_t2, globales]`."
            ),
            "donnees": d5,
            "indices": [
                "Une couche glissante fait reculer d'au plus W − 1 positions (la requête compte).",
                "Les reculs s'additionnent d'une couche à l'autre.",
                "Le motif se répète tous les 4 blocs : la 4e, la 8e… sont globales.",
            ],
        },
        {
            "id": "E6",
            "type": "calcul",
            "etape": "Cache à fenêtre",
            "titre": "Mémoire du cache avec et sans fenêtre",
            "enonce": (
                "Modèle de L couches dont G globales et L − G glissantes de fenêtre W ; kv têtes "
                "de clés/valeurs de taille hd ; bfloat16 (2 octets) ; lot de b séquences ; T jetons "
                "déjà vus. Une couche globale garde k et v des T jetons ; une couche glissante, "
                "seulement de ceux dont le prochain jeton aura besoin. Donne la taille du cache, "
                "celle qu'il aurait si toutes les couches étaient globales, puis floor(1000 · "
                "rapport). `E6 = [octets_fenetre, octets_tout_global, rapport]`."
            ),
            "donnees": e6,
            "indices": [
                "Le prochain jeton voit W clés : la sienne (calculée à ce pas) et W − 1 en cache.",
                "Par couche et par jeton : 2 (k et v) × b × kv × hd × 2 octets.",
                "Au-delà de W, la part glissante ne grandit plus : seules les G globales grossissent.",
            ],
        },
        {
            "id": "E7",
            "type": "expliquer",
            "etape": "Vrais poids : OLMo 2 1B, et OLMo 3",
            "titre": "Explication notée",
            "enonce": (
                "Explique au tuteur (10 à 20 lignes) ce qu'OLMo 2 change au Llama de S3-1 et au "
                "Qwen3 de S3-2, puis ce qu'OLMo 3 ajoute, et pourquoi : normes à la sortie des "
                "branches (flux résiduel jamais normé), QK-norm sur toute la largeur, fenêtre "
                "glissante au motif 3:1, cache à fenêtre, RoPE par type de couche, YaRN laissé à "
                "S3-6. Appuie-toi sur CAP-S3-015 : logits égaux à transformers, flux résiduel bloc "
                "par bloc, part de chaque tête, perte avec une fenêtre sur des poids entraînés "
                "sans elle, mémoire du cache, poids projetés en mémoire (mmap). Grille /20 : "
                'exactitude 8, pourquoi 6, limites 4, clarté 2. Note ≥ 16 -> jeton `E7 = "..."`.'
            ),
            "donnees": {"sel_tuteur": new_salt(), "note_min": 16},
            "indices": [
                "CAP-S3-015 section 3 : RMS du flux de 0,145 (entrée) à 1,226 (sortie du bloc 15).",
                "Section 6 : perplexité 31,55 sans fenêtre, 93,58 au motif 3:1 avec W = 64.",
                "Section 7 : OLMo 3 7B à 65 536 jetons, 9 728 Mio contre 32 768 Mio (29,7 %).",
            ],
        },
        {
            "id": "E8",
            "type": "anki",
            "etape": "Révision J+1",
            "titre": "Cartes Anki J+1",
            "enonce": "Au moins un jour après le début de S3-4, sans notes : `E8 = [r1, r2, r3, r4]`.",
            "donnees": {"cartes": [ANKI_POOL[i][0] for i in anki], "idx": anki},
            "indices": [
                "Révise companions/anki/S3-4.csv.",
                "La réponse attendue est le début du dos de la carte, avant le tiret long.",
                "Les nombres sans guillemets ni espaces, les mots entre guillemets.",
            ],
        },
    ]


SKELETON = '''"""Porte S3-4 : ton code. Lance `uv run python porte.py check S3-4`."""

import torch  # noqa: F401


def olmo_scores(x, wq, wk, gq, gk, n_heads, n_kv_heads, theta):
    """E2 : scores (n_heads, T, T) d'une couche OLMo, QK-norm sur toute la largeur, sans masque."""
    raise NotImplementedError


def window_mask(q_pos, k_pos, window):
    """E4 : masque booléen (T, S) causal, et fenêtre de W clés si window n'est pas None."""
    raise NotImplementedError
'''

ANSWERS_TEMPLATE = """# Porte S3-4 : réponses sans code.
# E1 = [0, 0, 0, 0]
# E3 = [0, 0]
# E5 = [0, 0, 0, 0]
# E6 = [0, 0, 0]
# E7 = "jeton-du-tuteur"
# E8 = [0, 0, "", 0]
"""


def student_answers(gate: dict[str, Any], student_dir: Path) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    out: dict[str, Any] = {k: None for k in ex}
    code = student_dir / "porte_s3_4.py"
    if code.exists():
        mod = safe_call(lambda: load_student_module(code, "eleve_porte_s3_4"))
        if mod is not None:
            if hasattr(mod, "olmo_scores"):
                out["E2"] = safe_call(lambda: run_scores(mod.olmo_scores, ex["E2"]["donnees"]))
            if hasattr(mod, "window_mask"):
                out["E4"] = safe_call(lambda: run_mask(mod.window_mask, ex["E4"]["donnees"]))
    toml_path = student_dir / "reponses.toml"
    if toml_path.exists():
        data = safe_call(lambda: tomllib.loads(toml_path.read_text(encoding="utf-8"))) or {}
        for k in ("E1", "E3", "E5", "E6", "E7", "E8"):
            if k in data:
                out[k] = data[k]
    return out
