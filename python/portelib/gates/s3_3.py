"""Porte du bloc S3-3 (MoE type DeepSeek-V3 : MLA, routage, expert partagé, équilibrage).

Sa clé ouvre S3-4. Réponses entières quand c'est possible ; valeurs réelles comparées par
floor(1000·x), tirages gardés seulement loin des bords (marge 0,02) et sans quasi-égalité dans les
choix d'experts ; chaque bug connu doit changer la réponse sur les données tirées (leçon
d'ERR-0014). Aucun exercice ne demande les vrais poids.
"""

from __future__ import annotations

import math
import random
import tomllib
from pathlib import Path
from typing import Any

import torch

from ..core import far_from_edge, floor_milli, load_student_module, new_salt, safe_call

TITRE = "S3-3 MoE type DeepSeek-V3 : MLA, routage des experts, expert partagé, équilibrage"
EPS = 1e-6

ANKI_POOL = [
    ("Experts routés par bloc MoE de DeepSeek-V3 ?", 256),
    ("Experts routés choisis par jeton dans DeepSeek-V3 ?", 8),
    ("Experts partagés par bloc MoE de DeepSeek-V3 ?", 1),
    ("Valeurs mises en cache par jeton et par bloc dans la MLA de DeepSeek-V3 ?", 576),
    ("Le biais de routage change-t-il les poids des experts choisis ? (oui/non)", "non"),
    (
        "Fonction de score du routeur de DeepSeek-V3 ? (sigmoide ou softmax, sans accent)",
        "sigmoide",
    ),
    ("Groupes d'experts gardés par jeton dans DeepSeek-V3 (sur 8) ?", 4),
    ("Blocs denses (sans MoE) au début de DeepSeek-V3 ?", 3),
    ("Rang du latent k/v (kv_lora_rank) de DeepSeek-V3 ?", 512),
    ("Dimension de la clé RoPE partagée par les têtes dans DeepSeek-V3 ?", 64),
]


def _far(vals: list[float]) -> bool:
    return all(math.isfinite(v) and far_from_edge(v) for v in vals)


def _min_gap(vals: list[float]) -> float:
    s = sorted(vals)
    return min((b - a for a, b in zip(s, s[1:], strict=False)), default=math.inf)


# ------------------------------------------------------------------ E1 : RoPE par paires


def rope_vector(x: list[float], p: int, theta: float, kind: str = "paires") -> list[float]:
    """x (d,) tourné à la position p. paires : (x0, x1), (x2, x3)… ; moities : (x_i, x_{i+d/2})."""
    d = len(x)
    out = [0.0] * d
    for i in range(d // 2):
        a = p * theta ** (-2 * i / d)
        if kind == "sens":
            a = -a
        if kind == "lent_d_abord":
            a = p * theta ** (-2 * (d // 2 - 1 - i) / d)
        j, k = (i, i + d // 2) if kind == "moities" else (2 * i, 2 * i + 1)
        out[j] = x[j] * math.cos(a) - x[k] * math.sin(a)
        out[k] = x[j] * math.sin(a) + x[k] * math.cos(a)
    return out


ROPE_BUGS = ["moities", "sens", "lent_d_abord"]


def e1_answer(d: dict) -> list[int]:
    return [floor_milli(v) for v in rope_vector(d["x"], d["p"], d["theta"])]


# ------------------------------------------------------------------ E2 : MLA


def mla_tensors(d: dict) -> tuple[torch.Tensor, ...]:
    """x (1, T, C), wq (h·(nope+rope), C), wkv_a (r+rope, C), g (r,), wkv_b (h·(nope+v), r),
    wo (C, h·v)."""
    g = torch.Generator().manual_seed(d["seed"])
    C, h, nope, rp, v, r, T = d["C"], d["h"], d["nope"], d["rope"], d["v"], d["r"], d["T"]
    x = torch.randn(1, T, C, generator=g)
    wq = torch.randn(h * (nope + rp), C, generator=g) * 0.5
    wkv_a = torch.randn(r + rp, C, generator=g) * 0.5
    gain = 0.5 + 1.5 * torch.rand(r, generator=g)
    wkv_b = torch.randn(h * (nope + v), r, generator=g) * 0.5
    wo = torch.randn(C, h * v, generator=g) * 0.5
    return x, wq, wkv_a, gain, wkv_b, wo


def _rope_pairs(t: torch.Tensor, theta: float, halves: bool = False) -> torch.Tensor:
    """t (..., T, d) tourné aux positions 0 .. T − 1 ; paires voisines (ou moitiés si halves)."""
    T, d = t.shape[-2], t.shape[-1]
    inv = 1.0 / theta ** (torch.arange(0, d, 2, dtype=t.dtype) / d)
    ang = torch.arange(T, dtype=t.dtype)[:, None] * inv[None, :]
    cos, sin = ang.cos(), ang.sin()
    a, b = (t[..., : d // 2], t[..., d // 2 :]) if halves else (t[..., 0::2], t[..., 1::2])
    ra, rb = a * cos - b * sin, a * sin + b * cos
    if halves:
        return torch.cat([ra, rb], dim=-1)
    return torch.stack([ra, rb], dim=-1).flatten(-2)


def ref_mla(x, wq, wkv_a, g, wkv_b, wo, n_heads, rope_dim, theta, *, bug: str = ""):
    """Référence (bug vide) et ses versions fausses : MLA naïve (k et v reconstruits), causale."""
    B, T, _ = x.shape
    h, rp, r = n_heads, rope_dim, g.shape[0]
    qk = wq.shape[0] // h
    nope, v = qk - rp, wo.shape[1] // h
    q = (x @ wq.T).view(B, T, h, qk).transpose(1, 2)
    if bug == "ordre":  # partie RoPE prise au début de chaque tête
        q_rot, q_nope = q.split([rp, nope], dim=-1)
    else:
        q_nope, q_rot = q.split([nope, rp], dim=-1)
    c, k_rot = (x @ wkv_a.T).split([r, rp], dim=-1)
    if bug != "sans_norme":
        c = c * torch.rsqrt(c.pow(2).mean(-1, keepdim=True) + EPS) * g
    halves = bug == "moities"
    q_rot = _rope_pairs(q_rot, theta, halves)
    if bug != "sans_rope_k":
        k_rot = _rope_pairs(k_rot, theta, halves)
    k_nope, val = (c @ wkv_b.T).view(B, T, h, nope + v).transpose(1, 2).split([nope, v], dim=-1)
    k = torch.cat([k_nope, k_rot[:, None].expand(B, h, T, rp)], dim=-1)
    sc = torch.cat([q_nope, q_rot], dim=-1) @ k.transpose(-2, -1)
    sc = sc / math.sqrt(nope if bug == "echelle_nope" else nope + rp)
    if bug != "non_causale":
        sc = sc.masked_fill(~torch.ones(T, T, dtype=torch.bool).tril(), float("-inf"))
    w = torch.softmax(sc, dim=-1)
    return (w @ val).transpose(1, 2).reshape(B, T, h * v) @ wo.T


MLA_BUGS = ["ordre", "sans_norme", "moities", "sans_rope_k", "echelle_nope", "non_causale"]


def run_mla(fn, d: dict) -> list[int]:
    x, wq, wkv_a, g, wkv_b, wo = mla_tensors(d)
    with torch.no_grad():
        out = fn(
            x.clone(), wq.clone(), wkv_a.clone(), g.clone(), wkv_b.clone(), wo.clone(),
            d["h"], d["rope"], d["theta"],
        )  # fmt: skip
    if tuple(out.shape) != (1, d["T"], d["C"]):
        raise ValueError("forme de sortie fausse")
    return [floor_milli(float(v)) for v in out.reshape(-1)]


# ------------------------------------------------------------------ E3 : cache


def cache_answer(e: dict) -> list[int]:
    """[octets MLA, octets si k et v gardés par tête, floor(1000 · rapport)], bfloat16."""
    base = e["L"] * e["b"] * e["T"] * 2
    mla = base * (e["r"] + e["rope"])
    mha = base * e["h"] * (e["nope"] + e["rope"] + e["v"])
    return [mla, mha, math.floor(1000 * mha / mla)]


# ------------------------------------------------------------------ E4 : routeur


def ref_route(logits, bias, top_k, n_group, topk_group, norm_topk_prob, scaling, *, bug: str = ""):
    """logits (N, E), bias (E,) -> poids (N, top_k), indices (N, top_k), comme DeepSeek-V3."""
    if bug == "softmax":
        scores = logits.float().softmax(-1)
    else:
        scores = logits.float().sigmoid()
    choice = scores + bias.float()
    N, E = scores.shape
    per = E // n_group
    src = scores if bug == "groupe_sans_biais" else choice
    if bug == "max_groupe":
        gs = src.view(N, n_group, per).max(-1).values
    else:
        gs = src.view(N, n_group, per).topk(min(2, per), dim=-1).values.sum(-1)
    if bug != "sans_groupes":
        kept = gs.topk(topk_group, dim=-1).indices
        mask = torch.zeros(N, n_group, dtype=torch.bool).scatter_(1, kept, True)
        mask = mask[:, :, None].expand(N, n_group, per).reshape(N, E)
        choice = choice.masked_fill(~mask, 0.0 if bug == "masque_zero" else float("-inf"))
    idx = choice.topk(top_k, dim=-1).indices
    w = (choice if bug == "poids_biaises" else scores).gather(1, idx)
    if norm_topk_prob and bug != "sans_normalisation":
        w = w / (w.sum(-1, keepdim=True) + 1e-20)
    return w * (1.0 if bug == "sans_echelle" else scaling), idx


ROUTE_BUGS = [
    "softmax", "groupe_sans_biais", "max_groupe", "sans_groupes", "masque_zero",
    "poids_biaises", "sans_normalisation", "sans_echelle",
]  # fmt: skip


def run_route(fn, d: dict) -> list:
    """Pour chaque réglage (normalisation, échelle) et chaque jeton : [[expert, floor(1000·poids)]…]
    triés par numéro d'expert (l'ordre rendu par topk ne compte pas)."""
    logits = torch.tensor(d["logits"], dtype=torch.float32)
    bias = torch.tensor(d["biais"], dtype=torch.float32)
    N, K = logits.shape[0], d["K"]
    out = []
    for norm, scale in d["reglages"]:
        with torch.no_grad():
            w, idx = fn(logits.clone(), bias.clone(), K, d["G"], d["TG"], norm, scale)
        w, idx = torch.as_tensor(w).double(), torch.as_tensor(idx).long()
        if tuple(w.shape) != (N, K) or tuple(idx.shape) != (N, K):
            raise ValueError("formes attendues : (N, top_k) et (N, top_k)")
        for t in range(N):
            pairs = sorted(zip(idx[t].tolist(), w[t].tolist(), strict=True))
            out.append([[i, floor_milli(x)] for i, x in pairs])
    return out


def _route_safe(d: dict) -> bool:
    """Loin des bords, sans quasi-égalité de scores biaisés ni de scores de groupes."""
    logits = torch.tensor(d["logits"], dtype=torch.float64)
    bias = torch.tensor(d["biais"], dtype=torch.float64)
    choice = logits.sigmoid() + bias
    N, E = choice.shape
    per = E // d["G"]
    gs = choice.view(N, d["G"], per).topk(2, dim=-1).values.sum(-1)
    for t in range(N):
        if _min_gap(choice[t].tolist()) < 2e-3 or _min_gap(gs[t].tolist()) < 2e-3:
            return False
    for norm, scale in d["reglages"]:
        w, _ = ref_route(logits, bias, d["K"], d["G"], d["TG"], norm, scale)
        if not _far(w.reshape(-1).tolist()):
            return False
    return True


# ------------------------------------------------------------------ E5 : équilibrage


def bias_update(bias_milli: list[int], load: list[int], gamma_milli: int) -> list[int]:
    """b_i + gamma · signe(charge moyenne − charge_i), tout en millièmes."""
    E, total = len(load), sum(load)
    return [
        b + gamma_milli * ((total > E * n) - (total < E * n))
        for b, n in zip(bias_milli, load, strict=True)
    ]


def sequence_loss(s: list[list[float]], K: int, alpha: float, kind: str = "ok") -> float:
    """Perte complémentaire d'une séquence (DeepSeek-V3, version normalisée des scores)."""
    T, E = len(s), len(s[0])
    sn = s if kind == "brut" else [[v / sum(row) for v in row] for row in s]
    count = [0] * E
    for row in sn:
        for i in sorted(range(E), key=lambda j: -row[j])[:K]:
            count[i] += 1
    f = [E / (K * T) * c for c in count] if kind != "sans_facteur" else count
    P = [sum(row[i] for row in sn) / (1 if kind == "somme" else T) for i in range(E)]
    return alpha * sum(fi * pi for fi, pi in zip(f, P, strict=True))


def e5_answer(d: dict) -> list[int]:
    new = bias_update(d["biais_milliemes"], d["charges"], d["gamma_milliemes"])
    return new + [floor_milli(sequence_loss(d["scores"], d["K"], d["alpha"]))]


# ------------------------------------------------------------------ E6 : paramètres


def ds_params(e: dict) -> list[int]:
    """[total, activés par jeton, attention d'un bloc] d'un modèle de type DeepSeek-V3."""
    C, h, r, rp = e["C"], e["h"], e["r"], e["rope"]
    nope, v, qr = e["nope"], e["v"], e["q_lora"]
    q = C * h * (nope + rp) if qr is None else C * qr + qr + qr * h * (nope + rp)
    attn = q + C * (r + rp) + r + r * h * (nope + v) + h * v * C
    expert = 3 * C * e["m"]
    moe = (e["E"] + e["S"]) * expert + e["E"] * C
    n_moe = e["L"] - e["dense"]
    total = 2 * e["V"] * C + e["L"] * (attn + 2 * C) + e["dense"] * 3 * C * e["H"]
    total += n_moe * moe + C
    active = total - e["V"] * C - n_moe * (e["E"] - e["K"]) * expert
    return [total, active, attn]


# ------------------------------------------------------------------- génération


def _bugs_all_differ(ref, variants) -> bool:
    return all(safe_call(fn) != ref for fn in variants)


def generate(rng: random.Random) -> list[dict[str, Any]]:
    while True:
        x = [rng.randint(-4, 4) for _ in range(4)]
        if sum(v != 0 for v in x) < 3:
            continue
        d1 = {"x": x, "p": rng.randint(2, 40), "theta": rng.choice([100.0, 10000.0])}
        vals = rope_vector(x, d1["p"], d1["theta"])
        if not _far(vals):
            continue
        ref = e1_answer(d1)
        alts = [
            [floor_milli(v) for v in rope_vector(x, d1["p"], d1["theta"], k)] for k in ROPE_BUGS
        ]
        if all(a != ref for a in alts):
            break

    while True:
        d2 = {
            "seed": rng.randint(1, 10**6),
            "C": 8,
            "h": rng.choice([2, 3]),
            "nope": rng.choice([2, 4]),
            "rope": rng.choice([2, 4]),
            "v": rng.choice([2, 3]),
            "r": rng.choice([3, 5, 6]),
            "T": rng.choice([3, 4, 5]),
            "theta": rng.choice([100.0, 10000.0]),
        }
        with torch.no_grad():
            raw = ref_mla(*mla_tensors(d2), d2["h"], d2["rope"], d2["theta"]).reshape(-1)
        if not _far(raw.tolist()):
            continue
        ref = run_mla(ref_mla, d2)
        if _bugs_all_differ(
            ref,
            [lambda b=b, d2=d2: run_mla(lambda *a, b=b: ref_mla(*a, bug=b), d2) for b in MLA_BUGS],
        ):
            break

    while True:
        e3 = {
            "L": rng.randint(20, 64),
            "h": rng.choice([16, 32, 64, 128]),
            "nope": rng.choice([64, 128]),
            "rope": rng.choice([32, 64]),
            "v": rng.choice([64, 128]),
            "r": rng.choice([256, 512]),
            "T": rng.choice([4096, 8192, 32768]),
            "b": rng.choice([1, 2, 4]),
        }
        q = e3["h"] * (e3["nope"] + e3["rope"] + e3["v"]) / (e3["r"] + e3["rope"])
        if far_from_edge(q):
            break

    while True:
        G = rng.choice([2, 3, 4])
        per = rng.choice([3, 4])
        TG = rng.randint(1, G - 1)
        K = rng.choice([k for k in (2, 3) if k <= TG * per])
        E, N = G * per, 8
        d4 = {
            "logits": [[round(rng.gauss(0, 1.5), 2) for _ in range(E)] for _ in range(N)],
            "biais": [round(rng.uniform(-1.2, 0.6), 2) for _ in range(E)],
            "K": K,
            "G": G,
            "TG": TG,
            "reglages": [[True, rng.choice([1.5, 2.5])], [False, 1.0]],
        }
        if not _route_safe(d4):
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
        E5 = rng.choice([4, 6])
        mean = rng.randint(3, 9)
        load = [mean] + [rng.randint(0, 2 * mean) for _ in range(E5 - 1)]
        load[-1] = E5 * mean - sum(load[:-1])  # le total vaut E × moyenne : une charge = moyenne
        if load[-1] < 0 or load.count(mean) != 1 or len(set(load)) < 3:
            continue
        rng.shuffle(load)
        scores = []
        for _ in range(4):
            row = rng.sample(range(5, 96), 4)
            scores.append([v / 100 for v in row])
        d5 = {
            "charges": load,
            "biais_milliemes": [rng.randint(-50, 50) for _ in range(E5)],
            "gamma_milliemes": rng.choice([1, 10]),
            "scores": scores,
            "K": 2,
            "alpha": 1.0,
        }
        tops = [sorted(r, reverse=True) for r in scores]
        if any(t[1] - t[2] < 0.02 for t in tops):
            continue
        L = sequence_loss(scores, 2, 1.0)
        alts = [sequence_loss(scores, 2, 1.0, k) for k in ("brut", "somme", "sans_facteur")]
        if far_from_edge(L) and all(floor_milli(a) != floor_milli(L) for a in alts):
            break

    e6 = {
        "V": rng.choice([102400, 129280, 151936]),
        "C": rng.choice([2048, 4096, 5120, 7168]),
        "L": rng.randint(24, 64),
        "dense": rng.choice([1, 2, 3]),
        "H": rng.choice([10944, 12288, 18432]),
        "m": rng.choice([1408, 1536, 2048]),
        "E": rng.choice([64, 128, 160, 256]),
        "S": rng.choice([1, 2]),
        "K": rng.choice([6, 8]),
        "h": rng.choice([16, 32, 64, 128]),
        "q_lora": rng.choice([None, 1536]),
        "r": 512,
        "nope": 128,
        "rope": 64,
        "v": 128,
    }

    anki = rng.sample(range(len(ANKI_POOL)), 4)
    return [
        {
            "id": "E1",
            "type": "calcul",
            "etape": "RoPE par paires voisines",
            "titre": "Tourner un vecteur comme DeepSeek-V3",
            "enonce": (
                "x de dimension 4, position p, base theta. DeepSeek-V3 tourne les paires VOISINES "
                "(x0, x1) et (x2, x3) : la paire i tourne de l'angle p · theta^(−2i/4), "
                "(a, b) -> (a cos − b sin, a sin + b cos). Donne les 4 coordonnées tournées en "
                "floor(1000·x). `E1 = [y0, y1, y2, y3]`."
            ),
            "donnees": d1,
            "indices": [
                "Paire 0 : angle p (fréquence 1). Paire 1 : angle p / √theta.",
                "Pas de moitiés ici : x0 tourne avec x1, pas avec x2.",
                "Calcule en radians ; floor de −1,2345 vaut −1235 en millièmes.",
            ],
        },
        {
            "id": "E2",
            "type": "code",
            "etape": "MLA : un latent pour k et v",
            "titre": "mla",
            "enonce": (
                "Dans `exercises/S3-3/porte_s3_3.py`, écris `mla(x, wq, wkv_a, g, wkv_b, wo, "
                "n_heads, rope_dim, theta)` : x (1, T, C) ; wq (h·(nope+rope), C) ; wkv_a "
                "(r+rope, C) ; g (r,) le gain de la RMSNorm du latent ; wkv_b (h·(nope+v), r) ; "
                "wo (C, h·v). Les tailles nope, v, r se lisent dans les formes. Comme DeepSeek-V3 "
                "sans compression de q : chaque tête de q = [partie sans RoPE (nope), partie RoPE "
                "(rope)] ; x·wkv_aᵀ = [latent c (r), clé RoPE k_rot (rope), une seule pour toutes "
                "les têtes] ; RMSNorm du latent seul (eps = 1e-6, gain g) ; RoPE par paires "
                "voisines aux positions 0 .. T − 1 (fréquences theta^(−2i/rope)) sur la partie "
                "RoPE de q et sur k_rot ; c·wkv_bᵀ = [k sans RoPE (nope), v (v)] par tête ; "
                "k = [k sans RoPE, k_rot] ; attention causale, échelle 1/√(nope + rope), puis wo. "
                "Sortie (1, T, C)."
            ),
            "donnees": d2,
            "indices": [
                "k_rot vient de x directement (après wkv_a), pas du latent : il n'est pas normé.",
                "Dans chaque tête de q, les nope premières valeurs d'abord, la partie RoPE ensuite.",
                "L'échelle compte toute la tête du produit scalaire : nope + rope.",
            ],
        },
        {
            "id": "E3",
            "type": "calcul",
            "etape": "Cache latent et absorption",
            "titre": "Cache MLA contre k et v par tête",
            "enonce": (
                "Modèle de L blocs, h têtes, parties nope et rope de q et k, v par tête, latent de "
                "rang r. bfloat16 (2 octets), T jetons, lot de b séquences. La MLA met en cache "
                "le latent normé (r) et la clé RoPE partagée (rope) ; une attention classique "
                "garderait k (nope + rope) et v de chaque tête. Donne les deux tailles en octets, "
                "puis floor(1000 · rapport). `E3 = [octets_mla, octets_k_v_par_tete, rapport]`."
            ),
            "donnees": e3,
            "indices": [
                "MLA : L × b × T × (r + rope) × 2 octets ; le nombre de têtes n'y est pas.",
                "Par tête : h × (nope + rope + v) valeurs par jeton et par bloc.",
                "Le rapport ne dépend ni de L, ni de T, ni de b.",
            ],
        },
        {
            "id": "E4",
            "type": "code",
            "etape": "Le routeur",
            "titre": "route",
            "enonce": (
                "Dans le même fichier, écris `route(logits, bias, top_k, n_group, topk_group, "
                "norm_topk_prob, scaling)` : logits (N, E), bias (E,). Rends (poids (N, top_k), "
                "indices (N, top_k)) comme le routeur de DeepSeek-V3 : scores = sigmoïde des "
                "logits ; scores de choix = scores + biais ; experts rangés en n_group groupes "
                "consécutifs ; score d'un groupe = somme de ses 2 meilleurs scores de choix ; "
                "garder les topk_group meilleurs groupes, les autres experts sont exclus ; "
                "choisir les top_k meilleurs scores de choix restants ; poids = scores SANS "
                "biais des experts choisis, divisés par leur somme si norm_topk_prob, puis "
                "multipliés par scaling. La porte trie chaque jeton par numéro d'expert."
            ),
            "donnees": d4,
            "indices": [
                "Un score biaisé peut être négatif : un expert exclu doit valoir −inf, pas 0.",
                "Le biais sert à choisir (groupes et experts) ; jamais à peser.",
                "Groupe g : experts g·E/n_group à (g+1)·E/n_group − 1.",
            ],
        },
        {
            "id": "E5",
            "type": "calcul",
            "etape": "Équilibrage sans perte",
            "titre": "Biais mis à jour, perte par séquence",
            "enonce": (
                "1) Charges (jetons reçus par expert) et biais en millièmes : chaque biais gagne "
                "gamma si l'expert est sous la charge moyenne, perd gamma au-dessus, ne bouge pas "
                "s'il y est exactement. 2) Perte complémentaire d'une séquence de 4 jetons, "
                "4 experts, K = 2, alpha = 1 : s' = s / somme de la ligne ; f_i = E/(K·T) × "
                "nombre de jetons dont i est dans les K meilleurs ; P_i = moyenne de s'_i sur "
                "les jetons ; perte = alpha × somme f_i · P_i, en floor(1000·x). "
                "`E5 = [biais_0, …, biais_(E−1), perte]` (biais en millièmes, entiers)."
            ),
            "donnees": d5,
            "indices": [
                "Charge moyenne = total / E ; compare chaque charge à elle (signe, pas écart).",
                "Les K meilleurs d'un jeton sont les mêmes avant et après la division par la somme.",
                "Équilibre parfait : f_i = 1 et P_i = 1/E, la perte vaut alpha.",
            ],
        },
        {
            "id": "E6",
            "type": "calcul",
            "etape": "Le modèle complet",
            "titre": "Paramètres totaux et activés",
            "enonce": (
                "Modèle de type DeepSeek-V3 : V jetons, dimension C, L blocs dont les `dense` "
                "premiers ont un MLP SwiGLU de largeur H, les autres un MoE : E experts routés et "
                "S partagés, SwiGLU de largeur m chacun, routeur E × C, K experts routés choisis "
                "par jeton. Attention MLA de h têtes : si q_lora est null, q = C × h·(nope+rope) ; "
                "sinon C × q_lora + q_lora (norme) + q_lora × h·(nope+rope) ; puis C × (r + rope), "
                "r (norme du latent), r × h·(nope + v), et h·v × C. Deux RMSNorm de C par bloc, "
                "une finale, embeddings et tête de sortie séparés, aucun biais. Activés = total "
                "− embeddings d'entrée − experts routés non choisis (le routeur compte en entier). "
                "`E6 = [total, actives, attention_par_bloc]`."
            ),
            "donnees": e6,
            "indices": [
                "Un expert SwiGLU : 3 × C × m (gate, up, down). Les partagés travaillent toujours.",
                "Blocs MoE : L − dense ; chacun laisse E − K experts routés au repos.",
                "Le tampon de biais du routeur n'est pas un paramètre (il n'est pas appris).",
            ],
        },
        {
            "id": "E7",
            "type": "expliquer",
            "etape": "De Qwen3 à DeepSeek-V3, sur ta machine",
            "titre": "Explication notée",
            "enonce": (
                "Explique au tuteur (10 à 20 lignes) ce que DeepSeek-V3 ajoute au Qwen3 de S3-2 et "
                "pourquoi : MLA (latent, clé RoPE partagée, absorption), routeur (sigmoïde, "
                "biais qui choisit sans peser, groupes), expert partagé, équilibrage sans perte "
                "complémentaire et ce que la perte par séquence garde. Appuie-toi sur CAP-S3-011 : "
                "paramètres totaux et activés, cache à 32 768 jetons, temps d'un pas de décodage "
                "naïf contre absorbé, charge des experts selon le mode d'équilibrage, vrais biais. "
                'Grille /20 : exactitude 8, pourquoi 6, limites 4, clarté 2. Note ≥ 16 -> jeton `E7 = "..."`.'
            ),
            "donnees": {"sel_tuteur": new_salt(), "note_min": 16},
            "indices": [
                "CAP-S3-011 section 1 : 671 026 404 352 paramètres, 36 625 603 584 activés (5,46 %).",
                "Section 2 : 576 valeurs par jeton et par bloc contre 40 960 (rapport 71,11).",
                "Section 6 : charge max/moyenne sans équilibrage, avec perte, avec biais.",
            ],
        },
        {
            "id": "E8",
            "type": "anki",
            "etape": "Révision J+1",
            "titre": "Cartes Anki J+1",
            "enonce": "Au moins un jour après le début de S3-3, sans notes : `E8 = [r1, r2, r3, r4]`.",
            "donnees": {"cartes": [ANKI_POOL[i][0] for i in anki], "idx": anki},
            "indices": [
                "Révise companions/anki/S3-3.csv.",
                "La réponse attendue est le début du dos de la carte, avant le tiret long.",
                "Les nombres sans guillemets ni espaces, les mots entre guillemets.",
            ],
        },
    ]


SKELETON = '''"""Porte S3-3 : ton code. Lance `uv run python porte.py check S3-3`."""

import torch  # noqa: F401


def mla(x, wq, wkv_a, g, wkv_b, wo, n_heads, rope_dim, theta):
    """E2 : attention MLA de DeepSeek-V3 (naïve, causale), x (1, T, C) -> (1, T, C)."""
    raise NotImplementedError


def route(logits, bias, top_k, n_group, topk_group, norm_topk_prob, scaling):
    """E4 : routeur de DeepSeek-V3, logits (N, E) -> (poids (N, top_k), indices (N, top_k))."""
    raise NotImplementedError
'''

ANSWERS_TEMPLATE = """# Porte S3-3 : réponses sans code.
# E1 = [0, 0, 0, 0]
# E3 = [0, 0, 0]
# E5 = [0, 0, 0, 0, 0]
# E6 = [0, 0, 0]
# E7 = "jeton-du-tuteur"
# E8 = [0, 0, "", 0]
"""


def student_answers(gate: dict[str, Any], student_dir: Path) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    out: dict[str, Any] = {k: None for k in ex}
    code = student_dir / "porte_s3_3.py"
    if code.exists():
        mod = safe_call(lambda: load_student_module(code, "eleve_porte_s3_3"))
        if mod is not None:
            if hasattr(mod, "mla"):
                out["E2"] = safe_call(lambda: run_mla(mod.mla, ex["E2"]["donnees"]))
            if hasattr(mod, "route"):
                out["E4"] = safe_call(lambda: run_route(mod.route, ex["E4"]["donnees"]))
    toml_path = student_dir / "reponses.toml"
    if toml_path.exists():
        data = safe_call(lambda: tomllib.loads(toml_path.read_text(encoding="utf-8"))) or {}
        for k in ("E1", "E3", "E5", "E6", "E7", "E8"):
            if k in data:
                out[k] = data[k]
    return out
