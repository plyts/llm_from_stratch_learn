"""Porte du bloc S3-2 (Qwen3 : QK-norm, head_dim découplé, réglages, gabarit). Sa clé ouvre S3-3.

Réponses entières quand c'est possible ; valeurs réelles comparées par floor(1000·x), tirages
gardés seulement loin des bords (marge 0,02) ; chaque bug connu doit changer la réponse sur les
données tirées (leçon d'ERR-0014). Aucun exercice ne demande les vrais poids (1,5 Go).
"""

from __future__ import annotations

import math
import random
import tomllib
from pathlib import Path
from typing import Any

import torch

from ..core import far_from_edge, floor_milli, load_student_module, new_salt, safe_call

TITRE = "S3-2 Qwen3 : QK-norm, head_dim découplé, réglages, gabarit de conversation"
EPS = 1e-6

ANKI_POOL = [
    ("QK-norm normalise q sur quel axe ? (un mot : tête ou modèle)", "tête"),
    ("Nombre de valeurs du gain q_norm de Qwen3-0.6B ?", 128),
    ("QK-norm s'applique avant ou après RoPE ? (avant/après)", "avant"),
    ("Les scores après QK-norm changent-ils si W_q est multiplié par 10 ? (oui/non)", "non"),
    ("head_dim de Qwen3-0.6B ?", 128),
    ("rope_theta de Qwen3-0.6B ?", 1000000),
    ("Paramètres de Qwen3-0.6B (tête liée) ?", 596049920),
    ("Cache KV de Qwen3-0.6B à 8192 jetons en bfloat16, en Mio ?", 896),
    ("Qwen3 a-t-il des biais sur q, k, v ? (oui/non)", "non"),
    ("Têtes de clés/valeurs de Qwen3-0.6B ?", 8),
]


def _far_nonzero(vals: list[float]) -> bool:
    return all(v == 0.0 or (math.isfinite(v) and far_from_edge(v)) for v in vals)


def _exec_fn(src: str, name: str):
    ns: dict[str, Any] = {"torch": torch}
    exec(compile(src, f"<{name}>", "exec"), ns)  # noqa: S102 - code généré par nous
    return ns[name]


# ------------------------------------------------------------------ E1 : attention QK-norm


def qk_tensors(d: dict) -> tuple[torch.Tensor, ...]:
    """x (1, T, C), wq (h·hd, C), wk et wv (kv·hd, C), wo (C, h·hd), gq et gk (hd,)."""
    g = torch.Generator().manual_seed(d["seed"])
    C, h, kv, hd, T = d["C"], d["h"], d["kv"], d["hd"], d["T"]
    x = torch.randn(1, T, C, generator=g)
    wq = torch.randn(h * hd, C, generator=g) * 0.5
    wk = torch.randn(kv * hd, C, generator=g) * 0.5
    wv = torch.randn(kv * hd, C, generator=g) * 0.5
    wo = torch.randn(C, h * hd, generator=g) * 0.5
    gq = 0.5 + 1.5 * torch.rand(hd, generator=g)
    gk = 0.5 + 1.5 * torch.rand(hd, generator=g)
    return x, wq, wk, wv, wo, gq, gk


def _rms(t: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
    return t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + EPS) * gain


def _rope(t: torch.Tensor, theta: float) -> torch.Tensor:
    """t (B, n, T, d) tourné aux positions 0 .. T − 1, convention rotate_half."""
    T, d = t.shape[2], t.shape[3]
    inv = 1.0 / theta ** (torch.arange(0, d, 2).float() / d)
    ang = torch.arange(T).float()[:, None] * inv[None, :]
    emb = torch.cat([ang, ang], dim=-1)
    half = d // 2
    rot = torch.cat([-t[..., half:], t[..., :half]], dim=-1)
    return t * emb.cos() + rot * emb.sin()


def _attend(q, k, v, wo, scale_dim: int):
    B, h, T, hd = q.shape
    n = h // k.shape[1]
    k, v = k.repeat_interleave(n, dim=1), v.repeat_interleave(n, dim=1)
    sc = q @ k.transpose(-2, -1) / math.sqrt(scale_dim)
    mask = torch.ones(T, T, dtype=torch.bool).tril()
    w = torch.softmax(sc.masked_fill(~mask, float("-inf")), dim=-1)
    return (w @ v).transpose(1, 2).reshape(B, T, h * hd) @ wo.T


def ref_qk_attention(x, wq, wk, wv, wo, gq, gk, theta, *, bug: str = "") -> torch.Tensor:
    """Référence (bug vide) et ses versions fausses : projeter, normer par tête, tourner, attendre."""
    B, T, C = x.shape
    hd = gq.shape[0]
    h, kv = wq.shape[0] // hd, wk.shape[0] // hd
    if bug == "largeur":  # RMSNorm sur les h·hd coordonnées d'un coup, gain répété
        q = _rms(x @ wq.T, gq.repeat(h)).view(B, T, h, hd)
        k = _rms(x @ wk.T, gk.repeat(kv)).view(B, T, kv, hd)
    else:
        q, k = (x @ wq.T).view(B, T, h, hd), (x @ wk.T).view(B, T, kv, hd)
        if bug not in ("sans_norme", "apres_rope"):
            q, k = _rms(q, gq), _rms(k, gq if bug == "gain_de_q" else gk)
    v = (x @ wv.T).view(B, T, kv, hd).transpose(1, 2)
    q, k = _rope(q.transpose(1, 2), theta), _rope(k.transpose(1, 2), theta)
    if bug == "apres_rope":
        q, k = _rms(q, gq), _rms(k, gk)
    return _attend(q, k, v, wo, h * hd if bug == "echelle" else hd)


QK_BUGS = ["apres_rope", "sans_norme", "largeur", "gain_de_q", "echelle"]


def run_qk(fn, d: dict) -> list[int]:
    x, wq, wk, wv, wo, gq, gk = qk_tensors(d)
    with torch.no_grad():
        out = fn(
            x.clone(), wq.clone(), wk.clone(), wv.clone(), wo.clone(), gq.clone(), gk.clone(),
            d["theta"],
        )  # fmt: skip
    if tuple(out.shape) != (1, d["T"], d["C"]):
        raise ValueError("forme de sortie fausse")
    return [floor_milli(float(v)) for v in out.reshape(-1)]


# ------------------------------------------------------------------ E2 : des scores bornés


def qk_score(q: list[int], k: list[int], gq: list[float], gk: list[float], kind="ok") -> float:
    """Score q̂·k̂ / sqrt(d) à la position 0 (pas de rotation), eps = 0."""

    def norm(v, g):
        r = math.sqrt(sum(x * x for x in v) / len(v))
        return [v[i] / r * g[i] for i in range(len(v))]

    if kind == "brut":
        qh, kh = q, k
    elif kind == "sans_gain":
        qh, kh = norm(q, [1.0] * len(q)), norm(k, [1.0] * len(k))
    else:
        qh, kh = norm(q, gq), norm(k, gk)
    return sum(a * b for a, b in zip(qh, kh, strict=True)) / math.sqrt(len(q))


def qk_bound(gq: list[float], gk: list[float]) -> float:
    return max(abs(v) for v in gq) * max(abs(v) for v in gk) * math.sqrt(len(gq))


def e2_answer(d: dict) -> list[int]:
    s = qk_score(d["q"], d["k"], d["gq"], d["gk"])
    # q multiplié par 10 : la RMSNorm efface le facteur -> même score
    s10 = qk_score([10 * v for v in d["q"]], d["k"], d["gq"], d["gk"])
    return [floor_milli(s), floor_milli(qk_bound(d["gq"], d["gk"])), floor_milli(s10)]


# ------------------------------------------------------------------ E3 : paramètres


def qwen3_params(d: dict) -> list[int]:
    """[paramètres, paramètres de q_proj d'un bloc, paramètres de normes d'un bloc]."""
    V, C, L, h, kv, hd, H = d["V"], d["C"], d["L"], d["h"], d["kv"], d["hd"], d["H"]
    attn = 2 * C * h * hd + 2 * C * kv * hd + 2 * hd
    block = attn + 3 * C * H + 2 * C
    params = V * C + L * block + C + (0 if d["tie"] else V * C)
    return [params, C * h * hd, 2 * C + 2 * hd]


# ------------------------------------------------------------------ E4 : longueurs d'onde


def wavelengths(d: int, theta: float) -> list[float]:
    return [2 * math.pi * theta ** (2 * i / d) for i in range(d // 2)]


def e4_answer(e: dict) -> list[int]:
    wl = wavelengths(e["d"], e["theta"])
    return [math.floor(wl[-1]), sum(lam > e["N"] for lam in wl)]


# ------------------------------------------------------------------ E5 : cache KV


def cache_answer(e: dict) -> list[int]:
    base = 2 * e["L"] * e["kv"] * e["T"] * e["b"] * 2  # k et v, bfloat16
    return [base * e["hd"], base * (e["C"] // e["h"])]


# ------------------------------------------------------------------ E6 : gabarit de conversation


CHAT_CORRECT = """def chat_prompt(messages, add_generation_prompt=True, enable_thinking=True):
    parts = []
    for m in messages:
        role, content = m["role"], m["content"]
        if role == "assistant" and "</think>" in content:
            content = content.split("</think>")[-1].lstrip("\\n")
        parts.append("<|im_start|>" + role + "\\n" + content + "<|im_end|>\\n")
    if add_generation_prompt:
        parts.append("<|im_start|>assistant\\n")
        if not enable_thinking:
            parts.append("<think>\\n\\n</think>\\n\\n")
    return "".join(parts)
"""

CHAT_BUGS = [
    ("        if not enable_thinking:\n", "        if enable_thinking:\n"),  # réglage inversé
    ('content + "<|im_end|>\\n")', 'content + "<|im_end|>")'),  # saut de ligne oublié
    ('.split("</think>")[-1].lstrip("\\n")', '.split("</think>")[-1]'),  # lignes vides gardées
    (  # raisonnement des tours passés renvoyé au modèle
        'if role == "assistant" and "</think>" in content:',
        'if role == "user" and "</think>" in content:',
    ),
    ('parts.append("<|im_start|>assistant\\n")', 'parts.append("<|im_start|>assistant")'),
    ('"<think>\\n\\n</think>\\n\\n"', '"<think>\\n</think>\\n"'),  # bloc vide mal formé
]

SUJETS = ["la Loire", "le Rhône", "Lyon", "Nantes", "le ciel", "la mer", "un chat", "le pain"]


def run_chat(fn, d: dict) -> list[str]:
    """Le texte produit pour chaque conversation tirée × réflexion permise ou non × invite ou non."""
    out = []
    for conv in d["conversations"]:
        for think in (True, False):
            for gen in (True, False):
                s = fn(conv, add_generation_prompt=gen, enable_thinking=think)
                if not isinstance(s, str):
                    raise TypeError("chat_prompt doit renvoyer une chaîne")
                out.append(s)
    return out


# ------------------------------------------------------------------- génération


def generate(rng: random.Random) -> list[dict[str, Any]]:
    good_ref = lambda *a: ref_qk_attention(*a)  # noqa: E731
    while True:
        h = rng.choice([2, 4])
        hd = rng.choice([h_d for h_d in (4, 6, 8) if h_d != 8 // h])  # découplé de C / h
        d1 = {
            "seed": rng.randint(1, 10**6),
            "C": 8,
            "h": h,
            "kv": rng.choice([k for k in (1, 2) if h % k == 0 and k < h]),
            "hd": hd,
            "T": rng.choice([3, 4, 5]),
            "theta": rng.choice([10000.0, 1000000.0]),
        }
        with torch.no_grad():
            raw = ref_qk_attention(*qk_tensors(d1), d1["theta"]).reshape(-1).tolist()
        if not _far_nonzero(raw):
            continue
        ref = run_qk(good_ref, d1)
        if all(
            safe_call(lambda b=b, d1=d1: run_qk(lambda *a, b=b: ref_qk_attention(*a, bug=b), d1))
            != ref
            for b in QK_BUGS
        ):
            break

    while True:
        q = [rng.randint(-4, 4) for _ in range(4)]
        k = [rng.randint(-4, 4) for _ in range(4)]
        gq = [round(rng.uniform(0.5, 2.0), 2) for _ in range(4)]
        gk = [round(rng.uniform(0.5, 2.0), 2) for _ in range(4)]
        if sum(v != 0 for v in q) < 3 or sum(v != 0 for v in k) < 3:
            continue
        d2 = {"q": q, "k": k, "gq": gq, "gk": gk}
        vals = [qk_score(q, k, gq, gk), qk_bound(gq, gk)]
        if not _far_nonzero(vals) or abs(vals[0]) < 0.05:
            continue
        ref = e2_answer(d2)
        if all(
            floor_milli(qk_score(q, k, gq, gk, kind)) != ref[0] for kind in ("brut", "sans_gain")
        ):
            break

    h3 = rng.choice([16, 32])
    C3 = rng.choice([c for c in (1024, 2048, 2560, 4096) if c // h3 != 128])
    e3 = {
        "V": 151936,
        "C": C3,
        "L": rng.randint(20, 40),
        "h": h3,
        "kv": rng.choice([4, 8]),
        "hd": 128,
        "H": rng.choice([3072, 6144, 9728, 12288]),
        "tie": rng.random() < 0.5,
    }

    while True:
        e4 = {
            "d": rng.choice([64, 128]),
            "theta": rng.choice([10000.0, 500000.0, 1000000.0]),
            "N": rng.choice([4096, 8192, 32768, 40960]),
        }
        lam = wavelengths(e4["d"], e4["theta"])[-1]
        frac = lam - math.floor(lam)
        if 0.02 < frac < 0.98 and all(
            abs(v - e4["N"]) > 1 for v in wavelengths(e4["d"], e4["theta"])
        ):
            break

    h5 = rng.choice([16, 32, 64])
    C5 = rng.choice([c for c in (1024, 2048, 4096, 5120) if c // h5 != 128])
    e5 = {
        "L": rng.randint(24, 64),
        "kv": rng.choice([4, 8]),
        "hd": 128,
        "C": C5,
        "h": h5,
        "T": rng.choice([4096, 8192, 32768]),
        "b": rng.choice([1, 2, 4]),
    }

    good_chat = _exec_fn(CHAT_CORRECT, "chat_prompt")
    while True:
        a, b, c = rng.sample(SUJETS, 3)
        convs = [
            [{"role": "user", "content": f"Parle-moi de {a}."}],
            [
                {"role": "system", "content": "Réponds en une phrase."},
                {"role": "user", "content": f"Où est {b} ?"},
                {
                    "role": "assistant",
                    "content": f"<think>\nJe cherche {b}.\n</think>\n\n{b.capitalize()} est en France.",
                },
                {"role": "user", "content": f"Et {c} ?"},
            ],
        ]
        d6 = {"conversations": convs}
        ref = run_chat(good_chat, d6)
        if all(
            safe_call(
                lambda o=o, n=n, d6=d6: run_chat(
                    _exec_fn(CHAT_CORRECT.replace(o, n, 1), "chat_prompt"), d6
                )
            )
            != ref
            for o, n in CHAT_BUGS
        ):
            old, new = rng.choice(CHAT_BUGS)
            buggy = CHAT_CORRECT.replace(old, new, 1)
            break

    anki = rng.sample(range(len(ANKI_POOL)), 4)
    return [
        {
            "id": "E1",
            "type": "code",
            "etape": "QK-norm",
            "titre": "qk_attention",
            "enonce": (
                "Dans `exercises/S3-2/porte_s3_2.py`, écris `qk_attention(x, wq, wk, wv, wo, gq, gk, "
                "theta)` : x (1, T, C) ; wq (h·hd, C), wk et wv (kv·hd, C), wo (C, h·hd) ; gq et gk "
                "(hd,) les gains de q_norm et k_norm. hd = taille de gq (PAS C / h) ; h et kv s'en "
                "déduisent. Comme Qwen3 : projeter, découper en têtes, RMSNorm de chaque tête "
                "(eps = 1e-6, gain gq ou gk), puis RoPE aux positions 0 .. T − 1 (convention "
                "rotate_half, fréquences theta^(−2i/hd)), attention causale groupée (la tête q i lit "
                "la tête kv i // (h / kv)), échelle 1/√hd, puis wo. Sortie (1, T, C)."
            ),
            "donnees": d1,
            "indices": [
                "La norme se fait sur le dernier axe de (1, T, têtes, hd) : une tête à la fois.",
                "Norme d'abord, rotation ensuite : les gains ne commutent pas avec RoPE.",
                "q_proj fait h·hd lignes, qui n'est pas C ici : lis hd dans gq.shape.",
            ],
        },
        {
            "id": "E2",
            "type": "calcul",
            "etape": "Des scores bornés",
            "titre": "Score après QK-norm, borne, invariance",
            "enonce": (
                "q et k de dimension 4 à la position 0 (pas de rotation), gains gq et gk, eps = 0. "
                "q̂_i = q_i / rms(q) × gq_i (pareil pour k), score = q̂·k̂ / √4. Donne le score, la "
                "borne max|gq| × max|gk| × √4, puis le score si q est multiplié par 10, en "
                "floor(1000·x). `E2 = [score, borne, score_q_fois_10]`."
            ),
            "donnees": d2,
            "indices": [
                "rms(q) = racine de (q0² + q1² + q2² + q3²) / 4.",
                "Le gain se multiplie APRÈS la division par rms.",
                "Que devient rms(10·q) ? Et q / rms(q) ?",
            ],
        },
        {
            "id": "E3",
            "type": "calcul",
            "etape": "head_dim découplé",
            "titre": "Paramètres d'un Qwen3",
            "enonce": (
                "Un modèle de type Qwen3 : V jetons, dimension C, L blocs, h têtes q et kv têtes kv "
                "de hd dimensions chacune (hd ≠ C / h), SwiGLU de largeur H, aucun biais, deux "
                "RMSNorm par bloc plus q_norm et k_norm (hd gains chacune), une RMSNorm finale, tête "
                "liée si tie. Donne le nombre de paramètres, les paramètres de q_proj d'un bloc, "
                "et les paramètres de toutes les normes d'un bloc. "
                "`E3 = [parametres, q_proj_par_bloc, normes_par_bloc]`."
            ),
            "donnees": e3,
            "indices": [
                "q_proj : C × (h · hd) ; o_proj aussi ; k_proj et v_proj : C × (kv · hd).",
                "Normes d'un bloc : 2 × C (avant attention, avant MLP) + 2 × hd (q_norm, k_norm).",
                "Tête liée : la matrice V × C ne compte qu'une fois.",
            ],
        },
        {
            "id": "E4",
            "type": "calcul",
            "etape": "Les autres réglages",
            "titre": "Longueurs d'onde de RoPE",
            "enonce": (
                "RoPE de dimension d et de base theta : fréquence i = theta^(−2i/d), longueur "
                "d'onde λ_i = 2π · theta^(2i/d), pour i = 0 .. d/2 − 1. Donne floor(λ) de la plus "
                "lente (i = d/2 − 1), puis le nombre de fréquences dont λ dépasse N jetons (elles "
                "ne font pas un tour complet sur le contexte). `E4 = [lambda_max, n_lentes]`."
            ),
            "donnees": e4,
            "indices": [
                "La plus lente : exposant 2(d/2 − 1)/d = (d − 2)/d, pas 1.",
                "theta plus grand -> longueurs d'onde plus longues : plus de positions distinctes.",
                "Compte les i pour lesquels 2π · theta^(2i/d) > N.",
            ],
        },
        {
            "id": "E5",
            "type": "calcul",
            "etape": "Cache KV",
            "titre": "Cache avec la taille de tête de la config",
            "enonce": (
                "Cache KV en bfloat16 (2 octets) d'un modèle de L blocs, kv têtes kv de hd "
                "dimensions, pour T jetons et un lot de b séquences. Donne sa taille en octets, "
                "puis la taille qu'on calculerait à tort avec C / h au lieu de hd. "
                "`E5 = [octets, octets_avec_C_sur_h]`."
            ),
            "donnees": e5,
            "indices": [
                "2 (k et v) × L × kv × T × b × hd × 2 octets.",
                "Le cache garde k et v : têtes kv, jamais têtes q.",
                "hd vient de la config ; C / h n'est qu'une coïncidence quand ils sont égaux.",
            ],
        },
        {
            "id": "E6",
            "type": "bug",
            "etape": "Gabarit de conversation",
            "titre": "chat_prompt bogue",
            "enonce": (
                "Cette fonction contient exactement un bug. Copie-la dans "
                "`exercises/S3-2/porte_s3_2.py` (même nom) et corrige-la. La porte la lance sur des "
                "conversations cachées (user seul ; system, user, assistant avec raisonnement, "
                "user), réflexion permise ou non, invite de réponse ou non, et compare chaque texte "
                "à celui du gabarit de Qwen3.\n\n```python\n" + buggy + "```"
            ),
            "donnees": {"code_bogue": buggy, **d6},
            "indices": [
                "Chaque tour finit par <|im_end|> suivi d'un saut de ligne.",
                "enable_thinking=False ajoute un bloc <think> VIDE : le modèle répond sans réfléchir.",
                "Le raisonnement d'une réponse passée de l'assistant n'est pas renvoyé au modèle.",
            ],
        },
        {
            "id": "E7",
            "type": "expliquer",
            "etape": "De Llama 3 à Qwen3, sur ta machine",
            "titre": "Explication notée",
            "enonce": (
                "Explique au tuteur (10 à 20 lignes) ce qui sépare Qwen3 du Llama de S3-1 et "
                "pourquoi : QK-norm (où, sur quel axe, avant RoPE), ce qu'elle rend invariant, "
                "head_dim découplé (coût en paramètres et en cache), theta 1e6, gabarit et mode "
                "réflexion. Appuie-toi sur CAP-S3-007 : écart de logits avec transformers et sa "
                "cause, scores mesurés par bloc, cache à 8192 jetons. "
                'Grille /20 : exactitude 8, pourquoi 6, limites 4, clarté 2. Note ≥ 16 -> jeton `E7 = "..."`.'
            ),
            "donnees": {"sel_tuteur": new_salt(), "note_min": 16},
            "indices": [
                "CAP-S3-007 : écart 1,3e-05 à 4,9e-05 ; 0 si l'on multiplie par 128 ** -0.5.",
                "Avec QK-norm, |score| max de 12 à 47 selon le bloc ; projections brutes de 0,6 à 1 580.",
                "Cache à 8192 jetons en bfloat16 : 896 Mio (calculé), contre 180 pour SmolLM2.",
            ],
        },
        {
            "id": "E8",
            "type": "anki",
            "etape": "Révision J+1",
            "titre": "Cartes Anki J+1",
            "enonce": "Au moins un jour après le début de S3-2, sans notes : `E8 = [r1, r2, r3, r4]`.",
            "donnees": {"cartes": [ANKI_POOL[i][0] for i in anki], "idx": anki},
            "indices": [
                "Révise companions/anki/S3-2.csv.",
                "La réponse attendue est le début du dos de la carte, avant le tiret long.",
                "Les nombres sans guillemets ni espaces, les mots entre guillemets.",
            ],
        },
    ]


SKELETON = '''"""Porte S3-2 : ton code. Lance `uv run python porte.py check S3-2`."""

import torch  # noqa: F401


def qk_attention(x, wq, wk, wv, wo, gq, gk, theta):
    """E1 : attention de Qwen3 (QK-norm par tête avant RoPE), x (1, T, C) -> (1, T, C)."""
    raise NotImplementedError


# E6 : colle ici chat_prompt de l'énoncé, puis corrige le bug.
'''

ANSWERS_TEMPLATE = """# Porte S3-2 : réponses sans code.
# E2 = [0, 0, 0]
# E3 = [0, 0, 0]
# E4 = [0, 0]
# E5 = [0, 0]
# E7 = "jeton-du-tuteur"
# E8 = ["", 0, "", 0]
"""


def student_answers(gate: dict[str, Any], student_dir: Path) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    out: dict[str, Any] = {k: None for k in ex}
    code = student_dir / "porte_s3_2.py"
    if code.exists():
        mod = safe_call(lambda: load_student_module(code, "eleve_porte_s3_2"))
        if mod is not None:
            if hasattr(mod, "qk_attention"):
                out["E1"] = safe_call(lambda: run_qk(mod.qk_attention, ex["E1"]["donnees"]))
            if hasattr(mod, "chat_prompt"):
                out["E6"] = safe_call(lambda: run_chat(mod.chat_prompt, ex["E6"]["donnees"]))
    toml_path = student_dir / "reponses.toml"
    if toml_path.exists():
        data = safe_call(lambda: tomllib.loads(toml_path.read_text(encoding="utf-8"))) or {}
        for k in ("E2", "E3", "E4", "E5", "E7", "E8"):
            if k in data:
                out[k] = data[k]
    return out
