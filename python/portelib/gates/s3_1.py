"""Porte du bloc S3-1 (de GPT-2 à Llama 3). Sa clé ouvre S3-2.

Réponses entières quand c'est possible ; valeurs réelles comparées par floor(1000·x), tirages
gardés seulement loin des bords (marge 0,02) ; chaque bug connu doit changer la réponse sur les
données tirées (leçon d'ERR-0014). Aucun exercice ne demande les vrais poids (269 Mo).
"""

from __future__ import annotations

import math
import random
import tomllib
from pathlib import Path
from typing import Any

import torch

from ..core import far_from_edge, floor_milli, load_student_module, new_salt, safe_call

TITRE = "S3-1 De GPT-2 à Llama 3 : RMSNorm, RoPE, SwiGLU, GQA, cache KV"

ANKI_POOL = [
    ("Que retire LayerNorm que RMSNorm ne retire pas ? (un mot)", "moyenne"),
    ("Paramètres d'une RMSNorm de dimension 576 ?", 576),
    ("Têtes de requêtes de SmolLM2-135M ?", 9),
    ("Têtes de clés/valeurs de SmolLM2-135M ?", 3),
    ("Paramètres de SmolLM2-135M (tête liée) ?", 134515008),
    ("Combien de matrices dans un SwiGLU ?", 3),
    ("RoPE fait-il tourner v ? (oui/non)", "non"),
    ("Mise à l'échelle llama3 : les hautes fréquences changent-elles ? (oui/non)", "non"),
    ("Cache KV de SmolLM2 à 8192 jetons en bfloat16, en Mio ?", 180),
    ("Écart max des logits entre notre Llama et transformers sur SmolLM2 (CAP-S3-003) ?", 0),
]


def _far_nonzero(vals: list[float]) -> bool:
    return all(v == 0.0 or (math.isfinite(v) and far_from_edge(v)) for v in vals)


def _exec_fn(src: str, name: str):
    ns: dict[str, Any] = {"torch": torch}
    exec(compile(src, f"<{name}>", "exec"), ns)  # noqa: S102 - code généré par nous
    return ns[name]


# ------------------------------------------------------------------ E1 : RMSNorm


def rmsnorm_answer(x: list[int], w: list[float], kind: str = "rms") -> list[float]:
    """[rms, y_0 .. y_{n-1}] avec eps = 0 ; les autres « kind » sont les erreurs classiques."""
    n = len(x)
    if kind == "layernorm":  # retire la moyenne : ce n'est plus RMSNorm
        mu = sum(x) / n
        z = [v - mu for v in x]
        r = math.sqrt(sum(v * v for v in z) / n)
        return [r] + [z[i] / r * w[i] for i in range(n)]
    ms = sum(v * v for v in x) / n
    if kind == "somme":
        ms = sum(v * v for v in x)
    r = ms if kind == "sans_racine" else math.sqrt(ms)
    return [r] + [x[i] / r * w[i] for i in range(n)]


# ------------------------------------------------------------------ E2 : RoPE et llama3


def rope_answer(q: list[int], m: int, theta: float, kind: str = "ok") -> list[float]:
    """q de dimension 4 tourné à la position m, convention rotate_half : paires (0, 2) et (1, 3)."""
    f = [1.0, theta ** (-0.25 if kind == "exposant" else -0.5)]
    sgn = -1.0 if kind == "sens" else 1.0
    pairs = [(0, 1), (2, 3)] if kind == "entrelace" else [(0, 2), (1, 3)]
    out = [0.0] * 4
    for p, (a, b) in enumerate(pairs):
        c, s = math.cos(m * f[p]), sgn * math.sin(m * f[p])
        out[a] = q[a] * c - q[b] * s
        out[b] = q[a] * s + q[b] * c
    return out


def llama3_zones(d: int, theta: float, n_orig: int, low: float, high: float) -> list[int]:
    """[inchangées, divisées par factor, mélangées] parmi les d/2 fréquences."""
    haut = bas = 0
    for i in range(d // 2):
        lam = 2 * math.pi * theta ** (2 * i / d)
        if lam < n_orig / high:
            haut += 1
        elif lam > n_orig / low:
            bas += 1
    return [haut, bas, d // 2 - haut - bas]


# ------------------------------------------------------------------ E3 : SwiGLU


def _silu(z: float) -> float:
    return z / (1 + math.exp(-z))


def _gelu(z: float) -> float:
    return 0.5 * z * (1 + math.tanh(math.sqrt(2 / math.pi) * (z + 0.044715 * z**3)))


def swiglu_answer(x, Wg, Wu, Wd, kind: str = "ok") -> list[float]:
    g = [sum(Wg[j][i] * x[i] for i in range(len(x))) for j in range(len(Wg))]
    u = [sum(Wu[j][i] * x[i] for i in range(len(x))) for j in range(len(Wu))]
    if kind == "silu_up":
        h = [g[j] * _silu(u[j]) for j in range(len(g))]
    elif kind == "gelu":
        h = [_gelu(g[j]) * u[j] for j in range(len(g))]
    elif kind == "sans_up":
        h = [_silu(g[j]) for j in range(len(g))]
    else:
        h = [_silu(g[j]) * u[j] for j in range(len(g))]
    return [sum(Wd[i][j] * h[j] for j in range(len(h))) for i in range(len(Wd))]


# ------------------------------------------------------------------ E4 : attention groupée


def gqa_tensors(d: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(d["seed"])
    q = torch.randn(1, d["h"], d["T"], d["hd"], generator=g) * 1.5
    k = torch.randn(1, d["kv"], d["S"], d["hd"], generator=g) * 1.5
    v = torch.randn(1, d["kv"], d["S"], d["hd"], generator=g)
    return q, k, v


def ref_gqa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    h, T, hd = q.shape[1], q.shape[2], q.shape[3]
    n_rep, S = h // k.shape[1], k.shape[2]
    k, v = k.repeat_interleave(n_rep, dim=1), v.repeat_interleave(n_rep, dim=1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(hd)
    mask = torch.ones(T, S, dtype=torch.bool).tril(diagonal=S - T)
    return torch.softmax(scores.masked_fill(~mask, float("-inf")), dim=-1) @ v


def _gqa_bugs() -> list:
    """Attentions fausses que la porte doit refuser sur chaque tirage."""

    def _attend(q, kk, vv, mask_diag):
        T, S = q.shape[2], kk.shape[2]
        sc = q @ kk.transpose(-2, -1) / math.sqrt(q.shape[3])
        if mask_diag is not None:
            mask = torch.ones(T, S, dtype=torch.bool).tril(diagonal=mask_diag)
            sc = sc.masked_fill(~mask, float("-inf"))
        return torch.softmax(sc, dim=-1) @ vv

    def tile(q, k, v):  # repeat en bloc : tête q 1 -> tête kv 1 au lieu de 0
        n = q.shape[1] // k.shape[1]
        return _attend(q, k.repeat(1, n, 1, 1), v.repeat(1, n, 1, 1), k.shape[2] - q.shape[2])

    def no_offset(q, k, v):  # masque sans le décalage S - T du cache
        n = q.shape[1] // k.shape[1]
        kk, vv = k.repeat_interleave(n, dim=1), v.repeat_interleave(n, dim=1)
        return _attend(q, kk, vv, 0)

    def no_mask(q, k, v):
        n = q.shape[1] // k.shape[1]
        kk, vv = k.repeat_interleave(n, dim=1), v.repeat_interleave(n, dim=1)
        return _attend(q, kk, vv, None)

    def scale_dmodel(q, k, v):  # 1/sqrt(h·d) au lieu de 1/sqrt(d)
        return ref_gqa(q / math.sqrt(q.shape[1]), k, v)

    def v_neighbour(q, k, v):  # v lu dans la tête kv voisine
        return ref_gqa(q, k, v.roll(1, dims=1))

    return [tile, no_offset, no_mask, scale_dmodel, v_neighbour]


def run_gqa(fn, d: dict) -> list[int]:
    q, k, v = gqa_tensors(d)
    with torch.no_grad():
        out = fn(q.clone(), k.clone(), v.clone())
    if tuple(out.shape) != (1, d["h"], d["T"], d["hd"]):
        raise ValueError("forme de sortie fausse")
    return [floor_milli(float(x)) for x in out.reshape(-1)]


# ------------------------------------------------------------------ E5 : cache KV


CACHE_CORRECT = """class KVCache:
    def __init__(self):
        self.layers = []

    @property
    def length(self):
        return 0 if not self.layers else self.layers[0][0].shape[2]

    def update(self, layer, k, v):
        if layer == len(self.layers):
            self.layers.append((k, v))
        else:
            pk, pv = self.layers[layer]
            self.layers[layer] = (torch.cat([pk, k], dim=2), torch.cat([pv, v], dim=2))
        return self.layers[layer]
"""

CACHE_BUGS = [
    (  # écrase au lieu d'ajouter
        "self.layers[layer] = (torch.cat([pk, k], dim=2), torch.cat([pv, v], dim=2))",
        "self.layers[layer] = (k, v)",
    ),
    (  # nouveaux jetons mis devant les anciens
        "self.layers[layer] = (torch.cat([pk, k], dim=2), torch.cat([pv, v], dim=2))",
        "self.layers[layer] = (torch.cat([k, pk], dim=2), torch.cat([v, pv], dim=2))",
    ),
    ("self.layers[0][0].shape[2]", "self.layers[0][0].shape[1]"),  # compte les têtes kv
    ("        return self.layers[layer]\n", "        return k, v\n"),  # seulement le présent
    ("return 0 if not self.layers else", "return 0 if True else"),  # positions remises à 0
]

MINI = {"V": 17, "C": 16, "L": 2, "h": 4, "kv": 2, "H": 24}


def mini_llama(seed: int):
    from s3.s3_1_llama import LlamaConfig, LlamaModel

    cfg = LlamaConfig(
        vocab_size=MINI["V"],
        d_model=MINI["C"],
        n_layers=MINI["L"],
        n_heads=MINI["h"],
        n_kv_heads=MINI["kv"],
        hidden_dim=MINI["H"],
        rope_theta=100.0,
        rms_eps=1e-5,
        context_length=32,
        tie_embeddings=True,
        rope_scaling=None,
    )
    m = LlamaModel(cfg).eval()
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in sorted(m.named_parameters()):
            r = torch.randn(p.shape, generator=g)
            p.copy_(
                1 + 0.2 * r
                if name.endswith("layernorm.weight") or name == "norm.weight"
                else r * 0.6
            )
    return m


def run_cache(cls, d: dict) -> list[int]:
    """Préfixe de p jetons, puis un morceau de 2 jetons, puis des jetons un par un."""
    m = mini_llama(d["seed"])
    idx = torch.tensor([d["idx"]])
    p = d["p"]
    cache = cls()
    vals: list[float] = []
    with torch.no_grad():
        vals += m(idx[:, :p], cache=cache)[0, -1].tolist()
        vals += m(idx[:, p : p + 2], cache=cache)[0].reshape(-1).tolist()
        for t in range(p + 2, idx.shape[1]):
            vals += m(idx[:, t : t + 1], cache=cache)[0, -1].tolist()
    return [floor_milli(v) for v in vals] + [int(cache.length)]


def _raw_cache(d: dict) -> list[float]:
    """Logits du calcul complet aux positions que run_cache compare (p − 1 et suivantes)."""
    m = mini_llama(d["seed"])
    with torch.no_grad():
        full = m(torch.tensor([d["idx"]]))[0]
    p = d["p"]
    return full[p - 1 :].reshape(-1).tolist()


# ------------------------------------------------------------------ E6 : budget d'un Llama


def llama_budget(d: dict) -> list[int]:
    """[paramètres, paramètres k_proj + v_proj par bloc, octets du cache KV, octets en MHA]."""
    V, C, L, h, kv, H = d["V"], d["C"], d["L"], d["h"], d["kv"], d["H"]
    hd = C // h
    attn = 2 * C * h * hd + 2 * C * kv * hd
    block = attn + 3 * C * H + 2 * C
    params = V * C + L * block + C + (0 if d["tie"] else V * C)
    cache = 2 * L * kv * d["T"] * hd * 2  # bfloat16 : 2 octets, batch 1
    return [params, 2 * C * kv * hd, cache, cache * h // kv]


# ------------------------------------------------------------------- génération


def generate(rng: random.Random) -> list[dict[str, Any]]:
    while True:
        x = [rng.randint(-4, 4) for _ in range(5)]
        w = [round(rng.uniform(0.5, 2.0), 1) for _ in range(5)]
        if sum(v != 0 for v in x) < 3 or abs(sum(x) / 5) < 0.4:
            continue
        ref = rmsnorm_answer(x, w)
        if not _far_nonzero(ref):
            continue
        refm = [floor_milli(v) for v in ref]
        bugs = [
            [floor_milli(v) for v in rmsnorm_answer(x, w, k)]
            for k in ("layernorm", "somme", "sans_racine")
        ]
        if all(b != refm for b in bugs):
            break
    e1 = {"x": x, "w": w}

    while True:
        q = [rng.randint(-3, 3) for _ in range(4)]
        m = rng.randint(1, 9)
        theta = rng.choice([100.0, 400.0, 2500.0])
        ref = rope_answer(q, m, theta)
        if sum(v != 0 for v in q) < 3 or not _far_nonzero(ref):
            continue
        refm = [floor_milli(v) for v in ref]
        if all(
            [floor_milli(v) for v in rope_answer(q, m, theta, k)] != refm
            for k in ("entrelace", "sens", "exposant")
        ):
            break
    while True:
        z = {
            "d": rng.choice([64, 128]),
            "theta": rng.choice([10000.0, 500000.0]),
            "factor": rng.choice([8.0, 16.0, 32.0]),
            "low": 1.0,
            "high": 4.0,
            "n_orig": rng.choice([2048, 4096, 8192]),
        }
        zones = llama3_zones(z["d"], z["theta"], z["n_orig"], z["low"], z["high"])
        if zones[2] >= 1 and zones[0] != zones[1]:
            break
    e2 = {"q": q, "m": m, "theta": theta, "llama3": z}

    while True:
        x3 = [rng.randint(-2, 2) for _ in range(2)]
        Wg = [[rng.randint(-2, 2) for _ in range(2)] for _ in range(3)]
        Wu = [[rng.randint(-2, 2) for _ in range(2)] for _ in range(3)]
        Wd = [[rng.randint(-2, 2) for _ in range(3)] for _ in range(2)]
        ref = swiglu_answer(x3, Wg, Wu, Wd)
        if not _far_nonzero(ref) or all(v == 0 for v in ref):
            continue
        refm = [floor_milli(v) for v in ref]
        if all(
            [floor_milli(v) for v in swiglu_answer(x3, Wg, Wu, Wd, k)] != refm
            for k in ("silu_up", "gelu", "sans_up")
        ):
            break
    big = rng.choice([(2048, 5632), (3072, 8192), (4096, 14336)])
    e3 = {"x": x3, "Wg": Wg, "Wu": Wu, "Wd": Wd, "C": big[0], "H": big[1]}

    while True:
        h = rng.choice([4, 6, 8])
        kv = rng.choice(
            [k for k in (2, 3, 4) if h % k == 0 and k < h]
        )  # kv = 1 : tile = interleave
        d4 = {
            "seed": rng.randint(1, 10**6),
            "h": h,
            "kv": kv,
            "T": rng.choice([1, 2, 3]),
            "S": rng.choice([5, 6, 7]),
            "hd": 4,
        }
        q4, k4, v4 = gqa_tensors(d4)
        raw = ref_gqa(q4, k4, v4).reshape(-1).tolist()
        if not _far_nonzero(raw):
            continue
        ref = run_gqa(ref_gqa, d4)
        if all(safe_call(lambda f=f, d4=d4: run_gqa(f, d4)) != ref for f in _gqa_bugs()):
            break

    good = _exec_fn(CACHE_CORRECT, "KVCache")
    while True:
        p = rng.randint(2, 4)
        n = p + 2 + rng.randint(2, 3)
        d5 = {
            "seed": rng.randint(1, 10**6),
            "p": p,
            "idx": [rng.randrange(MINI["V"]) for _ in range(n)],
        }
        if not _far_nonzero(_raw_cache(d5)):
            continue
        ref = run_cache(good, d5)
        if all(
            safe_call(lambda s=s, d5=d5: run_cache(_exec_fn(s, "KVCache"), d5)) != ref
            for s in (CACHE_CORRECT.replace(o, nw, 1) for o, nw in CACHE_BUGS)
        ):
            old, new = rng.choice(CACHE_BUGS)
            buggy = CACHE_CORRECT.replace(old, new, 1)
            break

    C6 = rng.choice([512, 768, 1024, 2048])
    h6 = C6 // 64
    e6 = {
        "V": rng.choice([32000, 49152, 50304, 128256]),
        "C": C6,
        "L": rng.randint(12, 32),
        "h": h6,
        "kv": rng.choice([k for k in (1, 2, 4) if h6 % k == 0]),
        "H": 64 * math.ceil(8 * C6 / 3 / 64),
        "tie": rng.random() < 0.5,
        "T": rng.choice([2048, 4096, 8192]),
    }
    anki = rng.sample(range(len(ANKI_POOL)), 4)
    return [
        {
            "id": "E1",
            "type": "calcul",
            "etape": "RMSNorm",
            "titre": "Normaliser sans retirer la moyenne",
            "enonce": (
                "RMSNorm d'un vecteur x de dimension 5, gains w, eps = 0 : rms = racine de la "
                "moyenne des carrés, y_i = x_i / rms × w_i. Donne rms puis les 5 sorties, en "
                "floor(1000·x). `E1 = [rms, y0, y1, y2, y3, y4]`."
            ),
            "donnees": e1,
            "indices": [
                "Moyenne des carrés : (x0² + … + x4²) / 5, sans retirer la moyenne de x.",
                "Une composante nulle de x donne une sortie nulle, quel que soit le gain.",
                "floor(1000 × −0,4567) = −457 : on arrondit vers le bas, même en négatif.",
            ],
        },
        {
            "id": "E2",
            "type": "calcul",
            "etape": "RoPE",
            "titre": "Tourner une requête, puis classer les fréquences de llama3",
            "enonce": (
                "(a) q de dimension 4 à la position m, fréquences θ^(−2i/4) pour i = 0, 1, "
                "convention rotate_half de transformers : la coordonnée i tourne avec i + 2. Donne "
                "q tourné en floor(1000·x). (b) Mise à l'échelle llama3 (données « llama3 ») : "
                "longueur d'onde λ_i = 2π · θ^(2i/d) pour i = 0 .. d/2 − 1 ; compte les fréquences "
                "inchangées (λ < N/high), divisées par factor (λ > N/low) et mélangées (les autres). "
                "`E2 = [q0, q1, q2, q3, inchangees, divisees, melangees]`."
            ),
            "donnees": e2,
            "indices": [
                "Paire (q0, q2) d'angle m·1, paire (q1, q3) d'angle m·θ^(−1/2).",
                "(a, b) -> (a·cos − b·sin, a·sin + b·cos) : radians, pas degrés.",
                "Hautes fréquences = petites longueurs d'onde : elles restent telles quelles.",
            ],
        },
        {
            "id": "E3",
            "type": "calcul",
            "etape": "SwiGLU",
            "titre": "Une porte apprise dans le MLP",
            "enonce": (
                "SwiGLU sur x (dimension 2), cachée de taille 3 : g = Wg·x, u = Wu·x, "
                "h = silu(g) ⊙ u avec silu(z) = z / (1 + e^(−z)), y = Wd·h. Donne y en "
                "floor(1000·x), puis le nombre de paramètres d'un SwiGLU sans biais de dimension "
                "C et de largeur cachée H (données C, H). `E3 = [y0, y1, parametres]`."
            ),
            "donnees": e3,
            "indices": [
                "silu s'applique à g (la porte), pas à u.",
                "Wg et Wu ont 3 lignes et 2 colonnes ; Wd a 2 lignes et 3 colonnes.",
                "Trois matrices C × H, aucun biais.",
            ],
        },
        {
            "id": "E4",
            "type": "code",
            "etape": "Attention à requêtes groupées",
            "titre": "gqa_attention",
            "enonce": (
                "Dans `exercises/S3-1/porte_s3_1.py`, écris `gqa_attention(q, k, v)` : q de forme "
                "(B, h, T, d), k et v de forme (B, kv, S, d) avec kv qui divise h et S ≥ T. Les T "
                "requêtes sont les T DERNIÈRES positions des S jetons (les S − T premiers viennent "
                "du cache). La tête q numéro i lit la tête kv i // (h / kv). Attention causale, "
                "échelle 1/√d, sortie (B, h, T, d). La porte compare ta sortie à la sienne sur des "
                "tenseurs cachés."
            ),
            "donnees": d4,
            "indices": [
                "repeat_interleave sur l'axe des têtes, pas repeat : têtes q 0 et 1 -> tête kv 0.",
                "La requête t est en position S − T + t : elle voit les clés 0 .. S − T + t.",
                "torch.ones(T, S).tril(diagonal=S − T) donne ce masque.",
            ],
        },
        {
            "id": "E5",
            "type": "bug",
            "etape": "Cache KV",
            "titre": "KVCache bogue",
            "enonce": (
                "Ce cache contient exactement un bug. Copie-le dans `exercises/S3-1/porte_s3_1.py` "
                "(même nom ; `import torch`) et corrige-le. La porte le branche dans un mini-Llama "
                "caché (le modèle de S3-1 : il appelle `cache.length` et `cache.update(bloc, k, v)`, "
                "k et v de forme (B, kv, T, d)) : un préfixe, puis 2 jetons d'un coup, puis des "
                "jetons un par un, et compare tous les logits.\n\n```python\n" + buggy + "```"
            ),
            "donnees": {"code_bogue": buggy, **d5},
            "indices": [
                "Le cache garde, pour chaque bloc, k et v de TOUS les jetons déjà vus, dans l'ordre.",
                "length = nombre de jetons en cache : c'est lui qui donne la position du jeton suivant.",
                "Axe 2 = les jetons ; axe 1 = les têtes kv.",
            ],
        },
        {
            "id": "E6",
            "type": "calcul",
            "etape": "Le modèle complet et ses poids",
            "titre": "Budget d'un Llama : paramètres et cache",
            "enonce": (
                "Un Llama : V jetons, dimension C, L blocs, h têtes q de C/h, kv têtes kv, SwiGLU "
                "de largeur H, aucun biais, deux RMSNorm par bloc et une finale, tête liée si tie. "
                "Donne le nombre de paramètres, les paramètres de k_proj + v_proj d'un bloc, la "
                "taille du cache KV pour T jetons en bfloat16 (2 octets, batch 1), et la même "
                "taille si le modèle avait autant de têtes kv que de têtes q. "
                "`E6 = [parametres, kv_par_bloc, octets_cache, octets_cache_mha]`."
            ),
            "donnees": e6,
            "indices": [
                "Par bloc : q et o font C × C chacun ; k et v font C × (kv · C/h) chacun.",
                "Cache : 2 (k et v) × L × kv × T × (C/h) × 2 octets.",
                "Tête liée : la matrice V × C ne compte qu'une fois.",
            ],
        },
        {
            "id": "E7",
            "type": "expliquer",
            "etape": "De GPT-2 à Llama, sur ta machine",
            "titre": "Explication notée",
            "enonce": (
                "Explique au tuteur (10 à 20 lignes) les cinq changements de GPT-2 à Llama et ce "
                "que chacun apporte : RMSNorm, RoPE (et la mise à l'échelle llama3), SwiGLU, GQA, "
                "cache KV. Appuie-toi sur les mesures de CAP-S3-003 : logits identiques à "
                "transformers, vitesse avec et sans cache, mémoire du cache en MHA, GQA et MQA. "
                "Dis ce que GQA coûte et pourquoi le cache ne change pas la sortie. "
                'Grille /20 : exactitude 8, pourquoi 6, limites 4, clarté 2. Note ≥ 16 -> jeton `E7 = "..."`.'
            ),
            "donnees": {"sel_tuteur": new_salt(), "note_min": 16},
            "indices": [
                "CAP-S3-003 : écart 0 sur trois textes ; × 7,3 avec un préfixe de 200 jetons.",
                "À 8192 jetons en bfloat16 : 540 Mio en MHA, 180 en GQA, 60 en MQA (calculé).",
                "GQA partage k et v entre plusieurs têtes q : moins de mémoire, un peu moins d'expressivité.",
            ],
        },
        {
            "id": "E8",
            "type": "anki",
            "etape": "Révision J+1",
            "titre": "Cartes Anki J+1",
            "enonce": "Au moins un jour après le début de S3-1, sans notes : `E8 = [r1, r2, r3, r4]`.",
            "donnees": {"cartes": [ANKI_POOL[i][0] for i in anki], "idx": anki},
            "indices": [
                "Révise companions/anki/S3-1.csv.",
                "La réponse attendue est le début du dos de la carte, avant le tiret long.",
                "Les nombres sans guillemets ni espaces, les mots entre guillemets.",
            ],
        },
    ]


SKELETON = '''"""Porte S3-1 : ton code. Lance `uv run python porte.py check S3-1`."""

import torch  # noqa: F401


def gqa_attention(q, k, v):
    """E4 : attention causale groupée, q (B, h, T, d), k et v (B, kv, S, d) -> (B, h, T, d)."""
    raise NotImplementedError


# E5 : colle ici KVCache de l'énoncé, puis corrige le bug.
'''

ANSWERS_TEMPLATE = """# Porte S3-1 : réponses sans code.
# E1 = [0, 0, 0, 0, 0, 0]
# E2 = [0, 0, 0, 0, 0, 0, 0]
# E3 = [0, 0, 0]
# E6 = [0, 0, 0, 0]
# E7 = "jeton-du-tuteur"
# E8 = [0, 0, "", ""]
"""


def student_answers(gate: dict[str, Any], student_dir: Path) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    out: dict[str, Any] = {k: None for k in ex}
    code = student_dir / "porte_s3_1.py"
    if code.exists():
        mod = safe_call(lambda: load_student_module(code, "eleve_porte_s3_1"))
        if mod is not None:
            if hasattr(mod, "gqa_attention"):
                out["E4"] = safe_call(lambda: run_gqa(mod.gqa_attention, ex["E4"]["donnees"]))
            if hasattr(mod, "KVCache"):
                out["E5"] = safe_call(lambda: run_cache(mod.KVCache, ex["E5"]["donnees"]))
    toml_path = student_dir / "reponses.toml"
    if toml_path.exists():
        data = safe_call(lambda: tomllib.loads(toml_path.read_text(encoding="utf-8"))) or {}
        for k in ("E1", "E2", "E3", "E6", "E7", "E8"):
            if k in data:
                out[k] = data[k]
    return out
