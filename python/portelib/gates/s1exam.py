"""Porte de l'examen S1 (S1-EXAM) : synthèse de S1-1 à S1-6. Sa clé ouvre S2-1.

Aucune notion nouvelle : BPE à la main, fenêtres, attention à la main, forward complet d'un GPT
écrit en fonctions, compte et mémoire, chaîne texte -> token suivant, oral, révision J+7.
Réponses discrètes : entiers, floor(1000·x) loin des bords, booléens, lettres.
"""

from __future__ import annotations

import math
import random
import tomllib
from pathlib import Path
from typing import Any

import torch

from ..core import far_from_edge, floor_milli, load_student_module, new_salt, safe_call
from . import s1_1, s1_2, s1_3, s1_4, s1_5, s1_6

TITRE = "Examen S1 : du texte au token suivant, GPT-2 écrit à la main"

# Révision J+7 : cartes des six paquets S1 (questions en double retirées).
ANKI_POOL: list[tuple[str, Any]] = []
for _m in (s1_1, s1_2, s1_3, s1_4, s1_5, s1_6):
    for _q, _a in _m.ANKI_POOL:
        if _q not in {q for q, _ in ANKI_POOL}:
            ANKI_POOL.append((_q, _a))

PIPELINE = [
    "Découper le texte avec le motif regex de GPT-2",
    "Encoder chaque morceau en octets UTF-8, puis appliquer les fusions BPE par rang croissant",
    "Garder les context_length derniers ids",
    "Additionner wte(ids) et wpe(positions)",
    "Traverser les blocs : x + attn(ln_1(x)), puis x + mlp(ln_2(x))",
    "Normaliser avec ln_f",
    "Projeter avec lm_head (poids de wte) sur les V tokens",
    "Prendre l'argmax de la dernière position et décoder l'id",
]

FENETRES_CORRECT = """def fenetres(ids, L, stride):
    xs, ys = [], []
    start = 0
    while start + L < len(ids):
        xs.append(ids[start : start + L])
        ys.append(ids[start + 1 : start + L + 1])
        start += stride
    return xs, ys
"""

FENETRES_BUGS = [
    (
        "        ys.append(ids[start + 1 : start + L + 1])\n",
        "        ys.append(ids[start : start + L])\n",
    ),
    ("    while start + L < len(ids):\n", "    while start + L <= len(ids):\n"),
    ("        start += stride\n", "        start += L\n"),
    (
        "        xs.append(ids[start : start + L])\n",
        "        xs.append(ids[start + 1 : start + L + 1])\n",
    ),
    ("    start = 0\n", "    start = stride\n"),
]


def _exec_fn(src: str, name: str):
    ns: dict[str, Any] = {}
    exec(compile(src, f"<{name}>", "exec"), ns)  # noqa: S102 - code généré par nous
    return ns[name]


def bpe_rounds(text: str, rounds: int) -> list[int] | None:
    """Fusions BPE sur les octets UTF-8, nouveaux ids 256, 257… ; None si un tour a une égalité."""
    ids = list(text.encode("utf-8"))
    for r in range(rounds):
        stats: dict[tuple[int, int], int] = {}
        for p in zip(ids, ids[1:], strict=False):
            stats[p] = stats.get(p, 0) + 1
        counts = sorted(stats.values(), reverse=True)
        if len(counts) < 2 or counts[0] == counts[1]:
            return None
        pair = max(stats, key=stats.get)
        out, i = [], 0
        while i < len(ids):
            if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
                out.append(256 + r)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        ids = out
    return ids


def windows_canon(fn, ids: list[int], L: int, stride: int) -> list:
    xs, ys = fn(list(ids), L, stride)
    return [[[int(v) for v in row] for row in xs], [[int(v) for v in row] for row in ys]]


def run_fenetres(fn, d: dict) -> list:
    return [windows_canon(fn, c["ids"], c["L"], c["stride"]) for c in d["cas"]]


def attention_last_row(q: list[list[int]], k: list[list[int]], v: list[list[int]]) -> list[float]:
    """Poids d'attention causale de la dernière ligne, puis sa sortie (hd = len(q[0]))."""
    hd = len(q[0])
    i = len(q) - 1
    sc = [sum(a * b for a, b in zip(q[i], k[j], strict=True)) / math.sqrt(hd) for j in range(i + 1)]
    m = max(sc)
    e = [math.exp(s - m) for s in sc]
    w = [x / sum(e) for x in e]
    out = [sum(w[j] * v[j][c] for j in range(i + 1)) for c in range(hd)]
    return w + out


def run_forward(fn, d: dict) -> list:
    """Appelle gpt_forward(params, idx, n_heads) de l'élève sur le petit GPT caché (float64)."""
    st = s1_6.gpt_state(d["seed"], d["V"], d["ctx"], d["C"], d["L"], d["T"])
    params = {k: v.clone() for k, v in st.items() if k != "idx"}
    with torch.no_grad():
        out = fn(params, st["idx"].clone(), d["h"])
    return s1_6.canon(torch.as_tensor(out).tolist())


def reference_forward_raw(d: dict) -> list:
    good = s1_6._exec_class(s1_6.GPT_CORRECT, "GPTBogue")
    st = s1_6.gpt_state(d["seed"], d["V"], d["ctx"], d["C"], d["L"], d["T"])
    m = good(d["V"], d["ctx"], d["C"], d["h"], d["L"]).double().eval()
    s1_6.load_state(m, st)
    with torch.no_grad():
        return m(st["idx"]).tolist()


def memory_answer(c: dict) -> list:
    n = s1_6.count_params(c["V"], c["ctx"], c["C"], c["L"], c["lie"])
    return [n, floor_milli(n * 4 / 2**20), n * 16 <= 6 * 2**30]


# ------------------------------------------------------------------ génération


def generate(rng: random.Random) -> list[dict[str, Any]]:
    while True:
        text = "".join(rng.choice("abc ") for _ in range(rng.randint(12, 16)))
        e1 = bpe_rounds(text, 3)
        if e1 is not None:
            break
    good_f = _exec_fn(FENETRES_CORRECT, "fenetres")
    while True:
        cas = []
        for _ in range(2):
            L = rng.randint(2, 4)
            n = rng.randint(L + 4, L + 9)
            cas.append(
                {"ids": [rng.randrange(50) for _ in range(n)], "L": L, "stride": rng.randint(2, L)}
            )
        d2 = {"cas": cas}
        ref = run_fenetres(good_f, d2)
        old, new = rng.choice(FENETRES_BUGS)
        buggy = FENETRES_CORRECT.replace(old, new, 1)
        bad = _exec_fn(buggy, "fenetres")
        if safe_call(lambda bad=bad, d2=d2: run_fenetres(bad, d2)) != ref:
            break
    while True:
        q, k, v = ([[rng.randint(-3, 3) for _ in range(2)] for _ in range(3)] for _ in range(3))
        e3 = attention_last_row(q, k, v)
        if all(far_from_edge(x) for x in e3) and len({round(x, 6) for x in e3[:3]}) == 3:
            break
    while True:
        d4 = {"seed": rng.randint(1, 10**6), **s1_6.MINI}
        raw = reference_forward_raw(d4)
        if all(math.isfinite(x) and far_from_edge(x) for row in raw[0] for x in row):
            break
    configs = [
        {
            "V": rng.choice([50257, 32000, 100277]),
            "ctx": rng.choice([512, 1024, 2048]),
            "C": c,
            "L": L,
            "lie": rng.random() < 0.7,
        }
        for c, L in rng.sample(
            [(512, 8), (768, 12), (1024, 24), (1280, 36), (1600, 48), (2048, 16)], 2
        )
    ]
    while not all(far_from_edge(memory_answer(c)[0] * 4 / 2**20) for c in configs):
        for c in configs:
            c["ctx"] = rng.choice([512, 1024, 2048])
            c["V"] = rng.choice([50257, 32000, 100277])
    perm = list(range(len(PIPELINE)))
    rng.shuffle(perm)
    shown = {"ABCDEFGH"[i]: PIPELINE[p] for i, p in enumerate(perm)}
    anki = rng.sample(range(len(ANKI_POOL)), 4)
    return [
        {
            "id": "E1",
            "type": "calcul",
            "etape": "Partie 1 : tokenisation",
            "titre": "Trois fusions BPE à la main",
            "enonce": (
                "Pars des octets UTF-8 du texte. Fais 3 tours de BPE : à chaque tour, compte les paires "
                "adjacentes, fusionne la plus fréquente (elle est unique) en un nouvel id 256, puis "
                "257, puis 258. Donne la suite d'ids finale. `E1 = [ids…]`."
            ),
            "donnees": {"texte": text},
            "indices": [
                "« a » = 97, « b » = 98, « c » = 99, espace = 32.",
                "Recompte les paires après chaque fusion : la suite a changé.",
                "Une fusion remplace les occurrences de gauche à droite, sans chevauchement.",
            ],
        },
        {
            "id": "E2",
            "type": "calcul",
            "etape": "Partie 3 : attention à la main",
            "titre": "Dernière ligne d'une attention causale",
            "enonce": (
                "Une tête (hd = 2) sur 3 tokens. Pour le dernier token : les 3 poids d'attention "
                "causale (softmax de q·k / sqrt(hd)), puis sa sortie (2 composantes), sous forme "
                "floor(1000·x). `E2 = [w0, w1, w2, o0, o1]`."
            ),
            "donnees": {"q": q, "k": k, "v": v},
            "indices": [
                "Le dernier token voit les 3 tokens : pas de case masquée sur sa ligne.",
                "Retire le max des scores avant l'exponentielle.",
                "Sortie = somme des w_j × v_j.",
            ],
        },
        {
            "id": "E3",
            "type": "code",
            "etape": "Partie 4 : GPT de bout en bout",
            "titre": "gpt_forward en fonctions",
            "enonce": (
                "Dans `exercises/S1-EXAM/porte_s1exam.py`, écris `gpt_forward(params, idx, n_heads)` : "
                "params est un dict de tenseurs float64 aux noms de GPT-2 (`wte.weight`, `wpe.weight`, "
                "`h.<i>.ln_1.weight`, …, `ln_f.bias`), idx (B, T). Renvoie les logits (B, T, V), tête "
                "liée à wte, LayerNorm eps = 1e-5, GELU tanh. Sans `torch.nn` : des opérations sur "
                "tenseurs seulement. La porte compare floor(1000·x) sur un petit GPT caché."
            ),
            "donnees": d4,
            "indices": [
                "Le nombre de blocs se lit dans les clés : h.0, h.1…",
                "Linear : x @ W.T + b ; c_attn sort 3C colonnes : q, k, v.",
                "Masque causal avec -inf, softmax sur la dernière dimension, puis concaténation des têtes.",
            ],
        },
        {
            "id": "E4",
            "type": "bug",
            "etape": "Partie 2 : données",
            "titre": "fenetres",
            "enonce": (
                "Cette fonction de fenêtres glissantes contient exactement un bug. Copie-la dans "
                "`exercises/S1-EXAM/porte_s1exam.py` (même nom) et corrige-la. La porte compare (X, Y) "
                "sur des cas cachés.\n\n```python\n" + buggy + "```"
            ),
            "donnees": {"code_bogue": buggy, **d2},
            "indices": [
                "y est x décalé d'un token vers la droite.",
                "Une fenêtre a besoin de L + 1 tokens.",
                "La première fenêtre commence au token 0 et les suivantes avancent du stride.",
            ],
        },
        {
            "id": "E5",
            "type": "calcul",
            "etape": "Partie 5 : compter et prévoir la mémoire",
            "titre": "Paramètres, poids, RTX 3050",
            "enonce": (
                "Pour chaque configuration : nombre de paramètres (biais et ln_f compris, lm_head sans "
                "biais, lié ou non selon « lie ») ; mémoire des poids float32 en Mio, floor(1000·x) ; "
                "l'entraînement avec Adam en float32 (16 octets par paramètre, hors activations) "
                "tient-il dans 6 Gio (6 × 2^30 octets) ? `E5 = [[n, m, true|false], [n, m, true|false]]`."
            ),
            "donnees": {"configs": configs},
            "indices": [
                "V·C + ctx·C + L(12C² + 13C) + 2C, plus V·C si non lié.",
                "Mio = octets / 1 048 576.",
                "Compare 16 n à 6 442 450 944.",
            ],
        },
        {
            "id": "E6",
            "type": "ordre",
            "etape": "Partie 6 : du texte au token suivant",
            "titre": "La chaîne complète",
            "enonce": "Remets dans l'ordre les étapes qui mènent d'un texte au token suivant. `E6 = \"<lettres>\"`.",
            "donnees": {"etapes": shown},
            "indices": [
                "D'abord le tokenizer (S1-1), à la fin le décodage.",
                "Le recadrage se fait sur les ids, avant les embeddings.",
                "La LayerNorm finale précède la projection sur le vocabulaire.",
            ],
        },
        {
            "id": "E7",
            "type": "expliquer",
            "etape": "Partie 7 : oral de synthèse",
            "titre": "Oral de synthèse",
            "enonce": (
                "Explique au tuteur (15 à 25 lignes), sans notes, le trajet de « Hello, I am » jusqu'au "
                "token suivant dans GPT-2 124M : tokenisation, shapes à chaque étape, rôle de "
                "l'attention, du MLP, des résidus et des LayerNorm, les 124 439 808 paramètres, et ce "
                "qu'un modèle non entraîné produit. Grille /20 : exactitude 8, liens entre modules 6, "
                'limites 4, clarté 2. Note ≥ 16 -> jeton `E7 = "..."`.'
            ),
            "donnees": {"sel_tuteur": new_salt(), "note_min": 16},
            "indices": [
                "Suis une seule phrase de bout en bout, avec la shape de chaque tenseur.",
                "Relie chaque étape au module qui l'a construite (S1-1 à S1-6).",
                "Limites mesurées : perte initiale 10,93 pour ln V = 10,82 ; texte non entraîné sans sens.",
            ],
        },
        {
            "id": "E8",
            "type": "anki",
            "etape": "Révision J+7",
            "titre": "Cartes Anki J+7",
            "enonce": "Au moins 7 jours après le début de S1-1, sans notes : `E8 = [r1, r2, r3, r4]`.",
            "donnees": {"cartes": [ANKI_POOL[i][0] for i in anki], "idx": anki},
            "indices": [
                "Révise les paquets companions/anki/S1-1.csv à S1-6.csv.",
                "La réponse attendue est le début du dos de la carte, avant le tiret long.",
                "Les nombres sans guillemets ni espaces, les mots entre guillemets.",
            ],
        },
    ]


SKELETON = '''"""Examen S1 : ton code. Lance `uv run python porte.py check S1-EXAM`."""

import math  # noqa: F401

import torch  # noqa: F401


def gpt_forward(params, idx, n_heads):
    """E3 : logits (B, T, V) d'un GPT-2 décrit par params (dict de tenseurs), sans torch.nn."""
    raise NotImplementedError


# E4 : colle ici fenetres de l'énoncé, puis corrige le bug.
'''

ANSWERS_TEMPLATE = """# Examen S1 : réponses sans code.
# E1 = [0, 0, 0]
# E2 = [0, 0, 0, 0, 0]
# E5 = [[0, 0, false], [0, 0, false]]
# E6 = "ABCDEFGH"
# E7 = "jeton-du-tuteur"
# E8 = [0, 0, "", ""]
"""


def student_answers(gate: dict[str, Any], student_dir: Path) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    out: dict[str, Any] = {k: None for k in ex}
    code = student_dir / "porte_s1exam.py"
    if code.exists():
        mod = safe_call(lambda: load_student_module(code, "eleve_porte_s1exam"))
        if mod is not None:
            if hasattr(mod, "gpt_forward"):
                out["E3"] = safe_call(lambda: run_forward(mod.gpt_forward, ex["E3"]["donnees"]))
            if hasattr(mod, "fenetres"):
                out["E4"] = safe_call(lambda: run_fenetres(mod.fenetres, ex["E4"]["donnees"]))
    toml_path = student_dir / "reponses.toml"
    if toml_path.exists():
        data = safe_call(lambda: tomllib.loads(toml_path.read_text(encoding="utf-8"))) or {}
        for k in ("E1", "E2", "E5", "E6", "E7", "E8"):
            if k in data:
                out[k] = data[k]
    return out
