"""Porte du bloc S1-4 (attention). Sa clé ouvre S1-5.

Sorties réelles comparées par floor(1000·x), tirages gardés seulement loin des bords (marge 0,02).
"""

from __future__ import annotations

import math
import random
import tomllib
from pathlib import Path
from typing import Any

import torch

from ..core import far_from_edge, floor_milli, load_student_module, new_salt, safe_call

TITRE = "S1-4 Attention : produit scalaire, masque causal, multi-têtes"

ANKI_POOL = [
    ("Paramètres de l'attention d'un bloc de GPT-2 124M ?", 2362368),
    ("Nombre de cases masquées dans le masque causal pour T = 4 ?", 6),
    ("Nombre de têtes de GPT-2 124M ?", 12),
    ("Dimension par tête (hd) de GPT-2 124M ?", 64),
    ("Somme d'une ligne de poids d'attention ?", 1),
    ("On divise les scores par la racine de « hd » ou de « T » ?", "hd"),
    ("Masque causal : le token i peut-il regarder le token i + 1 ? (oui/non)", "non"),
    ("Valeur mise dans les cases masquées avant la softmax : « 0 » ou « -inf » ?", "-inf"),
]

ATT_CORRECT = """class AttentionBoguee(torch.nn.Module):
    def __init__(self, C, h, ctx):
        super().__init__()
        self.h, self.hd = h, C // h
        self.c_attn = torch.nn.Linear(C, 3 * C)
        self.c_proj = torch.nn.Linear(C, C)
        self.register_buffer("mask", torch.triu(torch.ones(ctx, ctx, dtype=torch.bool), diagonal=1))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)
        q, k, v = (t.view(B, T, self.h, self.hd).transpose(1, 2) for t in (q, k, v))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.hd)
        scores = scores.masked_fill(self.mask[:T, :T], float("-inf"))
        w = torch.softmax(scores, dim=-1)
        y = (w @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)
"""

ATT_BUGS = [
    (
        "        scores = q @ k.transpose(-2, -1) / math.sqrt(self.hd)\n",
        "        scores = q @ k.transpose(-2, -1)\n",
    ),
    ("diagonal=1))\n", "diagonal=0))\n"),
    ("        w = torch.softmax(scores, dim=-1)\n", "        w = torch.softmax(scores, dim=-2)\n"),
    (
        "        y = (w @ v).transpose(1, 2).contiguous().view(B, T, C)\n",
        "        y = (w @ v).contiguous().view(B, T, C)\n",
    ),
    (
        '        scores = scores.masked_fill(self.mask[:T, :T], float("-inf"))\n',
        '        scores = scores.masked_fill(self.mask[:T, :T].T, float("-inf"))\n',
    ),
]


def _exec_class(src: str, name: str):
    ns: dict[str, Any] = {"torch": torch, "math": math}
    exec(compile(src, f"<{name}>", "exec"), ns)  # noqa: S102 - code généré par nous
    return ns[name]


def rand_matrix(rng: random.Random, rows: int, cols: int) -> list[list[float]]:
    # 4 décimales : la ligne 0 de la sortie vaut v[0] ; avec 2 décimales, 1000·x serait entier (bord)
    return [[round(rng.uniform(-1.5, 1.5), 4) for _ in range(cols)] for _ in range(rows)]


def ref_head(q, k, v) -> list[list[float]]:
    """Une tête causale en float64, avec des boucles."""
    T, hd = len(q), len(q[0])
    out = []
    for i in range(T):
        s = [sum(q[i][c] * k[j][c] for c in range(hd)) / math.sqrt(hd) for j in range(i + 1)]
        m = max(s)
        e = [math.exp(x - m) for x in s]
        z = sum(e)
        out.append([sum(e[j] / z * v[j][c] for j in range(i + 1)) for c in range(len(v[0]))])
    return out


def canon(rows) -> list[list[int]]:
    return [[floor_milli(float(x)) for x in row] for row in rows]


def head_canon(fn, d: dict) -> list[list[int]]:
    t = [torch.tensor(d[n], dtype=torch.float64) for n in ("q", "k", "v")]
    return canon(fn(*t))


def module_weights(seed: int, C: int) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {
        "c_attn.weight": torch.randn(3 * C, C, generator=g, dtype=torch.float64) * 0.5,
        "c_attn.bias": torch.randn(3 * C, generator=g, dtype=torch.float64) * 0.1,
        "c_proj.weight": torch.randn(C, C, generator=g, dtype=torch.float64) * 0.5,
        "c_proj.bias": torch.randn(C, generator=g, dtype=torch.float64) * 0.1,
        "x": torch.randn(2, 5, C, generator=g, dtype=torch.float64),
    }


def run_module(cls, d: dict) -> list:
    w = module_weights(d["seed"], d["C"])
    m = cls(d["C"], d["h"], d["ctx"]).double().eval()
    with torch.no_grad():
        for name in ("c_attn.weight", "c_attn.bias", "c_proj.weight", "c_proj.bias"):
            m.get_parameter(name).copy_(w[name])
        out = m(w["x"])
    if not torch.isfinite(out).all():
        return ["non fini"]
    return [canon(seq) for seq in out]


def _flat(x) -> list[float]:
    if isinstance(x, list):
        return [v for item in x for v in _flat(item)]
    return [x]


def _all_far(rows) -> bool:
    return all(far_from_edge(float(v)) for v in _flat(rows))


# ------------------------------------------------------------------ génération


def generate(rng: random.Random) -> list[dict[str, Any]]:
    q1 = [[rng.randint(-3, 3) for _ in range(4)] for _ in range(3)]
    k1 = [[rng.randint(-3, 3) for _ in range(4)] for _ in range(3)]
    e2 = rng.sample(range(3, 40), 3)
    while True:
        d3 = {n: rand_matrix(rng, 4, 3) for n in ("q", "k", "v")}
        if _all_far(ref_head(d3["q"], d3["k"], d3["v"])):
            break
    B, T, h = rng.randint(2, 8), rng.choice([64, 128, 256]), rng.choice([4, 8, 12, 16])
    C = h * rng.choice([32, 64])
    e4 = {"B": B, "T": T, "C": C, "h": h}
    good = _exec_class(ATT_CORRECT, "AttentionBoguee")
    while True:
        d5 = {"seed": rng.randint(1, 10**6), "C": 6, "h": 2, "ctx": 6}
        w = module_weights(d5["seed"], 6)
        m = good(6, 2, 6).double().eval()
        with torch.no_grad():
            for name in ("c_attn.weight", "c_attn.bias", "c_proj.weight", "c_proj.bias"):
                m.get_parameter(name).copy_(w[name])
            raw = m(w["x"])
        if not _all_far(raw.tolist()):
            continue
        ref = run_module(good, d5)
        old, new = rng.choice(ATT_BUGS)
        buggy = ATT_CORRECT.replace(old, new, 1)
        bad = _exec_class(buggy, "AttentionBoguee")
        if safe_call(lambda bad=bad, d5=d5: run_module(bad, d5)) != ref:
            break
    e6 = {
        "C": rng.sample([256, 384, 512, 768, 1024, 1280], 2),
        "B": rng.randint(2, 16),
        "h": rng.choice([12, 16, 20]),
        "T": rng.choice([512, 1024, 2048]),
    }
    anki = rng.sample(range(len(ANKI_POOL)), 4)
    return [
        {
            "id": "E1",
            "type": "calcul",
            "etape": "Produit scalaire et échelle",
            "titre": "Scores bruts",
            "enonce": (
                "q et k (3 tokens, 4 composantes). Donne la matrice des scores BRUTS q @ k^T, avant "
                "division par sqrt(4). `E1 = [[s00, s01, s02], [s10, ...], [s20, ...]]`."
            ),
            "donnees": {"q": q1, "k": k1},
            "indices": [
                "s[i][j] = produit scalaire de la ligne i de q et de la ligne j de k.",
                "La matrice n'est pas symétrique : q et k sont différents.",
                "Ici tout est entier ; la division par 2 viendrait ensuite.",
            ],
        },
        {
            "id": "E2",
            "type": "calcul",
            "etape": "Le masque causal",
            "titre": "Cases masquées",
            "enonce": "Pour chaque T, nombre de cases mises à -inf par le masque causal. `E2 = [m1, m2, m3]`.",
            "donnees": {"T": e2},
            "indices": [
                "La case (i, j) est masquée si j > i.",
                "Ligne i : T - 1 - i cases masquées.",
                "Pour T = 4 : 3 + 2 + 1 + 0 = 6.",
            ],
        },
        {
            "id": "E3",
            "type": "code",
            "etape": "Softmax et somme pondérée",
            "titre": "attention_causale",
            "enonce": (
                "Dans `exercises/S1-4/porte_s1_4.py`, écris `attention_causale(q, k, v)` : une tête, "
                "tenseurs (T, hd), masque causal, renvoie (T, hd). La porte compare floor(1000·x) sur "
                "les données ci-dessous (float64)."
            ),
            "donnees": d3,
            "indices": [
                "scores = q @ k.T / sqrt(hd), shape (T, T).",
                "masked_fill avec torch.triu(..., diagonal=1) et -inf, puis softmax(dim=-1).",
                "La sortie est poids @ v.",
            ],
        },
        {
            "id": "E4",
            "type": "calcul",
            "etape": "Plusieurs têtes",
            "titre": "Shapes multi-têtes",
            "enonce": (
                "Donne les shapes de : c_attn(x), q après view + transpose, scores, poids @ v, sortie "
                "après fusion des têtes. `E4 = [[..], [..], [..], [..], [..]]`."
            ),
            "donnees": e4,
            "indices": [
                "c_attn produit q, k et v d'un coup : 3C.",
                "hd = C // h ; la dimension des têtes passe devant T.",
                "Les scores comparent chaque token à chaque token.",
            ],
        },
        {
            "id": "E5",
            "type": "bug",
            "etape": "Déboguer une attention",
            "titre": "AttentionBoguee",
            "enonce": (
                "Ce module contient exactement un bug. Copie-le dans `exercises/S1-4/porte_s1_4.py` "
                "(même nom) et corrige-le. La porte charge ses propres poids et compare floor(1000·x) "
                "des sorties.\n\n```python\n" + buggy + "```"
            ),
            "donnees": {"code_bogue": buggy, **d5},
            "indices": [
                "Vérifie chaque ligne de poids : somme à 1, rien au-dessus de la diagonale.",
                "La diagonale (un token se regarde lui-même) doit rester visible.",
                "Avant le view final, la dimension des têtes doit revenir après T.",
            ],
        },
        {
            "id": "E6",
            "type": "calcul",
            "etape": "Coût : paramètres et mémoire",
            "titre": "Paramètres et mémoire",
            "enonce": (
                "Paramètres de l'attention (c_attn + c_proj, avec biais) pour les deux valeurs de C ; "
                "puis mémoire en float32 des poids d'attention (B, h, T, T), en Mio arrondis au-dessus. "
                "`E6 = [p1, p2, mio]`."
            ),
            "donnees": e6,
            "indices": [
                "c_attn : C × 3C + 3C ; c_proj : C × C + C.",
                "Les poids d'attention ont B × h × T × T nombres de 4 octets.",
                "1 Mio = 2**20 octets.",
            ],
        },
        {
            "id": "E7",
            "type": "expliquer",
            "etape": "Pourquoi l'attention marche",
            "titre": "Explication notée",
            "enonce": (
                "Explique au tuteur (10 à 20 lignes) : rôle de q, k, v ; pourquoi diviser par sqrt(hd) "
                "(expérience 2) ; ce que garantit le masque (expérience 3) ; pourquoi plusieurs têtes ; "
                "le coût quadratique en T (banc d'essai). Grille /20 : exactitude 8, pourquoi 6, "
                'limites 4, clarté 2. Note ≥ 16 -> jeton `E7 = "..."`.'
            ),
            "donnees": {"sel_tuteur": new_salt(), "note_min": 16},
            "indices": [
                "Sans division, hd = 256 donnait un poids max moyen de 0,921 : la softmax sature.",
                "Avec masque, changer le futur laissait le passé identique (écart 0).",
                "Doubler T multiplie la matrice des poids par 4.",
            ],
        },
        {
            "id": "E8",
            "type": "anki",
            "etape": "Révision J+1",
            "titre": "Cartes Anki J+1",
            "enonce": "Au moins un jour après le début de S1-4, sans notes : `E8 = [r1, r2, r3, r4]`.",
            "donnees": {"cartes": [ANKI_POOL[i][0] for i in anki], "idx": anki},
            "indices": [
                "Révise companions/anki/S1-4.csv.",
                "La réponse attendue est le début du dos de la carte, avant le tiret long.",
                "Les nombres sans guillemets ni espaces, les mots entre guillemets.",
            ],
        },
    ]


SKELETON = '''"""Porte S1-4 : ton code. Lance `uv run python porte.py check S1-4`."""

import math  # noqa: F401

import torch  # noqa: F401


def attention_causale(q, k, v):
    """E3 : une tête causale ; q, k, v (T, hd) -> (T, hd)."""
    raise NotImplementedError


# E5 : colle ici AttentionBoguee de l'énoncé, puis corrige le bug.
'''

ANSWERS_TEMPLATE = """# Porte S1-4 : réponses sans code.
# E1 = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
# E2 = [0, 0, 0]
# E4 = [[0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0]]
# E6 = [0, 0, 0]
# E7 = "jeton-du-tuteur"
# E8 = [0, 0, "", ""]
"""


def student_answers(gate: dict[str, Any], student_dir: Path) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    out: dict[str, Any] = {k: None for k in ex}
    code = student_dir / "porte_s1_4.py"
    if code.exists():
        mod = safe_call(lambda: load_student_module(code, "eleve_porte_s1_4"))
        if mod is not None:
            if hasattr(mod, "attention_causale"):
                out["E3"] = safe_call(
                    lambda: head_canon(mod.attention_causale, ex["E3"]["donnees"])
                )
            if hasattr(mod, "AttentionBoguee"):
                out["E5"] = safe_call(lambda: run_module(mod.AttentionBoguee, ex["E5"]["donnees"]))
    toml_path = student_dir / "reponses.toml"
    if toml_path.exists():
        data = safe_call(lambda: tomllib.loads(toml_path.read_text(encoding="utf-8"))) or {}
        for k in ("E1", "E2", "E4", "E6", "E7", "E8"):
            if k in data:
                out[k] = data[k]
    return out
