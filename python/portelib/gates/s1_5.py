"""Porte du bloc S1-5 (bloc Transformer). Sa clé ouvre S1-6.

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

TITRE = "S1-5 Bloc Transformer : LayerNorm, GELU, MLP, résidus"

ANKI_POOL = [
    ("Paramètres d'un bloc de GPT-2 124M ?", 7087872),
    ("Taille de la couche cachée du MLP de GPT-2, en multiple de C ?", 4),
    ("Paramètres d'une LayerNorm sur C = 768 ?", 1536),
    ("GELU(0) vaut ?", 0),
    ("LayerNorm : variance « biaisée » ou « non biaisée » ?", "biaisée"),
    ("GPT-2 normalise « avant » ou « après » chaque sous-couche ?", "avant"),
    ("Combien d'additions résiduelles par bloc ?", 2),
    ("Part des paramètres du bloc dans le MLP, en % arrondi à l'entier ?", 67),
]

BLOCK_STEPS = [
    "Normaliser x avec ln_1",
    "Appliquer l'attention causale multi-têtes",
    "Ajouter la sortie de l'attention au flux résiduel",
    "Normaliser le résultat avec ln_2",
    "Appliquer le MLP : c_fc, GELU, c_proj",
    "Ajouter la sortie du MLP au flux résiduel",
]

BLOC_CORRECT = """class BlocBogue(torch.nn.Module):
    def __init__(self, C, h, ctx):
        super().__init__()
        self.ln_1 = torch.nn.LayerNorm(C)
        self.attn = CausalSelfAttention(C, h, ctx)
        self.ln_2 = torch.nn.LayerNorm(C)
        self.mlp = torch.nn.ModuleDict(
            {"c_fc": torch.nn.Linear(C, 4 * C), "c_proj": torch.nn.Linear(4 * C, C)}
        )

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        h = torch.nn.functional.gelu(self.mlp["c_fc"](self.ln_2(x)), approximate="tanh")
        x = x + self.mlp["c_proj"](h)
        return x
"""

BLOC_BUGS = [
    ("        x = x + self.attn(self.ln_1(x))\n", "        x = self.ln_1(x + self.attn(x))\n"),
    ('        x = x + self.mlp["c_proj"](h)\n', '        x = self.mlp["c_proj"](h)\n'),
    (
        '        h = torch.nn.functional.gelu(self.mlp["c_fc"](self.ln_2(x)), approximate="tanh")\n',
        '        h = torch.nn.functional.gelu(self.mlp["c_fc"](self.ln_1(x)), approximate="tanh")\n',
    ),
    (
        '        h = torch.nn.functional.gelu(self.mlp["c_fc"](self.ln_2(x)), approximate="tanh")\n',
        '        h = self.mlp["c_fc"](self.ln_2(x))\n',
    ),
    ("        x = x + self.attn(self.ln_1(x))\n", "        x = x + self.attn(x)\n"),
]

PARAM_NAMES = [
    "ln_1.weight",
    "ln_1.bias",
    "attn.c_attn.weight",
    "attn.c_attn.bias",
    "attn.c_proj.weight",
    "attn.c_proj.bias",
    "ln_2.weight",
    "ln_2.bias",
    "mlp.c_fc.weight",
    "mlp.c_fc.bias",
    "mlp.c_proj.weight",
    "mlp.c_proj.bias",
]


def _exec_class(src: str, name: str):
    from s1.s1_4_attention import CausalSelfAttention

    ns: dict[str, Any] = {"torch": torch, "math": math, "CausalSelfAttention": CausalSelfAttention}
    exec(compile(src, f"<{name}>", "exec"), ns)  # noqa: S102 - code généré par nous
    return ns[name]


def ln_ref(x: list[float], gamma: list[float], beta: list[float], eps: float = 1e-5) -> list[float]:
    n = len(x)
    mu = sum(x) / n
    var = sum((v - mu) ** 2 for v in x) / n
    return [(v - mu) / math.sqrt(var + eps) * g + b for v, g, b in zip(x, gamma, beta, strict=True)]


def gelu_ref(x: float) -> float:
    return 0.5 * x * (1 + math.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))


def canon(vals) -> list:
    if isinstance(vals, list | tuple):
        return [canon(v) for v in vals]
    return floor_milli(float(vals))


def _flat(x) -> list[float]:
    if isinstance(x, list | tuple):
        return [v for item in x for v in _flat(item)]
    return [float(x)]


def _all_far(vals) -> bool:
    return all(math.isfinite(v) and far_from_edge(v) for v in _flat(vals))


def ln_canon(fn, d: dict) -> list:
    x = torch.tensor(d["x"], dtype=torch.float64)
    g = torch.tensor(d["gamma"], dtype=torch.float64)
    b = torch.tensor(d["beta"], dtype=torch.float64)
    return canon(fn(x, g, b, 1e-5).tolist())


def block_state(seed: int, C: int) -> dict[str, torch.Tensor]:
    """Poids et entrée tirés d'une graine (float64) ; gamma des LayerNorm autour de 1."""
    shapes = {
        "ln_1.weight": (C,),
        "ln_1.bias": (C,),
        "attn.c_attn.weight": (3 * C, C),
        "attn.c_attn.bias": (3 * C,),
        "attn.c_proj.weight": (C, C),
        "attn.c_proj.bias": (C,),
        "ln_2.weight": (C,),
        "ln_2.bias": (C,),
        "mlp.c_fc.weight": (4 * C, C),
        "mlp.c_fc.bias": (4 * C,),
        "mlp.c_proj.weight": (C, 4 * C),
        "mlp.c_proj.bias": (C,),
    }
    g = torch.Generator().manual_seed(seed)
    out = {}
    for n in PARAM_NAMES:
        t = torch.randn(*shapes[n], generator=g, dtype=torch.float64) * 0.4
        if n.startswith("ln_") and n.endswith("weight"):
            t = 1 + 0.2 * t
        out[n] = t
    out["x"] = torch.randn(2, 5, C, generator=g, dtype=torch.float64)
    return out


def run_block(cls, d: dict) -> list:
    st = block_state(d["seed"], d["C"])
    m = cls(d["C"], d["h"], d["ctx"]).double().eval()
    with torch.no_grad():
        for n in PARAM_NAMES:
            m.get_parameter(n).copy_(st[n])
        out = m(st["x"])
    return canon(out.tolist())


# ------------------------------------------------------------------ génération


def generate(rng: random.Random) -> list[dict[str, Any]]:
    while True:
        x1 = [rng.randint(-9, 9) for _ in range(4)]
        if len(set(x1)) > 1 and _all_far(ln_ref(x1, [1] * 4, [0] * 4)):
            break
    while True:
        d2 = {
            "x": [round(rng.uniform(-3, 3), 4) for _ in range(6)],
            "gamma": [round(rng.uniform(0.5, 1.5), 4) for _ in range(6)],
            "beta": [round(rng.uniform(-0.5, 0.5), 4) for _ in range(6)],
        }
        if _all_far(ln_ref(d2["x"], d2["gamma"], d2["beta"])):
            break
    while True:
        x3 = [round(rng.uniform(-3, 3), 3) for _ in range(4)]
        if _all_far([gelu_ref(v) for v in x3]):
            break
    e4 = rng.sample([64, 128, 256, 384, 512, 1024, 1280, 1600], 3)
    good = _exec_class(BLOC_CORRECT, "BlocBogue")
    while True:
        d5 = {"seed": rng.randint(1, 10**6), "C": 6, "h": 2, "ctx": 6}
        st = block_state(d5["seed"], 6)
        m = good(6, 2, 6).double().eval()
        with torch.no_grad():
            for n in PARAM_NAMES:
                m.get_parameter(n).copy_(st[n])
            raw = m(st["x"]).tolist()
        if not _all_far(raw):
            continue
        ref = run_block(good, d5)
        old, new = rng.choice(BLOC_BUGS)
        buggy = BLOC_CORRECT.replace(old, new, 1)
        bad = _exec_class(buggy, "BlocBogue")
        if safe_call(lambda bad=bad, d5=d5: run_block(bad, d5)) != ref:
            break
    perm = list(range(len(BLOCK_STEPS)))
    rng.shuffle(perm)
    shown = {"ABCDEF"[i]: BLOCK_STEPS[p] for i, p in enumerate(perm)}
    anki = rng.sample(range(len(ANKI_POOL)), 4)
    return [
        {
            "id": "E1",
            "type": "calcul",
            "etape": "Normaliser une ligne",
            "titre": "LayerNorm à la main",
            "enonce": (
                "LayerNorm (gamma = 1, beta = 0, eps = 1e-5) du vecteur x. Donne floor(1000·y) pour "
                "chaque composante. `E1 = [y1, y2, y3, y4]`."
            ),
            "donnees": {"x": x1},
            "indices": [
                "Moyenne, puis variance BIAISÉE (division par 4).",
                "y = (x - moyenne) / sqrt(variance + eps).",
                "floor(-1234,5) = -1235.",
            ],
        },
        {
            "id": "E2",
            "type": "code",
            "etape": "LayerNorm à la main",
            "titre": "layer_norm",
            "enonce": (
                "Dans `exercises/S1-5/porte_s1_5.py`, écris `layer_norm(x, gamma, beta, eps)` "
                "(tenseurs 1D ou plus, normalisation sur la dernière dimension) sans `torch.nn`. La "
                "porte compare floor(1000·y) sur les données ci-dessous (float64)."
            ),
            "donnees": d2,
            "indices": [
                "mean(dim=-1, keepdim=True) garde la dimension pour la diffusion.",
                "var(..., unbiased=False) : variance biaisée.",
                "gamma multiplie, beta s'ajoute, après la normalisation.",
            ],
        },
        {
            "id": "E3",
            "type": "calcul",
            "etape": "GELU et MLP",
            "titre": "GELU (tanh)",
            "enonce": (
                "GELU, approximation tanh de GPT-2, pour chaque valeur. Donne floor(1000·y). "
                "`E3 = [g1, g2, g3, g4]`."
            ),
            "donnees": {"x": x3},
            "indices": [
                "GELU(x) = 0,5 x (1 + tanh(sqrt(2/π) (x + 0,044715 x³))).",
                "Pour x très négatif, GELU(x) est proche de 0 mais négatif.",
                "Vérifie avec torch.nn.functional.gelu(x, approximate='tanh').",
            ],
        },
        {
            "id": "E4",
            "type": "calcul",
            "etape": "Compter les paramètres du bloc",
            "titre": "Paramètres d'un bloc",
            "enonce": "Pour chaque C, paramètres d'un bloc de GPT-2 (biais compris). `E4 = [p1, p2, p3]`.",
            "donnees": {"C": e4},
            "indices": [
                "Attention : 4C² + 4C (S1-4).",
                "MLP : C × 4C + 4C, puis 4C × C + C.",
                "Deux LayerNorm de 2C chacune.",
            ],
        },
        {
            "id": "E5",
            "type": "bug",
            "etape": "Déboguer un bloc",
            "titre": "BlocBogue",
            "enonce": (
                "Ce bloc contient exactement un bug. Copie-le dans `exercises/S1-5/porte_s1_5.py` "
                "(même nom ; importe `CausalSelfAttention` depuis `s1.s1_4_attention`) et corrige-le. "
                "La porte charge ses propres poids et compare floor(1000·x) des sorties.\n\n```python\n"
                + buggy
                + "```"
            ),
            "donnees": {"code_bogue": buggy, **d5},
            "indices": [
                "Compare chaque ligne de forward au motif x = x + f(ln(x)).",
                "Chaque sous-couche a SA LayerNorm.",
                "Le MLP de GPT-2 a une non-linéarité entre c_fc et c_proj.",
            ],
        },
        {
            "id": "E6",
            "type": "ordre",
            "etape": "Le bloc pré-normalisé",
            "titre": "Étapes d'un bloc",
            "enonce": "Remets dans l'ordre les étapes du forward d'un bloc de GPT-2. `E6 = \"<lettres>\"`.",
            "donnees": {"etapes": shown},
            "indices": [
                "D'abord communiquer (attention), ensuite calculer (MLP).",
                "Chaque sous-couche reçoit une entrée normalisée.",
                "Le résultat de chaque sous-couche s'ajoute à x.",
            ],
        },
        {
            "id": "E7",
            "type": "expliquer",
            "etape": "Pourquoi résidus et normalisation",
            "titre": "Explication notée",
            "enonce": (
                "Explique au tuteur (10 à 20 lignes) : le rôle de la LayerNorm ; pourquoi GELU et une "
                "couche cachée 4C ; ce que montre l'expérience 4 sur les résidus (et ce qu'elle ne "
                "montre pas sur pré-norm contre post-norm) ; où sont les paramètres du bloc. Grille /20 : "
                'exactitude 8, pourquoi 6, limites 4, clarté 2. Note ≥ 16 -> jeton `E7 = "..."`.'
            ),
            "donnees": {"sel_tuteur": new_salt(), "note_min": 16},
            "indices": [
                "Sans résidus, l'écart-type de sortie tombait vers 0,02 et le gradient à l'entrée était 17 à 41 fois plus petit.",
                "À l'initialisation, pré-norm et post-norm donnaient le même gradient : la différence n'est pas là.",
                "Le MLP porte 66,6 % des paramètres du bloc.",
            ],
        },
        {
            "id": "E8",
            "type": "anki",
            "etape": "Révision J+1",
            "titre": "Cartes Anki J+1",
            "enonce": "Au moins un jour après le début de S1-5, sans notes : `E8 = [r1, r2, r3, r4]`.",
            "donnees": {"cartes": [ANKI_POOL[i][0] for i in anki], "idx": anki},
            "indices": [
                "Révise companions/anki/S1-5.csv.",
                "La réponse attendue est le début du dos de la carte, avant le tiret long.",
                "Les nombres sans guillemets ni espaces, les mots entre guillemets.",
            ],
        },
    ]


SKELETON = '''"""Porte S1-5 : ton code. Lance `uv run python porte.py check S1-5`."""

import torch  # noqa: F401
from s1.s1_4_attention import CausalSelfAttention  # noqa: F401


def layer_norm(x, gamma, beta, eps=1e-5):
    """E2 : normalisation sur la dernière dimension, sans torch.nn."""
    raise NotImplementedError


# E5 : colle ici BlocBogue de l'énoncé, puis corrige le bug.
'''

ANSWERS_TEMPLATE = """# Porte S1-5 : réponses sans code.
# E1 = [0, 0, 0, 0]
# E3 = [0, 0, 0, 0]
# E4 = [0, 0, 0]
# E6 = "ABCDEF"
# E7 = "jeton-du-tuteur"
# E8 = [0, 0, "", ""]
"""


def student_answers(gate: dict[str, Any], student_dir: Path) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    out: dict[str, Any] = {k: None for k in ex}
    code = student_dir / "porte_s1_5.py"
    if code.exists():
        mod = safe_call(lambda: load_student_module(code, "eleve_porte_s1_5"))
        if mod is not None:
            if hasattr(mod, "layer_norm"):
                out["E2"] = safe_call(lambda: ln_canon(mod.layer_norm, ex["E2"]["donnees"]))
            if hasattr(mod, "BlocBogue"):
                out["E5"] = safe_call(lambda: run_block(mod.BlocBogue, ex["E5"]["donnees"]))
    toml_path = student_dir / "reponses.toml"
    if toml_path.exists():
        data = safe_call(lambda: tomllib.loads(toml_path.read_text(encoding="utf-8"))) or {}
        for k in ("E1", "E3", "E4", "E6", "E7", "E8"):
            if k in data:
                out[k] = data[k]
    return out
