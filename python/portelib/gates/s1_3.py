"""Porte du bloc S1-3 (embeddings tokens + positions). Sa clé ouvre S1-4.

Tables à valeurs entières : les sorties sont exactes en float32, aucune tolérance n'est nécessaire.
"""

from __future__ import annotations

import random
import tomllib
from pathlib import Path
from typing import Any

import torch

from ..core import load_student_module, new_salt, safe_call

TITRE = "S1-3 Embeddings : tokens + positions à l'entrée de GPT-2"

ANKI_POOL = [
    ("Nombre de lignes de la table wte de GPT-2 124M ?", 50257),
    ("Nombre de lignes de la table wpe de GPT-2 124M ?", 1024),
    ("d_model de GPT-2 124M ?", 768),
    ("Paramètres d'embedding de GPT-2 124M (wte + wpe) ?", 39383808),
    ("Un embedding équivaut-il à one-hot @ W ? (oui/non)", "oui"),
    (
        "Le token 7 apparaît 3 fois dans le batch, perte = somme des sorties : gradient de chaque "
        "composante de la ligne 7 ?",
        3,
    ),
    ("Sans positions, permuter les tokens change-t-il l'ensemble des vecteurs ? (oui/non)", "non"),
    ("GPT-2 utilise des positions « apprises » ou « sinusoïdales » ?", "apprises"),
]

EMB_CORRECT = """class EmbeddingsGPT(torch.nn.Module):
    def __init__(self, V, ctx, d):
        super().__init__()
        self.context_length = ctx
        self.tok_emb = torch.nn.Embedding(V, d)
        self.pos_emb = torch.nn.Embedding(ctx, d)

    def forward(self, idx):
        B, T = idx.shape
        tok = self.tok_emb(idx)
        pos = self.pos_emb(torch.arange(T))
        return tok + pos
"""

EMB_BUGS = [
    (
        "        pos = self.pos_emb(torch.arange(T))\n",
        "        pos = self.pos_emb(torch.arange(self.context_length))\n",
    ),
    ("        pos = self.pos_emb(torch.arange(T))\n", "        pos = self.pos_emb(idx)\n"),
    (
        "        pos = self.pos_emb(torch.arange(T))\n",
        "        pos = self.pos_emb(torch.arange(1, T + 1))\n",
    ),
    ("        return tok + pos\n", "        return tok\n"),
    ("        return tok + pos\n", "        return tok * pos\n"),
]


def _exec_class(src: str, name: str):
    ns: dict[str, Any] = {"torch": torch}
    exec(compile(src, f"<{name}>", "exec"), ns)  # noqa: S102 - code généré par nous
    return ns[name]


def int_matrix(
    rng: random.Random, rows: int, cols: int, lo: int = -9, hi: int = 9
) -> list[list[int]]:
    return [[rng.randint(lo, hi) for _ in range(cols)] for _ in range(rows)]


def run_module(cls, case: dict) -> list:
    """Construit le module, copie les tables entières, renvoie [shape, sortie entière, refus T > ctx]."""
    wte = torch.tensor(case["wte"], dtype=torch.float32)
    wpe = torch.tensor(case["wpe"], dtype=torch.float32)
    V, d = wte.shape
    ctx = wpe.shape[0]
    m = cls(V, ctx, d)
    with torch.no_grad():
        m.tok_emb.weight.copy_(wte)
        m.pos_emb.weight.copy_(wpe)
        out = m(torch.tensor(case["idx"], dtype=torch.long))
        refuse = False
        try:
            m(torch.zeros((1, ctx + 1), dtype=torch.long))
        except (ValueError, IndexError, RuntimeError):
            refuse = True
    return [
        list(out.shape),
        [[[round(float(v)) for v in row] for row in seq] for seq in out],
        refuse,
    ]


def ref_output(case: dict) -> list:
    wte, wpe, idx = case["wte"], case["wpe"], case["idx"]
    return [
        [[wte[i][k] + wpe[t][k] for k in range(len(wte[0]))] for t, i in enumerate(seq)]
        for seq in idx
    ]


def grad_answer(idx: list[list[int]]) -> list[int]:
    flat = [i for seq in idx for i in seq]
    counts = {i: flat.count(i) for i in set(flat)}
    return [len(counts), max(counts.values()), len(idx)]


# ------------------------------------------------------------------ génération


def generate(rng: random.Random) -> list[dict[str, Any]]:
    W1 = int_matrix(rng, 6, 3)
    ids1 = [rng.randint(0, 5) for _ in range(4)]
    V, ctx, d = rng.randint(8, 12), rng.randint(5, 7), rng.randint(3, 4)
    e2 = {
        "wte": int_matrix(rng, V, d),
        "wpe": int_matrix(rng, ctx, d),
        "idx": [[rng.randint(0, V - 1) for _ in range(ctx - 1)] for _ in range(2)],
    }
    e3 = [
        [
            rng.randint(1000, 60000),
            rng.choice([256, 512, 1024, 2048]),
            rng.choice([64, 128, 256, 512, 768, 1024]),
        ]
        for _ in range(3)
    ]
    B, T = rng.randint(2, 16), rng.choice([64, 128, 256, 512])
    e4 = {"B": B, "T": T, "V": 50257, "ctx": 1024, "d": rng.choice([384, 768, 1024])}
    good = _exec_class(EMB_CORRECT, "EmbeddingsGPT")
    while True:
        V5, ctx5, d5 = rng.randint(8, 12), rng.randint(5, 7), 3
        case5 = {
            "wte": int_matrix(rng, V5, d5),
            "wpe": int_matrix(rng, ctx5, d5),
            "idx": [[rng.randint(0, V5 - 1) for _ in range(ctx5 - 2)] for _ in range(2)],
        }
        ref = run_module(good, case5)
        assert ref[1] == ref_output(case5) and ref[2] is True  # IndexError au-delà de ctx
        old, new = rng.choice(EMB_BUGS)
        buggy = EMB_CORRECT.replace(old, new, 1)
        bad = _exec_class(buggy, "EmbeddingsGPT")
        if safe_call(lambda bad=bad, c=case5: run_module(bad, c)) != ref:
            break
    while True:
        idx6 = [[rng.randint(0, 9) for _ in range(6)] for _ in range(rng.randint(2, 3))]
        flat = [i for s in idx6 for i in s]
        counts = sorted((flat.count(i) for i in set(flat)), reverse=True)
        if counts[0] >= 2:
            break
    anki = rng.sample(range(len(ANKI_POOL)), 4)
    return [
        {
            "id": "E1",
            "type": "calcul",
            "etape": "Une table de vecteurs",
            "titre": "Lire la table",
            "enonce": (
                "Table W (6 lignes, 3 colonnes) et identifiants ids. Donne la sortie de l'embedding "
                "(4 vecteurs de 3 entiers). `E1 = [[...], [...], [...], [...]]`."
            ),
            "donnees": {"W": W1, "ids": ids1},
            "indices": [
                "Un embedding ne calcule rien : il lit une ligne.",
                "La ligne 0 est la première ligne de W.",
                "one_hot(ids) @ W donne exactement la même chose.",
            ],
        },
        {
            "id": "E2",
            "type": "code",
            "etape": "Le module d'embeddings",
            "titre": "EmbeddingsGPT",
            "enonce": (
                "Dans `exercises/S1-3/porte_s1_3.py`, écris `class EmbeddingsGPT(torch.nn.Module)` : "
                "`__init__(V, ctx, d)` crée `tok_emb` et `pos_emb` (des `nn.Embedding`), `forward(idx)` "
                "renvoie tokens + positions de shape (B, T, d) et lève `ValueError` si T > ctx. La porte "
                "copie ses propres tables (entières) dans tes deux `nn.Embedding`."
            ),
            "donnees": {"cas": e2},
            "indices": [
                "pos = self.pos_emb(torch.arange(T)) a la shape (T, d).",
                "tok (B, T, d) + pos (T, d) : la diffusion ajoute pos à chaque séquence du batch.",
                "Teste T > ctx avant de lire la table des positions.",
            ],
        },
        {
            "id": "E3",
            "type": "calcul",
            "etape": "Compter les paramètres",
            "titre": "Paramètres d'embedding",
            "enonce": "Pour chaque cas [V, ctx, d], nombre de paramètres de wte + wpe. `E3 = [p1, p2, p3]`.",
            "donnees": {"cas": e3},
            "indices": [
                "wte a V lignes de d nombres.",
                "wpe a ctx lignes de d nombres.",
                "GPT-2 124M : 50257 × 768 + 1024 × 768 = 39 383 808.",
            ],
        },
        {
            "id": "E4",
            "type": "calcul",
            "etape": "Suivre les shapes",
            "titre": "Shapes à l'entrée",
            "enonce": (
                "Donne les shapes de idx, tok, pos, x et de la table wte. "
                "`E4 = [[..], [..], [..], [..], [..]]`."
            ),
            "donnees": e4,
            "indices": [
                "idx contient des entiers : pas de dimension d.",
                "pos ne dépend pas du batch.",
                "wte ne dépend ni de B ni de T.",
            ],
        },
        {
            "id": "E5",
            "type": "bug",
            "etape": "Déboguer les positions",
            "titre": "EmbeddingsGPT bogué",
            "enonce": (
                "Ce module contient exactement un bug. Copie-le dans `exercises/S1-3/porte_s1_3.py` sous le "
                "nom `EmbeddingsBogue`, corrige-le. La porte compare "
                "la sortie à la référence.\n\n```python\n"
                + buggy.replace("EmbeddingsGPT", "EmbeddingsBogue")
                + "```"
            ),
            "donnees": {"code_bogue": buggy, "cas": case5},
            "indices": [
                "Calcule à la main la sortie de la position 0 du premier exemple.",
                "Quelle est la shape de pos ? Doit-elle dépendre de idx ?",
                "La première position s'appelle 0.",
            ],
        },
        {
            "id": "E6",
            "type": "calcul",
            "etape": "Gradient creux",
            "titre": "Lignes qui reçoivent un gradient",
            "enonce": (
                "Batch idx ci-dessous ; perte = somme de toutes les composantes de x = tok + pos. "
                "Donne : le nombre de lignes de wte au gradient non nul, la valeur du gradient de chaque "
                "composante de la ligne du token le plus fréquent, la valeur du gradient de chaque "
                "composante de la ligne 0 de wpe. `E6 = [lignes, g_tok, g_pos0]`."
            ),
            "donnees": {"idx": idx6},
            "indices": [
                "d(somme)/d(composante) = 1 pour chaque apparition.",
                "Un token vu k fois accumule k.",
                "La position 0 est utilisée une fois par séquence du batch.",
            ],
        },
        {
            "id": "E7",
            "type": "expliquer",
            "etape": "Pourquoi des positions",
            "titre": "Explication notée",
            "enonce": (
                "Explique au tuteur (10 à 20 lignes) : pourquoi un embedding est une couche linéaire "
                "sur un one-hot, et pourquoi on ne la calcule jamais ainsi (expérience 1) ; ce qui se "
                "passe sans positions (expérience 3) ; positions apprises contre sinusoïdales "
                "(expérience 5) ; pourquoi le gradient est creux (expérience 4). Grille /20 : exactitude 8, "
                'pourquoi 6, limites 4, clarté 2. Note ≥ 16 -> jeton `E7 = "..."`.'
            ),
            "donnees": {"sel_tuteur": new_salt(), "note_min": 16},
            "indices": [
                "one-hot (4, 256, 50257) en float32 : 196,3 Mio pour lire 1 024 lignes.",
                "Sans positions, la séquence inversée donnait les mêmes vecteurs.",
                "Un batch de 2 048 tokens touchait environ 1 % des lignes de wte.",
            ],
        },
        {
            "id": "E8",
            "type": "anki",
            "etape": "Révision J+1",
            "titre": "Cartes Anki J+1",
            "enonce": "Au moins un jour après le début de S1-3, sans notes : `E8 = [r1, r2, r3, r4]`.",
            "donnees": {"cartes": [ANKI_POOL[i][0] for i in anki], "idx": anki},
            "indices": [
                "Révise companions/anki/S1-3.csv.",
                "La réponse attendue est le début du dos de la carte, avant le tiret long.",
                "Les nombres sans guillemets ni espaces, les mots entre guillemets.",
            ],
        },
    ]


SKELETON = '''"""Porte S1-3 : ton code. Lance `uv run python porte.py check S1-3`."""

import torch


class EmbeddingsGPT(torch.nn.Module):
    """E2 : tok_emb, pos_emb ; forward(idx) -> (B, T, d) ; ValueError si T > ctx."""


# E5 : colle ici le module de l'énoncé sous le nom EmbeddingsBogue, puis corrige le bug.
'''

ANSWERS_TEMPLATE = """# Porte S1-3 : réponses sans code.
# E1 = [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]]
# E3 = [0, 0, 0]
# E4 = [[0, 0], [0, 0, 0], [0, 0], [0, 0, 0], [0, 0]]
# E6 = [0, 0, 0]
# E7 = "jeton-du-tuteur"
# E8 = [0, 0, "", ""]
"""


def student_answers(gate: dict[str, Any], student_dir: Path) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    out: dict[str, Any] = {k: None for k in ex}
    code = student_dir / "porte_s1_3.py"
    if code.exists():
        mod = safe_call(lambda: load_student_module(code, "eleve_porte_s1_3"))
        if mod is not None:
            if hasattr(mod, "EmbeddingsGPT"):
                out["E2"] = safe_call(
                    lambda: run_module(mod.EmbeddingsGPT, ex["E2"]["donnees"]["cas"])
                )
            if hasattr(mod, "EmbeddingsBogue"):
                out["E5"] = safe_call(
                    lambda: run_module(mod.EmbeddingsBogue, ex["E5"]["donnees"]["cas"])
                )
    toml_path = student_dir / "reponses.toml"
    if toml_path.exists():
        data = safe_call(lambda: tomllib.loads(toml_path.read_text(encoding="utf-8"))) or {}
        for k in ("E1", "E3", "E4", "E6", "E7", "E8"):
            if k in data:
                out[k] = data[k]
    return out
