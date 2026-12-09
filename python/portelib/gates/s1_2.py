"""Porte du bloc S1-2 (données : fenêtre glissante). Sa clé ouvre S1-3.

Les exercices de code sont jugés contre une découpe explicite (boucle) écrite ici.
"""

from __future__ import annotations

import math
import random
import tomllib
from pathlib import Path
from typing import Any

from ..core import load_student_module, new_salt, safe_call

TITRE = "S1-2 Données : fenêtre glissante, Dataset, DataLoader, train/val"

ANKI_POOL = [
    ("Combien de tokens faut-il pour former une paire (x, y) avec L = 4 ?", 5),
    ("Nombre de fenêtres pour N = 10 tokens, L = 4, stride = 1 ?", 6),
    ("Nombre de fenêtres pour N = 10 tokens, L = 4, stride = 4 ?", 2),
    ("y[t] est égal à x[t + ?]", 1),
    (
        "Plus petit stride pour qu'aucune cible ne soit vue deux fois par époque : « 1 », « L » ou « 2L » ?",
        "L",
    ),
    ("Train/val : on coupe par « position » ou par « fenêtre » ?", "position"),
    ("drop_last=True, 10 fenêtres, batch de 4 : combien de batches ?", 2),
    ("Tensor.unfold copie-t-il les données ? (oui/non)", "non"),
]

PIPELINE_STEPS = [
    "Lire le texte brut",
    "Tokeniser tout le texte avec le tokenizer GPT-2",
    "Couper la suite d'identifiants en train et val par position",
    "Découper chaque partie en fenêtres (x, y) de L tokens",
    "Mélanger les fenêtres de train avec une graine fixée",
    "Regrouper les fenêtres en batches (B, L)",
]

DATASET_CORRECT = '''class FenetreDataset:
    """Fenêtres (x, y) de L tokens, départs 0, stride, 2 * stride…"""

    def __init__(self, ids, L, stride):
        self.ids = list(ids)
        self.L = L
        self.stride = stride

    def __len__(self):
        n = len(self.ids)
        if n < self.L + 1:
            return 0
        return (n - self.L - 1) // self.stride + 1

    def __getitem__(self, i):
        start = i * self.stride
        x = self.ids[start : start + self.L]
        y = self.ids[start + 1 : start + self.L + 1]
        return x, y
'''

DATASET_BUGS = [
    (
        "        return (n - self.L - 1) // self.stride + 1\n",
        "        return (n - self.L) // self.stride + 1\n",
    ),
    ("        start = i * self.stride\n", "        start = i\n"),
    (
        "        y = self.ids[start + 1 : start + self.L + 1]\n",
        "        y = self.ids[start : start + self.L]\n",
    ),
    (
        "        x = self.ids[start : start + self.L]\n",
        "        x = self.ids[start + 1 : start + self.L + 1]\n",
    ),
]


def _exec_class(src: str, name: str):
    ns: dict[str, Any] = {}
    exec(compile(src, f"<{name}>", "exec"), ns)  # noqa: S102 - code généré par nous
    return ns[name]


def naive_windows(ids: list[int], L: int, stride: int) -> list[list[list[int]]]:
    xs, ys, start = [], [], 0
    while start + L < len(ids):
        xs.append(list(ids[start : start + L]))
        ys.append(list(ids[start + 1 : start + L + 1]))
        start += stride
    return [xs, ys]


def n_windows(n: int, L: int, stride: int) -> int:
    return 0 if n < L + 1 else (n - L - 1) // stride + 1


def to_lists(m) -> list[list[int]]:
    return [[int(v) for v in row] for row in m]


def windows_canon(fn, ids: list[int], L: int, stride: int) -> list:
    X, Y = fn(list(ids), L, stride)
    return [to_lists(X), to_lists(Y)]


def dataset_canon(cls, ids: list[int], L: int, stride: int) -> list:
    ds = cls(list(ids), L, stride)
    n = len(ds)
    items = []
    for i in range(n):
        x, y = ds[i]
        items.append([[int(v) for v in x], [int(v) for v in y]])
    return [n, items]


def batches_answer(n: int, L: int, stride: int, B: int, drop_last: bool) -> list[int]:
    W = n_windows(n, L, stride)
    nb = W // B if drop_last else -(-W // B)
    used = nb * B if drop_last else W
    return [nb, used * L]


def memory_answer(cases: list[list[int]]) -> list[int]:
    out = [math.ceil(2 * n_windows(n, L, 1) * L * 8 / 2**20) for n, L in cases]
    out.append(math.ceil(cases[0][0] * 8 / 2**10))
    return out


# ------------------------------------------------------------------ génération


def generate(rng: random.Random) -> list[dict[str, Any]]:
    e1 = []
    for _ in range(3):
        L = rng.randint(3, 6)
        stride = rng.randint(1, L + 1)
        ids = [rng.randint(0, 50256) for _ in range(rng.randint(2 * L + 3, 3 * L + 8))]
        e1.append({"ids": ids, "L": L, "stride": stride})
    e2 = []
    while len(e2) < 4:
        n, L, stride = rng.randint(50, 5000), rng.choice([8, 16, 32, 64, 128]), rng.randint(1, 80)
        if n_windows(n, L, stride) > 0:
            e2.append([n, L, stride])
    e3 = []
    for drop in (True, False, rng.choice([True, False])):
        while True:
            n, L = rng.randint(200, 3000), rng.choice([16, 32, 64])
            stride, B = rng.choice([L // 2, L, 1 + rng.randint(1, L)]), rng.choice([4, 8, 16])
            W = n_windows(n, L, stride)
            if W > B and W % B != 0:  # drop_last change vraiment quelque chose
                break
        e3.append({"n": n, "L": L, "stride": stride, "B": B, "drop_last": drop})
    e4 = [
        [rng.randint(20, 200) * 1000, rng.choice([128, 256, 512])],
        [rng.randint(20, 200) * 1000, 1024],
    ]
    good = _exec_class(DATASET_CORRECT, "FenetreDataset")
    while True:
        cases = []
        for _ in range(3):
            L = rng.randint(3, 6)
            stride = rng.randint(2, L)
            ids = [rng.randint(0, 999) for _ in range(rng.randint(2 * L + 2, 4 * L))]
            cases.append({"ids": ids, "L": L, "stride": stride})
        ref = [dataset_canon(good, c["ids"], c["L"], c["stride"]) for c in cases]
        assert ref == [[n_windows(len(c["ids"]), c["L"], c["stride"]), _pairs(c)] for c in cases]
        old, new = rng.choice(DATASET_BUGS)
        buggy = DATASET_CORRECT.replace(old, new, 1)
        bad = _exec_class(buggy, "FenetreDataset")
        badv = safe_call(
            lambda bad=bad, cases=cases: [
                dataset_canon(bad, c["ids"], c["L"], c["stride"]) for c in cases
            ]
        )
        if badv != ref:
            break
    perm = list(range(len(PIPELINE_STEPS)))
    rng.shuffle(perm)
    shown = {"ABCDEF"[i]: PIPELINE_STEPS[p] for i, p in enumerate(perm)}
    anki = rng.sample(range(len(ANKI_POOL)), 4)
    return [
        {
            "id": "E1",
            "type": "code",
            "etape": "Entrée et cible",
            "titre": "sliding_windows",
            "enonce": (
                "Dans `exercises/S1-2/porte_s1_2.py`, écris `sliding_windows(ids, L, stride)` qui "
                "renvoie `(X, Y)` : toutes les fenêtres x de L tokens (départs 0, stride, 2·stride…) "
                "et leurs cibles y décalées d'un token. Listes ou tenseurs acceptés. La porte compare "
                "sur 3 cas."
            ),
            "donnees": {"cas": e1},
            "indices": [
                "Une paire (x, y) demande L + 1 tokens consécutifs.",
                "y[t] = x[t + 1] ; la dernière cible est le token juste après x.",
                "Pas de fenêtre incomplète : on s'arrête quand il ne reste plus L + 1 tokens.",
            ],
        },
        {
            "id": "E2",
            "type": "calcul",
            "etape": "Compter les fenêtres",
            "titre": "Nombre de fenêtres",
            "enonce": "Pour chaque cas [N, L, stride], nombre de paires (x, y). `E2 = [w1, w2, w3, w4]`.",
            "donnees": {"cas": e2},
            "indices": [
                "Le dernier départ possible est N - L - 1.",
                "Départs : 0, s, 2s… jusqu'à N - L - 1 inclus.",
                "Vérifie ta formule sur N = 10, L = 4, stride = 4 : 2 fenêtres.",
            ],
        },
        {
            "id": "E3",
            "type": "calcul",
            "etape": "Dataset et DataLoader",
            "titre": "Batches par époque",
            "enonce": (
                "Pour chaque cas, nombre de batches par époque et nombre de cibles (tokens de y) vues "
                "par époque. `E3 = [[batches, cibles], [batches, cibles], [batches, cibles]]`."
            ),
            "donnees": {"cas": e3},
            "indices": [
                "Commence par le nombre de fenêtres W.",
                "drop_last=True jette le dernier batch incomplet ; False le garde.",
                "Chaque fenêtre utilisée apporte L cibles.",
            ],
        },
        {
            "id": "E4",
            "type": "calcul",
            "etape": "Vue ou copie",
            "titre": "Mémoire des fenêtres",
            "enonce": (
                "Identifiants en int64 (8 octets), stride = 1. Pour chaque cas [N, L] : mémoire de X "
                "et Y entièrement copiés, en Mio arrondis au-dessus. Puis la mémoire des N "
                "identifiants du premier cas, en Kio arrondis au-dessus. `E4 = [mio1, mio2, kio]`."
            ),
            "donnees": {"cas": e4},
            "indices": [
                "Nombre de fenêtres avec stride 1 : N - L.",
                "X et Y : 2 × W × L × 8 octets ; 1 Mio = 2**20 octets.",
                "Une vue unfold ne coûte que les N identifiants : N × 8 octets.",
            ],
        },
        {
            "id": "E5",
            "type": "bug",
            "etape": "Déboguer un Dataset",
            "titre": "FenetreDataset",
            "enonce": (
                "Ce Dataset contient exactement un bug. Copie-le dans `exercises/S1-2/porte_s1_2.py` "
                "et corrige-le (même nom). La porte compare `len(ds)` et toutes les paires sur 3 "
                "cas.\n\n```python\n" + buggy + "```"
            ),
            "donnees": {"code_bogue": buggy, "cas": cases},
            "indices": [
                "Teste à la main sur ids = list(range(10)), L = 4, stride = 2 : 3 fenêtres.",
                "Regarde la dernière fenêtre : x et y ont-ils bien L éléments ?",
                "y doit être décalé d'un token par rapport à x, et les départs espacés de stride.",
            ],
        },
        {
            "id": "E6",
            "type": "ordre",
            "etape": "Le pipeline sans fuite",
            "titre": "Étapes du pipeline de données",
            "enonce": 'Remets dans l\'ordre les étapes du pipeline. `E6 = "<lettres>"`.',
            "donnees": {"etapes": shown},
            "indices": [
                "On tokenise avant de découper quoi que ce soit.",
                "La coupe train/val vient AVANT les fenêtres (expérience 5).",
                "On mélange des fenêtres, puis on les regroupe.",
            ],
        },
        {
            "id": "E7",
            "type": "expliquer",
            "etape": "Pourquoi le pas et la découpe comptent",
            "titre": "Explication notée",
            "enonce": (
                "Explique au tuteur (10 à 20 lignes) : pourquoi y est x décalé d'un token et combien "
                "de prédictions une fenêtre apporte ; ce que change le stride (taille de l'époque, "
                "recouvrement, mesure de l'expérience 2) ; pourquoi on coupe train/val par position "
                "(mesure de l'expérience 5) ; vue contre copie (expérience 3). Grille /20 : "
                'exactitude 8, pourquoi 6, limites 4, clarté 2. Note ≥ 16 -> jeton `E7 = "..."`.'
            ),
            "donnees": {"sel_tuteur": new_salt(), "note_min": 16},
            "indices": [
                "Une fenêtre de L tokens donne L prédictions, une par position.",
                "Stride 1 avec L = 256 : chaque token est vu environ 255 fois par époque.",
                "Avec un découpage des fenêtres au hasard, 100 % des positions de val étaient vues en train.",
            ],
        },
        {
            "id": "E8",
            "type": "anki",
            "etape": "Révision J+1",
            "titre": "Cartes Anki J+1",
            "enonce": "Au moins un jour après le début de S1-2, sans notes : `E8 = [r1, r2, r3, r4]`.",
            "donnees": {"cartes": [ANKI_POOL[i][0] for i in anki], "idx": anki},
            "indices": [
                "Révise companions/anki/S1-2.csv.",
                "La réponse attendue est le début du dos de la carte, avant le tiret long.",
                "Les nombres sans guillemets, les mots entre guillemets.",
            ],
        },
    ]


def _pairs(c: dict) -> list:
    xs, ys = naive_windows(c["ids"], c["L"], c["stride"])
    return [[x, y] for x, y in zip(xs, ys, strict=True)]


SKELETON = '''"""Porte S1-2 : ton code. Lance `uv run python porte.py check S1-2`."""


def sliding_windows(ids, L, stride):
    """E1 : renvoie (X, Y), listes de fenêtres x et de cibles y décalées d'un token."""
    raise NotImplementedError


# E5 : colle ici FenetreDataset de l'énoncé, puis corrige le bug.
'''

ANSWERS_TEMPLATE = """# Porte S1-2 : réponses sans code.
# E2 = [0, 0, 0, 0]
# E3 = [[0, 0], [0, 0], [0, 0]]
# E4 = [0, 0, 0]
# E6 = "ABCDEF"
# E7 = "jeton-du-tuteur"
# E8 = [0, 0, "", ""]
"""


def student_answers(gate: dict[str, Any], student_dir: Path) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    out: dict[str, Any] = {k: None for k in ex}
    code = student_dir / "porte_s1_2.py"
    if code.exists():
        mod = safe_call(lambda: load_student_module(code, "eleve_porte_s1_2"))
        if mod is not None:
            if hasattr(mod, "sliding_windows"):
                out["E1"] = safe_call(
                    lambda: [
                        windows_canon(mod.sliding_windows, c["ids"], c["L"], c["stride"])
                        for c in ex["E1"]["donnees"]["cas"]
                    ]
                )
            if hasattr(mod, "FenetreDataset"):
                out["E5"] = safe_call(
                    lambda: [
                        dataset_canon(mod.FenetreDataset, c["ids"], c["L"], c["stride"])
                        for c in ex["E5"]["donnees"]["cas"]
                    ]
                )
    toml_path = student_dir / "reponses.toml"
    if toml_path.exists():
        data = safe_call(lambda: tomllib.loads(toml_path.read_text(encoding="utf-8"))) or {}
        for k in ("E2", "E3", "E4", "E6", "E7", "E8"):
            if k in data:
                out[k] = data[k]
    return out
