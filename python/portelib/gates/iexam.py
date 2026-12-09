"""Porte de l'examen Installation (I-EXAM) : synthèse de I-1, I-2 et I-3. Sa clé ouvre S1-1.

Exercices de code : l'élève écrit un pas de SGD complet à la main (MLP 1 couche cachée ReLU +
entropie croisée), puis répare un backward bogué. Les réponses sont discrètes : booléen « écart
≤ 1e-5 », argmax, floor(1000·x) loin des bords.
"""

from __future__ import annotations

import math
import random
import tomllib
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from ..core import far_from_edge, floor_milli, load_student_module, new_salt, safe_call

TITRE = "Examen Installation : environnement, PyTorch, rétropropagation"
TOL = 1e-5

ANKI_POOL = [
    (
        "Octets par paramètre pour entraîner en float32 avec AdamW (poids + gradients + 2 moments) ?",
        16,
    ),
    ("Shape de torch.zeros(3) + torch.zeros(3, 1) ? (liste)", [3, 3]),
    ("floor(1000 × entropie croisée) pour des logits nuls sur 8 classes ?", 2079),
    ("Nombre de paramètres de nn.Linear(768, 3072) ?", 2362368),
    ("c = a + a : valeur de dc/da ?", 2),
    ("Différence centrée : (f(x+h) - f(x-h)) divisé par combien de fois h ?", 2),
    ("y = a*3 ; deux backward ; PyTorch donne a.grad = ?", 6),
    ("t = tanh(x) = 0.5 : floor(1000 × dérivée locale de tanh) ?", 750),
]

DEBUG_STEPS = [
    "Écrire un test qui compare au gradient de référence (autograd float64 ou différence centrée)",
    "Réduire l'entrée au plus petit cas qui échoue encore",
    "Isoler l'opération coupable en testant chaque étape séparément",
    "Relire sa dérivée locale et les shapes de chaque gradient",
    "Corriger, puis relancer toute la suite de tests",
]

BACKWARD_CORRECT = '''def backward_2couches(X, y, W1, b1, W2, b2):
    """Gradients de la perte moyenne pour logits = relu(X @ W1.T + b1) @ W2.T + b2."""
    N = X.shape[0]
    z1 = X @ W1.T + b1                     # (N, H)
    h = z1.clamp(min=0)                    # (N, H)
    logits = h @ W2.T + b2                 # (N, C)
    p = logits.softmax(dim=-1)             # (N, C)
    onehot = torch.zeros_like(p)
    onehot[torch.arange(N), y] = 1.0
    dlogits = (p - onehot) / N             # (N, C)
    dW2 = dlogits.T @ h                    # (C, H)
    db2 = dlogits.sum(dim=0)               # (C,)
    dh = dlogits @ W2                      # (N, H)
    dz1 = dh * (z1 > 0)                    # (N, H)
    dW1 = dz1.T @ X                        # (H, D)
    db1 = dz1.sum(dim=0)                   # (H,)
    return dW1, db1, dW2, db2
'''

BACKWARD_BUGS = [
    (
        "    dlogits = (p - onehot) / N             # (N, C)\n",
        "    dlogits = p - onehot                   # (N, C)\n",
    ),
    (
        "    dW2 = dlogits.T @ h                    # (C, H)\n",
        "    dW2 = dlogits.T @ z1                   # (C, H)\n",
    ),
    (
        "    dz1 = dh * (z1 > 0)                    # (N, H)\n",
        "    dz1 = dh                               # (N, H)\n",
    ),
    (
        "    dlogits = (p - onehot) / N             # (N, C)\n",
        "    dlogits = (onehot - p) / N             # (N, C)\n",
    ),
    (
        "    dh = dlogits @ W2                      # (N, H)\n",
        "    dh = dlogits @ W2 * h                  # (N, H)\n",
    ),
]


def _exec_fn(src: str, name: str):
    ns: dict[str, Any] = {"torch": torch}
    exec(compile(src, f"<{name}>", "exec"), ns)  # noqa: S102 - code généré par nous
    return ns[name]


# ------------------------------------------------------------ cas numériques


def mlp_case(c: dict) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(c["seed"])
    N, D, H, C = c["n"], c["d"], c["h"], c["c"]
    X = torch.randn(N, D, generator=g)
    y = torch.randint(0, C, (N,), generator=g)
    W1 = torch.randn(H, D, generator=g) * 0.5
    b1 = torch.randn(H, generator=g) * 0.1
    W2 = torch.randn(C, H, generator=g) * 0.5
    b2 = torch.randn(C, generator=g) * 0.1
    return X, y, W1, b1, W2, b2


def mlp_grads(c: dict) -> tuple[torch.Tensor, ...]:
    """Référence : autograd (la porte appelle l'élève sous no_grad)."""
    X, y, *params = mlp_case(c)
    with torch.enable_grad():
        ps = [p.clone().requires_grad_(True) for p in params]
        W1, b1, W2, b2 = ps
        F.cross_entropy(F.relu(X @ W1.T + b1) @ W2.T + b2, y).backward()
    return tuple(p.grad for p in ps)


def _close(got, ref) -> bool:
    return all(
        isinstance(a, torch.Tensor)
        and tuple(a.shape) == tuple(r.shape)
        and (a - r).abs().max().item() <= TOL
        for a, r in zip(got, ref, strict=True)
    )


def step_canon(c: dict, new_params) -> list:
    _, _, *params = mlp_case(c)
    ref = [p - c["lr"] * g for p, g in zip(params, mlp_grads(c), strict=True)]
    new = list(new_params)
    ok = len(new) == 4 and _close(new, ref)
    if not ok:
        return [False, -1, -1, -1]
    W1, W2 = params[0], params[2]
    return [
        True,
        int((new[0] - W1).abs().argmax()),
        int((new[2] - W2).abs().argmax()),
        floor_milli(float(new[1].sum())),
    ]


def grads_canon(c: dict, grads) -> list:
    ref = mlp_grads(c)
    g = list(grads)
    ok = len(g) == 4 and _close(g, ref)
    if not ok:
        return [False, -1, -1, -1]
    return [
        True,
        int(g[0].abs().argmax()),
        int(g[2].abs().argmax()),
        floor_milli(float(g[1].sum())),
    ]


def _mlp_case_ok(c: dict) -> bool:
    _, _, *params = mlp_case(c)
    g = mlp_grads(c)
    nb1 = params[1] - c["lr"] * g[1]
    return far_from_edge(float(nb1.sum())) and far_from_edge(float(g[1].sum()))


def _shape_lines(rng: random.Random) -> tuple[str, list[list[int]]]:
    B, T = rng.choice([2, 4, 8]), rng.choice([5, 16, 64])
    C, V = rng.choice([12, 48, 96]), rng.choice([10, 50, 257])
    src = (
        f"x = torch.randn({B}, {T}, {C})\n"
        f"W = torch.randn({V}, {C})\n"
        f"idx = torch.randint(0, {V}, ({B}, {T}))\n"
        "logits = x @ W.T                                    # ligne A\n"
        "flat = logits.view(-1, logits.shape[-1])            # ligne B\n"
        "lp = logits.log_softmax(dim=-1)                     # ligne C\n"
        "g = lp.gather(-1, idx[..., None])                   # ligne D\n"
        "loss = -g.mean()                                    # ligne E\n"
    )
    ns: dict[str, Any] = {"torch": torch}
    exec(src, ns)  # noqa: S102 - code généré par nous
    return src, [list(ns[k].shape) for k in ("logits", "flat", "lp", "g", "loss")]


def memory_answer(n_params: int) -> list:
    train = n_params * 16
    return [math.ceil(train / 2**20), math.ceil(n_params * 2 / 2**20), train <= 6 * 2**30]


def block_mlp_params(d: int) -> int:
    """Linear(d, 4d) + Linear(4d, d) + LayerNorm(d) : 8d² + 7d."""
    return (4 * d * d + 4 * d) + (4 * d * d + d) + 2 * d


# ------------------------------------------------------------------ génération


def generate(rng: random.Random) -> list[dict[str, Any]]:
    n_params = rng.choice([31, 85, 124, 162, 355, 410]) * 10**6 + rng.randint(1, 999_999)

    def cases(k: int) -> list[dict]:
        out = []
        while len(out) < k:
            c = {
                "seed": rng.randint(0, 10**6),
                "n": rng.choice([6, 8, 12]),
                "d": rng.choice([3, 4, 5]),
                "h": rng.choice([6, 8, 10]),
                "c": rng.choice([3, 4]),
                "lr": rng.choice([0.1, 0.5, 1.0]),
            }
            if _mlp_case_ok(c):
                out.append(c)
        return out

    e2 = cases(3)
    good = _exec_fn(BACKWARD_CORRECT, "backward_2couches")
    while True:
        old, new = rng.choice(BACKWARD_BUGS)
        buggy = BACKWARD_CORRECT.replace(old, new, 1)
        bad = _exec_fn(buggy, "backward_2couches")
        e3 = cases(3)
        ref = [grads_canon(c, good(*mlp_case(c))) for c in e3]
        badv = [safe_call(lambda c=c, bad=bad: grads_canon(c, bad(*mlp_case(c)))) for c in e3]
        if all(r[0] for r in ref) and badv != ref:
            break
    shape_src, _ = _shape_lines(rng)
    d = rng.choice([64, 128, 256, 384, 512, 768])
    perm = list(range(5))
    rng.shuffle(perm)
    shown = {"ABCDE"[i]: DEBUG_STEPS[p] for i, p in enumerate(perm)}
    anki = rng.sample(range(len(ANKI_POOL)), 4)
    return [
        {
            "id": "E1",
            "type": "calcul",
            "etape": "Partie 1 : mémoire",
            "titre": "Tient-il sur la RTX 3050 ?",
            "enonce": (
                f"Un modèle a {n_params} paramètres. `E1 = [a, b, c]` avec a = mémoire d'entraînement "
                "float32 + AdamW en Mio arrondie au-dessus, b = mémoire des poids en float16 en Mio arrondie "
                "au-dessus, c = true si l'entraînement tient en théorie dans 6 Gio (6·2³⁰ octets), sinon false."
            ),
            "donnees": {"n_params": n_params},
            "indices": [
                "Entraînement : poids + gradients + 2 moments AdamW, 4 octets chacun.",
                "1 Mio = 2²⁰ octets ; arrondir au-dessus (math.ceil).",
                "Activations ignorées : c'est le « en théorie » de la question.",
            ],
        },
        {
            "id": "E2",
            "type": "code",
            "etape": "Partie 3 : un pas de SGD à la main",
            "titre": "pas_sgd sans autograd",
            "enonce": (
                "Dans `exercises/I-EXAM/porte_iexam.py`, écris `pas_sgd(X, y, W1, b1, W2, b2, lr)` qui renvoie "
                "`(W1, b1, W2, b2)` après UN pas de SGD sur la perte `cross_entropy(relu(X @ W1.T + b1) @ W2.T + b2, y)` "
                "(moyenne). Sans autograd : la porte t'appelle sous `torch.no_grad()`. Tolérance 1e-5."
            ),
            "donnees": {"cas": e2},
            "indices": [
                "Gradient de la perte moyenne par rapport aux logits : (softmax − one-hot) / N.",
                "Couche linéaire (I-2) : dW = dy.T @ entrée, db = dy.sum(0), d(entrée) = dy @ W.",
                "ReLU laisse passer le gradient là où z1 > 0 seulement.",
            ],
        },
        {
            "id": "E3",
            "type": "bug",
            "etape": "Partie 4 : réparer un backward",
            "titre": "backward_2couches",
            "enonce": (
                "Cette fonction contient exactement un bug. Copie-la dans `exercises/I-EXAM/porte_iexam.py` et "
                "corrige-la (même nom). La porte compare tes gradients à autograd sur 3 cas.\n\n```python\n"
                + buggy
                + "```"
            ),
            "donnees": {"code_bogue": buggy, "cas": e3},
            "indices": [
                "Compare chaque gradient à autograd séparément : lequel est faux en premier ?",
                "Vérifie la shape et la formule de chaque ligne contre la Partie 3.",
                "Une seule ligne diffère de la version juste.",
            ],
        },
        {
            "id": "E4",
            "type": "calcul",
            "etape": "Partie 2 : shapes",
            "titre": "Shapes d'une perte de LLM",
            "enonce": (
                "Sans exécuter, donne la shape de logits, flat, lp, g, loss (scalaire : []). "
                "`E4 = [[...], [...], [...], [...], []]`.\n\n```python\n" + shape_src + "```"
            ),
            "donnees": {"code": shape_src},
            "indices": [
                "x @ W.T : (B, T, C) @ (C, V).",
                "view(-1, V) fusionne toutes les dimensions de tête.",
                "gather garde la shape de l'index ; mean() sans dim rend un scalaire.",
            ],
        },
        {
            "id": "E5",
            "type": "ordre",
            "etape": "Partie 5 : méthode de débogage",
            "titre": "Déboguer un gradient faux",
            "enonce": 'Remets dans l\'ordre les étapes de la méthode. `E5 = "<lettres>"`.',
            "donnees": {"etapes": shown},
            "indices": [
                "Sans test, on ne sait même pas qu'il y a un bug.",
                "On réduit avant d'isoler.",
                "La correction se termine toujours par la suite complète.",
            ],
        },
        {
            "id": "E6",
            "type": "expliquer",
            "etape": "Partie 7 : oral de synthèse",
            "titre": "Oral de synthèse",
            "enonce": (
                "Explique au tuteur (15 à 25 lignes) ce qui se passe, de bout en bout, pendant un pas "
                "d'entraînement PyTorch d'un MLP : graphe construit au forward, backward comme dans micrograd "
                "mais sur des tenseurs, accumulation et zero_grad, pourquoi la perte initiale vaut ln C, pourquoi "
                "on compare en float64 et pourquoi on fige les versions. Grille /20 : exactitude 8, liens entre "
                'modules 6, limites 4, clarté 2. Note ≥ 16 → jeton `E6 = "..."`.'
            ),
            "donnees": {"sel_tuteur": new_salt(), "note_min": 16},
            "indices": [
                "Relis les sections « À retenir » de I-1, I-2 et I-3.",
                "Un nœud du graphe PyTorch couvre un tenseur entier, pas un scalaire.",
                "Les tolérances : 1e-5 en float32, 1e-9 en float64.",
            ],
        },
        {
            "id": "E7",
            "type": "anki",
            "etape": "Révision J+7",
            "titre": "Cartes Anki J+7",
            "enonce": "Au moins 7 jours après le début de I-1, sans notes : `E7 = [r1, r2, r3, r4]`.",
            "donnees": {"cartes": [ANKI_POOL[i][0] for i in anki], "idx": anki},
            "indices": [
                "Révise les paquets I-1, I-2 et I-3.",
                "La réponse attendue est le début du dos de la carte.",
                "Les shapes s'écrivent comme des listes TOML : [3, 3].",
            ],
        },
        {
            "id": "E8",
            "type": "calcul",
            "etape": "Partie 6 : vers GPT-2",
            "titre": "Paramètres d'un MLP de bloc",
            "enonce": (
                f"Dans un bloc de type GPT-2 de dimension d = {d}, le MLP est Linear(d, 4d) → GELU → Linear(4d, d), "
                "précédé d'un LayerNorm(d) (un poids et un biais par dimension). Nombre total de paramètres ? "
                "`E8 = <entier>`."
            ),
            "donnees": {"d": d},
            "indices": [
                "nn.Linear(a, b) : a·b + b.",
                "LayerNorm(d) : 2d.",
                "Pour d = 768, le MLP seul a 4 722 432 paramètres (I-2).",
            ],
        },
    ]


SKELETON = '''"""Examen Installation : ton code. Lance `uv run python porte.py check I-EXAM`."""

import torch


def pas_sgd(X, y, W1, b1, W2, b2, lr):
    """E2 : un pas de SGD sans autograd ; renvoie (W1, b1, W2, b2) mis à jour."""
    raise NotImplementedError


# E3 : colle ici backward_2couches de l'énoncé, puis corrige le bug.
'''

ANSWERS_TEMPLATE = """# Examen Installation : réponses sans code.
# E1 = [0, 0, false]
# E4 = [[], [], [], [], []]
# E5 = "ABCDE"
# E6 = "jeton-du-tuteur"
# E7 = [0, [0, 0], 0, 0]
# E8 = 0
"""


def student_answers(gate: dict[str, Any], student_dir: Path) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    out: dict[str, Any] = {k: None for k in ex}
    code = student_dir / "porte_iexam.py"
    if code.exists():
        mod = safe_call(lambda: load_student_module(code, "eleve_porte_iexam"))
        if mod is not None:
            if hasattr(mod, "pas_sgd"):

                def e2():
                    res = []
                    for c in ex["E2"]["donnees"]["cas"]:
                        X, y, *params = mlp_case(c)
                        with torch.no_grad():
                            res.append(step_canon(c, mod.pas_sgd(X, y, *params, c["lr"])))
                    return res

                out["E2"] = safe_call(e2)
            if hasattr(mod, "backward_2couches"):

                def e3():
                    res = []
                    for c in ex["E3"]["donnees"]["cas"]:
                        with torch.no_grad():
                            res.append(grads_canon(c, mod.backward_2couches(*mlp_case(c))))
                    return res

                out["E3"] = safe_call(e3)
    toml_path = student_dir / "reponses.toml"
    if toml_path.exists():
        data = safe_call(lambda: tomllib.loads(toml_path.read_text(encoding="utf-8"))) or {}
        for k in ("E1", "E4", "E5", "E6", "E7", "E8"):
            if k in data:
                out[k] = data[k]
    return out
