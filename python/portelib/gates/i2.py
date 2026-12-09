"""Porte du bloc I-2 (Remise à niveau PyTorch).

Les réponses canoniques combinent un booléen « écart ≤ 1e-5 » et des entiers tirés des
données (argmax, floor(1000·x)), pour qu'une réponse ne se devine pas sans calculer.
"""

from __future__ import annotations

import random
import tomllib
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from ..core import far_from_edge, floor_milli, load_student_module, new_salt, safe_call

TITRE = "I-2 Remise à niveau PyTorch : shapes, broadcasting, autograd, boucle d'entraînement"
TOL = 1e-5

ANKI_POOL = [
    ("Shape de torch.zeros(3) + torch.zeros(3, 1) ? (liste)", [3, 3]),
    (
        "w = tensor([2.], requires_grad=True) ; deux fois (w*3).sum().backward() sans zero_grad : w.grad ?",
        6,
    ),
    ("Shape de dW pour une couche dont W a la shape (768, 3072) ? (liste)", [768, 3072]),
    ("Shape de db si dy a la shape (2, 5, 7) ? (liste)", [7]),
    ("floor(1000 × entropie croisée) pour des logits nuls sur 8 classes ?", 2079),
    ("Dimension (entier) de l'argmax pour prédire la classe à partir de logits (N, C) ?", -1),
    ("Nombre de paramètres de nn.Linear(768, 3072) ?", 2362368),
    (
        "Les 5 étapes d'un pas d'entraînement, initiales dans l'ordre (z=zero_grad f=forward l=loss b=backward s=step) ?",
        "zflbs",
    ),
]

TRAIN_CORRECT = '''def entrainer_et_predire(X, y, sondes, steps, lr, seed):
    """Entraîne un MLP 2-16-2 (SGD, entropie croisée) puis renvoie
    (nombre de bonnes prédictions sur X, liste des classes prédites pour les sondes)."""
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 2))
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        logits = model(X)
        loss = nn.functional.cross_entropy(logits, y)
        loss.backward()
        opt.step()
    with torch.no_grad():
        correct = int((model(X).argmax(dim=-1) == y).sum())
        preds = model(sondes).argmax(dim=-1).tolist()
    return correct, preds
'''

TRAIN_BUGS = [
    (
        "        opt.zero_grad()\n        logits = model(X)\n        loss = nn.functional.cross_entropy(logits, y)\n        loss.backward()\n",
        "        logits = model(X)\n        loss = nn.functional.cross_entropy(logits, y)\n        loss.backward()\n        opt.zero_grad()\n",
    ),
    ("        loss.backward()\n", ""),
    (
        "correct = int((model(X).argmax(dim=-1) == y).sum())",
        "correct = int((model(X).argmax(dim=0) == y).sum())",
    ),
    ("        logits = model(X)\n", "        logits = model(X).detach()\n"),
    (
        "preds = model(sondes).argmax(dim=-1).tolist()",
        "preds = model(sondes).argmax(dim=0).tolist()",
    ),
]


def _exec_fn(src: str, name: str):
    ns: dict[str, Any] = {}
    exec(compile(src, f"<{name}>", "exec"), ns)  # noqa: S102 - code généré par nous
    return ns[name]


def blobs(n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    half = n // 2
    a = torch.randn(half, 2, generator=g) * 0.5 + torch.tensor([2.0, 2.0])
    b = torch.randn(n - half, 2, generator=g) * 0.5 + torch.tensor([-2.0, -2.0])
    return torch.cat([a, b]), torch.cat([torch.ones(half), torch.zeros(n - half)]).long()


def train_data(d: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    X, y = blobs(d["n"], d["seed_donnees"])
    sondes, _ = blobs(d["n_sondes"], d["seed_sondes"])
    perm = torch.randperm(d["n_sondes"], generator=torch.Generator().manual_seed(d["seed_sondes"]))
    return X, y, sondes[perm]


# ------------------------------------------------------------ cas numériques


def linear_case(c: dict) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(c["seed"])
    x = torch.randn(*c["x_shape"], generator=g)
    W = torch.randn(c["d_out"], c["x_shape"][-1], generator=g)
    b = torch.randn(c["d_out"], generator=g)
    dy = torch.randn(*c["x_shape"][:-1], c["d_out"], generator=g)
    return x, W, b, dy


def linear_autograd(c: dict) -> tuple[torch.Tensor, ...]:
    x, W, b, dy = linear_case(c)
    with torch.enable_grad():  # la porte appelle l'élève sous no_grad ; la référence en a besoin
        xr, Wr, br = (t.clone().requires_grad_(True) for t in (x, W, b))
        F.linear(xr, Wr, br).backward(dy)
    return xr.grad, Wr.grad, br.grad


def linear_canon(c: dict, dx, dW, db) -> list:
    rdx, rdW, rdb = linear_autograd(c)
    ok = all(
        tuple(a.shape) == tuple(r.shape) and (a - r).abs().max().item() <= TOL
        for a, r in ((dx, rdx), (dW, rdW), (db, rdb))
    )
    return [ok, int(dW.abs().argmax()), int(dx.abs().argmax()), floor_milli(float(db.sum()))]


def ce_case(c: dict) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(c["seed"])
    logits = torch.randn(c["n"], c["v"], generator=g) * c["echelle"]
    targets = torch.randint(0, c["v"], (c["n"],), generator=g)
    return logits, targets


def ce_canon(c: dict, loss) -> list:
    logits, targets = ce_case(c)
    ref = F.cross_entropy(logits, targets)
    ok = (
        isinstance(loss, torch.Tensor)
        and tuple(loss.shape) == ()
        and bool(torch.isfinite(loss))
        and abs(loss.item() - ref.item()) <= TOL * max(1.0, abs(ref.item()))
    )
    return [ok, floor_milli(loss.item()) if ok else -1]


# ------------------------------------------------------------------ génération


def _shape_lines(rng: random.Random) -> tuple[str, list[list[int]]]:
    B, T, H = rng.choice([2, 3, 4, 8]), rng.choice([5, 7, 16, 32]), rng.choice([2, 3, 4, 12])
    C = H * rng.choice([2, 4, 8, 16])
    src = (
        f"x = torch.randn({B}, {T}, {C})\n"
        f"a = x.view({B}, {T}, {H}, {C // H}).transpose(1, 2)   # ligne A\n"
        "s = a @ a.transpose(-2, -1)                          # ligne B\n"
        "m = s.sum(dim=-1, keepdim=True)                      # ligne C\n"
        "p = x.mean(dim=1)                                    # ligne D\n"
        f"W = torch.randn({H}, {C})\n"
        "q = x[:, :, None, :] * W                             # ligne E\n"
    )
    ns: dict[str, Any] = {"torch": torch}
    exec(src, ns)  # noqa: S102 - code généré par nous
    return src, [list(ns[k].shape) for k in "asmpq"]


def generate(rng: random.Random) -> list[dict[str, Any]]:
    # E1 broadcasting
    pairs = []
    while len(pairs) < 6:
        na, nb = rng.randint(0, 4), rng.randint(1, 4)
        a = [rng.choice([1, 1, 2, 3, 5, 7]) for _ in range(na)]
        b = [rng.choice([1, 2, 3, 5, 7]) for _ in range(nb)]
        pairs.append([a, b])
    # E2 linear backward
    lin = []
    while len(lin) < 3:
        c = {
            "seed": rng.randrange(10**6),
            "x_shape": rng.choice(
                [[rng.randint(2, 6), rng.randint(3, 8)], [2, rng.randint(2, 5), rng.randint(3, 8)]]
            ),
            "d_out": rng.randint(2, 6),
        }
        _, _, db = linear_autograd(c)
        if far_from_edge(float(db.sum())):
            lin.append(c)
    # E3 entropie croisée (le dernier cas a des logits énormes : stabilité)
    ce = []
    for echelle in (1.0, 5.0, 1000.0):
        while True:
            c = {
                "seed": rng.randrange(10**6),
                "n": rng.randint(3, 9),
                "v": rng.randint(4, 30),
                "echelle": echelle,
            }
            lg, tg = ce_case(c)
            if far_from_edge(F.cross_entropy(lg, tg).item()):
                ce.append(c)
                break
    # E4 bug dans la boucle d'entraînement
    good = _exec_fn(TRAIN_CORRECT, "entrainer_et_predire")
    while True:
        d = {
            "n": rng.choice([48, 64, 80, 96]),
            "seed_donnees": rng.randrange(10**6),
            "n_sondes": 12,
            "seed_sondes": rng.randrange(10**6),
            "steps": 150,
            "lr": 0.1,
            "seed": rng.randrange(1000),
        }
        X, y, sondes = train_data(d)
        _, ys = blobs(d["n_sondes"], d["seed_sondes"])
        ys = ys[
            torch.randperm(12, generator=torch.Generator().manual_seed(d["seed_sondes"]))
        ].tolist()
        ref = good(X, y, sondes, d["steps"], d["lr"], d["seed"])
        if ref[0] != d["n"] or ref[1] != ys:  # la référence doit être parfaite et stable
            continue
        old, new = rng.choice(TRAIN_BUGS)
        buggy = TRAIN_CORRECT.replace(old, new, 1)
        args = (X, y, sondes, d["steps"], d["lr"], d["seed"])
        bad = safe_call(lambda b=buggy, a=args: _exec_fn(b, "entrainer_et_predire")(*a))
        if bad is None or list(bad) != list(ref):
            break
    # E5 shapes, E6 paramètres
    shape_src, _ = _shape_lines(rng)
    d_model = rng.choice([64, 128, 256, 384, 512, 768])
    mult = rng.choice([2, 3, 4])
    sizes = [d_model, mult * d_model, rng.choice([d_model, 2 * d_model]), rng.randint(2, 50)]
    anki = rng.sample(range(len(ANKI_POOL)), 4)

    return [
        {
            "id": "E1",
            "type": "code",
            "etape": "Broadcasting",
            "titre": "broadcast_shape",
            "enonce": (
                "Dans `exercises/I-2/porte_i2.py`, implémente `broadcast_shape(a, b) -> tuple` sans appeler "
                "torch : la shape issue du broadcasting, ou `ValueError` si incompatibles."
            ),
            "donnees": {"paires": pairs},
            "indices": [
                "Aligne les shapes par la DROITE (complète la plus courte avec des 1 à gauche).",
                "Deux dimensions sont compatibles si elles sont égales ou si l'une vaut 1.",
                "Vérifie avec torch.broadcast_shapes(a, b).",
            ],
        },
        {
            "id": "E2",
            "type": "code",
            "etape": "Autograd à la main",
            "titre": "linear_backward",
            "enonce": (
                "Implémente `linear_backward(x, W, b, dy) -> (dx, dW, db)` pour y = x @ W.T + b, SANS autograd "
                "(la porte t'appelle sous torch.no_grad()). x peut être (N, d_in) ou (B, T, d_in)."
            ),
            "donnees": {"cas": lin},
            "indices": [
                "Écris les shapes : dW doit avoir la shape de W, (d_out, d_in).",
                "Aplatis les dimensions de tête : x -> (N, d_in), dy -> (N, d_out).",
                "dW = dy.T @ x ; db = dy.sum(0) ; dx = dy @ W.",
            ],
        },
        {
            "id": "E3",
            "type": "code",
            "etape": "Entropie croisée",
            "titre": "cross_entropy stable",
            "enonce": (
                "Implémente `cross_entropy(logits, targets) -> tenseur scalaire ()` sans torch.nn.functional : "
                "moyenne de -log softmax(logits)[cible]. Le 3e cas a des logits de l'ordre de 1000."
            ),
            "donnees": {"cas": ce},
            "indices": [
                "log softmax(z) = z - log(sum(exp(z))).",
                "Retire le max de chaque ligne avant exp : le résultat ne change pas, mais exp ne déborde plus.",
                "Sélectionne la bonne colonne avec logits[torch.arange(N), targets].",
            ],
        },
        {
            "id": "E4",
            "type": "bug",
            "etape": "Boucle d'entraînement",
            "titre": "Corriger entrainer_et_predire",
            "enonce": (
                "Cette fonction contient exactement un bug. Copie-la dans `exercises/I-2/porte_i2.py` et "
                "corrige-la sans changer sa signature. La porte l'appelle sur ses propres données.\n\n"
                "```python\n" + buggy + "```"
            ),
            "donnees": {"code_bogue": buggy, **d},
            "indices": [
                "Récite les 5 étapes d'un pas : zero_grad, forward, perte, backward, step. Rien ne manque ? Ordre ?",
                "Le graphe de calcul est-il conservé jusqu'à la perte ?",
                "logits a la shape (N, 2) : sur quelle dimension prendre l'argmax ?",
            ],
        },
        {
            "id": "E5",
            "type": "shape",
            "etape": "Tenseurs et shapes",
            "titre": "Prédire 5 shapes",
            "enonce": (
                "Sans exécuter, donne les shapes de a, s, m, p, q (lignes A à E) :\n\n```python\n"
                + shape_src
                + "```\nRéponse : `E5 = [[...], [...], [...], [...], [...]]` dans reponses.toml."
            ),
            "donnees": {"code": shape_src},
            "indices": [
                "view découpe la dernière dimension C en (H, C/H) ; transpose(1, 2) échange T et H.",
                "a @ a.transpose(-2, -1) : (..., T, d) @ (..., d, T) -> (..., T, T).",
                "x[:, :, None, :] insère une dimension de taille 1, puis broadcasting avec W (H, C).",
            ],
        },
        {
            "id": "E6",
            "type": "calcul",
            "etape": "nn.Module et paramètres",
            "titre": "Compter les paramètres",
            "enonce": (
                f"Un MLP empile nn.Linear de tailles {sizes} (donc {len(sizes) - 1} couches). Toutes ont un "
                "biais SAUF la dernière (bias=False). Nombre total de paramètres ? `E6 = <entier>`."
            ),
            "donnees": {"tailles": sizes},
            "indices": [
                "nn.Linear(a, b) a un poids (b, a) et un biais (b,).",
                "Additionne couche par couche, sans biais pour la dernière.",
                "Vérifie : sum(p.numel() for p in model.parameters()).",
            ],
        },
        {
            "id": "E7",
            "type": "expliquer",
            "etape": "Pourquoi autograd",
            "titre": "Explication notée",
            "enonce": (
                "Explique au tuteur (10 à 20 lignes) : ce qu'est le graphe de calcul, ce qu'une feuille "
                "(requires_grad) reçoit dans .grad, pourquoi zero_grad est nécessaire, à quoi sert "
                "torch.no_grad(), et pourquoi on vérifie un gradient écrit à la main contre autograd. "
                'Grille /20 : exactitude 8, shapes 4, pourquoi 4, limites 4. Note ≥ 16 → jeton `E7 = "..."`.'
            ),
            "donnees": {"sel_tuteur": new_salt(), "note_min": 16},
            "indices": [
                "Chaque opération enregistre comment propager le gradient vers ses entrées.",
                "Expérience 3 du guide : w.grad passe de 3 à 6 puis 9.",
                "Limite : autograd calcule exactement le gradient du code écrit, même si ce code est faux.",
            ],
        },
        {
            "id": "E8",
            "type": "anki",
            "etape": "Révision J+1",
            "titre": "Cartes Anki J+1",
            "enonce": "Au moins un jour après le début de I-2, sans notes : `E8 = [r1, r2, r3, r4]`.",
            "donnees": {"cartes": [ANKI_POOL[i][0] for i in anki], "idx": anki},
            "indices": [
                "Révise companions/anki/I-2.csv.",
                "Écris les réponses exactement comme au dos des cartes (minuscules et espaces normalisés).",
                "Les shapes s'écrivent comme des listes TOML : [3, 3].",
            ],
        },
    ]


SKELETON = '''"""Porte I-2 : ton code (page blanche). Lance `uv run python porte.py check I-2`."""

import torch


def broadcast_shape(a: tuple, b: tuple) -> tuple:
    """E1 : shape issue du broadcasting de a et b ; ValueError si incompatibles. Sans torch."""
    raise NotImplementedError


def linear_backward(x, W, b, dy):
    """E2 : (dx, dW, db) pour y = x @ W.T + b, sans autograd. x: (..., d_in), W: (d_out, d_in)."""
    raise NotImplementedError


def cross_entropy(logits, targets):
    """E3 : moyenne de -log softmax(logits)[cible], stable, tenseur scalaire (). Sans torch.nn.functional."""
    raise NotImplementedError


# E4 : colle ici entrainer_et_predire de l'énoncé, puis corrige le bug.
'''

ANSWERS_TEMPLATE = """# Porte I-2 : réponses sans code.
# E5 = [[0, 0], [0], [0], [0], [0]]
# E6 = 0
# E7 = "jeton-du-tuteur"
# E8 = ["", "", "", ""]
"""


def _broadcast_answers(fn, pairs):
    out = []
    for a, b in pairs:
        try:
            out.append(list(fn(tuple(a), tuple(b))))
        except ValueError:
            out.append("erreur")
    return out


def student_answers(gate: dict[str, Any], student_dir: Path) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    out: dict[str, Any] = {k: None for k in ex}
    code = student_dir / "porte_i2.py"
    if code.exists():
        mod = safe_call(lambda: load_student_module(code, "eleve_porte_i2"))
        if mod is not None:
            if hasattr(mod, "broadcast_shape"):
                out["E1"] = safe_call(
                    lambda: _broadcast_answers(mod.broadcast_shape, ex["E1"]["donnees"]["paires"])
                )
            if hasattr(mod, "linear_backward"):

                def e2():
                    res = []
                    for c in ex["E2"]["donnees"]["cas"]:
                        with torch.no_grad():
                            dx, dW, db = mod.linear_backward(*linear_case(c))
                        res.append(linear_canon(c, dx, dW, db))
                    return res

                out["E2"] = safe_call(e2)
            if hasattr(mod, "cross_entropy"):

                def e3():
                    res = []
                    for c in ex["E3"]["donnees"]["cas"]:
                        with torch.no_grad():
                            res.append(ce_canon(c, mod.cross_entropy(*ce_case(c))))
                    return res

                out["E3"] = safe_call(e3)
            if hasattr(mod, "entrainer_et_predire"):
                d = ex["E4"]["donnees"]
                X, y, sondes = train_data(d)
                out["E4"] = safe_call(
                    lambda: [
                        list(v) if isinstance(v, (list, tuple)) else v
                        for v in mod.entrainer_et_predire(
                            X, y, sondes, d["steps"], d["lr"], d["seed"]
                        )
                    ]
                )
    toml_path = student_dir / "reponses.toml"
    if toml_path.exists():
        data = safe_call(lambda: tomllib.loads(toml_path.read_text(encoding="utf-8"))) or {}
        for k in ("E5", "E6", "E7", "E8"):
            if k in data:
                out[k] = data[k]
    return out
