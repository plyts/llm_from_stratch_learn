"""Porte du bloc S2-1 (perte, perplexité, pré-entraînement). Sa clé ouvre S2-2.

Sorties réelles comparées par floor(1000·x), tirages gardés seulement loin des bords (marge 0,02).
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

TITRE = "S2-1 Perte, perplexité, pré-entraînement"

ANKI_POOL = [
    ("Perte d'un modèle uniforme sur V = 50 257 tokens, floor(1000·x) ?", 10824),
    ("Perplexité = exp de … ? (un mot)", "perte"),
    ("Gradient de l'entropie croisée par rapport aux logits : softmax moins … ?", "one-hot"),
    ("Que soustrait-on aux logits avant exp : « max » ou « moyenne » ?", "max"),
    ("Mode du modèle pendant l'évaluation : « train » ou « eval » ?", "eval"),
    ("Au milieu du cosinus, le lr vaut la moyenne de max_lr et de … ?", "min_lr"),
    ("clip à 1,0 et norme globale 4 : facteur appliqué aux gradients, floor(1000·x) ?", 250),
    ("Méthode de l'optimiseur appelée avant backward pour ne pas accumuler ?", "zero_grad"),
]

EVAL_CORRECT = """def evaluate(model, batches, max_batches=None):
    was_training = model.training
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for i, (x, y) in enumerate(batches):
            if max_batches is not None and i >= max_batches:
                break
            logits = model(x)
            total += float(F.cross_entropy(logits.flatten(0, 1), y.flatten()))
            n += 1
    model.train(was_training)
    return total / n
"""

EVAL_BUGS = [
    ("    model.eval()\n", ""),
    ("    model.train(was_training)\n", ""),
    ("i >= max_batches", "i > max_batches"),
    ("    return total / n\n", "    return total / len(batches)\n"),
    ("            total += float(", "            total = float("),
]

# Petit GPT caché (E4, E6) : float64, poids tirés d'une graine.
MINI = {"V": 11, "ctx": 6, "C": 8, "h": 2, "L": 1, "B": 2, "T": 5}


def _exec_fn(src: str, name: str):
    ns: dict[str, Any] = {"torch": torch, "F": F, "math": math}
    exec(compile(src, f"<{name}>", "exec"), ns)  # noqa: S102 - code généré par nous
    return ns[name]


def _flat(x) -> list[float]:
    if isinstance(x, list | tuple):
        return [v for item in x for v in _flat(item)]
    return [float(x)]


def _all_far(vals) -> bool:
    return all(math.isfinite(v) and far_from_edge(v) for v in _flat(vals))


def canon(vals) -> Any:
    if isinstance(vals, list | tuple):
        return [canon(v) for v in vals]
    return floor_milli(float(vals))


# ------------------------------------------------------------------- E1, E3 : à la main


def hand_loss(logits: list[list[int]], targets: list[int]) -> float:
    total = 0.0
    for row, t in zip(logits, targets, strict=True):
        m = max(row)
        lse = m + math.log(sum(math.exp(z - m) for z in row))
        total += lse - row[t]
    return total / len(targets)


def hand_grad_row(row: list[int], t: int, n: int) -> list[float]:
    m = max(row)
    e = [math.exp(z - m) for z in row]
    s = sum(e)
    return [(e[j] / s - (1.0 if j == t else 0.0)) / n for j in range(len(row))]


# ---------------------------------------------------------------- E2 : entropie croisée


def ce_cases(seed: int) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(2, 3, 7, generator=g, dtype=torch.float64) * 3
    ta = torch.randint(0, 7, (2, 3), generator=g)
    b = torch.randn(1, 2, 5, generator=g, dtype=torch.float64) * 3
    b[0, 0, 1] = 1000.0  # exp(1000) déborde même en float64
    b[0, 1, 3] = -1000.0
    tb = torch.randint(0, 5, (1, 2), generator=g)
    return {"a": a, "ta": ta, "b": b, "tb": tb}


def run_ce(fn, d: dict) -> list:
    c = ce_cases(d["seed"])
    a = c["a"].clone().requires_grad_(True)
    loss_a = fn(a, c["ta"])
    loss_a.backward()
    loss_b = fn(c["b"].clone(), c["tb"])
    grad0 = (a.grad[0, 0] * 6).tolist()  # × N = B·T : valeurs d'ordre 1
    return [canon(float(loss_a.detach())), canon(float(loss_b)), canon(grad0)]


def ref_ce(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten())


# ----------------------------------------------------------------- modèle caché (E4, E6)


def hidden_model(seed: int, dropout: float):
    from s1.s1_6_gpt import GPTConfig, GPTModel

    m = GPTModel(
        GPTConfig(
            vocab_size=MINI["V"],
            context_length=MINI["ctx"],
            d_model=MINI["C"],
            n_heads=MINI["h"],
            n_layers=MINI["L"],
            dropout=dropout,
        )
    ).double()
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn(p.shape, generator=g, dtype=torch.float64) * 0.5)
    return m


def hidden_batches(seed: int, n: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    g = torch.Generator().manual_seed(seed + 1)
    out = []
    for _ in range(n):
        seq = torch.randint(0, MINI["V"], (MINI["B"], MINI["T"] + 1), generator=g)
        out.append((seq[:, :-1], seq[:, 1:]))
    return out


def run_eval(fn, d: dict) -> list:
    m = hidden_model(d["seed"], dropout=0.5)
    m.train()
    torch.manual_seed(0)  # un bug qui laisse le dropout actif reste reproductible
    val = fn(m, hidden_batches(d["seed"], d["n_batches"]), d["max_batches"])
    return [canon(float(val)), bool(m.training)]


def eval_raw(d: dict) -> float:
    m = hidden_model(d["seed"], dropout=0.5).eval()
    batches = hidden_batches(d["seed"], d["n_batches"])[: d["max_batches"]]
    with torch.no_grad():
        return sum(float(ref_ce(m(x), y)) for x, y in batches) / len(batches)


# ----------------------------------------------------------------------- E5 : planning


def lr_at(step: int, max_lr: float, min_lr: float, warmup: int, total: int) -> float:
    if step < warmup:
        return max_lr * (step + 1) / warmup
    if step >= total:
        return min_lr
    ratio = (step - warmup) / (total - warmup)
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * ratio)) * (max_lr - min_lr)


def lr_answer(d: dict) -> list[float]:
    """lr × 10⁴ aux pas demandés (max_lr et min_lr sont donnés en unités de 1e-4)."""
    return [lr_at(s, d["max_lr"], d["min_lr"], d["warmup"], d["total"]) for s in d["pas"]]


# -------------------------------------------------------------------- E6 : un pas


def run_steps(fn, d: dict, raw: bool = False) -> list:
    m = hidden_model(d["seed"], dropout=0.0)
    opt = torch.optim.SGD(m.parameters(), lr=d["lr"], momentum=0.9)
    losses = []
    for x, y in hidden_batches(d["seed"], d["n_steps"]):
        losses.append(float(fn(m, opt, x, y, d["clip"])))
    with torch.no_grad():
        x, y = hidden_batches(d["seed"] + 7, 1)[0]
        after = float(ref_ce(m(x), y))
    out = losses + [after]
    return out if raw else canon(out)


def ref_train_step(model, opt, x, y, clip):
    opt.zero_grad(set_to_none=True)
    loss = ref_ce(model(x), y)
    loss.backward()
    if clip is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    opt.step()
    return loss.item()


def first_grad_norm(d: dict) -> float:
    m = hidden_model(d["seed"], dropout=0.0)
    x, y = hidden_batches(d["seed"], 1)[0]
    ref_ce(m(x), y).backward()
    return float(torch.sqrt(sum((p.grad**2).sum() for p in m.parameters())))


# ------------------------------------------------------------------- génération


def generate(rng: random.Random) -> list[dict[str, Any]]:
    while True:
        e1 = {
            "logits": [[rng.randint(-3, 3) for _ in range(4)] for _ in range(3)],
            "cibles": [rng.randrange(4) for _ in range(3)],
        }
        loss = hand_loss(e1["logits"], e1["cibles"])
        if far_from_edge(loss) and far_from_edge(math.exp(loss)):
            break
    while True:
        e2 = {"seed": rng.randint(1, 10**6)}
        c = ce_cases(e2["seed"])
        a = c["a"].clone().requires_grad_(True)
        la = ref_ce(a, c["ta"])
        la.backward()
        vals = [float(la.detach()), float(ref_ce(c["b"], c["tb"])), *(a.grad[0, 0] * 6).tolist()]
        if _all_far(vals):
            break
    while True:
        e3 = {"ligne": [rng.randint(-3, 3) for _ in range(4)], "cible": rng.randrange(4), "N": 2}
        if _all_far(hand_grad_row(e3["ligne"], e3["cible"], e3["N"])):
            break
    good = _exec_fn(EVAL_CORRECT, "evaluate")
    while True:
        d4 = {"seed": rng.randint(1, 10**6), "n_batches": 4, "max_batches": 3, **MINI}
        if not _all_far([eval_raw(d4)]):
            continue
        ref = run_eval(good, d4)
        # Chaque bug connu doit changer la réponse sur ces données (pas seulement celui tiré).
        if all(
            safe_call(lambda b=b, d4=d4: run_eval(_exec_fn(b, "evaluate"), d4)) != ref
            for b in (EVAL_CORRECT.replace(o, n, 1) for o, n in EVAL_BUGS)
        ):
            old, new = rng.choice(EVAL_BUGS)
            buggy = EVAL_CORRECT.replace(old, new, 1)
            break
    while True:
        max_lr = rng.choice([3, 6, 10, 20])  # unités de 1e-4
        warmup = rng.choice([30, 70, 90, 150, 300])
        total = warmup + rng.choice([200, 400, 1000, 2000])
        e5 = {
            "max_lr": max_lr,
            "min_lr": round(max_lr * rng.uniform(0.05, 0.2), 4),
            "warmup": warmup,
            "total": total,
            "pas": [
                rng.randrange(0, warmup - 1),
                rng.randrange(warmup + 1, warmup + (total - warmup) // 2),
                rng.randrange(warmup + (total - warmup) // 2 + 1, total - 1),
                total + rng.randint(1, 500),
            ],
        }
        if _all_far(lr_answer(e5)):
            break
    while True:
        d6 = {"seed": rng.randint(1, 10**6), "lr": 0.05, "clip": 0.5, "n_steps": 4, **MINI}
        if first_grad_norm(d6) > 2 * d6["clip"] and _all_far(
            run_steps(ref_train_step, d6, raw=True)
        ):
            break
    anki = rng.sample(range(len(ANKI_POOL)), 4)
    return [
        {
            "id": "E1",
            "type": "calcul",
            "etape": "La perte : -log p(cible)",
            "titre": "Entropie croisée et perplexité à la main",
            "enonce": (
                "Trois positions, vocabulaire de 4 tokens. Pour chaque position, les logits et la "
                "cible. Donne la perte moyenne (entropie croisée, log naturel) et la perplexité, "
                "sous forme floor(1000·x). `E1 = [perte, perplexite]`."
            ),
            "donnees": e1,
            "indices": [
                "Par position : log Σ exp(z) − z_cible.",
                "Soustrais le max de la ligne avant exp : même résultat, nombres plus petits.",
                "Moyenne des trois pertes ; perplexité = exp(perte moyenne).",
            ],
        },
        {
            "id": "E2",
            "type": "code",
            "etape": "Stabilité : log-sum-exp",
            "titre": "cross_entropy stable",
            "enonce": (
                "Dans `exercises/S2-1/porte_s2_1.py`, écris `cross_entropy(logits, targets)` : "
                "logits (..., V), targets (...) entiers -> tenseur scalaire, moyenne de −log p(cible). "
                "La porte l'appelle en float64 sur des logits ordinaires puis sur des logits de "
                "±1000 (exp(1000) déborde), et lit aussi le gradient de la première position."
            ),
            "donnees": e2,
            "indices": [
                "reshape(-1, V) et reshape(-1) d'abord : N lignes.",
                "m = max de chaque ligne ; log Σ exp(z − m) + m.",
                "gather(-1, cibles) pour lire le logit de la bonne réponse ; .mean() à la fin.",
            ],
        },
        {
            "id": "E3",
            "type": "calcul",
            "etape": "Le gradient : softmax − one-hot",
            "titre": "Gradient d'une ligne de logits",
            "enonce": (
                "La perte est la moyenne sur N positions. Pour la ligne de logits donnée et sa cible, "
                "donne dPerte/dz pour chacun des 4 logits, sous forme floor(1000·x). "
                "`E3 = [g0, g1, g2, g3]`."
            ),
            "donnees": e3,
            "indices": [
                "Pour une seule position : softmax(z) − one_hot(cible).",
                "La moyenne sur N positions divise chaque gradient par N.",
                "La somme des 4 composantes vaut 0 : c'est une vérification.",
            ],
        },
        {
            "id": "E4",
            "type": "bug",
            "etape": "Évaluer sans tricher",
            "titre": "evaluate bogue",
            "enonce": (
                "Cette fonction contient exactement un bug. Copie-la dans "
                "`exercises/S2-1/porte_s2_1.py` (mêmes noms ; `import torch` et "
                "`import torch.nn.functional as F`) et corrige-la. La porte l'appelle sur un petit "
                "GPT caché en mode train avec dropout 0,5 (4 batches, max_batches = 3) et compare "
                "la perte et le mode du modèle après l'appel.\n\n```python\n" + buggy + "```"
            ),
            "donnees": {"code_bogue": buggy, **d4},
            "indices": [
                "Pendant l'évaluation, le dropout doit être coupé.",
                "Après l'évaluation, le modèle doit revenir dans le mode où on l'a trouvé.",
                "Compte les batches réellement évalués ; arrête-toi après exactement max_batches.",
            ],
        },
        {
            "id": "E5",
            "type": "calcul",
            "etape": "Le planning du taux d'apprentissage",
            "titre": "Échauffement puis cosinus",
            "enonce": (
                "Échauffement linéaire : lr(s) = max_lr·(s + 1)/warmup pour s < warmup ; puis "
                "cosinus de max_lr à min_lr entre warmup et total ; min_lr au-delà. max_lr et "
                "min_lr sont donnés en unités de 1e-4. Donne lr × 10⁴ aux 4 pas demandés, sous "
                "forme floor(1000·x). `E5 = [l1, l2, l3, l4]`."
            ),
            "donnees": e5,
            "indices": [
                "Pendant l'échauffement, le pas 0 vaut déjà max_lr / warmup.",
                "ratio = (s − warmup) / (total − warmup) ; lr = min + ½(1 + cos(π·ratio))(max − min).",
                "Au-delà de total : min_lr.",
            ],
        },
        {
            "id": "E6",
            "type": "code",
            "etape": "Un pas d'entraînement",
            "titre": "train_step",
            "enonce": (
                "Dans `exercises/S2-1/porte_s2_1.py`, écris `train_step(model, opt, x, y, clip)` : "
                "un pas complet (remise à zéro des gradients, perte, arrière, rognage de la norme "
                "globale à `clip`, mise à jour) ; renvoie la perte (float). La porte enchaîne 4 pas "
                "de SGD avec momentum sur un petit GPT caché, puis mesure la perte sur un batch neuf."
            ),
            "donnees": d6,
            "indices": [
                "Sans opt.zero_grad(), les gradients s'additionnent d'un pas à l'autre.",
                "torch.nn.utils.clip_grad_norm_(model.parameters(), clip) entre backward et step.",
                "Ici, la norme du gradient dépasse clip : sans rognage, les pertes changent.",
            ],
        },
        {
            "id": "E7",
            "type": "expliquer",
            "etape": "Lire les courbes : surapprentissage",
            "titre": "Explication notée",
            "enonce": (
                "Explique au tuteur (10 à 20 lignes) : pourquoi la perte d'un modèle non entraîné "
                "vaut environ ln V et ce que dit la perplexité ; pourquoi on soustrait le max ; "
                "pourquoi évaluer en mode eval et sans gradient ; à quoi servent l'échauffement, le "
                "cosinus et le rognage ; ce que montrent nos courbes train/val sur 72 096 tokens et "
                "ce qu'il faudrait pour réduire l'écart. "
                'Grille /20 : exactitude 8, pourquoi 6, limites 4, clarté 2. Note ≥ 16 -> jeton `E7 = "..."`.'
            ),
            "donnees": {"sel_tuteur": new_salt(), "note_min": 16},
            "indices": [
                "ln 50 257 = 10,82 : la perte d'un modèle qui hésite entre 50 257 tokens à égalité.",
                "CAP-S2-004 : au dernier pas, train 2,36 et val 3,73 ; la val n'a gagné que 0,07 sur les 230 derniers pas.",
                "Plus de données, un modèle plus petit, du dropout, ou s'arrêter plus tôt.",
            ],
        },
        {
            "id": "E8",
            "type": "anki",
            "etape": "Révision J+1",
            "titre": "Cartes Anki J+1",
            "enonce": "Au moins un jour après le début de S2-1, sans notes : `E8 = [r1, r2, r3, r4]`.",
            "donnees": {"cartes": [ANKI_POOL[i][0] for i in anki], "idx": anki},
            "indices": [
                "Révise companions/anki/S2-1.csv.",
                "La réponse attendue est le début du dos de la carte, avant le tiret long.",
                "Les nombres sans guillemets ni espaces, les mots entre guillemets.",
            ],
        },
    ]


SKELETON = '''"""Porte S2-1 : ton code. Lance `uv run python porte.py check S2-1`."""

import torch  # noqa: F401
import torch.nn.functional as F  # noqa: F401


def cross_entropy(logits, targets):
    """E2 : (..., V) et (...) -> scalaire, moyenne de -log p(cible), stable (log-sum-exp)."""
    raise NotImplementedError


def train_step(model, opt, x, y, clip):
    """E6 : zero_grad, perte, backward, clip_grad_norm_, step ; renvoie la perte (float)."""
    raise NotImplementedError


# E4 : colle ici evaluate de l'énoncé, puis corrige le bug.
'''

ANSWERS_TEMPLATE = """# Porte S2-1 : réponses sans code.
# E1 = [0, 0]
# E3 = [0, 0, 0, 0]
# E5 = [0, 0, 0, 0]
# E7 = "jeton-du-tuteur"
# E8 = [0, "", "", ""]
"""


def student_answers(gate: dict[str, Any], student_dir: Path) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    out: dict[str, Any] = {k: None for k in ex}
    code = student_dir / "porte_s2_1.py"
    if code.exists():
        mod = safe_call(lambda: load_student_module(code, "eleve_porte_s2_1"))
        if mod is not None:
            if hasattr(mod, "cross_entropy"):
                out["E2"] = safe_call(lambda: run_ce(mod.cross_entropy, ex["E2"]["donnees"]))
            if hasattr(mod, "evaluate"):
                out["E4"] = safe_call(lambda: run_eval(mod.evaluate, ex["E4"]["donnees"]))
            if hasattr(mod, "train_step"):
                out["E6"] = safe_call(lambda: run_steps(mod.train_step, ex["E6"]["donnees"]))
    toml_path = student_dir / "reponses.toml"
    if toml_path.exists():
        data = safe_call(lambda: tomllib.loads(toml_path.read_text(encoding="utf-8"))) or {}
        for k in ("E1", "E3", "E5", "E7", "E8"):
            if k in data:
                out[k] = data[k]
    return out
