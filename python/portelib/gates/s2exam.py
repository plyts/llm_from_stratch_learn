"""Porte de l'examen S2 (S2-EXAM) : synthèse de S2-1 à S2-6. Sa clé ouvre S3-1.

Aucune notion nouvelle : perte, perplexité et planning à la main, décodage à la main, conversion des
poids publiés, mesures d'un classifieur, perte avec ignore_index, un pas d'optimiseur avec
accumulation de micro-lots, oral, révision J+7. Réponses entières quand c'est possible ; sorties
réelles comparées par floor(1000·x), tirages gardés loin des bords (marge 0,02) ; chaque bug connu
doit changer la réponse sur les données tirées (leçon d'ERR-0014). Aucun exercice ne demande les
vrais poids ni un GPU.
"""

from __future__ import annotations

import math
import random
import tomllib
from pathlib import Path
from typing import Any

import torch

from ..core import far_from_edge, floor_milli, load_student_module, new_salt, safe_call
from . import s2_1, s2_2, s2_3, s2_4, s2_5, s2_6

TITRE = "Examen S2 : entraîner, décoder, charger, affiner GPT-2"

# Révision J+7 : cartes des six paquets S2 (questions en double retirées).
ANKI_POOL: list[tuple[str, Any]] = []
for _m in (s2_1, s2_2, s2_3, s2_4, s2_5, s2_6):
    for _q, _a in _m.ANKI_POOL:
        if _q not in {q for q, _ in ANKI_POOL}:
            ANKI_POOL.append((_q, _a))

PAD = 50256  # token de remplissage de GPT-2 (= fin de texte)

ACCUM_CORRECT = """def train_step_accum(model, opt, micro_batches, clip):
    opt.zero_grad(set_to_none=True)
    n = len(micro_batches)
    total = 0.0
    for x, y in micro_batches:
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten()) / n
        loss.backward()
        total += loss.item()
    if clip is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    opt.step()
    return total
"""

ACCUM_BUGS = [
    # zero_grad dans la boucle : seul le dernier micro-lot compte
    (
        "    opt.zero_grad(set_to_none=True)\n    n = len(micro_batches)\n    total = 0.0\n"
        "    for x, y in micro_batches:\n",
        "    n = len(micro_batches)\n    total = 0.0\n    for x, y in micro_batches:\n"
        "        opt.zero_grad(set_to_none=True)\n",
    ),
    # zero_grad oublié : les gradients du pas précédent s'ajoutent
    ("    opt.zero_grad(set_to_none=True)\n", ""),
    # pas de division par n : gradient et perte n fois trop grands
    ("y.flatten()) / n\n", "y.flatten())\n"),
    # un pas d'optimiseur par micro-lot
    (
        "        total += loss.item()\n    if clip is not None:\n"
        "        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)\n    opt.step()\n",
        "        total += loss.item()\n        opt.step()\n    if clip is not None:\n"
        "        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)\n",
    ),
    # rognage d'un gradient partiel, dans la boucle
    (
        "        total += loss.item()\n    if clip is not None:\n"
        "        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)\n",
        "        total += loss.item()\n        if clip is not None:\n"
        "            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)\n",
    ),
    # renvoie la part du dernier micro-lot, pas la perte du pas
    ("    return total\n", "    return loss.item()\n"),
]


def _exec_fn(src: str, name: str):
    ns: dict[str, Any] = {"torch": torch}
    exec(compile(src, f"<{name}>", "exec"), ns)  # noqa: S102 - code généré par nous
    return ns[name]


# ------------------------------------------------------------------ E1, E2, E4 : à la main


def loss_lr_answer(d: dict) -> list[float]:
    """[perte moyenne, perplexité, lr × 10⁴ aux trois pas] (valeurs réelles, avant floor)."""
    loss = s2_1.hand_loss(d["logits"], d["cibles"])
    return [loss, math.exp(loss), *s2_1.lr_answer(d["planning"])]


def decode_answer(d: dict) -> list:
    """[[probabilités après température puis top-k], [ids gardés par top-p après température]]."""
    z = [v / d["T"] for v in d["logits"]]
    probs = s2_2.hand_top_k(z, d["k"])
    mask = s2_2.ref_top_p_mask(torch.tensor([z], dtype=torch.float64), d["p"])[0]
    return [probs, [i for i, keep in enumerate(mask) if keep]]


def classif_answer(d: dict) -> list[float]:
    """[VP, FP, FN, VN, précision, rappel, F1, indices du dernier token réel de chaque ligne]."""
    r = s2_4.threshold_scores(d["p_spam"], d["y"], d["seuil"])[:7]
    last = [max(j for j, t in enumerate(row) if t != PAD) for row in d["ids"]]
    return [*r, *last]


# ------------------------------------------------------------------ E6 : accumulation


def _raw_accum(fn, d: dict) -> list[float]:
    """Deux entraînements du mini-GPT caché de S2-1 : avec rognage, puis sans (clip = None).

    Pour chacun : la perte renvoyée à chaque pas, puis la perte sur un lot tenu à part.
    """
    out = []
    n = d["n_micro"]
    for clip in (d["clip"], None):
        m = s2_1.hidden_model(d["seed"], dropout=0.0)
        opt = torch.optim.SGD(m.parameters(), lr=d["lr"], momentum=0.9)
        lots = s2_1.hidden_batches(d["seed"], d["n_steps"] * n)
        for s in range(d["n_steps"]):
            out.append(float(fn(m, opt, lots[s * n : (s + 1) * n], clip)))
        with torch.no_grad():
            x, y = s2_1.hidden_batches(d["seed"] + 7, 1)[0]
            out.append(float(s2_1.ref_ce(m(x), y)))
    return out


def run_accum(fn, d: dict) -> list[int]:
    return [floor_milli(v) for v in _raw_accum(fn, d)]


def first_accum_norm(seed: int, n: int) -> float:
    """Norme du gradient moyen du premier pas (n micro-lots), avant rognage."""
    m = s2_1.hidden_model(seed, dropout=0.0)
    for x, y in s2_1.hidden_batches(seed, n):
        (s2_1.ref_ce(m(x), y) / n).backward()
    return float(torch.sqrt(sum((p.grad**2).sum() for p in m.parameters())))


# ------------------------------------------------------------------- génération


def _gen_e1(rng: random.Random) -> dict:
    while True:
        max_lr = rng.choice([3, 6, 10, 20])  # unités de 1e-4
        warmup = rng.choice([30, 70, 90, 150, 300])
        total = warmup + rng.choice([200, 400, 1000, 2000])
        d = {
            "logits": [[rng.randint(-3, 3) for _ in range(4)] for _ in range(3)],
            "cibles": [rng.randrange(4) for _ in range(3)],
            "planning": {
                "max_lr": max_lr,
                "min_lr": round(max_lr * rng.uniform(0.05, 0.2), 4),
                "warmup": warmup,
                "total": total,
                "pas": [
                    rng.randrange(0, warmup - 1),
                    rng.randrange(warmup + 1, total - 1),
                    total + rng.randint(1, 500),
                ],
            },
        }
        if all(math.isfinite(v) and far_from_edge(v) for v in loss_lr_answer(d)):
            return d


def _gen_e2(rng: random.Random) -> dict:
    while True:
        d = {
            "logits": rng.sample(range(-4, 5), 6),
            "T": rng.choice([0.5, 2.0]),
            "k": rng.choice([2, 3]),
            "p": rng.choice([0.5, 0.8]),
        }
        z = torch.tensor([[v / d["T"] for v in d["logits"]]], dtype=torch.float64)
        probs, kept = decode_answer(d)
        if s2_2._far_nonzero(probs) and s2_2.top_p_margin(z, d["p"]) > 0.02 and len(kept) > 1:
            return d


def _gen_e4(rng: random.Random) -> dict:
    while True:
        n = rng.choice([11, 13])
        y = [int(rng.random() < 0.4) for _ in range(n)]
        p = [round(rng.uniform(0.05, 0.95) if t else rng.uniform(0.01, 0.7), 2) for t in y]
        s = rng.choice([0.3, 0.4, 0.5, 0.6, 0.7])
        r = s2_4.threshold_scores(p, y, s)
        if (
            0 < sum(y) < n
            and r[0] > 0
            and r[1] > 0
            and r[2] > 0
            and all(abs(v - s) >= 0.01 for v in p)  # aucun score pile sur le seuil
            and all(far_from_edge(v) for v in r[4:7])
        ):
            break
    T = rng.randint(6, 8)
    lens = rng.sample(range(2, T + 1), 3)
    ids = [[rng.randrange(1000, 40000) for _ in range(L)] + [PAD] * (T - L) for L in lens]
    return {"p_spam": p, "y": y, "seuil": s, "ids": ids}


def _gen_e3(rng: random.Random) -> dict:
    convert_bugs = s2_3._convert_bugs()
    while True:
        d3 = {
            "seed": rng.randint(1, 10**6),
            "prefix": rng.choice(["", "transformer."]),
            "lm_head": rng.random() < 0.5,
            "idx": [
                [rng.randrange(s2_3.MINI["V"]) for _ in range(s2_3.MINI["ctx"])] for _ in range(2)
            ],
        }
        m = s2_3.mini_model()
        m.load_state_dict(s2_3.ref_convert(s2_3.hf_state(d3["seed"], d3["prefix"], d3["lm_head"])))
        if not s2_3._far_nonzero(s2_3._raw_last(m, d3["idx"])):
            continue
        ref = s2_3.run_convert(s2_3.ref_convert, d3)
        if all(safe_call(lambda f=f, d3=d3: s2_3.run_convert(f, d3)) != ref for f in convert_bugs):
            return d3


def _gen_e5(rng: random.Random) -> dict:
    ce_bugs = s2_5._ce_bugs()
    while True:
        B, T, V = rng.randint(2, 3), rng.randint(3, 5), rng.randint(5, 9)
        cibles = [[rng.randrange(V) for _ in range(T)] for _ in range(B)]
        cibles[0][0] = -100  # au moins une position ignorée, une ligne terminée par du remplissage
        for row in cibles:
            for j in range(T):
                if rng.random() < 0.3:
                    row[j] = -100
        cibles[-1][-1] = -100
        d5 = {"seed": rng.randint(1, 10**6), "B": B, "T": T, "V": V, "cibles": cibles}
        if not s2_5._safe(s2_5._raw_ce(s2_5.ref_cross_entropy, d5)):
            continue
        ref = s2_5.run_ce(s2_5.ref_cross_entropy, d5)
        if all(safe_call(lambda f=f, d5=d5: s2_5.run_ce(f, d5)) != ref for f in ce_bugs):
            return d5


def _gen_e6(rng: random.Random) -> tuple[dict, str]:
    good = _exec_fn(ACCUM_CORRECT, "train_step_accum")
    while True:
        seed = rng.randint(1, 10**6)
        n = rng.choice([2, 3])
        d6 = {"seed": seed, "lr": 0.05, "n_steps": 3, "n_micro": n, **s2_1.MINI}
        d6["clip"] = round(0.5 * first_accum_norm(seed, n), 4)  # le rognage agit au premier pas
        raw = _raw_accum(good, d6)
        if not all(math.isfinite(v) and far_from_edge(v) for v in raw):
            continue
        ref = [floor_milli(v) for v in raw]
        # Chaque bug connu doit changer la réponse sur ces données (pas seulement celui tiré).
        if all(
            safe_call(lambda b=b, d6=d6: run_accum(_exec_fn(b, "train_step_accum"), d6)) != ref
            for b in (ACCUM_CORRECT.replace(o, nw, 1) for o, nw in ACCUM_BUGS)
        ):
            old, new = rng.choice(ACCUM_BUGS)
            return d6, ACCUM_CORRECT.replace(old, new, 1)


def generate(rng: random.Random) -> list[dict[str, Any]]:
    e1 = _gen_e1(rng)
    e2 = _gen_e2(rng)
    d3 = _gen_e3(rng)
    e4 = _gen_e4(rng)
    d5 = _gen_e5(rng)
    d6, buggy = _gen_e6(rng)
    anki = rng.sample(range(len(ANKI_POOL)), 4)
    return [
        {
            "id": "E1",
            "type": "calcul",
            "etape": "Partie 1 : perte, perplexité, taux d'apprentissage",
            "titre": "Perte, perplexité et planning à la main",
            "enonce": (
                "Trois positions, vocabulaire de 4 tokens : donne la perte moyenne (entropie croisée, "
                "log naturel) et la perplexité. Puis, pour le planning donné (échauffement linéaire "
                "lr = max_lr × (pas + 1) / warmup, puis cosinus de max_lr à min_lr jusqu'à total, "
                "min_lr ensuite ; max_lr et min_lr en unités de 1e-4), le taux aux trois pas demandés, "
                "en unités de 1e-4. Tout en floor(1000·x). "
                "`E1 = [perte, perplexite, lr1, lr2, lr3]`."
            ),
            "donnees": e1,
            "indices": [
                "Par position : log Σ exp(z) − z_cible ; perplexité = exp(perte moyenne).",
                "Pendant le cosinus : ratio = (pas − warmup) / (total − warmup).",
                "lr = min + ½ (1 + cos(π · ratio)) (max − min) ; après total, lr = min_lr.",
            ],
        },
        {
            "id": "E2",
            "type": "calcul",
            "etape": "Partie 2 : décodage",
            "titre": "Température, top-k et top-p à la main",
            "enonce": (
                "Six logits (ids 0 à 5). Divise-les par la température T. (a) Garde les k plus grands, "
                "softmax sur eux, 0 pour les autres : les 6 probabilités en floor(1000·x). (b) Sans "
                "top-k, sur la distribution après température : les ids gardés par top-p (par "
                "probabilité décroissante, un token est gardé si la masse cumulée AVANT lui est < p), "
                "en ordre croissant. `E2 = [[p0, p1, p2, p3, p4, p5], [ids…]]`."
            ),
            "donnees": e2,
            "indices": [
                "T < 1 rend la distribution plus pointue, T > 1 plus plate ; l'ordre des tokens ne change pas.",
                "(a) Le softmax ne porte que sur les k logits gardés : leurs probabilités font 1.",
                "(b) Le token le plus probable est toujours gardé ; celui qui franchit p aussi.",
            ],
        },
        {
            "id": "E3",
            "type": "code",
            "etape": "Partie 3 : poids publiés",
            "titre": "convert_hf",
            "enonce": (
                "Dans `exercises/S2-EXAM/porte_s2exam.py`, écris `convert_hf(sd)` : un dict au format "
                "du fichier publié -> un dict pour notre GPTModel. Retire un préfixe « transformer. », "
                "ignore les masques h.i.attn.bias (et h.i.attn.masked_bias) et un lm_head.weight "
                "éventuel, transpose les quatre poids Conv1D de chaque bloc, pose lm_head.weight = "
                "wte.weight. La porte charge ton dict (strict) dans un mini-GPT caché (V = 11, "
                "ctx = 6, C = 8, 2 blocs) et compare les logits de la dernière position."
            ),
            "donnees": d3,
            "indices": [
                "h.0.attn.c_attn.bias est un paramètre : ne l'enlève pas avec les masques.",
                "Les quatre poids à transposer finissent par attn.c_attn.weight, attn.c_proj.weight, mlp.c_fc.weight, mlp.c_proj.weight.",
                "attn.c_proj.weight est carré : l'oublier ne lève aucune erreur.",
            ],
        },
        {
            "id": "E4",
            "type": "calcul",
            "etape": "Partie 4 : classification",
            "titre": "Lire le bon token, mesurer au seuil",
            "enonce": (
                "(a) Pour des scores p_spam, des étiquettes y (1 = spam) et un seuil s (spam si "
                "p ≥ s) : VP, FP, FN, VN, puis précision, rappel et F1 du spam en floor(1000·x). "
                f"(b) Trois lignes d'ids complétées à droite avec {PAD} : pour chaque ligne, l'indice "
                "(à partir de 0) de la position que lit la tête de classification. "
                "`E4 = [VP, FP, FN, VN, precision, rappel, f1, i1, i2, i3]`."
            ),
            "donnees": e4,
            "indices": [
                "Précision = VP / (VP + FP) ; rappel = VP / (VP + FN) ; F1 = 2PR / (P + R).",
                "Avec l'attention causale, seule la dernière position a vu tout le message.",
                f"La dernière position du tenseur est souvent un {PAD} : lis le dernier token réel.",
            ],
        },
        {
            "id": "E5",
            "type": "code",
            "etape": "Partie 5 : instructions",
            "titre": "cross_entropy avec ignore_index",
            "enonce": (
                "Dans `exercises/S2-EXAM/porte_s2exam.py`, écris `cross_entropy(logits, targets, "
                "ignore_index=-100)` : logits (B, T, V), targets (B, T) -> moyenne de -log p(cible) "
                "sur les seules positions où targets != ignore_index (ValueError s'il n'y en a "
                "aucune). La porte l'appelle avec ignore_index = -1, rétropropage et compare la "
                "perte et la norme |gradient|₁ de chaque position ; puis elle l'appelle sans "
                "ignore_index sur des cibles marquées -100."
            ),
            "donnees": d5,
            "indices": [
                "Aplatis : (B·T, V) et (B·T,), puis un masque booléen keep = targets != ignore_index.",
                "La moyenne divise par le nombre de positions gardées, pas par B·T.",
                "Une position ignorée ne doit recevoir aucun gradient : retire-la avant le calcul.",
            ],
        },
        {
            "id": "E6",
            "type": "bug",
            "etape": "Partie 6 : entraîner sur GPU distant",
            "titre": "train_step_accum bogue",
            "enonce": (
                "Un pas d'optimiseur avec accumulation : n micro-lots, la perte de chacun divisée par "
                "n, gradients additionnés, rognage (si clip n'est pas None) une fois les n "
                "micro-lots passés, un seul opt.step(), et la perte moyenne du pas renvoyée. Cette "
                "fonction contient exactement un bug. Copie-la dans "
                "`exercises/S2-EXAM/porte_s2exam.py` (même nom) et corrige-la. La porte entraîne "
                "un mini-GPT caché 3 pas avec rognage puis 3 pas sans, et compare les pertes "
                "renvoyées et la perte finale.\n\n```python\n" + buggy + "```"
            ),
            "donnees": {"code_bogue": buggy, **d6},
            "indices": [
                "Un pas = n micro-lots : remise à zéro avant le premier, opt.step() après le dernier.",
                "Les gradients s'additionnent d'un backward à l'autre : la division par n en fait une moyenne.",
                "Le rognage porte sur le gradient complet du pas, et la valeur renvoyée sur tout le pas.",
            ],
        },
        {
            "id": "E7",
            "type": "expliquer",
            "etape": "Partie 7 : oral de synthèse",
            "titre": "Oral de synthèse",
            "enonce": (
                "Explique au tuteur (15 à 25 lignes), sans notes, comment on passe d'un GPT-2 aux "
                "poids aléatoires à un modèle qui classe des SMS et suit une consigne : perte et "
                "perplexité, planning et rognage, décodage, poids publiés (Conv1D, tête liée), "
                "fine-tuning de classification (dernier token réel), fine-tuning d'instructions "
                "(-100), entraînement sur GPU distant (accumulation, points de reprise), chiffres "
                "de tes captures et limites. Grille /20 : exactitude 8, liens entre modules 6, "
                'limites 4, clarté 2. Note ≥ 16 -> jeton `E7 = "..."`.'
            ),
            "donnees": {"sel_tuteur": new_salt(), "note_min": 16},
            "indices": [
                "Suis un seul modèle de bout en bout et relie chaque étape au module qui l'a construite (S2-1 à S2-6).",
                "Chiffres mesurés : perte initiale 10,6683 < ln V (CAP-S2-003) ; F1 test 0,9407 (CAP-S2-015).",
                "Limites : une seule graine en S2-5 (0,425 contre 0,344 n'est pas établi) ; étapes GPU à exécuter par toi.",
            ],
        },
        {
            "id": "E8",
            "type": "anki",
            "etape": "Révision J+7",
            "titre": "Cartes Anki J+7",
            "enonce": "Au moins 7 jours après le début de S2-1, sans notes : `E8 = [r1, r2, r3, r4]`.",
            "donnees": {"cartes": [ANKI_POOL[i][0] for i in anki], "idx": anki},
            "indices": [
                "Révise les paquets companions/anki/S2-1.csv à S2-6.csv.",
                "La réponse attendue est le début du dos de la carte, avant le tiret long.",
                "Les nombres sans guillemets ni espaces, les mots entre guillemets.",
            ],
        },
    ]


SKELETON = '''"""Examen S2 : ton code. Lance `uv run python porte.py check S2-EXAM`."""

import torch  # noqa: F401


def convert_hf(sd):
    """E3 : dict au format du fichier publié -> dict pour notre GPTModel."""
    raise NotImplementedError


def cross_entropy(logits, targets, ignore_index=-100):
    """E5 : moyenne de -log p(cible) sur les positions où targets != ignore_index."""
    raise NotImplementedError


# E6 : colle ici train_step_accum de l'énoncé, puis corrige le bug.
'''

ANSWERS_TEMPLATE = """# Examen S2 : réponses sans code.
# E1 = [0, 0, 0, 0, 0]
# E2 = [[0, 0, 0, 0, 0, 0], [0]]
# E4 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
# E7 = "jeton-du-tuteur"
# E8 = [0, 0, "", ""]
"""


def student_answers(gate: dict[str, Any], student_dir: Path) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    out: dict[str, Any] = {k: None for k in ex}
    code = student_dir / "porte_s2exam.py"
    if code.exists():
        mod = safe_call(lambda: load_student_module(code, "eleve_porte_s2exam"))
        if mod is not None:
            if hasattr(mod, "convert_hf"):
                out["E3"] = safe_call(lambda: s2_3.run_convert(mod.convert_hf, ex["E3"]["donnees"]))
            if hasattr(mod, "cross_entropy"):
                out["E5"] = safe_call(lambda: s2_5.run_ce(mod.cross_entropy, ex["E5"]["donnees"]))
            if hasattr(mod, "train_step_accum"):
                out["E6"] = safe_call(lambda: run_accum(mod.train_step_accum, ex["E6"]["donnees"]))
    toml_path = student_dir / "reponses.toml"
    if toml_path.exists():
        data = safe_call(lambda: tomllib.loads(toml_path.read_text(encoding="utf-8"))) or {}
        for k in ("E1", "E2", "E4", "E7", "E8"):
            if k in data:
                out[k] = data[k]
    return out
