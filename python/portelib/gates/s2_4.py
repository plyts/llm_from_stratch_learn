"""Porte du bloc S2-4 (fine-tuning de classification). Sa clé ouvre S2-5.

Réponses entières quand c'est possible ; sorties réelles comparées par floor(1000·x), tirages
gardés seulement loin des bords (marge 0,02) ; chaque bug connu doit changer la réponse sur les
données tirées (leçon d'ERR-0014). Aucun exercice ne demande les vrais poids ni le jeu SMS.
"""

from __future__ import annotations

import math
import random
import tomllib
from pathlib import Path
from typing import Any

import torch

from ..core import far_from_edge, floor_milli, load_student_module, new_salt, safe_call

TITRE = "S2-4 Fine-tuning de classification : GPT-2 détecte le spam"

ANKI_POOL = [
    ("SMS dans le jeu SMS Spam Collection brut ?", 5574),
    ("SMS distincts après dédoublonnage ?", 5171),
    ("Spam distincts après dédoublonnage ?", 653),
    ("Paramètres de la tête de classification à 2 classes sur GPT-2 124M ?", 1538),
    ("Paramètres entraînables avec le dernier bloc, ln_f et la tête (2 classes) ?", 7090946),
    ("Token de remplissage utilisé pour GPT-2 (id) ?", 50256),
    ("Position lue pour un message de n tokens complété à droite ? (écris n-1)", "n-1"),
    ("Exactitude de « toujours ham » sur notre test, en % arrondi à l'unité ?", 87),
]

MINI = {"V": 11, "ctx": 8, "C": 8, "h": 2, "L": 2}
PAD = MINI["V"] - 1  # token de remplissage du mini-modèle
FRACS = [(0.7, 0.1, 0.2), (0.8, 0.1, 0.1), (0.6, 0.2, 0.2)]


def _safe(vals: list[float]) -> bool:
    """0 et 1 exacts sont sûrs (divisions exactes) ; sinon floor(1000 x) doit être loin d'un bord."""
    return all(v in (0.0, 1.0) or (math.isfinite(v) and far_from_edge(v)) for v in vals)


def _exec_fn(src: str, name: str):
    ns: dict[str, Any] = {"torch": torch}
    exec(compile(src, f"<{name}>", "exec"), ns)  # noqa: S102 - code généré par nous
    return ns[name]


# ------------------------------------------------------------------ E1 : données


def dedupe_counts(rows: list[list]) -> list[int]:
    """[distincts gardés, spam gardés, lignes retirées] ; un texte à deux étiquettes est retiré."""
    labels: dict[str, set[int]] = {}
    for y, t in rows:
        labels.setdefault(t, set()).add(y)
    kept = {t: next(iter(s)) for t, s in labels.items() if len(s) == 1}
    return [len(kept), sum(kept.values()), len(rows) - len(kept)]


def split_counts(n_ham: int, n_spam: int, fracs: list[float]) -> list[int]:
    """Découpe stratifiée : par classe, coupures à round(n·f0) et round(n·(f0+f1))."""
    out = [0, 0, 0]
    for n in (n_ham, n_spam):
        a, b = round(n * fracs[0]), round(n * (fracs[0] + fracs[1]))
        out[0] += a
        out[1] += b - a
        out[2] += n - b
    return out


# ------------------------------------------------------------------ E2 : remplissage


def pad_right(seqs: list[list[int]], max_len: int, pad_id: int) -> list:
    """[ids (lignes complétées à droite jusqu'à la plus longue, ≤ max_len), longueurs]."""
    cut = [s[:max_len] for s in seqs]
    T = max(len(s) for s in cut)
    return [[s + [pad_id] * (T - len(s)) for s in cut], [len(s) for s in cut]]


# ------------------------------------------------------------------ E3 : tête et gel


def head_counts(V: int, ctx: int, C: int, L: int, n_blocks: int, K: int) -> list[int]:
    """[tête, entraînables, total, gelés] après remplacement de lm_head (V, C) par (K, C) + biais."""
    block = 12 * C * C + 13 * C
    head = K * C + K
    trainable = n_blocks * block + 2 * C + head
    total = V * C + ctx * C + L * block + 2 * C + head  # wte reste (ses V·C ne sont plus partagés)
    return [head, trainable, total, total - trainable]


# ------------------------------------------------------------------ E4, E5 : modèle caché


def mini_classifier(seed: int, K: int):
    """Mini-GPT (V = 11, ctx = 8, C = 8, 2 blocs) à poids tirés (échelle 0,3), tête (K, C) + biais."""
    from s1.s1_6_gpt import GPTConfig, GPTModel

    cfg = GPTConfig(
        vocab_size=MINI["V"],
        context_length=MINI["ctx"],
        d_model=MINI["C"],
        n_heads=MINI["h"],
        n_layers=MINI["L"],
        dropout=0.0,
    )
    m = GPTModel(cfg)
    m.lm_head = torch.nn.Linear(MINI["C"], K, bias=True)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in m.named_parameters():
            z = torch.randn(p.shape, generator=g) * 0.3
            if name.endswith(("ln_1.weight", "ln_2.weight", "ln_f.weight")):
                z = 1 + z  # gains des LayerNorm autour de 1
            elif name.startswith(("wte", "wpe", "lm_head")):
                z = z * 1.6  # sorties assez écartées pour que chaque bug se voie
            p.copy_(z)
    return m.eval()


def ref_class_logits(model, ids, lengths):
    return model(ids)[torch.arange(ids.shape[0]), lengths - 1]


def _raw_class(fn, d: dict) -> list[float]:
    m = mini_classifier(d["seed"], d["K"])
    with torch.no_grad():
        out = fn(m, torch.tensor(d["ids"]), torch.tensor(d["lengths"]))
    return [float(v) for v in out.reshape(-1)]


def run_class(fn, d: dict) -> list[int]:
    return [floor_milli(v) for v in _raw_class(fn, d)]


def _class_bugs() -> list:
    def last_pos(model, ids, lengths):
        return model(ids)[:, -1]

    def first_pos(model, ids, lengths):
        return model(ids)[:, 0]

    def no_minus_one(model, ids, lengths):
        return model(ids)[torch.arange(ids.shape[0]), lengths.clamp(max=ids.shape[1] - 1)]

    def mean_all(model, ids, lengths):
        return model(ids).mean(dim=1)

    return [last_pos, first_pos, no_minus_one, mean_all]


TRAIN_CORRECT = """def train_epoch(model, batches, opt):
    model.train()
    total = 0.0
    for ids, lengths, y in batches:
        logits = model(ids)[torch.arange(len(y)), lengths - 1]
        loss = torch.nn.functional.cross_entropy(logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item()
    return total / len(batches)
"""

TRAIN_BUGS = [
    ("        opt.zero_grad()\n", ""),  # les gradients s'accumulent d'un lot à l'autre
    (
        "        loss.backward()\n        opt.step()\n",
        "        opt.step()\n        loss.backward()\n",
    ),  # chaque pas applique le gradient du lot précédent
    (
        "        logits = model(ids)[torch.arange(len(y)), lengths - 1]\n",
        "        logits = model(ids)[:, -1]\n",
    ),  # lit un token de remplissage
    ("    return total / len(batches)\n", "    return loss.item()\n"),  # perte du dernier lot
]


def _batches(d: dict) -> list:
    return [
        (torch.tensor(b["ids"]), torch.tensor(b["lengths"]), torch.tensor(b["y"]))
        for b in d["lots"]
    ]


def _raw_train(fn, d: dict) -> list[float]:
    m = mini_classifier(d["seed"], 2)
    for p in m.parameters():
        p.requires_grad_(False)
    for mod in (m.h[-1], m.ln_f, m.lm_head):
        for p in mod.parameters():
            p.requires_grad_(True)
    opt = torch.optim.AdamW(
        [p for p in m.parameters() if p.requires_grad], lr=d["lr"], weight_decay=0.0
    )
    losses = [float(fn(m, _batches(d), opt)) for _ in range(2)]  # deux époques
    m.eval()
    probe = d["sonde"]
    with torch.no_grad():
        z = ref_class_logits(m, torch.tensor(probe["ids"]), torch.tensor(probe["lengths"]))
    return losses + [float(v) for v in z.reshape(-1)]


def run_train(fn, d: dict) -> list[int]:
    return [floor_milli(v) for v in _raw_train(fn, d)]


# ------------------------------------------------------------------ E6 : mesures


def threshold_scores(p: list[float], y: list[int], s: float) -> list:
    """[VP, FP, FN, VN, précision, rappel, F1, exactitude de « toujours ham »] au seuil s."""
    pred = [int(v >= s) for v in p]
    tp = sum(a == 1 and b == 1 for a, b in zip(pred, y, strict=True))
    fp = sum(a == 1 and b == 0 for a, b in zip(pred, y, strict=True))
    fn = sum(a == 0 and b == 1 for a, b in zip(pred, y, strict=True))
    tn = len(y) - tp - fp - fn
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return [tp, fp, fn, tn, prec, rec, f1, (tn + fp) / len(y)]


# ------------------------------------------------------------------- génération


def _rows_e1(rng: random.Random) -> list[list]:
    n = rng.randint(9, 12)
    base = [[int(rng.random() < 0.35), f"sms{i:02d}"] for i in range(n)]
    rows = [list(r) for r in base]
    for r in rng.sample(base, rng.randint(2, 4)):  # doublons exacts
        rows.append(list(r))
    for r in rng.sample(base, rng.randint(1, 2)):  # même texte, autre étiquette
        rows.append([1 - r[0], r[1]])
    rng.shuffle(rows)
    return rows


def _seqs(rng: random.Random, n: int, lo: int, hi: int) -> list[list[int]]:
    return [[rng.randint(0, 9) for _ in range(rng.randint(lo, hi))] for _ in range(n)]


def _class_data(rng: random.Random) -> dict:
    T = rng.randint(5, MINI["ctx"])
    lengths = [T, 1, rng.randint(2, T - 1), rng.randint(2, T - 1)]
    rng.shuffle(lengths)
    ids = [[rng.randint(0, PAD - 1) for _ in range(n)] + [PAD] * (T - n) for n in lengths]
    return {"ids": ids, "lengths": lengths}


def generate(rng: random.Random) -> list[dict[str, Any]]:
    while True:
        rows = _rows_e1(rng)
        fr = list(rng.choice(FRACS))
        n_ham, n_spam = rng.randint(300, 5000), rng.randint(40, 800)
        cuts = [n * f for n in (n_ham, n_spam) for f in (fr[0], fr[0] + fr[1])]
        if all(abs(x - math.floor(x) - 0.5) > 0.05 for x in cuts):  # pas d'arrondi au milieu
            break
    e1 = {"lignes": rows, "n_ham": n_ham, "n_spam": n_spam, "fracs": fr}

    max_len = rng.randint(4, 6)
    a = _seqs(rng, 3, 1, max_len - 1)  # lot A : rien de tronqué, T < max_len
    b = _seqs(rng, 3, 1, max_len - 1)
    b[rng.randrange(3)] = [rng.randint(0, 9) for _ in range(max_len + rng.randint(1, 3))]
    e2 = {"lot_A": a, "lot_B": b, "max_len": max_len, "pad_id": 50256}

    L = rng.randint(2, 8)
    e3 = {
        "V": rng.randint(1000, 60000),
        "ctx": rng.choice([128, 256, 512, 1024]),
        "C": rng.choice([64, 96, 128, 192, 256]),
        "L": L,
        "n_blocs": rng.randint(0, L),
        "K": rng.randint(2, 5),
    }

    bugs = _class_bugs()
    while True:
        d4 = {"seed": rng.randint(1, 10**6), "K": rng.choice([2, 3]), **_class_data(rng)}
        if not _safe(_raw_class(ref_class_logits, d4)):
            continue
        ref = run_class(ref_class_logits, d4)
        if all(safe_call(lambda f=f, d4=d4: run_class(f, d4)) != ref for f in bugs):
            break

    good = _exec_fn(TRAIN_CORRECT, "train_epoch")
    while True:
        d5 = {
            "seed": rng.randint(1, 10**6),
            "lr": rng.choice([0.01, 0.02, 0.05]),
            "lots": [
                {**_class_data(rng), "y": [rng.randint(0, 1) for _ in range(4)]} for _ in range(3)
            ],
            "sonde": _class_data(rng),
        }
        if not _safe(_raw_train(good, d5)):
            continue
        ref = run_train(good, d5)
        if all(
            safe_call(lambda s=s, d5=d5: run_train(_exec_fn(s, "train_epoch"), d5)) != ref
            for s in (TRAIN_CORRECT.replace(o, n, 1) for o, n in TRAIN_BUGS)
        ):
            old, new = rng.choice(TRAIN_BUGS)
            buggy = TRAIN_CORRECT.replace(old, new, 1)
            break

    while True:
        n = rng.choice([17, 19, 23])
        y = [int(rng.random() < 0.35) for _ in range(n)]
        p = [round(rng.uniform(0.05, 0.95) if t else rng.uniform(0.01, 0.7), 2) for t in y]
        s = rng.choice([0.3, 0.4, 0.5, 0.6, 0.7])
        r = threshold_scores(p, y, s)
        if (
            0 < sum(y) < n
            and r[0] > 0
            and r[1] > 0
            and r[2] > 0
            and all(abs(v - s) >= 0.01 for v in p)  # aucun score pile sur le seuil
            and _safe(r[4:])
        ):
            break
    e6 = {"p_spam": p, "y": y, "seuil": s}
    anki = rng.sample(range(len(ANKI_POOL)), 4)
    return [
        {
            "id": "E1",
            "type": "calcul",
            "etape": "Dédoublonner et découper sans fuite",
            "titre": "Doublons, conflits et découpe stratifiée",
            "enonce": (
                "`lignes` : des SMS [étiquette, texte] (0 = ham, 1 = spam). Dédoublonne comme "
                "`dedupe` : un texte gardé une fois ; un texte vu avec deux étiquettes est retiré "
                "entièrement. Donne le nombre de textes gardés, de spam gardés, de lignes retirées. "
                "Puis, pour un autre corpus déjà dédoublonné de n_ham ham et n_spam spam, découpe "
                "chaque classe à round(n·f0) et round(n·(f0 + f1)) et donne les tailles train, val, "
                "test. `E1 = [gardes, spam_gardes, retirees, train, val, test]`."
            ),
            "donnees": e1,
            "indices": [
                "Compte d'abord les textes distincts, puis retire ceux qui ont deux étiquettes.",
                "Lignes retirées = lignes de départ − textes gardés.",
                "Découpe chaque classe séparément, puis additionne ham et spam.",
            ],
        },
        {
            "id": "E2",
            "type": "calcul",
            "etape": "Compléter à droite",
            "titre": "Deux lots de tokens",
            "enonce": (
                "Pour chaque lot (A puis B) : tronque chaque séquence à max_len (on garde le DÉBUT), "
                "complète à droite par pad_id jusqu'à la plus longue séquence DU LOT, et donne les "
                "longueurs réelles. `E2 = [idsA, longueursA, idsB, longueursB]` (ids = liste de lignes)."
            ),
            "donnees": e2,
            "indices": [
                "T = la plus longue séquence du lot après troncature, pas max_len.",
                "Une séquence tronquée garde ses max_len premiers tokens.",
                "La longueur réelle compte les tokens avant le remplissage.",
            ],
        },
        {
            "id": "E3",
            "type": "calcul",
            "etape": "Changer la tête et geler",
            "titre": "Paramètres entraînables",
            "enonce": (
                "Un GPT (V tokens, contexte ctx, dimension C, L blocs, tête liée à wte) devient un "
                "classifieur : lm_head est remplacée par une couche (K, C) avec biais, puis on gèle "
                "tout sauf les n_blocs derniers blocs, ln_f et la tête. Donne le nombre de paramètres "
                "de la tête, les entraînables, le total du nouveau modèle et les gelés. "
                "`E3 = [tete, entrainables, total, geles]`."
            ),
            "donnees": e3,
            "indices": [
                "Un bloc : 12·C² + 13·C paramètres ; ln_f : 2·C ; la tête : K·C + K.",
                "wte reste dans le modèle ; ses V·C paramètres ne sont plus partagés avec la tête.",
                "Gelés = total − entraînables.",
            ],
        },
        {
            "id": "E4",
            "type": "code",
            "etape": "Lire au dernier token réel",
            "titre": "class_logits",
            "enonce": (
                "Dans `exercises/S2-4/porte_s2_4.py`, écris `class_logits(model, ids, lengths)` : "
                "ids (B, T) complété à droite, lengths (B,) -> logits de classe (B, K) lus au dernier "
                "token réel de chaque ligne. La porte l'appelle sur un mini-GPT caché à K classes "
                "(V = 11, ctx = 8, C = 8, 2 blocs) et compare les sorties."
            ),
            "donnees": d4,
            "indices": [
                "model(ids) donne (B, T, K) ; il faut une position différente par ligne.",
                "La ligne b se lit en position lengths[b] − 1.",
                "torch.arange(B) pour les lignes, lengths − 1 pour les colonnes.",
            ],
        },
        {
            "id": "E5",
            "type": "bug",
            "etape": "Entraîner une époque",
            "titre": "train_epoch bogue",
            "enonce": (
                "Cette fonction entraîne le classifieur sur une époque ; elle contient exactement un "
                "bug. Copie-la dans `exercises/S2-4/porte_s2_4.py` (même nom ; `import torch`) et "
                "corrige-la. La porte l'appelle deux fois sur un mini-GPT caché (dernier bloc, ln_f "
                "et tête entraînables, AdamW), puis compare les deux pertes renvoyées et les logits "
                "d'un lot sonde.\n\n```python\n" + buggy + "```"
            ),
            "donnees": {"code_bogue": buggy, **d5},
            "indices": [
                "L'ordre d'un pas : remettre les gradients à zéro, backward, step.",
                "Les lots sont complétés à droite : quelle position contient la réponse ?",
                "La fonction doit renvoyer la perte moyenne de l'époque.",
            ],
        },
        {
            "id": "E6",
            "type": "calcul",
            "etape": "Précision, rappel, seuil",
            "titre": "Mesurer au seuil choisi",
            "enonce": (
                "p_spam : probabilités de « spam » données par un classifieur ; y : la vérité. Au "
                "seuil s (spam si p ≥ s), donne VP, FP, FN, VN, puis précision, rappel et F1 du spam "
                "et l'exactitude d'un modèle qui répond toujours « ham », en floor(1000·x). "
                "`E6 = [VP, FP, FN, VN, precision, rappel, f1, toujours_ham]`."
            ),
            "donnees": e6,
            "indices": [
                "Précision = VP / (VP + FP) : parmi ce que j'appelle spam, combien en sont.",
                "Rappel = VP / (VP + FN) : parmi les vrais spam, combien j'en attrape.",
                "F1 = 2·P·R / (P + R) ; « toujours ham » a raison sur tous les ham.",
            ],
        },
        {
            "id": "E7",
            "type": "expliquer",
            "etape": "Résultats et limites",
            "titre": "Explication notée",
            "enonce": (
                "Explique au tuteur (10 à 20 lignes), chiffres de CAP-S2-015 à l'appui : pourquoi on "
                "dédoublonne avant de découper, pourquoi on lit le dernier token réel, ce qu'on gèle "
                "et pourquoi, pourquoi l'exactitude seule trompe sur un jeu déséquilibré, ce que "
                "donnent la tête seule et la lecture en position −1, comment choisir un seuil sans "
                "toucher au test, et ce que le modèle ne sait pas faire (messages hors distribution). "
                'Grille /20 : exactitude 8, pourquoi 6, limites 4, clarté 2. Note ≥ 16 -> jeton `E7 = "..."`.'
            ),
            "donnees": {"sel_tuteur": new_salt(), "note_min": 16},
            "indices": [
                "CAP-S2-015, sections 1 et 2 : les doublons et la ligne de base « toujours ham ».",
                "Sections 4 et 7 : le test du modèle principal et des variantes.",
                "Section 6 : les messages écrits pour l'occasion, dont deux en français.",
            ],
        },
        {
            "id": "E8",
            "type": "anki",
            "etape": "Révision J+1",
            "titre": "Cartes Anki J+1",
            "enonce": "Au moins un jour après le début de S2-4, sans notes : `E8 = [r1, r2, r3, r4]`.",
            "donnees": {"cartes": [ANKI_POOL[i][0] for i in anki], "idx": anki},
            "indices": [
                "Révise companions/anki/S2-4.csv.",
                "La réponse attendue est le début du dos de la carte, avant le tiret long.",
                "Les nombres sans guillemets ni espaces, les mots entre guillemets.",
            ],
        },
    ]


SKELETON = '''"""Porte S2-4 : ton code. Lance `uv run python porte.py check S2-4`."""

import torch  # noqa: F401


def class_logits(model, ids, lengths):
    """E4 : ids (B, T) complété à droite, lengths (B,) -> (B, K) au dernier token réel."""
    raise NotImplementedError


# E5 : colle ici train_epoch de l'énoncé, puis corrige le bug.
'''

ANSWERS_TEMPLATE = """# Porte S2-4 : réponses sans code.
# E1 = [0, 0, 0, 0, 0, 0]
# E2 = [[[0, 0], [0, 0]], [0, 0], [[0, 0], [0, 0]], [0, 0]]
# E3 = [0, 0, 0, 0]
# E6 = [0, 0, 0, 0, 0, 0, 0, 0]
# E7 = "jeton-du-tuteur"
# E8 = [0, 0, "", ""]
"""


def student_answers(gate: dict[str, Any], student_dir: Path) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    out: dict[str, Any] = {k: None for k in ex}
    code = student_dir / "porte_s2_4.py"
    if code.exists():
        mod = safe_call(lambda: load_student_module(code, "eleve_porte_s2_4"))
        if mod is not None:
            if hasattr(mod, "class_logits"):
                out["E4"] = safe_call(lambda: run_class(mod.class_logits, ex["E4"]["donnees"]))
            if hasattr(mod, "train_epoch"):
                out["E5"] = safe_call(lambda: run_train(mod.train_epoch, ex["E5"]["donnees"]))
    toml_path = student_dir / "reponses.toml"
    if toml_path.exists():
        data = safe_call(lambda: tomllib.loads(toml_path.read_text(encoding="utf-8"))) or {}
        for k in ("E1", "E2", "E3", "E6", "E7", "E8"):
            if k in data:
                out[k] = data[k]
    return out
