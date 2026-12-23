"""Porte de l'examen S3 (S3-EXAM) : synthèse de S3-1 à S3-8. Sa clé ouvre S4a-1.

Aucune notion nouvelle. Le cache de cinq dispositions (MHA, GQA, MLA, motif 5:1 à fenêtre,
hybride 3:1) calculé à la main ; quatre fonctions à écrire, chacune tirée d'un module différent
(attention de Qwen3, routeur de DeepSeek-V3, puits de GPT-OSS, règle delta de Qwen3-Next) ; un
cache circulaire à corriger (Mistral et Gemma 3) ; oral ; révision J+7. Les données des exercices
de code sont tirées par les générateurs des modules, qui ne gardent que des tirages où chaque bug
connu change la réponse (leçon d'ERR-0014) ; le cache à corriger est vérifié de la même façon ici.
Aucun exercice ne demande de vrais poids ni un GPU.
"""

from __future__ import annotations

import random
import tomllib
from pathlib import Path
from typing import Any

from ..core import load_student_module, new_salt, safe_call
from . import s3_1, s3_2, s3_3, s3_4, s3_5, s3_6, s3_7, s3_8

TITRE = "Examen S3 : lire, comparer et vérifier les architectures modernes"

# Révision J+7 : cartes des huit paquets S3 (questions en double retirées).
ANKI_POOL: list[tuple[str, Any]] = []
for _m in (s3_1, s3_2, s3_3, s3_4, s3_5, s3_6, s3_7, s3_8):
    for _q, _a in _m.ANKI_POOL:
        if _q not in {q for q, _ in ANKI_POOL}:
            ANKI_POOL.append((_q, _a))

EXAM_FILE = "exercises/S3-EXAM/porte_s3exam.py"


# ------------------------------------------------------------------ E1 : cinq caches


def cache_answer(e: dict) -> list[int]:
    """Octets du cache en bfloat16, lot de 1, après T jetons, pour les cinq dispositions."""
    L, h, kv, hd, T, W = e["L"], e["h"], e["kv"], e["hd"], e["T"], e["W"]
    by = 2
    mha = L * 2 * h * hd * T * by
    gqa = L * 2 * kv * hd * T * by
    mla = L * (e["r"] + e["rope"]) * T * by
    G = L // 6  # couche i globale si (i + 1) est un multiple de 6
    fenetre = 2 * kv * hd * by * (G * T + (L - G) * (W - 1))
    A = L // 4  # bloc i à attention si (i + 1) est un multiple de 4
    etat = (e["K"] - 1) * (2 * e["Hk"] * e["dk"] + e["Hv"] * e["dv"]) + e["Hv"] * e["dk"] * e["dv"]
    hybride = A * 2 * kv * hd * T * by + (L - A) * etat * by
    return [mha, gqa, mla, fenetre, hybride]


# ------------------------------------------------------------------ E6 : l'anneau à corriger

RING_CORRECT = """def ring_update(buf, positions):
    cap = len(buf)
    visible = [p for p in buf if p >= 0] + list(positions)
    for p in positions[max(0, len(positions) - cap) :]:
        buf[p % cap] = p
    return visible
"""

# Mêmes erreurs que RING_BUGS de S3-5, écrites dans le code (chaque remplacement : une ligne).
RING_SOURCE_BUGS = {
    # écrire avant de lire : le pas se voit deux fois et perd le passé écrasé
    "ecrire_avant": (
        "    visible = [p for p in buf if p >= 0] + list(positions)\n"
        "    for p in positions[max(0, len(positions) - cap) :]:\n"
        "        buf[p % cap] = p\n",
        "    for p in positions[max(0, len(positions) - cap) :]:\n"
        "        buf[p % cap] = p\n"
        "    visible = [p for p in buf if p >= 0] + list(positions)\n",
    ),
    # les cases vides (−1) sont rendues comme des positions
    "cases_vides": (
        "    visible = [p for p in buf if p >= 0] + list(positions)\n",
        "    visible = list(buf) + list(positions)\n",
    ),
    # un morceau trop long garde ses PREMIÈRES positions
    "premiers": (
        "    for p in positions[max(0, len(positions) - cap) :]:\n",
        "    for p in positions[:cap]:\n",
    ),
    # ordre chronologique au lieu de l'ordre des cases
    "ordre_chrono": (
        "    visible = [p for p in buf if p >= 0] + list(positions)\n",
        "    visible = sorted(p for p in buf if p >= 0) + list(positions)\n",
    ),
}


def _exec_fn(src: str, name: str):
    ns: dict[str, Any] = {}
    exec(compile(src, f"<{name}>", "exec"), ns)  # noqa: S102 - code de l'énoncé, pas de l'élève
    return ns[name]


def ring_variants() -> dict[str, str]:
    out = {}
    for name, (old, new) in RING_SOURCE_BUGS.items():
        assert RING_CORRECT.count(old) == 1, name
        out[name] = RING_CORRECT.replace(old, new, 1)
    return out


def _gen_ring(rng: random.Random) -> tuple[dict, str, str]:
    good = _exec_fn(RING_CORRECT, "ring_update")
    variants = ring_variants()
    while True:
        cap = rng.randint(3, 5)
        morceaux = [rng.randint(1, cap + 2) for _ in range(rng.randint(3, 5))]
        d = {"cap": cap, "morceaux": morceaux}
        ref = s3_5.run_ring(good, d)
        if ref != s3_5.run_ring(s3_5.ref_ring, d):
            continue
        outs = [
            safe_call(lambda src=src, d=d: s3_5.run_ring(_exec_fn(src, "ring_update"), d))
            for src in variants.values()
        ]
        if all(o != ref for o in outs) and len({repr(o) for o in outs}) == len(outs):
            name = rng.choice(sorted(variants))
            return d, name, variants[name]


# ------------------------------------------------------------------ tirage


def _module_exercise(mod, titre: str, rng: random.Random) -> dict[str, Any]:
    """Un exercice d'un module, tiré par le générateur du module (sous-graine du tirage)."""
    sub = random.Random(rng.randrange(2**32))
    return next(e for e in mod.generate(sub) if e["titre"] == titre)


def _cache_data(rng: random.Random) -> dict[str, Any]:
    h = rng.choice([16, 32])
    return {
        "L": rng.choice([24, 36, 48]),
        "h": h,
        "kv": rng.choice([2, 4, 8]),
        "hd": 128,
        "r": rng.choice([256, 512]),
        "rope": 64,
        "W": rng.choice([512, 1024, 4096]),
        "Hk": 16,
        "dk": 128,
        "Hv": rng.choice([16, 32]),
        "dv": 128,
        "K": 4,
        "T": rng.choice([8192, 32768, 131072]),
    }


def _in_exam_file(enonce: str, first: bool) -> str:
    """Les énoncés des modules nomment leur fichier : l'examen n'en a qu'un."""
    for mod in ("S3-2", "S3-3", "S3-6", "S3-8"):
        path = f"`exercises/{mod}/porte_{mod.lower().replace('-', '_')}.py`"
        enonce = enonce.replace(
            f"Dans {path}", f"Dans `{EXAM_FILE}`" if first else "Dans le même fichier"
        )
    return enonce


def generate(rng: random.Random) -> list[dict[str, Any]]:
    e1 = _cache_data(rng)
    qk = _module_exercise(s3_2, "qk_attention", rng)
    rt = _module_exercise(s3_3, "route", rng)
    sk = _module_exercise(s3_6, "sink_attention", rng)
    gd = _module_exercise(s3_8, "gated_delta", rng)
    d6, bug, buggy = _gen_ring(rng)
    anki = rng.sample(range(len(ANKI_POOL)), 4)
    return [
        {
            "id": "E1",
            "type": "calcul",
            "etape": "Partie 1 : le cache de cinq dispositions",
            "titre": "Cinq caches pour un même modèle",
            "enonce": (
                "Un modèle de L blocs, h têtes de requête de hd, bfloat16 (2 octets), lot de 1, "
                "après T jetons (T > W). Donne la taille du cache en octets pour cinq dispositions. "
                "(1) MHA : k et v de chaque tête dans chaque bloc. (2) GQA : kv têtes de clés et de "
                "valeurs. (3) MLA : par bloc et par jeton, un latent de r nombres et une clé RoPE "
                "partagée de rope nombres. (4) Motif 5:1 de Gemma 3 avec la GQA du (2) : le bloc i "
                "(à partir de 0) est global si (i + 1) est un multiple de 6 et garde les T jetons ; "
                "les autres ont une fenêtre de W clés et un cache circulaire de W − 1 positions "
                "(S3-5). (5) Hybride 3:1 de Qwen3-Next : le bloc i a l'attention (GQA du (2), T "
                "jetons) si (i + 1) est un multiple de 4 ; chaque autre bloc est un Gated DeltaNet "
                "qui garde les K − 1 dernières entrées de sa convolution, de largeur 2 · Hk · dk + "
                "Hv · dv, et une mémoire de dk × dv par tête de valeurs. "
                "`E1 = [mha, gqa, mla, fenetre_5_1, hybride_3_1]`."
            ),
            "donnees": e1,
            "indices": [
                "Écris d'abord les octets par jeton et par bloc de chaque disposition, puis multiplie.",
                "L est un multiple de 12 : L / 6 blocs globaux, L / 4 blocs d'attention.",
                "Le cache du motif 5:1 et l'état des blocs DeltaNet ne dépendent plus de T.",
            ],
        },
        {
            "id": "E2",
            "type": "code",
            "etape": "Partie 2 : l'attention de Qwen3 (S3-1, S3-2)",
            "titre": "qk_attention",
            "enonce": _in_exam_file(qk["enonce"], first=True),
            "donnees": qk["donnees"],
            "indices": qk["indices"],
        },
        {
            "id": "E3",
            "type": "code",
            "etape": "Partie 3 : le routeur de DeepSeek-V3 (S3-3)",
            "titre": "route",
            "enonce": _in_exam_file(rt["enonce"], first=False),
            "donnees": rt["donnees"],
            "indices": rt["indices"],
        },
        {
            "id": "E4",
            "type": "code",
            "etape": "Partie 4 : les puits de GPT-OSS (S3-6)",
            "titre": "sink_attention",
            "enonce": _in_exam_file(sk["enonce"], first=False),
            "donnees": sk["donnees"],
            "indices": sk["indices"],
        },
        {
            "id": "E5",
            "type": "code",
            "etape": "Partie 5 : la règle delta de Qwen3-Next (S3-8)",
            "titre": "gated_delta",
            "enonce": _in_exam_file(gd["enonce"], first=False),
            "donnees": gd["donnees"],
            "indices": gd["indices"],
        },
        {
            "id": "E6",
            "type": "bug",
            "etape": "Partie 6 : le cache circulaire (S3-4, S3-5)",
            "titre": "ring_update bogue",
            "enonce": (
                "Le cache d'UNE couche glissante, sans tenseurs : buf est une liste de W − 1 cases "
                "(−1 = vide) modifiée en place, positions les positions absolues du morceau "
                "(consécutives, croissantes). La fonction rend ce que voit ce pas : les positions "
                "des cases pleines dans l'ordre des cases, puis celles du morceau ; ensuite "
                "seulement, elle écrit la position p dans la case p mod (W − 1), et seules les "
                "W − 1 dernières positions du morceau restent. Cette fonction contient exactement "
                f"un bug. Copie-la dans `{EXAM_FILE}` (même nom) et corrige-la. La porte envoie "
                "plusieurs morceaux de suite à un anneau vide et compare ce que voit chaque pas, "
                "puis l'anneau final.\n\n```python\n" + buggy + "```"
            ),
            "donnees": {"code_bogue": buggy, **d6},
            "indices": [
                "Lis d'abord, écris ensuite : le morceau voit le passé gardé, puis lui-même.",
                "Une case à −1 n'a jamais été écrite ; l'ordre rendu est celui des cases.",
                "Morceau plus long que l'anneau : seules ses W − 1 dernières positions restent.",
            ],
        },
        {
            "id": "E7",
            "type": "expliquer",
            "etape": "Partie 7 : oral de synthèse",
            "titre": "Oral de synthèse",
            "enonce": (
                "Explique au tuteur (15 à 25 lignes), sans notes, comment tu lis une architecture "
                "nouvelle comme un diff de Llama 3, et comment tu vérifies ton code : les axes qui "
                "changent (attention : GQA, QK-norm, MLA, puits, porte ; positions : RoPE partiel, "
                "YaRN ; cache : fenêtre, anneau, MLA, état fixe ; MLP : SwiGLU, GeGLU, MoE et ses "
                "routeurs ; placement des normes ; formats des fichiers), puis les preuves (logits "
                "contre transformers, tenseurs dorés, comptes contre les fichiers, mutants), avec "
                "des chiffres de tes captures et les limites. Grille /20 : exactitude 8, liens "
                'entre modules 6, limites 4, clarté 2. Note ≥ 16 -> jeton `E7 = "..."`.'
            ),
            "donnees": {"sel_tuteur": new_salt(), "note_min": 16},
            "indices": [
                "Pars d'un config.json : chaque clé qui change renvoie à un module (S3-1 à S3-8).",
                "Chiffres mesurés : vrai Qwen3.5-0.8B à 6,19e-07 relatif de transformers ; cache à 262 144 jetons : 3 081,6 contre 12 288 Mio (CAP-S3-031).",
                "Limites : des modèles géants vérifiés par leurs comptes, leurs en-têtes ou un seul bloc ; aucune étape GPU exécutée par l'IA.",
            ],
        },
        {
            "id": "E8",
            "type": "anki",
            "etape": "Révision J+7",
            "titre": "Cartes Anki J+7",
            "enonce": "Au moins 7 jours après le début de S3-1, sans notes : `E8 = [r1, r2, r3, r4]`.",
            "donnees": {"cartes": [ANKI_POOL[i][0] for i in anki], "idx": anki},
            "indices": [
                "Révise les paquets companions/anki/S3-1.csv à S3-8.csv.",
                "La réponse attendue est le début du dos de la carte, avant le tiret long.",
                "Les nombres sans guillemets ni espaces, les mots entre guillemets.",
            ],
        },
    ]


SKELETON = '''"""Examen S3 : ton code. Lance `uv run python porte.py check S3-EXAM`."""

import torch  # noqa: F401


def qk_attention(x, wq, wk, wv, wo, gq, gk, theta):
    """E2 : attention de Qwen3 (QK-norm par tête avant RoPE, têtes groupées)."""
    raise NotImplementedError


def route(logits, bias, top_k, n_group, topk_group, norm_topk_prob, scaling):
    """E3 : routeur de DeepSeek-V3 -> (poids (N, top_k), indices (N, top_k))."""
    raise NotImplementedError


def sink_attention(q, k, v, sinks):
    """E4 : attention causale avec un puits appris par tête."""
    raise NotImplementedError


def gated_delta(q, k, v, g, beta, S0):
    """E5 : règle delta à porte pour une tête -> (o (T, dv), S final (dk, dv))."""
    raise NotImplementedError


# E6 : colle ici ring_update de l'énoncé, puis corrige le bug.
'''

ANSWERS_TEMPLATE = """# Examen S3 : réponses sans code.
# E1 = [0, 0, 0, 0, 0]
# E7 = "jeton-du-tuteur"
# E8 = [0, 0, "", ""]
"""


def student_answers(gate: dict[str, Any], student_dir: Path) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    out: dict[str, Any] = {k: None for k in ex}
    code = student_dir / "porte_s3exam.py"
    if code.exists():
        mod = safe_call(lambda: load_student_module(code, "eleve_porte_s3exam"))
        if mod is not None:
            calls = {
                "E2": ("qk_attention", s3_2.run_qk),
                "E3": ("route", s3_3.run_route),
                "E4": ("sink_attention", s3_6.run_sink),
                "E5": ("gated_delta", s3_8.run_delta),
                "E6": ("ring_update", s3_5.run_ring),
            }
            for eid, (name, run) in calls.items():
                if hasattr(mod, name):
                    fn = getattr(mod, name)
                    d = ex[eid]["donnees"]
                    out[eid] = safe_call(lambda fn=fn, d=d, run=run: run(fn, d))
    toml_path = student_dir / "reponses.toml"
    if toml_path.exists():
        data = safe_call(lambda: tomllib.loads(toml_path.read_text(encoding="utf-8"))) or {}
        for k in ("E1", "E7", "E8"):
            if k in data:
                out[k] = data[k]
    return out
