"""Porte du bloc S1-1 (tokenisation BPE). Sa clé ouvre S1-2.

Les exercices de code sont jugés contre la référence du dépôt et contre tiktoken (GPT-2).
"""

from __future__ import annotations

import random
import tomllib
from functools import cache
from pathlib import Path
from typing import Any

import regex

from ..core import load_student_module, new_salt, safe_call

TITRE = "S1-1 Tokenisation : BPE sur octets et tokenizer de GPT-2"

ANKI_POOL = [
    ("Taille du vocabulaire de GPT-2, <|endoftext|> compris ?", 50257),
    ("Nombre de fusions BPE de GPT-2 ?", 50000),
    ("Identifiant de <|endoftext|> dans GPT-2 ?", 50256),
    ("Nombre d'octets UTF-8 de « ç » ?", 2),
    ("Nombre d'octets UTF-8 de l'emoji 👋 ?", 4),
    ("Nombre d'identifiants de base d'un BPE sur octets, avant toute fusion ?", 256),
    (
        "« hello » et « hello » précédé d'une espace donnent-ils le même token GPT-2 ? (oui/non)",
        "non",
    ),
    (
        "À l'encodage, on applique d'abord la fusion de rang le plus « haut » ou le plus « bas » ?",
        "bas",
    ),
]

GPT2_SPLIT_PATTERN = (
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}++| ?\p{N}++| ?[^\s\p{L}\p{N}]++|\s++$|\s+(?!\S)|\s"""
)

ENCODE_STEPS = [
    "Découper le texte avec le motif regex de GPT-2",
    "Encoder chaque morceau en octets UTF-8",
    "Traduire chaque octet en identifiant de base GPT-2",
    "Appliquer les fusions par rang croissant tant qu'il en existe une",
    "Concaténer les identifiants de tous les morceaux",
]

ENCODEUR_CORRECT = '''def encoder_morceau(data, merges, byte_to_id):
    """Identifiants GPT-2 d'un morceau (octets), avec merges {(a, b): rang}."""
    ids = [byte_to_id[b] for b in data]
    while len(ids) >= 2:
        paires = set(zip(ids, ids[1:]))
        pair = min(paires, key=lambda p: merges.get(p, float("inf")))
        if pair not in merges:
            break
        idx = merges[pair]
        out, i = [], 0
        while i < len(ids):
            if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
                out.append(idx)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        ids = out
    return ids
'''

ENCODEUR_BUGS = [
    (
        '        pair = min(paires, key=lambda p: merges.get(p, float("inf")))\n',
        "        pair = max(paires, key=lambda p: merges.get(p, -1))\n",
    ),
    ("    ids = [byte_to_id[b] for b in data]\n", "    ids = list(data)\n"),
    (
        "                out.append(idx)\n                i += 2\n",
        "                out.append(idx)\n                i += 1\n",
    ),
    ("    while len(ids) >= 2:\n", "    while len(ids) > 2:\n"),
]

CHARS = list("abcdefghijklmnopqrstuvwxyz ") + ["é", "ç", "à", "€", "ß", "👋", "漢", "ñ", "ü", "—"]

E4_TEMPLATES = [
    "It's {n} o'clock, isn't it?",
    "Bonjour   le monde ! {n} fois.",
    "def f(x):\n    return x*{n}",
    "we'll see: {n}% done...",
    "L'élève a {n} ans   ",
    "Hello,world;{n}  ok",
]

E5_TEXTES = [
    "Tokenization is the first step of every language model.",
    "Le tokenizer de GPT-2 découpe « déjà » en plusieurs octets.",
    "x = [i ** 2 for i in range(10)]  # 👋",
    "Numbers like 3.14159 and 50257 are split into pieces.",
    "Une phrase en français coûte plus de tokens qu'en anglais.",
]

MOTS = [
    "le",
    "la",
    "les",
    "des",
    "un",
    "token",
    "tokens",
    "octet",
    "bpe",
    "fusion",
    "rang",
    "texte",
]


def _exec_fn(src: str, name: str):
    ns: dict[str, Any] = {}
    exec(compile(src, f"<{name}>", "exec"), ns)  # noqa: S102 - code généré par nous
    return ns[name]


@cache
def gpt2_data() -> tuple[dict, dict]:
    """(merges, byte_to_id) de GPT-2, reconstruits depuis les rangs de tiktoken."""
    from s1.s1_1_bpe import GPT2Tokenizer

    t = GPT2Tokenizer()
    return t.merges, t.byte_to_id


def tiktoken_ids(text: str) -> list[int]:
    import tiktoken

    return tiktoken.get_encoding("gpt2").encode(text, disallowed_special=())


def encode_with(fn, text: str) -> list[int]:
    merges, b2i = gpt2_data()
    out: list[int] = []
    for chunk in regex.findall(GPT2_SPLIT_PATTERN, text):
        out.extend(int(i) for i in fn(chunk.encode("utf-8"), merges, b2i))
    return out


def chosen_pair(stats: dict) -> tuple[int, int]:
    """Paire la plus fréquente ; à égalité, la plus petite (indépendant de l'ordre du dict)."""
    best = max(stats.values())
    return min(p for p, c in stats.items() if c == best)


def apply_rounds(get_stats, merge, ids: list[int], rounds: int) -> list[int]:
    ids = list(ids)
    for r in range(rounds):
        stats = get_stats(ids)
        if not stats:
            break
        ids = [int(i) for i in merge(ids, tuple(chosen_pair(dict(stats))), 1000 + r)]
    return ids


def train_canon(tok_cls, text: str, n_merges: int) -> list:
    tok = tok_cls()
    tok.train(text, 256 + n_merges)
    merges = [[int(a), int(b), int(i)] for (a, b), i in tok.merges.items()]
    return [merges, len(tok.encode(text))]


def _unique_max_training(text: str, n_merges: int) -> bool:
    """Vrai si chaque étape d'entraînement a un seul maximum (aucune ambiguïté d'égalité)."""
    from s1.s1_1_bpe import get_stats, merge

    ids = list(text.encode("utf-8"))
    for k in range(n_merges):
        stats = get_stats(ids)
        counts = sorted(stats.values(), reverse=True)
        if len(counts) < 2 or counts[0] == counts[1]:
            return False
        ids = merge(ids, max(stats, key=stats.get), 256 + k)
    return True


def chunk_count(text: str) -> int:
    return len(regex.findall(GPT2_SPLIT_PATTERN, text))


# ------------------------------------------------------------------ génération


def generate(rng: random.Random) -> list[dict[str, Any]]:
    strings = ["".join(rng.choice(CHARS) for _ in range(rng.randint(5, 10))) for _ in range(4)]
    lists = [[rng.randint(1, 4) for _ in range(rng.randint(12, 20))] for _ in range(3)]
    rounds = rng.randint(2, 4)
    while True:
        text = " ".join(rng.choice(MOTS) for _ in range(rng.randint(25, 40)))
        n_merges = rng.randint(5, 8)
        if _unique_max_training(text, n_merges):
            break
    e4 = [t.format(n=rng.randint(1, 99999)) for t in rng.sample(E4_TEMPLATES, 4)]
    good = _exec_fn(ENCODEUR_CORRECT, "encoder_morceau")
    textes = rng.sample(E5_TEXTES, 3)
    assert [encode_with(good, t) for t in textes] == [tiktoken_ids(t) for t in textes]
    while True:
        old, new = rng.choice(ENCODEUR_BUGS)
        buggy = ENCODEUR_CORRECT.replace(old, new, 1)
        bad = _exec_fn(buggy, "encoder_morceau")
        badv = safe_call(lambda bad=bad: [encode_with(bad, t) for t in textes])
        if badv != [tiktoken_ids(t) for t in textes]:
            break
    perm = list(range(5))
    rng.shuffle(perm)
    shown = {"ABCDE"[i]: ENCODE_STEPS[p] for i, p in enumerate(perm)}
    anki = rng.sample(range(len(ANKI_POOL)), 4)
    return [
        {
            "id": "E1",
            "type": "calcul",
            "etape": "Octets et UTF-8",
            "titre": "Compter les octets",
            "enonce": "Nombre d'octets UTF-8 de chacune des 4 chaînes. `E1 = [n1, n2, n3, n4]`.",
            "donnees": {"chaines": strings},
            "indices": [
                "ASCII : 1 octet ; lettres accentuées latines : 2 ; € et 漢 : 3 ; emoji : 4.",
                "En Python : len(s.encode('utf-8')) pour vérifier.",
                "L'espace compte aussi.",
            ],
        },
        {
            "id": "E2",
            "type": "code",
            "etape": "Compter et fusionner",
            "titre": "get_stats et merge",
            "enonce": (
                "Dans `exercises/S1-1/porte_s1_1.py`, écris `get_stats(ids)` (dict paire -> nombre) et "
                "`merge(ids, pair, idx)`. La porte applique "
                f"{rounds} tours « paire la plus fréquente -> nouvel identifiant » sur 3 listes "
                "(à égalité, elle choisit elle-même la plus petite paire)."
            ),
            "donnees": {"listes": lists, "tours": rounds},
            "indices": [
                "get_stats parcourt zip(ids, ids[1:]).",
                "merge avance de 2 après une fusion, de 1 sinon : [5, 5, 5] -> [6, 5].",
                "Teste merge sur une liste vide et sur une liste d'un élément.",
            ],
        },
        {
            "id": "E3",
            "type": "code",
            "etape": "Entraîner un BPE",
            "titre": "BasicTokenizer.train",
            "enonce": (
                "Dans le même fichier, écris `class BasicTokenizer` avec `train(text, vocab_size)`, "
                "`encode(text)` et l'attribut `merges` ({(a, b): idx}, dans l'ordre d'apprentissage). "
                f"La porte l'entraîne avec {n_merges} fusions sur un texte donné et lit les fusions et la "
                "longueur de l'encodage (les égalités ont été évitées à la génération)."
            ),
            "donnees": {"texte": text, "fusions": n_merges},
            "indices": [
                "Départ : list(text.encode('utf-8')) ; nouvel identifiant 256 + i à la fusion i.",
                "encode applique les fusions apprises dans leur ordre d'apprentissage (rang croissant).",
                "Vérifie que decode(encode(t)) == t.",
            ],
        },
        {
            "id": "E4",
            "type": "calcul",
            "etape": "Le découpage de GPT-2",
            "titre": "Compter les morceaux",
            "enonce": (
                "Combien de morceaux le motif de découpage de GPT-2 produit-il pour chaque texte ? "
                "`E4 = [n1, n2, n3, n4]`."
            ),
            "donnees": {"textes": e4},
            "indices": [
                "Une espace s'attache au mot qui la suit : « le monde » -> ['le', ' monde'].",
                "Les contractions anglaises ('s, 't, 'll…) sont des morceaux à part.",
                "Plusieurs espaces au milieu : toutes sauf la dernière forment un morceau ; en fin de texte, un seul morceau.",
            ],
        },
        {
            "id": "E5",
            "type": "bug",
            "etape": "Déboguer un encodeur",
            "titre": "encoder_morceau",
            "enonce": (
                "Cet encodeur d'un morceau contient exactement un bug. Copie-le dans "
                "`exercises/S1-1/porte_s1_1.py` et corrige-le (même nom). La porte compare tes "
                "identifiants à ceux de tiktoken sur 3 phrases.\n\n```python\n" + buggy + "```"
            ),
            "donnees": {"code_bogue": buggy, "textes": textes},
            "indices": [
                "Compare sur un seul mot : « hello » doit donner [31373].",
                "Quelle fusion faut-il appliquer en premier : celle de rang le plus bas ou le plus haut ?",
                "GPT-2 ne numérote pas les octets comme Python.",
            ],
        },
        {
            "id": "E6",
            "type": "ordre",
            "etape": "L'encodage de GPT-2",
            "titre": "Étapes de l'encodage",
            "enonce": "Remets dans l'ordre les étapes de l'encodage GPT-2. `E6 = \"<lettres>\"`.",
            "donnees": {"etapes": shown},
            "indices": [
                "Les fusions ne traversent jamais deux morceaux.",
                "Le BPE travaille sur des identifiants, pas sur des caractères.",
                "La dernière étape assemble.",
            ],
        },
        {
            "id": "E7",
            "type": "expliquer",
            "etape": "Pourquoi la tokenisation compte",
            "titre": "Explication notée",
            "enonce": (
                "Explique au tuteur (10 à 20 lignes) : pourquoi un BPE sur octets n'a jamais de mot "
                "inconnu ; pourquoi le français coûte plus de tokens que l'anglais (mesure de "
                "l'expérience 5) ; ce que le découpage regex empêche ; deux problèmes causés par la "
                "tokenisation (nombres, espaces, token spécial injecté). Grille /20 : exactitude 8, "
                'pourquoi 6, limites 4, clarté 2. Note ≥ 16 -> jeton `E7 = "..."`.'
            ),
            "donnees": {"sel_tuteur": new_salt(), "note_min": 16},
            "indices": [
                "256 identifiants de base couvrent tous les octets possibles.",
                "Le corpus d'entraînement de GPT-2 était surtout anglais.",
                "'12345678' -> ['123', '45', '678'] (expérience 4).",
            ],
        },
        {
            "id": "E8",
            "type": "anki",
            "etape": "Révision J+1",
            "titre": "Cartes Anki J+1",
            "enonce": "Au moins un jour après le début de S1-1, sans notes : `E8 = [r1, r2, r3, r4]`.",
            "donnees": {"cartes": [ANKI_POOL[i][0] for i in anki], "idx": anki},
            "indices": [
                "Révise companions/anki/S1-1.csv.",
                "La réponse attendue est le début du dos de la carte, avant le tiret long.",
                "Les nombres sans guillemets, les mots entre guillemets.",
            ],
        },
    ]


SKELETON = '''"""Porte S1-1 : ton code. Lance `uv run python porte.py check S1-1`."""


def get_stats(ids):
    """E2 : {(a, b): nombre d'occurrences adjacentes}."""
    raise NotImplementedError


def merge(ids, pair, idx):
    """E2 : remplace chaque occurrence de pair par idx, de gauche à droite."""
    raise NotImplementedError


class BasicTokenizer:
    """E3 : train(text, vocab_size), encode(text), decode(ids), attribut merges."""


# E5 : colle ici encoder_morceau de l'énoncé, puis corrige le bug.
'''

ANSWERS_TEMPLATE = """# Porte S1-1 : réponses sans code.
# E1 = [0, 0, 0, 0]
# E4 = [0, 0, 0, 0]
# E6 = "ABCDE"
# E7 = "jeton-du-tuteur"
# E8 = [0, 0, "", ""]
"""


def student_answers(gate: dict[str, Any], student_dir: Path) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    out: dict[str, Any] = {k: None for k in ex}
    code = student_dir / "porte_s1_1.py"
    if code.exists():
        mod = safe_call(lambda: load_student_module(code, "eleve_porte_s1_1"))
        if mod is not None:
            if hasattr(mod, "get_stats") and hasattr(mod, "merge"):
                d = ex["E2"]["donnees"]
                out["E2"] = safe_call(
                    lambda: [
                        apply_rounds(mod.get_stats, mod.merge, li, d["tours"]) for li in d["listes"]
                    ]
                )
            if hasattr(mod, "BasicTokenizer"):
                d = ex["E3"]["donnees"]
                out["E3"] = safe_call(
                    lambda: train_canon(mod.BasicTokenizer, d["texte"], d["fusions"])
                )
            if hasattr(mod, "encoder_morceau"):
                out["E5"] = safe_call(
                    lambda: [
                        encode_with(mod.encoder_morceau, t) for t in ex["E5"]["donnees"]["textes"]
                    ]
                )
    toml_path = student_dir / "reponses.toml"
    if toml_path.exists():
        data = safe_call(lambda: tomllib.loads(toml_path.read_text(encoding="utf-8"))) or {}
        for k in ("E1", "E4", "E6", "E7", "E8"):
            if k in data:
                out[k] = data[k]
    return out
