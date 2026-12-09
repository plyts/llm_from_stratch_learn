"""Porte du bloc I-1 (Environnement).

`generate(rng)` tire des exercices neufs (entrées, bug) ; `student_answers`
calcule les réponses canoniques à partir du code et du fichier de réponses
de l'élève. Les solutions de référence sont dans `portelib.solutions.i1`.
"""

from __future__ import annotations

import random
import tomllib
from pathlib import Path
from typing import Any

from ..core import load_student_module, new_salt, safe_call

TITRE = "I-1 Environnement : versions, mémoire, installation"

DTYPES = {"float64": 8, "float32": 4, "bfloat16": 2, "float16": 2, "int8": 1}

INSTALL_STEPS = [
    "Installer Git",
    "Cloner le dépôt llm_from_stratch_learn",
    "Installer uv",
    "Installer Python 3.12 avec `uv python install 3.12`",
    "Lancer `uv sync` (crée .venv à partir de uv.lock)",
    "Lancer `uv run python scripts/check_env.py --strict`",
    "Installer Rust avec rustup (la version vient de rust-toolchain.toml)",
    "Lancer `cargo test` dans rust/",
]

ANKI_POOL = [
    (
        "Octets par paramètre pour entraîner en float32 avec AdamW (poids + gradients + 2 moments) ?",
        16,
    ),
    ("Octets occupés par un élément bfloat16 ?", 2),
    ("Python est figé en 3.x : quelle est la valeur de x ?", 12),
    ("Commande uv qui installe exactement le contenu de uv.lock ?", "uv sync"),
    ("Nom du fichier qui fige la version de Rust ?", "rust-toolchain.toml"),
    (
        "Combien de Gio de RAM le plan considère-t-il utilisables en local, sauf mesure contraire ?",
        8,
    ),
    ("VRAM (en Go) de la RTX 3050 Laptop de l'élève ?", 6),
    ("Suffixe de l'index PyTorch CUDA utilisé sous Windows (cuXXX) ?", "cu132"),
]

BATCH_CORRECT = '''def batch_max(libre_mio, reserve_mio, octets_par_exemple):
    """Plus grande taille de lot, puissance de 2, qui tient dans (libre - réserve) Mio.

    Renvoie 0 si même un seul exemple ne tient pas.
    """
    dispo = (libre_mio - reserve_mio) * 1024 * 1024
    if dispo < octets_par_exemple:
        return 0
    b = 1
    while b * 2 * octets_par_exemple <= dispo:
        b *= 2
    return b
'''

BUGS = [
    ("1024 * 1024", "1000 * 1000"),
    ("(libre_mio - reserve_mio)", "(libre_mio + reserve_mio)"),
    ("while b * 2 * octets_par_exemple <= dispo:", "while b * 2 * octets_par_exemple < dispo:"),
    ("    return b\n", "    return b * 2\n"),
    ("if dispo < octets_par_exemple:", "if dispo <= octets_par_exemple:"),
]


def _exec_fn(src: str, name: str):
    ns: dict[str, Any] = {}
    exec(compile(src, f"<{name}>", "exec"), ns)  # noqa: S102 - code généré par nous
    return ns[name]


def _version_cases(rng: random.Random) -> list[str]:
    def v3():
        return rng.randint(0, 9), rng.randint(0, 99), rng.randint(0, 40)

    makers = [
        lambda: "Python {}.{}.{}".format(*v3()),
        lambda: "rustc {}.{}.{} ({:x} 2026-0{}-1{})".format(
            *v3(), rng.getrandbits(36), rng.randint(1, 9), rng.randint(0, 9)
        ),
        lambda: "{}.{}.{}+cu{}".format(*v3(), rng.choice([126, 128, 130, 132])),
        lambda: "git version {}.{}.{}.windows.{}".format(*v3(), rng.randint(1, 3)),
        lambda: "uv {}.{}.{} (x86_64-pc-windows-msvc)".format(*v3()),
        lambda: f"NVIDIA driver {rng.randint(500, 620)}.{rng.randint(10, 99)}",
    ]
    rng.shuffle(makers)
    return [m() for m in makers[:5]]


def _bug_cases(rng: random.Random) -> tuple[str, list[list[int]]]:
    """Tire un bug et des entrées sur lesquelles il change au moins une sortie."""
    good = _exec_fn(BATCH_CORRECT, "batch_max")
    while True:
        old, new = rng.choice(BUGS)
        buggy_src = BATCH_CORRECT.replace(old, new, 1)
        bad = _exec_fn(buggy_src, "batch_max")
        cases = []
        for _ in range(4):
            per = rng.choice([1, 2, 3, 4, 6, 8]) * 1024 * 1024
            libre = rng.randint(512, 8192)
            reserve = rng.randint(0, 2048)
            cases.append([libre, reserve, per])
        # cas limite : la mémoire disponible est exactement une puissance de 2 d'exemples
        per = 1024 * 1024
        k = rng.randint(3, 10)
        cases.append([2**k + 100, 100, per])
        if any(good(*c) != bad(*c) for c in cases):
            return buggy_src, cases


def generate(rng: random.Random) -> list[dict[str, Any]]:
    versions = _version_cases(rng)
    shapes = []
    for _ in range(5):
        nd = rng.randint(1, 4)
        shapes.append(
            {
                "shape": [
                    rng.choice([1, 2, 3, 8, 12, 64, 768, 1024, 3072, 50257]) for _ in range(nd)
                ],
                "dtype": rng.choice(list(DTYPES)),
            }
        )
    n_params = rng.randrange(50, 1500) * 1_000_000
    buggy_src, bug_cases = _bug_cases(rng)
    letters = "ABCDEFGH"
    perm = list(range(len(INSTALL_STEPS)))
    rng.shuffle(perm)
    shown = {letters[i]: INSTALL_STEPS[p] for i, p in enumerate(perm)}
    anki = rng.sample(range(len(ANKI_POOL)), 4)

    return [
        {
            "id": "E1",
            "type": "code",
            "etape": "Lire les versions",
            "titre": "parse_version",
            "enonce": (
                "Dans `exercises/I-1/porte_i1.py`, implémente `parse_version(text) -> tuple[int, int, int]` : "
                "trouve le premier mot dont les deux premières parties séparées par des points sont des "
                "entiers, et renvoie (majeur, mineur, correctif). Le correctif vaut 0 s'il manque ; dans "
                "une partie, seuls les chiffres de tête comptent (`0+cu132` -> 0)."
            ),
            "donnees": {"entrees": versions},
            "indices": [
                "Découpe d'abord la chaîne en mots avec `split()`, puis chaque mot avec `split('.')`.",
                "Pour `'0+cu132'`, garde les caractères tant que `ch.isdigit()` est vrai.",
                "Un mot comme `(2d8144b78` n'a pas de point : il est ignoré.",
            ],
        },
        {
            "id": "E2",
            "type": "code",
            "etape": "Mesurer un tenseur",
            "titre": "tensor_bytes",
            "enonce": (
                "Implémente `tensor_bytes(shape, dtype) -> int` : nombre d'octets d'un tenseur dense "
                f"contigu. dtype ∈ {sorted(DTYPES)}."
            ),
            "donnees": {"entrees": shapes},
            "indices": [
                "Nombre d'éléments = produit des dimensions.",
                "float16 et bfloat16 occupent tous deux 2 octets ; float64 en occupe 8.",
                "Vérifie contre PyTorch : `t.numel() * t.element_size()`.",
            ],
        },
        {
            "id": "E3",
            "type": "calcul",
            "etape": "Mémoire d'entraînement",
            "titre": "Budget AdamW float32",
            "enonce": (
                "Un modèle a "
                + f"{n_params:,}".replace(",", " ")
                + " paramètres. On l'entraîne en float32 "
                "avec AdamW (poids + gradients + 2 moments), activations ignorées. Donne "
                "`E3 = [mio, tient]` dans `reponses.toml` : mio = octets // 2**20 (entier), "
                "tient = true si les octets ≤ 6 × 2**30 (VRAM de la RTX 3050 Laptop)."
            ),
            "donnees": {"n_params": n_params},
            "indices": [
                "Compte 4 octets par valeur float32, et 4 valeurs par paramètre.",
                "Division entière : `//` en Python.",
                "6 Gio = 6 * 1024**3 octets.",
            ],
        },
        {
            "id": "E4",
            "type": "bug",
            "etape": "Taille de lot",
            "titre": "Corriger batch_max",
            "enonce": (
                "La fonction ci-dessous contient exactement un bug. Copie-la dans "
                "`exercises/I-1/porte_i1.py`, corrige-la, sans changer sa signature. Elle doit "
                "renvoyer la plus grande taille de lot, puissance de 2, telle que "
                "lot × octets_par_exemple ≤ (libre − réserve) Mio, ou 0 si un exemple ne tient pas.\n\n"
                "```python\n" + buggy_src + "```"
            ),
            "donnees": {"code_bogue": buggy_src, "entrees": bug_cases},
            "indices": [
                "Teste à la main avec libre=1124, reserve=100, octets=1 Mio : la réponse est 1024.",
                "1 Mio = 1024 × 1024 octets, pas 10**6.",
                "Relis chaque comparaison : < ou <= ? Et la valeur renvoyée ?",
            ],
        },
        {
            "id": "E5",
            "type": "ordre",
            "etape": "Installer",
            "titre": "Remettre l'installation dans l'ordre du guide",
            "enonce": (
                'Remets ces étapes dans l\'ordre du guide I-1. Réponse : `E5 = "<lettres>"` '
                'dans reponses.toml (ex. "HGFEDCBA").'
            ),
            "donnees": {"etapes": shown},
            "indices": [
                "On ne clone pas sans Git ; on ne synchronise pas sans uv.",
                "La partie Python passe entièrement avant la partie Rust.",
                "Le script de vérification vient juste après la synchronisation.",
            ],
        },
        {
            "id": "E6",
            "type": "expliquer",
            "etape": "Pourquoi figer les versions",
            "titre": "Explication notée",
            "enonce": (
                "Explique au tuteur, en 10 à 20 lignes : pourquoi le projet fige Python, PyTorch et "
                "Rust (uv.lock, rust-toolchain.toml) ; pourquoi deux index PyTorch (CPU sous Linux, "
                "cu132 sous Windows) ; ce qui casserait sans cela ; une limite de l'approche. "
                "Grille sur 20 : exactitude 8, pourquoi 6, limites 4, clarté 2. Si la note ≥ 16, le "
                'tuteur te remet un jeton : `E6 = "<jeton>"`.'
            ),
            "donnees": {"sel_tuteur": new_salt(), "note_min": 16},
            "indices": [
                "Pense à la reproductibilité : même commande, même résultat, sur un clone neuf.",
                "Que se passe-t-il si `pip install torch` choisit une roue CUDA sur une machine sans GPU ?",
                "Limite : un lockfile ne fige pas le pilote NVIDIA ni le système.",
            ],
        },
        {
            "id": "E7",
            "type": "anki",
            "etape": "Révision J+1",
            "titre": "Cartes Anki J+1",
            "enonce": (
                "À faire au moins un jour après avoir commencé I-1, sans notes. Réponds aux 4 cartes "
                "dans l'ordre : `E7 = [r1, r2, r3, r4]` (entiers ou chaînes)."
            ),
            "donnees": {"cartes": [ANKI_POOL[i][0] for i in anki], "idx": anki},
            "indices": [
                "Révise le paquet companions/anki/I-1.csv.",
                "Les chaînes sont comparées en minuscules, espaces normalisés.",
                "Les réponses figurent toutes dans le guide I-1.",
            ],
        },
    ]


SKELETON = '''"""Porte I-1 : ton code (page blanche). Ne regarde pas les solutions.

Lance `uv run python porte.py check I-1` pour tester tes réponses.
"""


def parse_version(text: str) -> tuple[int, int, int]:
    """Exercice E1 : (majeur, mineur, correctif) du premier mot 'a.b[.c]' de `text`."""
    raise NotImplementedError


def tensor_bytes(shape: list[int], dtype: str) -> int:
    """Exercice E2 : nombre d'octets d'un tenseur dense de cette shape et de ce dtype."""
    raise NotImplementedError


# Exercice E4 : colle ici la fonction batch_max de l'énoncé, puis corrige le bug.
'''

ANSWERS_TEMPLATE = """# Porte I-1 : réponses aux exercices sans code.
# Décommente et complète. Format TOML : entiers sans guillemets, chaînes entre guillemets.

# E3 = [0, false]
# E5 = "ABCDEFGH"
# E6 = "jeton-donne-par-le-tuteur"
# E7 = [0, 0, "", ""]
"""


def student_answers(gate: dict[str, Any], student_dir: Path) -> dict[str, Any]:
    by_id = {e["id"]: e for e in gate["exercices"]}
    out: dict[str, Any] = {k: None for k in by_id}
    code = student_dir / "porte_i1.py"
    if code.exists():
        mod = safe_call(lambda: load_student_module(code, "eleve_porte_i1"))
        if mod is not None:
            if hasattr(mod, "parse_version"):
                out["E1"] = safe_call(
                    lambda: [list(mod.parse_version(t)) for t in by_id["E1"]["donnees"]["entrees"]]
                )
            if hasattr(mod, "tensor_bytes"):
                out["E2"] = safe_call(
                    lambda: [
                        mod.tensor_bytes(c["shape"], c["dtype"])
                        for c in by_id["E2"]["donnees"]["entrees"]
                    ]
                )
            if hasattr(mod, "batch_max"):
                out["E4"] = safe_call(
                    lambda: [mod.batch_max(*c) for c in by_id["E4"]["donnees"]["entrees"]]
                )
    toml_path = student_dir / "reponses.toml"
    if toml_path.exists():
        data = safe_call(lambda: tomllib.loads(toml_path.read_text(encoding="utf-8"))) or {}
        for k in ("E3", "E5", "E6", "E7"):
            if k in data:
                out[k] = data[k]
    return out
