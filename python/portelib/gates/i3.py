"""Porte du bloc I-3 (micrograd).

Les expressions sont évaluées avec la classe de l'élève puis comparées à PyTorch float64 ;
la réponse canonique est floor(1000·x) des valeurs et gradients (bords évités à la génération).
"""

from __future__ import annotations

import math
import random
import tomllib
from pathlib import Path
from typing import Any

import torch

from ..core import far_from_edge, floor_milli, load_student_module, new_salt, safe_call

TITRE = "I-3 micrograd : un moteur autograd scalaire fait main"

ANKI_POOL = [
    ("t = tanh(x) = 0.5 : floor(1000 × dérivée locale de tanh) ?", 750),
    ("c = a + a : valeur de dc/da ?", 2),
    (
        "backward parcourt l'ordre topologique dans quel sens : « direct » ou « inverse » ?",
        "inverse",
    ),
    ("Valeur initiale du gradient de la sortie avant la rétropropagation ?", 1),
    ("Paramètres d'un Neuron(3) de micrograd (poids + biais) ?", 4),
    ("Différence centrée : (f(x+h) - f(x-h)) divisé par combien de fois h ?", 2),
    ("y = a*3 ; deux backward ; PyTorch donne a.grad = ?", 6),
    ("Pour propager un gradient vers un parent : « = » ou « += » ?", "+="),
]

EXPR_TEMPLATES = [
    "out = (a * b + c).tanh() * {k} + a ** 2",
    "d = a * b\nout = (d + d * c).tanh() + d - c / a",
    "out = (a * a + {k}).log() * b - (c * b).relu() ** 2 + (b - a).tanh()",
    "d = a + b + c\nout = (d ** 2 + 1).log() + a * b * c - {k} / d",
    "out = ((a - b) * {k}).exp() / (c * c + 1) + b ** 3",
    "d = (a * c).tanh()\ne = d * d + b\nout = e * d - (e + {k}).log()",
]

VALEUR_CORRECT = """class Valeur:
    def __init__(self, data, _prev=()):
        self.data, self.grad, self._prev = float(data), 0.0, _prev
        self._backward = lambda: None

    def __add__(self, other):
        other = other if isinstance(other, Valeur) else Valeur(other)
        out = Valeur(self.data + other.data, (self, other))

        def _backward():
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Valeur) else Valeur(other)
        out = Valeur(self.data * other.data, (self, other))

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __sub__(self, other):
        return self + other * -1

    def __pow__(self, k):
        out = Valeur(self.data ** k, (self,))

        def _backward():
            self.grad += k * self.data ** (k - 1) * out.grad

        out._backward = _backward
        return out

    def tanh(self):
        import math

        t = math.tanh(self.data)
        out = Valeur(t, (self,))

        def _backward():
            self.grad += (1 - t ** 2) * out.grad

        out._backward = _backward
        return out

    def backward(self):
        ordre, vus = [], set()

        def visiter(v):
            if id(v) not in vus:
                vus.add(id(v))
                for p in v._prev:
                    visiter(p)
                ordre.append(v)

        visiter(self)
        self.grad = 1.0
        for v in reversed(ordre):
            v._backward()
"""

VALEUR_BUGS = [
    (
        "            self.grad += out.grad\n            other.grad += out.grad\n",
        "            self.grad = out.grad\n            other.grad = out.grad\n",
    ),
    (
        "            self.grad += other.data * out.grad\n",
        "            self.grad += self.data * out.grad\n",
    ),
    (
        "            self.grad += (1 - t ** 2) * out.grad\n",
        "            self.grad += (1 - t) * out.grad\n",
    ),
    ("        for v in reversed(ordre):\n", "        for v in ordre:\n"),
    (
        "            self.grad += k * self.data ** (k - 1) * out.grad\n",
        "            self.grad += k * self.data ** k * out.grad\n",
    ),
]

E3_EXPRS = [
    "d = a * b + a\nout = (d * c - b).tanh() * 3 + d ** 2",
    "d = (a + b).tanh()\nout = d * d * c + b ** 3 + a * a",
    "d = a * b\ne = d + d\nout = (e * c - b).tanh() + d ** 2",
]

BACKWARD_STEPS = [
    "Construire l'ordre topologique des nœuds à partir de la sortie",
    "Remettre à zéro le gradient des nœuds intermédiaires",
    "Mettre le gradient de la sortie à 1",
    "Parcourir les nœuds dans l'ordre topologique inverse",
    "Appeler la règle locale _backward de chaque nœud (avec +=)",
]

NUM_FUNCS = [
    "lambda x: x ** 3 - 2 * x",
    "lambda x: math.sin(x) * math.exp(x / 3)",
    "lambda x: math.log(x * x + 1) + 1 / (1 + math.exp(-x))",
    "lambda x: math.tanh(2 * x) * x ** 2",
    "lambda x: math.sqrt(x * x + 4) - math.cos(3 * x)",
]


# ---------------------------------------------------------------- évaluation


def _exec_class(src: str, name: str):
    ns: dict[str, Any] = {}
    exec(compile(src, f"<{name}>", "exec"), ns)  # noqa: S102 - code généré par nous
    return ns[name]


def eval_expr(src: str, cls, vals: dict[str, float]) -> list[int] | None:
    """Évalue l'expression avec la classe donnée ; renvoie floor(1000·x) de out, a.grad, b.grad, c.grad."""
    ns: dict[str, Any] = {k: cls(v) for k, v in vals.items()}
    exec(src, ns)  # noqa: S102 - expressions générées par la porte
    out = ns["out"]
    out.backward()
    return [floor_milli(out.data)] + [floor_milli(ns[k].grad) for k in ("a", "b", "c")]


def torch_expr(src: str, vals: dict[str, float]) -> list[float]:
    ns: dict[str, Any] = {
        k: torch.tensor(v, dtype=torch.float64, requires_grad=True) for k, v in vals.items()
    }
    leaves = dict(ns)
    exec(src, ns)  # noqa: S102
    ns["out"].backward()
    return [ns["out"].item()] + [leaves[k].grad.item() for k in ("a", "b", "c")]


def expr_ok(src: str, vals: dict[str, float]) -> bool:
    try:
        vs = torch_expr(src, vals)
    except Exception:  # noqa: BLE001
        return False
    return all(math.isfinite(v) and abs(v) < 1e5 and far_from_edge(v) for v in vs)


def torch_floor(src: str, vals: dict[str, float]) -> list[int]:
    return [floor_milli(v) for v in torch_expr(src, vals)]


def num_ref(fsrc: str, x: float) -> float:
    f = eval(fsrc, {"math": math})  # noqa: S307 - fonctions générées par la porte
    h = 1e-5
    return (f(x + h) - f(x - h)) / (2 * h)


# ------------------------------------------------------------------ génération


def _vals(rng: random.Random) -> dict[str, float]:
    return {k: round(rng.uniform(0.3, 2.0) * rng.choice([1, 1, -1]), 3) for k in "abc"}


def generate(rng: random.Random) -> list[dict[str, Any]]:
    exprs = []
    for tpl in rng.sample(EXPR_TEMPLATES, 4):
        while True:
            src = tpl.format(k=round(rng.uniform(0.5, 3.0), 2))
            vals = _vals(rng)
            if expr_ok(src, vals):
                exprs.append({"code": src, "valeurs": vals})
                break
    nums = []
    for fsrc in rng.sample(NUM_FUNCS, 3):
        while True:
            x = round(rng.uniform(0.2, 2.5), 3)
            if far_from_edge(num_ref(fsrc, x)):
                nums.append({"f": fsrc, "x": x})
                break
    good = _exec_class(VALEUR_CORRECT, "Valeur")
    while True:
        old, new = rng.choice(VALEUR_BUGS)
        buggy = VALEUR_CORRECT.replace(old, new, 1)
        bad = _exec_class(buggy, "Valeur")
        cases = []
        for src in E3_EXPRS:
            while True:
                vals = {k: round(rng.uniform(0.3, 1.5), 3) for k in "abc"}
                if expr_ok(src, vals):
                    cases.append({"code": src, "valeurs": vals})
                    break
        ref = [eval_expr(c["code"], good, c["valeurs"]) for c in cases]
        if ref != [torch_floor(c["code"], c["valeurs"]) for c in cases]:
            continue
        badv = [
            safe_call(lambda c=c, bad=bad: eval_expr(c["code"], bad, c["valeurs"])) for c in cases
        ]
        if badv != ref:
            break
    nin = rng.randint(2, 10)
    nouts = [rng.choice([4, 8, 16, 32]) for _ in range(rng.randint(1, 3))] + [rng.randint(1, 3)]
    letters = "ABCDE"
    perm = list(range(5))
    rng.shuffle(perm)
    shown = {letters[i]: BACKWARD_STEPS[p] for i, p in enumerate(perm)}
    anki = rng.sample(range(len(ANKI_POOL)), 4)
    return [
        {
            "id": "E1",
            "type": "code",
            "etape": "Le nœud Value",
            "titre": "Ta classe Value",
            "enonce": (
                "Dans `exercises/I-3/porte_i3.py`, écris `class Value` (data, grad, backward) avec +, -, *, /, "
                "** (exposant constant), opérandes Python à gauche comme à droite, tanh, relu, exp, log. La "
                "porte évalue 4 expressions, appelle `out.backward()` et lit out.data, a.grad, b.grad, c.grad."
            ),
            "donnees": {"expressions": exprs},
            "indices": [
                "Commence par __add__ et __mul__ ; - et / s'écrivent avec eux (a - b = a + (-1)*b, a / b = a * b**-1).",
                "__radd__, __rmul__, __rsub__, __rtruediv__ gèrent 2 * a, 1 - a, 3 / a.",
                "Compare chaque expression avec PyTorch en float64 avant de relancer la porte.",
            ],
        },
        {
            "id": "E2",
            "type": "code",
            "etape": "Vérifier par la dérivée numérique",
            "titre": "numerical_grad",
            "enonce": (
                "Implémente `numerical_grad(f, x, h=1e-5) -> float` par différence centrée. La porte "
                "l'appelle sur 3 fonctions et garde floor(1000·résultat)."
            ),
            "donnees": {"cas": nums},
            "indices": [
                "Différence centrée : (f(x + h) - f(x - h)) / (2 h).",
                "La différence avant (f(x+h) - f(x)) / h est moins précise : erreur en h au lieu de h².",
                "Garde h = 1e-5 : plus petit, l'arrondi flottant domine.",
            ],
        },
        {
            "id": "E3",
            "type": "bug",
            "etape": "Déboguer un moteur autograd",
            "titre": "Réparer Valeur",
            "enonce": (
                "Ce mini-moteur contient exactement un bug. Copie la classe dans `exercises/I-3/porte_i3.py`, "
                "corrige-la (même nom, `Valeur`). La porte calcule 3 expressions avec elle.\n\n```python\n"
                + buggy
                + "```"
            ),
            "donnees": {"code_bogue": buggy, "cas": cases},
            "indices": [
                "Teste c = a + a : dc/da doit valoir 2.",
                "Compare chaque règle locale à la dérivée apprise : d(ab)/da = b, d tanh = 1 - t², d x^k = k x^(k-1).",
                "Dans quel sens parcourt-on l'ordre topologique ?",
            ],
        },
        {
            "id": "E4",
            "type": "calcul",
            "etape": "Neurone, couche, MLP",
            "titre": "Paramètres d'un MLP micrograd",
            "enonce": f"Nombre de paramètres de `MLP({nin}, {nouts})` (micrograd : chaque neurone a un poids par entrée et un biais) ? `E4 = <entier>`.",
            "donnees": {"nin": nin, "nouts": nouts},
            "indices": [
                "Une couche Layer(nin, nout) a nout neurones de nin + 1 paramètres.",
                "L'entrée d'une couche est la sortie de la précédente.",
                "Vérifie avec len(MLP(...).parameters()).",
            ],
        },
        {
            "id": "E5",
            "type": "ordre",
            "etape": "Tri topologique et backward",
            "titre": "Les étapes de backward()",
            "enonce": 'Remets dans l\'ordre du guide les étapes de `backward()`. `E5 = "<lettres>"`.',
            "donnees": {"etapes": shown},
            "indices": [
                "On ne peut rien propager sans savoir dans quel ordre visiter les nœuds.",
                "La graine du calcul est dL/dL.",
                "Les règles locales s'appliquent pendant le parcours.",
            ],
        },
        {
            "id": "E6",
            "type": "expliquer",
            "etape": "Pourquoi +=",
            "titre": "Explication notée",
            "enonce": (
                "Explique au tuteur (10 à 20 lignes) : la règle de la chaîne sur un graphe, pourquoi un nœud "
                "réutilisé exige +=, pourquoi l'ordre topologique inverse, pourquoi seules les feuilles "
                "accumulent d'un backward à l'autre, et ce qui rend micrograd lent (expérience 4). Grille /20 : "
                'exactitude 8, pourquoi 6, limites 4, clarté 2. Note ≥ 16 → jeton `E6 = "..."`.'
            ),
            "donnees": {"sel_tuteur": new_salt(), "note_min": 16},
            "indices": [
                "Expérience 2 : c = a + a donne 1 au lieu de 2 avec =.",
                "Un nœud ne peut propager vers ses parents que lorsque tout son gradient est connu.",
                "27 458 nœuds Python pour 40 points et 337 paramètres.",
            ],
        },
        {
            "id": "E7",
            "type": "anki",
            "etape": "Révision J+1",
            "titre": "Cartes Anki J+1",
            "enonce": "Au moins un jour après le début de I-3, sans notes : `E7 = [r1, r2, r3, r4]`.",
            "donnees": {"cartes": [ANKI_POOL[i][0] for i in anki], "idx": anki},
            "indices": [
                "Révise companions/anki/I-3.csv.",
                "La réponse attendue est le début du dos de la carte, avant le tiret long.",
                'Les nombres s\'écrivent sans guillemets, les mots entre guillemets : [750, "inverse", ...].',
            ],
        },
    ]


SKELETON = '''"""Porte I-3 : ton code (page blanche). Lance `uv run python porte.py check I-3`."""

import math


class Value:
    """E1 : nœud scalaire (data, grad), opérateurs + - * / ** et tanh, relu, exp, log ; backward()."""

    def __init__(self, data, _prev=()):
        raise NotImplementedError


def numerical_grad(f, x, h=1e-5):
    """E2 : dérivée de f en x par différence centrée."""
    raise NotImplementedError


# E3 : colle ici la classe Valeur de l'énoncé, puis corrige le bug.
'''

ANSWERS_TEMPLATE = """# Porte I-3 : réponses sans code.
# E4 = 0
# E5 = "ABCDE"
# E6 = "jeton-du-tuteur"
# E7 = ["", 0, "", 0]
"""


def student_answers(gate: dict[str, Any], student_dir: Path) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    out: dict[str, Any] = {k: None for k in ex}
    code = student_dir / "porte_i3.py"
    if code.exists():
        mod = safe_call(lambda: load_student_module(code, "eleve_porte_i3"))
        if mod is not None:
            if hasattr(mod, "Value"):
                out["E1"] = safe_call(
                    lambda: [
                        eval_expr(c["code"], mod.Value, c["valeurs"])
                        for c in ex["E1"]["donnees"]["expressions"]
                    ]
                )
            if hasattr(mod, "numerical_grad"):
                out["E2"] = safe_call(
                    lambda: [
                        floor_milli(mod.numerical_grad(eval(c["f"], {"math": math}), c["x"]))  # noqa: S307
                        for c in ex["E2"]["donnees"]["cas"]
                    ]
                )
            if hasattr(mod, "Valeur"):
                out["E3"] = safe_call(
                    lambda: [
                        eval_expr(c["code"], mod.Valeur, c["valeurs"])
                        for c in ex["E3"]["donnees"]["cas"]
                    ]
                )
    toml_path = student_dir / "reponses.toml"
    if toml_path.exists():
        data = safe_call(lambda: tomllib.loads(toml_path.read_text(encoding="utf-8"))) or {}
        for k in ("E4", "E5", "E6", "E7"):
            if k in data:
                out[k] = data[k]
    return out
