"""Porte du bloc S1-6 (GPT-2 124M complet). Sa clé ouvre l'examen S1-EXAM.

Sorties réelles comparées par floor(1000·x), tirages gardés seulement loin des bords (marge 0,02).
"""

from __future__ import annotations

import math
import random
import tomllib
from pathlib import Path
from typing import Any

import torch

from ..core import far_from_edge, floor_milli, load_student_module, new_salt, safe_call

TITRE = "S1-6 GPT-2 124M complet : du texte aux logits, puis génération"

ANKI_POOL = [
    ("Paramètres de GPT-2 124M (poids de sortie liés à wte) ?", 124439808),
    ("Paramètres de GPT-2 124M sans liaison des poids ?", 163037184),
    ("Taille du vocabulaire de GPT-2 ?", 50257),
    ("Contexte maximal de GPT-2 124M, en tokens ?", 1024),
    ("Init GPT-2 des c_proj pour L = 12 : 0,02 / sqrt(…) ?", 24),
    ("Perte initiale attendue d'un GPT-2 non entraîné, arrondie à l'entier ?", 11),
    ("lm_head a-t-il un biais dans GPT-2 : « oui » ou « non » ?", "non"),
    ("Nom du module juste avant lm_head ?", "ln_f"),
]

GPT_CORRECT = """class GPTBogue(torch.nn.Module):
    def __init__(self, V, ctx, C, h, L):
        super().__init__()
        self.wte = torch.nn.Embedding(V, C)
        self.wpe = torch.nn.Embedding(ctx, C)
        self.h = torch.nn.ModuleList(TransformerBlock(C, h, ctx) for _ in range(L))
        self.ln_f = torch.nn.LayerNorm(C)
        self.lm_head = torch.nn.Linear(C, V, bias=False)
        self.lm_head.weight = self.wte.weight

    def forward(self, idx):
        B, T = idx.shape
        pos = torch.arange(T)
        x = self.wte(idx) + self.wpe(pos)
        for block in self.h:
            x = block(x)
        x = self.ln_f(x)
        return self.lm_head(x)
"""

GPT_BUGS = [
    ("        x = self.wte(idx) + self.wpe(pos)\n", "        x = self.wte(idx)\n"),
    ("        x = self.ln_f(x)\n", ""),
    ("        x = self.wte(idx) + self.wpe(pos)\n", "        x = self.wte(idx) + self.wpe(idx)\n"),
    ("        pos = torch.arange(T)\n", "        pos = torch.arange(1, T + 1)\n"),
    ("        self.lm_head.weight = self.wte.weight\n", ""),
]

# Petit GPT de la porte : V = 9 < ctx = 10, pour qu'un bug wpe(idx) ne plante pas.
MINI = {"V": 9, "ctx": 10, "C": 6, "h": 2, "L": 2, "T": 5}

BLOCK_PARAMS = {
    "ln_1.weight": lambda C: (C,),
    "ln_1.bias": lambda C: (C,),
    "attn.c_attn.weight": lambda C: (3 * C, C),
    "attn.c_attn.bias": lambda C: (3 * C,),
    "attn.c_proj.weight": lambda C: (C, C),
    "attn.c_proj.bias": lambda C: (C,),
    "ln_2.weight": lambda C: (C,),
    "ln_2.bias": lambda C: (C,),
    "mlp.c_fc.weight": lambda C: (4 * C, C),
    "mlp.c_fc.bias": lambda C: (4 * C,),
    "mlp.c_proj.weight": lambda C: (C, 4 * C),
    "mlp.c_proj.bias": lambda C: (C,),
}


def _exec_class(src: str, name: str):
    from s1.s1_5_block import TransformerBlock

    ns: dict[str, Any] = {"torch": torch, "math": math, "TransformerBlock": TransformerBlock}
    exec(compile(src, f"<{name}>", "exec"), ns)  # noqa: S102 - code généré par nous
    return ns[name]


def canon(vals) -> list:
    if isinstance(vals, list | tuple):
        return [canon(v) for v in vals]
    return floor_milli(float(vals))


def _flat(x) -> list[float]:
    if isinstance(x, list | tuple):
        return [v for item in x for v in _flat(item)]
    return [float(x)]


def _all_far(vals) -> bool:
    return all(math.isfinite(v) and far_from_edge(v) for v in _flat(vals))


def gpt_shapes(V: int, ctx: int, C: int, L: int) -> dict[str, tuple[int, ...]]:
    shapes = {"wte.weight": (V, C), "wpe.weight": (ctx, C)}
    for i in range(L):
        shapes.update({f"h.{i}.{n}": f(C) for n, f in BLOCK_PARAMS.items()})
    shapes.update({"ln_f.weight": (C,), "ln_f.bias": (C,)})
    return shapes


def gpt_state(seed: int, V: int, ctx: int, C: int, L: int, T: int) -> dict[str, torch.Tensor]:
    """Poids et entrée tirés d'une graine (float64) ; gamma des LayerNorm autour de 1."""
    g = torch.Generator().manual_seed(seed)
    out = {}
    for n, shape in gpt_shapes(V, ctx, C, L).items():
        t = torch.randn(*shape, generator=g, dtype=torch.float64) * 0.4
        if n.endswith("weight") and ("ln_" in n):
            t = 1 + 0.2 * t
        if n in ("wte.weight", "wpe.weight"):
            t = t * 2.0
        out[n] = t
    out["idx"] = torch.randint(0, V, (1, T), generator=g)
    return out


def load_state(m: torch.nn.Module, st: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for n, t in st.items():
            if n != "idx":
                m.get_parameter(n).copy_(t)


def run_gpt(cls, d: dict) -> list:
    st = gpt_state(d["seed"], d["V"], d["ctx"], d["C"], d["L"], d["T"])
    m = cls(d["V"], d["ctx"], d["C"], d["h"], d["L"]).double().eval()
    load_state(m, st)
    with torch.no_grad():
        out = m(st["idx"])
    return canon(out.tolist())


def count_params(V: int, ctx: int, C: int, L: int, tie: bool) -> int:
    n = V * C + ctx * C + L * (12 * C * C + 13 * C) + 2 * C
    return n if tie else n + V * C


def hand_generate(table: list[list[int]], start: list[int], n: int, ctx: int) -> list[int]:
    """Le « modèle » de E4 : lit le plus ancien token de sa fenêtre, prédit argmax de sa ligne."""
    seq = list(start)
    for _ in range(n):
        window = seq[-ctx:]
        row = table[window[0]]
        seq.append(max(range(len(row)), key=row.__getitem__))
    return seq[len(start) :]


def hidden_model(seed: int, V: int, ctx: int):
    """Le modèle caché de E6 : un petit GPT de référence aux poids tirés d'une graine."""
    from s1.s1_6_gpt import GPTConfig, GPTModel

    m = GPTModel(
        GPTConfig(vocab_size=V, context_length=ctx, d_model=8, n_heads=2, n_layers=1, dropout=0.0)
    ).eval()
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.5)
    return m


def ref_generate(model, idx: torch.Tensor, n: int, ctx: int) -> torch.Tensor:
    with torch.no_grad():
        for _ in range(n):
            logits = model(idx[:, -ctx:])
            idx = torch.cat([idx, logits[:, -1].argmax(-1, keepdim=True)], dim=1)
    return idx


def run_generation(fn, d: dict) -> list:
    model = hidden_model(d["seed"], d["V"], d["ctx"])
    idx = torch.tensor(d["prompt"], dtype=torch.long)
    out = fn(model, idx, d["n"], d["ctx"])
    return [[int(t) for t in row] for row in out.tolist()]


def _margins_ok(d: dict) -> bool:
    """Chaque argmax doit gagner nettement (pas d'égalité fragile en float32)."""
    model = hidden_model(d["seed"], d["V"], d["ctx"])
    idx = torch.tensor(d["prompt"], dtype=torch.long)
    with torch.no_grad():
        for _ in range(d["n"]):
            logits = model(idx[:, -d["ctx"] :])[:, -1]
            top2 = logits.topk(2, dim=-1).values
            if float((top2[:, 0] - top2[:, 1]).min()) < 1e-2:
                return False
            idx = torch.cat([idx, logits.argmax(-1, keepdim=True)], dim=1)
    return True


# ------------------------------------------------------------------ génération


def generate(rng: random.Random) -> list[dict[str, Any]]:
    while True:
        e1 = {
            "B": rng.choice([2, 4, 8, 16, 32]),
            "T": rng.choice([64, 128, 256, 512, 1024]),
            "V": rng.choice([50257, 50304, 32000, 100277]),
        }
        mio = e1["B"] * e1["T"] * e1["V"] * 4 / 2**20
        if far_from_edge(mio):
            break
    configs = []
    for tie in (True, True, False):
        configs.append(
            {
                "V": rng.choice([50257, 32000, 50304, 100277]),
                "ctx": rng.choice([256, 512, 1024, 2048]),
                "C": rng.choice([256, 384, 512, 768, 1024]),
                "L": rng.choice([4, 6, 8, 12, 24]),
                "lie": tie,
            }
        )
    while True:
        e3 = {
            "L": rng.choice([6, 12, 24, 36, 48]),
            "k": 0,
            "s0": round(rng.uniform(0.02, 0.05), 3),
            "s": round(rng.uniform(0.2, 0.5), 2),
        }
        e3["k"] = rng.randint(1, e3["L"])
        naive = math.sqrt(e3["s0"] ** 2 + 2 * e3["k"] * e3["s"] ** 2)
        gpt2 = math.sqrt(e3["s0"] ** 2 + e3["k"] * e3["s"] ** 2 / e3["L"])
        if far_from_edge(naive) and far_from_edge(gpt2):
            break
    while True:
        V4 = 5
        table = [rng.sample(range(-9, 10), V4) for _ in range(V4)]
        e4 = {"table": table, "debut": [rng.randrange(V4) for _ in range(3)], "n": 5, "ctx": 3}
        gen4 = hand_generate(table, e4["debut"], e4["n"], e4["ctx"])
        if len(set(gen4)) >= 3:
            break
    good = _exec_class(GPT_CORRECT, "GPTBogue")
    while True:
        d5 = {"seed": rng.randint(1, 10**6), **MINI}
        st = gpt_state(d5["seed"], d5["V"], d5["ctx"], d5["C"], d5["L"], d5["T"])
        m = good(d5["V"], d5["ctx"], d5["C"], d5["h"], d5["L"]).double().eval()
        load_state(m, st)
        with torch.no_grad():
            raw = m(st["idx"]).tolist()
        if not _all_far(raw):
            continue
        ref = run_gpt(good, d5)
        old, new = rng.choice(GPT_BUGS)
        buggy = GPT_CORRECT.replace(old, new, 1)
        bad = _exec_class(buggy, "GPTBogue")
        if safe_call(lambda bad=bad, d5=d5: run_gpt(bad, d5)) != ref:
            break
    while True:
        d6 = {"seed": rng.randint(1, 10**6), "V": 13, "ctx": 5, "n": 6}
        d6["prompt"] = [[rng.randrange(13) for _ in range(4)] for _ in range(2)]
        if _margins_ok(d6):
            break
    anki = rng.sample(range(len(ANKI_POOL)), 4)
    return [
        {
            "id": "E1",
            "type": "calcul",
            "etape": "Du texte aux logits",
            "titre": "Shapes et mémoire des logits",
            "enonce": (
                "Un batch de B séquences de T tokens entre dans un GPT au vocabulaire V. Donne la shape "
                "des logits, celle de `logits[:, -1, :]` (utilisée pour générer) et la mémoire des "
                "logits en float32, en Mio (2^20 octets), sous forme floor(1000·x). "
                "`E1 = [[d1, d2, d3], [d1, d2], m]`."
            ),
            "donnees": e1,
            "indices": [
                "Un score par mot du vocabulaire, pour chaque position de chaque séquence.",
                "[:, -1, :] garde seulement la dernière position.",
                "B × T × V nombres de 4 octets, divisés par 1 048 576.",
            ],
        },
        {
            "id": "E2",
            "type": "calcul",
            "etape": "Compter 124 M",
            "titre": "Paramètres d'un GPT",
            "enonce": (
                "Pour chaque configuration (biais compris, LayerNorm finale comprise), nombre de "
                "paramètres. « lie » indique si lm_head partage les poids de wte. "
                "`E2 = [p1, p2, p3]`."
            ),
            "donnees": {"configs": configs},
            "indices": [
                "wte : V·C ; wpe : ctx·C ; un bloc : 12C² + 13C (S1-5).",
                "ln_f : 2C. lm_head n'a pas de biais.",
                "Sans liaison, ajoute V·C pour lm_head.",
            ],
        },
        {
            "id": "E3",
            "type": "calcul",
            "etape": "Initialiser comme GPT-2",
            "titre": "Écart-type du flux résiduel",
            "enonce": (
                "Modèle simplifié : le flux résiduel part d'un écart-type s0 ; chaque sous-couche "
                "(2 par bloc) ajoute une contribution indépendante d'écart-type s (init naïve) ou "
                "s / sqrt(2L) (init GPT-2). Après k blocs sur L, donne les deux écarts-types, sous "
                "forme floor(1000·x). `E3 = [naif, gpt2]`."
            ),
            "donnees": e3,
            "indices": [
                "Des contributions indépendantes : les variances s'additionnent.",
                "Après k blocs : 2k contributions.",
                "Init GPT-2 : chaque contribution a la variance s² / (2L).",
            ],
        },
        {
            "id": "E4",
            "type": "calcul",
            "etape": "Générer, token par token",
            "titre": "Génération gloutonne à la main",
            "enonce": (
                "Un « modèle » jouet sur 5 tokens (0 à 4) ne voit que les ctx derniers tokens et lit "
                "seulement le PLUS ANCIEN token de cette fenêtre : s'il vaut a, les logits du token "
                "suivant sont la ligne a de la table. Génère n tokens en glouton à partir de « debut ». "
                "`E4 = [t1, t2, t3, t4, t5]`."
            ),
            "donnees": e4,
            "indices": [
                "À chaque pas : fenêtre = les ctx derniers tokens de la séquence actuelle.",
                "Le plus ancien de la fenêtre choisit la ligne ; argmax = position du maximum.",
                "Le token généré s'ajoute à la séquence avant le pas suivant.",
            ],
        },
        {
            "id": "E5",
            "type": "bug",
            "etape": "Assembler GPT-2",
            "titre": "GPTBogue",
            "enonce": (
                "Ce GPT contient exactement un bug. Copie-le dans `exercises/S1-6/porte_s1_6.py` "
                "(même nom ; importe `TransformerBlock` depuis `s1.s1_5_block`) et corrige-le. La "
                "porte charge ses propres poids (wte, wpe, h.*, ln_f) et compare floor(1000·x) des "
                "logits.\n\n```python\n" + buggy + "```"
            ),
            "donnees": {"code_bogue": buggy, **d5},
            "indices": [
                "Entrée du premier bloc : embedding du token + embedding de sa position 0, 1, 2…",
                "Entre le dernier bloc et la tête, GPT-2 normalise une dernière fois.",
                "La porte ne charge pas lm_head : il doit être le même tenseur que wte.",
            ],
        },
        {
            "id": "E6",
            "type": "code",
            "etape": "Coder la boucle de génération",
            "titre": "generate_greedy",
            "enonce": (
                "Dans `exercises/S1-6/porte_s1_6.py`, écris "
                "`generate_greedy(model, idx, max_new_tokens, context_length)` : idx (B, T) entiers ; "
                "renvoie (B, T + max_new_tokens). La porte l'appelle avec un petit GPT caché "
                "(contexte 5, prompt de 4 tokens, 6 nouveaux tokens) et compare les tokens."
            ),
            "donnees": d6,
            "indices": [
                "Recadre à chaque pas : idx[:, -context_length:].",
                "Seule la dernière position compte : logits[:, -1, :].",
                "argmax(dim=-1, keepdim=True), puis torch.cat sur la dimension 1.",
            ],
        },
        {
            "id": "E7",
            "type": "expliquer",
            "etape": "Mémoire, vitesse et limites",
            "titre": "Explication notée",
            "enonce": (
                "Explique au tuteur (10 à 20 lignes) : d'où viennent les 124 439 808 paramètres et "
                "ce que change la liaison wte/lm_head ; pourquoi les c_proj sont initialisés plus "
                "petits ; pourquoi la perte initiale vaut environ ln V et pourquoi le texte généré "
                "est du charabia ; pourquoi générer après 1000 tokens est lent sans cache KV. "
                'Grille /20 : exactitude 8, pourquoi 6, limites 4, clarté 2. Note ≥ 16 -> jeton `E7 = "..."`.'
            ),
            "donnees": {"sel_tuteur": new_salt(), "note_min": 16},
            "indices": [
                "wte porte 31 % des paramètres ; sans liaison, il y en aurait 163 037 184.",
                "Après 12 blocs, le flux résiduel valait 0,294 avec l'init GPT-2 contre 1,576 sans.",
                "Perte initiale mesurée : 10,93 pour ln V = 10,82.",
            ],
        },
        {
            "id": "E8",
            "type": "anki",
            "etape": "Révision J+1",
            "titre": "Cartes Anki J+1",
            "enonce": "Au moins un jour après le début de S1-6, sans notes : `E8 = [r1, r2, r3, r4]`.",
            "donnees": {"cartes": [ANKI_POOL[i][0] for i in anki], "idx": anki},
            "indices": [
                "Révise companions/anki/S1-6.csv.",
                "La réponse attendue est le début du dos de la carte, avant le tiret long.",
                "Les nombres sans guillemets ni espaces, les mots entre guillemets.",
            ],
        },
    ]


SKELETON = '''"""Porte S1-6 : ton code. Lance `uv run python porte.py check S1-6`."""

import torch  # noqa: F401
from s1.s1_5_block import TransformerBlock  # noqa: F401


def generate_greedy(model, idx, max_new_tokens, context_length):
    """E6 : (B, T) -> (B, T + max_new_tokens), argmax de la dernière position à chaque pas."""
    raise NotImplementedError


# E5 : colle ici GPTBogue de l'énoncé, puis corrige le bug.
'''

ANSWERS_TEMPLATE = """# Porte S1-6 : réponses sans code.
# E1 = [[0, 0, 0], [0, 0], 0]
# E2 = [0, 0, 0]
# E3 = [0, 0]
# E4 = [0, 0, 0, 0, 0]
# E7 = "jeton-du-tuteur"
# E8 = [0, 0, "", ""]
"""


def student_answers(gate: dict[str, Any], student_dir: Path) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    out: dict[str, Any] = {k: None for k in ex}
    code = student_dir / "porte_s1_6.py"
    if code.exists():
        mod = safe_call(lambda: load_student_module(code, "eleve_porte_s1_6"))
        if mod is not None:
            if hasattr(mod, "GPTBogue"):
                out["E5"] = safe_call(lambda: run_gpt(mod.GPTBogue, ex["E5"]["donnees"]))
            if hasattr(mod, "generate_greedy"):
                out["E6"] = safe_call(
                    lambda: run_generation(mod.generate_greedy, ex["E6"]["donnees"])
                )
    toml_path = student_dir / "reponses.toml"
    if toml_path.exists():
        data = safe_call(lambda: tomllib.loads(toml_path.read_text(encoding="utf-8"))) or {}
        for k in ("E1", "E2", "E3", "E4", "E7", "E8"):
            if k in data:
                out[k] = data[k]
    return out
