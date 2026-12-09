"""Porte du bloc S2-3 (poids publiés de GPT-2). Sa clé ouvre S2-4.

Réponses entières quand c'est possible ; sorties réelles comparées par floor(1000·x), tirages
gardés seulement loin des bords (marge 0,02) ; chaque bug connu doit changer la réponse sur les
données tirées (leçon d'ERR-0014). Aucun exercice ne demande les vrais poids (548 Mo).
"""

from __future__ import annotations

import math
import random
import tomllib
from pathlib import Path
from typing import Any

import torch

from ..core import far_from_edge, floor_milli, load_student_module, new_salt, safe_call

TITRE = "S2-3 Poids OpenAI : charger GPT-2 124M"

ANKI_POOL = [
    ("Nombre de tenseurs dans le fichier publié de GPT-2 124M ?", 160),
    ("Combien de ces tenseurs sont des masques attn.bias ?", 12),
    ("Forme de h.0.attn.c_attn.weight dans le fichier ? (écris 768x2304)", "768x2304"),
    (
        "Quel poids de chaque bloc se charge sans erreur même non transposé ? (nom court)",
        "attn.c_proj",
    ),
    ("Le fichier publié contient-il lm_head.weight ? (oui/non)", "non"),
    ("Taille de l'en-tête JSON du fichier publié, en octets ?", 14283),
    ("Dimension d'une tête d'attention, pour toutes les tailles de GPT-2 ?", 64),
    ("Paramètres de GPT-2 124M (tête liée) ?", 124439808),
]

MINI = {"V": 11, "ctx": 6, "C": 8, "h": 2, "L": 2}
CONV1D = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")


def _far_nonzero(vals: list[float]) -> bool:
    return all(v == 0.0 or (math.isfinite(v) and far_from_edge(v)) for v in vals)


def _exec_fn(src: str, name: str):
    ns: dict[str, Any] = {"torch": torch}
    exec(compile(src, f"<{name}>", "exec"), ns)  # noqa: S102 - code généré par nous
    return ns[name]


# ------------------------------------------------------------------ E1 : le fichier


def file_inventory(V: int, ctx: int, C: int, L: int, n_header: int) -> list[int]:
    """[paramètres (tête liée), tenseurs du fichier, octets du fichier] pour un GPT-2 publié."""
    params = V * C + ctx * C + L * (12 * C * C + 13 * C) + 2 * C
    tensors = 13 * L + 4  # 12 paramètres + 1 masque par bloc ; wte, wpe, ln_f (2)
    size = 8 + n_header + 4 * (params + L * ctx * ctx)
    return [params, tensors, size]


# ------------------------------------------------------------------ E2 : Conv1D


def conv1d_vs_linear(x: list[int], W: list[list[int]], b: list[int]) -> list[list[int]]:
    n = len(x)
    conv = [sum(x[i] * W[i][j] for i in range(n)) + b[j] for j in range(n)]  # x @ W + b
    wrong = [sum(x[i] * W[j][i] for i in range(n)) + b[j] for j in range(n)]  # x @ W.T + b
    return [conv, wrong]


# ------------------------------------------------------------------ E3, E4 : modèle caché


def hf_state(seed: int, prefix: str = "", lm_head: bool = False) -> dict[str, torch.Tensor]:
    """Mini-GPT au format du fichier publié : Conv1D (entrée, sortie), masques attn.bias."""
    g = torch.Generator().manual_seed(seed)
    V, ctx, C, L = MINI["V"], MINI["ctx"], MINI["C"], MINI["L"]

    def r(*shape):
        return torch.randn(*shape, generator=g) * 0.3

    sd = {"wte.weight": r(V, C) * 1.6, "wpe.weight": r(ctx, C) * 1.6}
    for i in range(L):
        q = f"h.{i}."
        sd.update(
            {
                q + "ln_1.weight": 1 + r(C),
                q + "ln_1.bias": r(C),
                q + "attn.bias": torch.tril(torch.ones(ctx, ctx)).view(1, 1, ctx, ctx),
                q + "attn.c_attn.weight": r(C, 3 * C),
                q + "attn.c_attn.bias": r(3 * C),
                q + "attn.c_proj.weight": r(C, C) * 2,
                q + "attn.c_proj.bias": r(C),
                q + "ln_2.weight": 1 + r(C),
                q + "ln_2.bias": r(C),
                q + "mlp.c_fc.weight": r(C, 4 * C),
                q + "mlp.c_fc.bias": r(4 * C),
                q + "mlp.c_proj.weight": r(4 * C, C),
                q + "mlp.c_proj.bias": r(C),
            }
        )
    sd["ln_f.weight"] = 1 + r(C)
    sd["ln_f.bias"] = r(C)
    out = {prefix + k: v for k, v in sd.items()}
    if lm_head:
        out["lm_head.weight"] = sd["wte.weight"].clone()
    return out


def mini_model():
    from s1.s1_6_gpt import GPTConfig, GPTModel

    cfg = GPTConfig(
        vocab_size=MINI["V"],
        context_length=MINI["ctx"],
        d_model=MINI["C"],
        n_heads=MINI["h"],
        n_layers=MINI["L"],
        dropout=0.0,
    )
    return GPTModel(cfg).eval()


def ref_convert(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out = {}
    for name, t in sd.items():
        k = name.removeprefix("transformer.")
        parts = k.split(".")
        if (len(parts) == 4 and parts[2] == "attn" and parts[3] in ("bias", "masked_bias")) or (
            k == "lm_head.weight"
        ):
            continue
        out[k] = t.T if k.endswith(CONV1D) else t
    out["lm_head.weight"] = out["wte.weight"]
    return out


def _logits(model, idx: list[list[int]]) -> list[int]:
    with torch.no_grad():
        out = model(torch.tensor(idx))[:, -1, :]  # dernière position : (B, V)
    return [floor_milli(float(v)) for v in out.reshape(-1)]


def _raw_last(model, idx: list[list[int]]) -> list[float]:
    with torch.no_grad():
        return [float(v) for v in model(torch.tensor(idx))[:, -1, :].reshape(-1)]


def run_convert(fn, d: dict) -> list[int]:
    sd = hf_state(d["seed"], d["prefix"], d["lm_head"])
    ours = fn(sd)
    m = mini_model()
    m.load_state_dict(ours, strict=True)
    return _logits(m, d["idx"])


LOAD_CORRECT = """def load_checked(model, ours):
    target = model.state_dict()
    missing = sorted(set(target) - set(ours))
    extra = sorted(set(ours) - set(target))
    if missing or extra:
        raise KeyError(f"clés manquantes {missing}, clés en trop {extra}")
    for k, t in ours.items():
        if tuple(t.shape) != tuple(target[k].shape):
            raise ValueError(f"{k} : forme {tuple(t.shape)}, {tuple(target[k].shape)} attendue")
    params = dict(model.named_parameters(remove_duplicate=False))
    with torch.no_grad():
        for k, t in ours.items():
            params[k].copy_(t)
    return model
"""

LOAD_BUGS = [
    # vérifier les formes en copiant : un échec tardif laisse un modèle à moitié chargé
    (
        """    for k, t in ours.items():
        if tuple(t.shape) != tuple(target[k].shape):
            raise ValueError(f"{k} : forme {tuple(t.shape)}, {tuple(target[k].shape)} attendue")
    params = dict(model.named_parameters(remove_duplicate=False))
    with torch.no_grad():
        for k, t in ours.items():
            params[k].copy_(t)
""",
        """    params = dict(model.named_parameters(remove_duplicate=False))
    with torch.no_grad():
        for k, t in ours.items():
            if tuple(t.shape) != tuple(target[k].shape):
                raise ValueError(f"{k} : forme {tuple(t.shape)}, {tuple(target[k].shape)} attendue")
            params[k].copy_(t)
""",
    ),
    ("            params[k].copy_(t)\n", "            params[k].data = t\n"),  # alias, pas copie
    ("    if missing or extra:\n", "    if extra:\n"),
    # (« if missing: » seul n'est pas un bug ici : la boucle des formes refuse déjà une clé
    # inconnue, avant toute copie ; la porte ne peut donc pas le distinguer.)
    (
        "dict(model.named_parameters(remove_duplicate=False))",
        "dict(model.named_parameters())",
    ),
]


def run_load(fn, d: dict) -> list:
    """Cinq scénarios : bon chargement, clé manquante, clé en trop, forme fausse, source modifiée."""
    base = ref_convert(hf_state(d["seed"]))

    def snapshot(m):
        return {k: v.clone() for k, v in m.state_dict().items()}

    def same(m, snap):
        return all(torch.equal(v, snap[k]) for k, v in m.state_dict().items())

    def failing(ours):
        m = mini_model()
        snap = snapshot(m)
        try:
            fn(m, ours)
            raised = False
        except Exception:  # noqa: BLE001 - toute exception compte comme refus
            raised = True
        return [raised, same(m, snap)]

    good = mini_model()
    fn(good, {k: v.clone() for k, v in base.items()})
    logits = _logits(good, d["idx"])
    missing = {k: v.clone() for k, v in base.items() if k != d["missing"]}
    extra = {k: v.clone() for k, v in base.items()}
    extra["h.7.ln_1.weight"] = torch.ones(MINI["C"])  # en dernier : après des copies possibles
    bad_shape = {k: v.clone() for k, v in base.items()}
    bad_shape[d["bad_shape"]] = torch.ones(MINI["C"] + 1)
    src = {k: v.clone() for k, v in base.items()}
    m = mini_model()
    fn(m, src)
    snap = snapshot(m)
    with torch.no_grad():
        src["wpe.weight"].add_(1.0)
    return [logits, failing(missing), failing(extra), failing(bad_shape), same(m, snap)]


# ------------------------------------------------------------------ E5, E6 : vérifier, comparer


def verify_stats(ours: list[list[float]], ref: list[list[float]], tol: float) -> list:
    a, b = torch.tensor(ours, dtype=torch.float64), torch.tensor(ref, dtype=torch.float64)
    max_abs = float((a - b).abs().max())
    rel = max_abs / float(b.abs().max())
    agree = int((a.argmax(-1) == b.argmax(-1)).sum())
    return [floor_milli(max_abs), agree, rel <= tol]


def loss_ppl(probs: list[float]) -> list[float]:
    loss = -sum(math.log(p) for p in probs) / len(probs)
    return [loss, math.exp(loss)]


# ------------------------------------------------------------------- génération


def generate(rng: random.Random) -> list[dict[str, Any]]:
    e1 = {
        "V": rng.randint(1000, 60000),
        "ctx": rng.choice([128, 256, 512, 1024]),
        "C": rng.choice([64, 96, 128, 192, 256]),
        "L": rng.randint(2, 8),
        "n_header": rng.randint(4000, 20000),
    }
    while True:
        x = [rng.randint(-3, 3) for _ in range(3)]
        W = [[rng.randint(-2, 2) for _ in range(3)] for _ in range(3)]
        b = [rng.randint(-2, 2) for _ in range(3)]
        conv, wrong = conv1d_vs_linear(x, W, b)
        if sum(c != w for c, w in zip(conv, wrong, strict=True)) >= 2:  # l'erreur se voit
            break
    e2 = {"x": x, "W": W, "b": b}

    convert_bugs = _convert_bugs()
    while True:
        d3 = {
            "seed": rng.randint(1, 10**6),
            "prefix": rng.choice(["", "transformer."]),
            "lm_head": rng.random() < 0.5,
            "idx": [[rng.randrange(MINI["V"]) for _ in range(MINI["ctx"])] for _ in range(2)],
        }
        m = mini_model()
        m.load_state_dict(ref_convert(hf_state(d3["seed"], d3["prefix"], d3["lm_head"])))
        if not _far_nonzero(_raw_last(m, d3["idx"])):
            continue
        ref = run_convert(ref_convert, d3)
        if all(safe_call(lambda f=f, d3=d3: run_convert(f, d3)) != ref for f in convert_bugs):
            break

    good = _exec_fn(LOAD_CORRECT, "load_checked")
    names = list(ref_convert(hf_state(0)))
    while True:
        d4 = {
            "seed": rng.randint(1, 10**6),
            "idx": [[rng.randrange(MINI["V"]) for _ in range(MINI["ctx"])] for _ in range(2)],
            "missing": rng.choice(names[1:-1]),
            "bad_shape": rng.choice(["ln_f.weight", "ln_f.bias"]),  # tard dans l'ordre
        }
        m = mini_model()
        m.load_state_dict(ref_convert(hf_state(d4["seed"])))
        if not _far_nonzero(_raw_last(m, d4["idx"])):
            continue
        ref = run_load(good, d4)
        if all(
            safe_call(lambda s=s, d4=d4: run_load(_exec_fn(s, "load_checked"), d4)) != ref
            for s in (LOAD_CORRECT.replace(o, n, 1) for o, n in LOAD_BUGS)
        ):
            old, new = rng.choice(LOAD_BUGS)
            buggy = LOAD_CORRECT.replace(old, new, 1)
            break

    while True:
        ref5 = [[round(rng.uniform(-6, 6), 2) for _ in range(5)] for _ in range(4)]
        # écarts à 4 décimales : floor(1000 × écart) ne tombe pas pile sur un entier
        ours5 = [
            [v + rng.choice([0.0, round(rng.uniform(-0.03, 0.03), 4)]) for v in row] for row in ref5
        ]
        r = rng.randrange(4)  # une ligne dont l'argmax peut basculer
        j = max(range(5), key=lambda c: ref5[r][c])
        ours5[r][j] -= rng.choice([0.0, round(rng.uniform(0.3, 1.5), 4)])
        ours5 = [[round(v, 4) for v in row] for row in ours5]
        tol = rng.choice([1e-3, 5e-3, 2e-2])
        a, b = torch.tensor(ours5, dtype=torch.float64), torch.tensor(ref5, dtype=torch.float64)
        max_abs = float((a - b).abs().max())
        rel = max_abs / float(b.abs().max())
        gaps = [torch.topk(m, 2, dim=-1).values for m in (a, b)]
        if (
            max_abs > 0
            and far_from_edge(max_abs)
            and abs(rel - tol) > 0.2 * tol
            and min(float((t[:, 0] - t[:, 1]).min()) for t in gaps) > 0.05
        ):
            break
    e5 = {"ours": ours5, "ref": ref5, "tol": tol}

    while True:
        pa = [round(rng.uniform(0.02, 0.9), 2) for _ in range(6)]
        pb = [round(rng.uniform(0.02, 0.9), 2) for _ in range(6)]
        vals = loss_ppl(pa) + loss_ppl(pb)
        if _far_nonzero(vals) and abs(vals[0] - vals[2]) > 0.05:
            break
    e6 = {"A": pa, "B": pb}
    anki = rng.sample(range(len(ANKI_POOL)), 4)
    return [
        {
            "id": "E1",
            "type": "calcul",
            "etape": "Le fichier publié",
            "titre": "Paramètres, tenseurs et octets du fichier",
            "enonce": (
                "Un GPT-2 publié au même format que le fichier 124M : V tokens, contexte ctx, "
                "dimension C, L blocs, tête liée (pas de lm_head), un masque attn.bias float32 "
                "(1, 1, ctx, ctx) par bloc, tout en float32, en-tête JSON de n_header octets. Donne "
                "le nombre de paramètres, le nombre de tenseurs du fichier et sa taille en octets. "
                "`E1 = [parametres, tenseurs, octets]`."
            ),
            "donnees": e1,
            "indices": [
                "Par bloc : 12·C² + 13·C paramètres (S1-5) ; plus wte, wpe et ln_f.",
                "Par bloc : 12 tenseurs de paramètres + 1 masque.",
                "Octets = 8 + n_header + 4 × (paramètres + nombres des masques).",
            ],
        },
        {
            "id": "E2",
            "type": "calcul",
            "etape": "Conv1D contre nn.Linear",
            "titre": "La même matrice, deux conventions",
            "enonce": (
                "W est rangé comme dans le fichier publié (Conv1D, forme (entrée, sortie)). "
                "Calcule y = x @ W + b (ce que voulait OpenAI), puis ce que donnerait nn.Linear avec "
                "la même matrice non transposée : x @ W.T + b. `E2 = [[y0, y1, y2], [z0, z1, z2]]`."
            ),
            "donnees": e2,
            "indices": [
                "y_j = Σ_i x_i · W[i][j] + b_j : on parcourt une COLONNE de W.",
                "Avec W.T, on parcourt une LIGNE de W : z_j = Σ_i x_i · W[j][i] + b_j.",
                "Les deux ont la même forme : seule la valeur trahit l'erreur.",
            ],
        },
        {
            "id": "E3",
            "type": "code",
            "etape": "Convertir les noms et les formes",
            "titre": "convert_hf",
            "enonce": (
                "Dans `exercises/S2-3/porte_s2_3.py`, écris `convert_hf(sd)` : un dict au format du "
                "fichier publié -> un dict pour notre GPTModel. Retire un préfixe « transformer. », "
                "ignore les masques h.i.attn.bias (et h.i.attn.masked_bias) et un lm_head.weight "
                "éventuel, transpose les quatre poids Conv1D de chaque bloc, et pose "
                "lm_head.weight = wte.weight. La porte charge ton dict (strict) dans un mini-GPT "
                "caché (V = 11, ctx = 6, C = 8, 2 blocs) et compare les logits de la dernière position."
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
            "type": "bug",
            "etape": "Charger tout ou rien",
            "titre": "load_checked bogue",
            "enonce": (
                "Cette fonction copie un dict déjà converti dans le modèle ; elle contient "
                "exactement un bug. Copie-la dans `exercises/S2-3/porte_s2_3.py` (même nom ; "
                "`import torch`) et corrige-la. La porte la teste sur cinq scénarios : bon "
                "chargement, clé manquante, clé en trop, forme fausse, source modifiée après coup.\n\n"
                "```python\n" + buggy + "```"
            ),
            "donnees": {"code_bogue": buggy, **d4},
            "indices": [
                "Tout vérifier (clés manquantes ET en trop, formes) avant la première copie.",
                "copy_ copie les nombres ; .data = t partagerait la mémoire de la source.",
                "lm_head.weight et wte.weight sont le même paramètre : named_parameters() le cache par défaut.",
            ],
        },
        {
            "id": "E5",
            "type": "calcul",
            "etape": "Vérifier contre une référence",
            "titre": "Écart avec une référence indépendante",
            "enonce": (
                "Logits de notre modèle (ours) et d'une référence (ref), 4 positions × 5 tokens. "
                "Donne floor(1000 × écart absolu max), le nombre de positions où les deux argmax "
                "coïncident, et si l'écart relatif (écart max / |ref| max) est ≤ tol. "
                "`E5 = [ecart_milli, argmax_egaux, true|false]`."
            ),
            "donnees": e5,
            "indices": [
                "Écart absolu max : le plus grand |ours − ref| sur les 20 valeurs.",
                "Divise par le plus grand |ref|, pas par la valeur à la même place.",
                "Un écart minuscule ne garantit pas le même argmax si deux logits sont proches.",
            ],
        },
        {
            "id": "E6",
            "type": "calcul",
            "etape": "Comparer sur notre corpus",
            "titre": "Perte et perplexité de deux modèles",
            "enonce": (
                "Deux modèles, A et B, donnent ces probabilités au bon token sur les mêmes 6 "
                "positions. Calcule pour chacun la perte (moyenne de −ln p) et la perplexité "
                "(exp de la perte), en floor(1000·x). `E6 = [perteA, pplA, perteB, pplB]`."
            ),
            "donnees": e6,
            "indices": [
                "Perte = −(ln p1 + … + ln p6) / 6, logarithme népérien.",
                "Perplexité = exp(perte) : un nombre « moyen » de choix équiprobables.",
                "Plus la perte est basse, meilleur est le modèle sur ces tokens.",
            ],
        },
        {
            "id": "E7",
            "type": "expliquer",
            "etape": "Mémoire et vitesse sur ta machine",
            "titre": "Explication notée",
            "enonce": (
                "Explique au tuteur (10 à 20 lignes) : ce que contient le fichier publié (CAP-S2-010), "
                "pourquoi il faut transposer, pourquoi le piège de c_proj est silencieux et ce qu'il "
                "coûte (perte 4,834 -> 8,586), comment on sait que notre chargement est juste, "
                "pourquoi GPT-2 fait moins bien que le modèle de S2-1 sur notre texte à T = 128 mais "
                "mieux à T = 1 024, et ce que GPT-2 124M demande en mémoire sur ta carte de 6 Go. "
                'Grille /20 : exactitude 8, pourquoi 6, limites 4, clarté 2. Note ≥ 16 -> jeton `E7 = "..."`.'
            ),
            "donnees": {"sel_tuteur": new_salt(), "note_min": 16},
            "indices": [
                "CAP-S2-010 : 148 tenseurs de paramètres, 12 masques, 48 poids Conv1D dont 12 carrés.",
                "Deux oracles indépendants : le tenseur doré calculé à la main et transformers.",
                "S2-1 a appris NOTRE corpus ; GPT-2 a vu bien plus de texte, surtout anglais, et profite d'un long contexte.",
            ],
        },
        {
            "id": "E8",
            "type": "anki",
            "etape": "Révision J+1",
            "titre": "Cartes Anki J+1",
            "enonce": "Au moins un jour après le début de S2-3, sans notes : `E8 = [r1, r2, r3, r4]`.",
            "donnees": {"cartes": [ANKI_POOL[i][0] for i in anki], "idx": anki},
            "indices": [
                "Révise companions/anki/S2-3.csv.",
                "La réponse attendue est le début du dos de la carte, avant le tiret long.",
                "Les nombres sans guillemets ni espaces, les mots entre guillemets.",
            ],
        },
    ]


def _convert_bugs() -> list:
    """Conversions fausses que la porte doit refuser sur chaque tirage."""

    def no_cproj(sd):
        out = ref_convert(sd)
        for i in range(MINI["L"]):
            k = f"h.{i}.attn.c_proj.weight"
            out[k] = out[k].T  # transposition oubliée : formes intactes
        return out

    def no_mlp_cproj(sd):
        out = ref_convert(sd)
        for i in range(MINI["L"]):
            k = f"h.{i}.mlp.c_proj.weight"
            out[k] = out[k].T
        return out

    def keep_masks(sd):
        out = ref_convert(sd)
        out.update(
            {
                k: v
                for k, v in sd.items()
                if k.removeprefix("transformer.").endswith(".attn.bias") and "c_attn" not in k
            }
        )
        return out

    def drop_c_attn_bias(sd):
        return {k: v for k, v in ref_convert(sd).items() if not k.endswith("c_attn.bias")}

    def head_zero(sd):
        out = ref_convert(sd)
        out["lm_head.weight"] = torch.zeros_like(out["wte.weight"])
        return out

    def swap_ln(sd):
        out = ref_convert(sd)
        for i in range(MINI["L"]):
            a, b = f"h.{i}.ln_1.weight", f"h.{i}.ln_2.weight"
            out[a], out[b] = out[b], out[a]
        return out

    return [no_cproj, no_mlp_cproj, keep_masks, drop_c_attn_bias, head_zero, swap_ln]


SKELETON = '''"""Porte S2-3 : ton code. Lance `uv run python porte.py check S2-3`."""

import torch  # noqa: F401


def convert_hf(sd):
    """E3 : format du fichier publié -> dict pour notre GPTModel (lm_head.weight = wte.weight)."""
    raise NotImplementedError


# E4 : colle ici load_checked de l'énoncé, puis corrige le bug.
'''

ANSWERS_TEMPLATE = """# Porte S2-3 : réponses sans code.
# E1 = [0, 0, 0]
# E2 = [[0, 0, 0], [0, 0, 0]]
# E5 = [0, 0, false]
# E6 = [0, 0, 0, 0]
# E7 = "jeton-du-tuteur"
# E8 = [0, 0, "", ""]
"""


def student_answers(gate: dict[str, Any], student_dir: Path) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    out: dict[str, Any] = {k: None for k in ex}
    code = student_dir / "porte_s2_3.py"
    if code.exists():
        mod = safe_call(lambda: load_student_module(code, "eleve_porte_s2_3"))
        if mod is not None:
            if hasattr(mod, "convert_hf"):
                out["E3"] = safe_call(lambda: run_convert(mod.convert_hf, ex["E3"]["donnees"]))
            if hasattr(mod, "load_checked"):
                out["E4"] = safe_call(lambda: run_load(mod.load_checked, ex["E4"]["donnees"]))
    toml_path = student_dir / "reponses.toml"
    if toml_path.exists():
        data = safe_call(lambda: tomllib.loads(toml_path.read_text(encoding="utf-8"))) or {}
        for k in ("E1", "E2", "E5", "E6", "E7", "E8"):
            if k in data:
                out[k] = data[k]
    return out
