"""Porte du bloc S2-2 (décodage). Sa clé ouvre S2-3.

Sorties réelles comparées par floor(1000·x), tirages gardés seulement loin des bords (marge 0,02) ;
chaque bug connu doit changer la réponse sur les données tirées (leçon d'ERR-0014).
"""

from __future__ import annotations

import math
import random
import tomllib
from pathlib import Path
from typing import Any

import torch

from ..core import far_from_edge, floor_milli, load_student_module, new_salt, safe_call

TITRE = "S2-2 Décodage : température, top-k, top-p"

ANKI_POOL = [
    ("Température qui ne change rien aux logits ?", 1),
    ("T qui tend vers 0 revient à quel décodage ? (un mot)", "glouton"),
    ("top-k = 1 revient à quel décodage ? (un mot)", "glouton"),
    ("Probabilités 0,5 0,3 0,2 et top-p = 0,7 : combien de tokens gardés ?", 2),
    ("Probabilités 0,5 0,3 0,2 et top-p = 0,45 : combien de tokens gardés ?", 1),
    ("Ordre appliqué ici : température, top-k, puis … ?", "top-p"),
    ("Argument de torch.multinomial qui rend le tirage reproductible ?", "generator"),
    ("Entropie d'une distribution uniforme sur 4 tokens, en nats, floor(1000·x) ?", 1386),
]

SAMPLE_CORRECT = """def sample_next(logits, temperature=1.0, top_k=None, top_p=None, generator=None):
    if temperature == 0:
        return logits.argmax(dim=-1)
    z = logits / temperature
    if top_k is not None:
        seuil = torch.topk(z, top_k, dim=-1).values[..., -1:]
        z = z.masked_fill(z < seuil, float("-inf"))
    if top_p is not None:
        sz, order = torch.sort(z, dim=-1, descending=True)
        pr = torch.softmax(sz, dim=-1)
        remove = (torch.cumsum(pr, dim=-1) - pr) >= top_p
        z = z.masked_fill(torch.zeros_like(remove).scatter(-1, order, remove), float("-inf"))
    probs = torch.softmax(z, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
"""

SAMPLE_BUGS = [
    ("    z = logits / temperature\n", "    z = logits * temperature\n"),
    ("z.masked_fill(z < seuil,", "z.masked_fill(z <= seuil,"),
    (
        "remove = (torch.cumsum(pr, dim=-1) - pr) >= top_p",
        "remove = torch.cumsum(pr, dim=-1) >= top_p",
    ),
    ("num_samples=1, generator=generator)", "num_samples=1)"),
    ("    probs = torch.softmax(z, dim=-1)\n", "    probs = torch.softmax(logits, dim=-1)\n"),
]


def _exec_fn(src: str, name: str):
    ns: dict[str, Any] = {"torch": torch, "math": math}
    exec(compile(src, f"<{name}>", "exec"), ns)  # noqa: S102 - code généré par nous
    return ns[name]


def _far_nonzero(vals: list[float]) -> bool:
    return all(v == 0.0 or (math.isfinite(v) and far_from_edge(v)) for v in vals)


# --------------------------------------------------------------- E1, E2 : à la main


def softmax_list(z: list[float]) -> list[float]:
    m = max(z)
    e = [math.exp(v - m) for v in z]
    s = sum(e)
    return [v / s for v in e]


def hand_temperature(logits: list[int], T: float) -> list[float]:
    return softmax_list([v / T for v in logits])


def hand_top_k(logits: list[int], k: int) -> list[float]:
    seuil = sorted(logits, reverse=True)[k - 1]
    kept = [i for i, v in enumerate(logits) if v >= seuil]
    p = softmax_list([logits[i] for i in kept])
    out = [0.0] * len(logits)
    for i, v in zip(kept, p, strict=True):
        out[i] = v
    return out


# ------------------------------------------------------------------ E3 : top-p (code)


def top_p_cases(seed: int) -> dict[str, Any]:
    g = torch.Generator().manual_seed(seed)
    z = torch.round(torch.randn(3, 6, generator=g, dtype=torch.float64) * 2 * 1e4) / 1e4
    return {"logits": z.tolist()}


def ref_top_p_mask(z: torch.Tensor, p: float) -> list[list[bool]]:
    sz, order = torch.sort(z, dim=-1, descending=True)
    pr = torch.softmax(sz, dim=-1)
    keep_sorted = (torch.cumsum(pr, dim=-1) - pr) < p
    keep = torch.zeros_like(keep_sorted).scatter(-1, order, keep_sorted)
    return keep.tolist()


def top_p_margin(z: torch.Tensor, p: float) -> float:
    sz, _ = torch.sort(z, dim=-1, descending=True)
    pr = torch.softmax(sz, dim=-1)
    return float((torch.cumsum(pr, dim=-1) - pr - p).abs().min())


def run_top_p(fn, d: dict) -> list:
    z = torch.tensor(d["logits"], dtype=torch.float64)
    out = []
    for p in d["p"]:
        res = fn(z.clone(), p)
        out.append(torch.isfinite(res).tolist())
    return out


# --------------------------------------------------------------- E4 : sample_next


def run_sample(fn, d: dict) -> list[int]:
    z = torch.tensor(d["logits"], dtype=torch.float64).expand(d["n"], len(d["logits"]))
    torch.manual_seed(d["seed"] + 999)  # un oubli du générateur tire d'un autre flux
    draws = fn(
        z,
        temperature=d["T"],
        top_k=d["k"],
        top_p=d["p"],
        generator=torch.Generator().manual_seed(d["seed"]),
    )
    return torch.bincount(draws.reshape(-1), minlength=len(d["logits"])).tolist()


# ------------------------------------------------------------------ E5 : generate


def hidden_model(seed: int, V: int, ctx: int):
    from s1.s1_6_gpt import GPTConfig, GPTModel

    m = GPTModel(
        GPTConfig(vocab_size=V, context_length=ctx, d_model=8, n_heads=2, n_layers=1, dropout=0.0)
    ).eval()
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.8)
    return m


def ref_generate(model, idx, n, ctx, eos, mode="ok"):
    """Glouton avec fin de texte. mode : ok | ignore (eos ignoré) | any (stop au 1er fini) | nopad."""
    done = torch.zeros(idx.shape[0], dtype=torch.bool)
    with torch.no_grad():
        for _ in range(n):
            nxt = model(idx[:, -ctx:])[:, -1].argmax(-1)
            if mode in ("ok", "any"):
                nxt = torch.where(done, torch.full_like(nxt, eos), nxt)
            done = done | (nxt == eos)
            idx = torch.cat([idx, nxt.unsqueeze(-1)], dim=1)
            if mode == "any" and bool(done.any()):
                break
            if mode in ("ok", "nopad") and bool(done.all()):
                break
    return idx


def run_generate(fn, d: dict) -> list:
    model = hidden_model(d["seed"], d["V"], d["ctx"])
    idx = torch.tensor(d["prompt"], dtype=torch.long)
    out = fn(model, idx, d["n"], d["ctx"], temperature=0.0, eos_id=d["eos"])
    return [[int(t) for t in row] for row in out.tolist()]


def _greedy_margins_ok(d: dict) -> bool:
    model = hidden_model(d["seed"], d["V"], d["ctx"])
    idx = torch.tensor(d["prompt"], dtype=torch.long)
    with torch.no_grad():
        for _ in range(d["n"]):
            lg = model(idx[:, -d["ctx"] :])[:, -1]
            top2 = lg.topk(2, dim=-1).values
            if float((top2[:, 0] - top2[:, 1]).min()) < 1e-2:
                return False
            idx = torch.cat([idx, lg.argmax(-1, keepdim=True)], dim=1)
    return True


# ------------------------------------------------------------------- E6 : répétition


def repeated_ngrams(ids: list[int], n: int) -> list[int]:
    grams = [tuple(ids[i : i + n]) for i in range(len(ids) - n + 1)]
    seen, rep = set(), 0
    for g in grams:
        rep += g in seen
        seen.add(g)
    return [rep, len(grams)]


# ------------------------------------------------------------------- génération


def generate(rng: random.Random) -> list[dict[str, Any]]:
    while True:
        e1 = {
            "logits": [rng.randint(-3, 3) for _ in range(4)],
            "T": rng.choice([0.5, 0.7, 1.5, 2.0]),
        }
        if len(set(e1["logits"])) >= 3 and _far_nonzero(hand_temperature(e1["logits"], e1["T"])):
            break
    while True:
        logits = [rng.randint(-2, 4) for _ in range(6)]
        k = rng.choice([2, 3])
        seuil = sorted(logits, reverse=True)[k - 1]
        tie = sum(v == seuil for v in logits) > 1
        e2 = {"logits": logits, "k": k}
        if tie and _far_nonzero(hand_top_k(logits, k)):  # une égalité au seuil : la règle compte
            break
    while True:
        e3 = {"seed": rng.randint(1, 10**6), "p": rng.sample([0.5, 0.8, 0.9, 0.95], 2)}
        z = torch.tensor(top_p_cases(e3["seed"])["logits"], dtype=torch.float64)
        e3["logits"] = z.tolist()
        masks = [ref_top_p_mask(z, p) for p in e3["p"]]
        sizes = {sum(row) for m in masks for row in m}
        if all(top_p_margin(z, p) > 1e-3 for p in e3["p"]) and len(sizes) >= 2:
            break
    good = _exec_fn(SAMPLE_CORRECT, "sample_next")
    while True:
        d4 = {
            "logits": [round(rng.uniform(-2, 3), 2) for _ in range(6)],
            "T": rng.choice([0.6, 0.8, 1.3]),
            "k": rng.choice([3, 4]),
            "p": rng.choice([0.6, 0.75]),
            "n": 3000,
            "seed": rng.randint(1, 10**6),
        }
        z = torch.tensor(d4["logits"], dtype=torch.float64) / d4["T"]
        z = z.masked_fill(z < torch.topk(z, d4["k"]).values[-1], float("-inf"))
        if top_p_margin(z.unsqueeze(0), d4["p"]) < 1e-3:
            continue
        ref = run_sample(good, d4)
        if all(
            safe_call(lambda b=b, d4=d4: run_sample(_exec_fn(b, "sample_next"), d4)) != ref
            for b in (SAMPLE_CORRECT.replace(o, n, 1) for o, n in SAMPLE_BUGS)
        ):
            old, new = rng.choice(SAMPLE_BUGS)
            buggy = SAMPLE_CORRECT.replace(old, new, 1)
            break
    while True:
        d5 = {"seed": rng.randint(1, 10**6), "V": 11, "ctx": 5, "n": 8}
        d5["prompt"] = [[rng.randrange(11) for _ in range(3)] for _ in range(2)]
        if not _greedy_margins_ok(d5):
            continue
        model = hidden_model(d5["seed"], d5["V"], d5["ctx"])
        idx = torch.tensor(d5["prompt"])
        full = ref_generate(model, idx, d5["n"], d5["ctx"], eos=-1, mode="ignore")
        d5["eos"] = int(full[0, 4])  # 2e token généré de la ligne 0
        outs = {
            m: ref_generate(model, idx, d5["n"], d5["ctx"], d5["eos"], m).tolist()
            for m in ("ok", "ignore", "any", "nopad")
        }
        if len({str(v) for v in outs.values()}) == 4:
            break
    while True:
        ids = [rng.randrange(4) for _ in range(14)]
        e6 = {"ids": ids}
        r2, r3 = repeated_ngrams(ids, 2), repeated_ngrams(ids, 3)
        if r2[0] >= 2 and r3[0] >= 1:
            break
    anki = rng.sample(range(len(ANKI_POOL)), 4)
    return [
        {
            "id": "E1",
            "type": "calcul",
            "etape": "La température",
            "titre": "Softmax à la température T",
            "enonce": (
                "Quatre logits et une température T. Donne les quatre probabilités "
                "softmax(logits / T), sous forme floor(1000·x). `E1 = [p0, p1, p2, p3]`."
            ),
            "donnees": e1,
            "indices": [
                "Divise d'abord chaque logit par T.",
                "Soustrais le max avant exp, puis divise par la somme.",
                "T < 1 creuse les écarts ; T > 1 les aplatit.",
            ],
        },
        {
            "id": "E2",
            "type": "calcul",
            "etape": "Top-k",
            "titre": "Filtrer les k meilleurs, à la main",
            "enonce": (
                "Six logits (T = 1). Applique top-k : garde les logits ≥ au k-ième plus grand "
                "(égalités au seuil comprises), mets les autres à −∞, puis softmax. Donne les six "
                "probabilités sous forme floor(1000·x) (0 pour un token filtré). `E2 = [p0, …, p5]`."
            ),
            "donnees": e2,
            "indices": [
                "Trie les logits par ordre décroissant : le seuil est le k-ième.",
                "Deux logits égaux au seuil sont gardés tous les deux.",
                "Softmax sur les seuls logits gardés.",
            ],
        },
        {
            "id": "E3",
            "type": "code",
            "etape": "Top-p (le noyau)",
            "titre": "top_p_filter",
            "enonce": (
                "Dans `exercises/S2-2/porte_s2_2.py`, écris `top_p_filter(logits, p)` : logits "
                "(B, V) -> même shape, −∞ hors du noyau. Le noyau garde, du plus probable au moins "
                "probable, chaque token tant que la probabilité cumulée AVANT lui est < p. La porte "
                "l'appelle sur 3 lignes de 6 logits en float64, pour deux valeurs de p, et compare "
                "les tokens gardés."
            ),
            "donnees": e3,
            "indices": [
                "torch.sort(..., descending=True) rend les valeurs triées et leur ordre d'origine.",
                "cumul avant = cumsum(probs) − probs : le premier vaut 0, il est toujours gardé.",
                "scatter remet le masque dans l'ordre d'origine avant masked_fill.",
            ],
        },
        {
            "id": "E4",
            "type": "bug",
            "etape": "Tirer au sort, de façon reproductible",
            "titre": "sample_next bogue",
            "enonce": (
                "Cette fonction contient exactement un bug. Copie-la dans "
                "`exercises/S2-2/porte_s2_2.py` (même nom ; `import torch`) et corrige-la. La porte "
                "tire 3000 tokens avec un générateur à graine et compare le nombre de tirages de "
                "chaque token.\n\n```python\n" + buggy + "```"
            ),
            "donnees": {"code_bogue": buggy, **d4},
            "indices": [
                "La température DIVISE les logits.",
                "Top-k garde les valeurs égales au seuil ; top-p regarde le cumul AVANT chaque token.",
                "Le tirage doit utiliser le générateur reçu, et les logits filtrés.",
            ],
        },
        {
            "id": "E5",
            "type": "code",
            "etape": "Générer jusqu'à la fin du texte",
            "titre": "generate avec eos_id",
            "enonce": (
                "Dans `exercises/S2-2/porte_s2_2.py`, écris "
                "`generate(model, idx, max_new_tokens, context_length, temperature=1.0, top_k=None, "
                "top_p=None, eos_id=None, generator=None)`. Une ligne qui a produit eos_id ne produit "
                "plus que eos_id ; la boucle s'arrête quand toutes les lignes ont fini. La porte "
                "l'appelle en glouton (temperature = 0) sur un petit GPT caché (contexte 5, 2 "
                "lignes, 8 tokens au plus) et compare les tokens."
            ),
            "donnees": d5,
            "indices": [
                "Garde un masque `done` de shape (B,) : vrai pour une ligne qui a fini.",
                "torch.where(done, eos, nxt) avant d'ajouter le token, puis done |= (nxt == eos).",
                "Arrête-toi quand done.all(), pas au premier eos.",
            ],
        },
        {
            "id": "E6",
            "type": "calcul",
            "etape": "Mesurer la répétition",
            "titre": "n-grammes répétés",
            "enonce": (
                "Pour la suite de tokens donnée, compte les n-grammes (fenêtres de n tokens "
                "consécutifs) déjà vus plus tôt dans la suite, et le nombre total de n-grammes, pour "
                "n = 2 puis n = 3. `E6 = [[rep2, total2], [rep3, total3]]`."
            ),
            "donnees": e6,
            "indices": [
                "Une suite de L tokens a L − n + 1 n-grammes.",
                "Parcours de gauche à droite ; un n-gramme compte s'il est déjà apparu avant.",
                "La 3e occurrence d'un n-gramme compte aussi (elle a été vue avant).",
            ],
        },
        {
            "id": "E7",
            "type": "expliquer",
            "etape": "Choisir ses réglages",
            "titre": "Explication notée",
            "enonce": (
                "Explique au tuteur (10 à 20 lignes) : ce que fait la température, la différence "
                "entre top-k et top-p, pourquoi le glouton répète (mesure de CAP-S2-006), pourquoi "
                "T = 1,5 sans filtre produit des tokens étrangers au corpus, comment rendre un tirage "
                "reproductible, et ce que coûte le choix du token face à un forward. "
                'Grille /20 : exactitude 8, pourquoi 6, limites 4, clarté 2. Note ≥ 16 -> jeton `E7 = "..."`.'
            ),
            "donnees": {"sel_tuteur": new_salt(), "note_min": 16},
            "indices": [
                "CAP-S2-006 : 46,4 % de 4-grammes répétés en glouton, 3,7 % avec top-p = 0,9.",
                "Le noyau varie de 1 à 31 800 tokens selon la position ; un top-k est fixe.",
                "50 257 tokens dont la plupart n'apparaissent pas dans le corpus : à T = 1,5, leur masse cumulée pèse.",
            ],
        },
        {
            "id": "E8",
            "type": "anki",
            "etape": "Révision J+1",
            "titre": "Cartes Anki J+1",
            "enonce": "Au moins un jour après le début de S2-2, sans notes : `E8 = [r1, r2, r3, r4]`.",
            "donnees": {"cartes": [ANKI_POOL[i][0] for i in anki], "idx": anki},
            "indices": [
                "Révise companions/anki/S2-2.csv.",
                "La réponse attendue est le début du dos de la carte, avant le tiret long.",
                "Les nombres sans guillemets ni espaces, les mots entre guillemets.",
            ],
        },
    ]


SKELETON = '''"""Porte S2-2 : ton code. Lance `uv run python porte.py check S2-2`."""

import torch  # noqa: F401


def top_p_filter(logits, p):
    """E3 : (B, V) -> (B, V), -inf hors du noyau ; le plus probable toujours gardé."""
    raise NotImplementedError


def generate(model, idx, max_new_tokens, context_length, temperature=1.0, top_k=None,
             top_p=None, eos_id=None, generator=None):
    """E5 : (B, T) -> (B, T + n) ; une ligne finie ne produit plus que eos_id."""
    raise NotImplementedError


# E4 : colle ici sample_next de l'énoncé, puis corrige le bug.
'''

ANSWERS_TEMPLATE = """# Porte S2-2 : réponses sans code.
# E1 = [0, 0, 0, 0]
# E2 = [0, 0, 0, 0, 0, 0]
# E6 = [[0, 0], [0, 0]]
# E7 = "jeton-du-tuteur"
# E8 = [0, "", "", ""]
"""


def student_answers(gate: dict[str, Any], student_dir: Path) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    out: dict[str, Any] = {k: None for k in ex}
    code = student_dir / "porte_s2_2.py"
    if code.exists():
        mod = safe_call(lambda: load_student_module(code, "eleve_porte_s2_2"))
        if mod is not None:
            if hasattr(mod, "top_p_filter"):
                out["E3"] = safe_call(lambda: run_top_p(mod.top_p_filter, ex["E3"]["donnees"]))
            if hasattr(mod, "sample_next"):
                out["E4"] = safe_call(lambda: run_sample(mod.sample_next, ex["E4"]["donnees"]))
            if hasattr(mod, "generate"):
                out["E5"] = safe_call(lambda: run_generate(mod.generate, ex["E5"]["donnees"]))
    toml_path = student_dir / "reponses.toml"
    if toml_path.exists():
        data = safe_call(lambda: tomllib.loads(toml_path.read_text(encoding="utf-8"))) or {}
        for k in ("E1", "E2", "E6", "E7", "E8"):
            if k in data:
                out[k] = data[k]
    return out


def floor_list(vals: list[float]) -> list[int]:
    return [floor_milli(v) for v in vals]
