"""Porte du bloc S2-5 (fine-tuning d'instructions). Sa clé ouvre S2-6.

Réponses entières quand c'est possible ; sorties réelles comparées par floor(1000·x), tirages
gardés seulement loin des bords (marge 0,02) ; chaque bug connu doit changer la réponse sur les
données tirées (leçon d'ERR-0014). Aucun exercice ne demande les vrais poids. E1 demande le
tokeniseur GPT-2 (tiktoken, déjà installé).
"""

from __future__ import annotations

import math
import random
import tomllib
from pathlib import Path
from typing import Any

import torch

from ..core import far_from_edge, floor_milli, load_student_module, new_salt, safe_call

TITRE = "S2-5 Fine-tuning d'instructions : GPT-2 apprend à suivre une consigne"

ANKI_POOL = [
    ("Valeur par défaut de ignore_index dans PyTorch ?", -100),
    ("Id du token de fin de texte de GPT-2 ?", 50256),
    ("Exemples d'entraînement du jeu synthétique (8 consignes × 90) ?", 720),
    ("Consignes vues à l'entraînement dans notre jeu ?", 8),
    ("Cibles masquées en tête d'un exemple dont le prompt fait n tokens ? (écris n-1)", "n-1"),
    ("Tokens GPT-2 d'un exemple d'entraînement, médiane ?", 26),
    ("Tokens GPT-2 du prompt seul, médiane ?", 21),
    ("Mot anglais qui ouvre la ligne de la réponse dans notre format ?", "Response"),
]

MINI = {"V": 11, "ctx": 8, "C": 8, "h": 2, "L": 2}
EOS_PAD = 50256

NO_INPUT = [  # consignes sans entrée (la ligne « Input: » disparaît)
    ("Say hello in French.", "bonjour"),
    ("Give the number that comes after nine.", "ten"),
    ("Name the first month of the year.", "January"),
    ("Write the word cat backwards.", "tac"),
    ("Name a color of the sky on a clear day.", "blue"),
]


def _safe(vals: list[float]) -> bool:
    """0 et 1 exacts sont sûrs ; sinon floor(1000 x) doit être loin d'un bord."""
    return all(v in (0.0, 1.0) or (math.isfinite(v) and far_from_edge(v)) for v in vals)


def _exec_fn(src: str, name: str):
    ns: dict[str, Any] = {"torch": torch}
    exec(compile(src, f"<{name}>", "exec"), ns)  # noqa: S102 - code généré par nous
    return ns[name]


# ------------------------------------------------------------------ E1 : format et tokens


def format_prompt(instruction: str, inp: str) -> str:
    if inp:
        return f"Instruction: {instruction}\nInput: {inp}\nResponse:"
    return f"Instruction: {instruction}\nResponse:"


def _encoder():
    import tiktoken

    return tiktoken.get_encoding("gpt2").encode


def token_counts(items: list[dict], space: bool = True, eos: bool = True, keep_input=False):
    """[n_prompt, longueur totale] par exemple ; les options fabriquent les bugs connus."""
    enc = _encoder()
    out = []
    for it in items:
        if keep_input and not it["input"]:
            prompt = f"Instruction: {it['instruction']}\nInput: \nResponse:"
        else:
            prompt = format_prompt(it["instruction"], it["input"])
        p = enc(prompt)
        r = enc((" " if space else "") + it["response"])
        out += [len(p), len(p) + len(r) + int(eos)]
    return out


# ------------------------------------------------------------------ E2 : lot masqué


def collate_lists(examples, pad_id, max_len, ignore=-100, variant=None) -> list:
    """[x, y] comme s2_5.collate(mask_prompt=True) ; `variant` fabrique les bugs connus."""
    T = min(max(len(ids) for ids, _ in examples) - 1, max_len)
    xs, ys = [], []
    for ids, n in examples:
        inp, tgt = ids[:-1][:T], ids[1:][:T]
        if variant == "garde_la_fin":
            inp, tgt = ids[:-1][-T:], ids[1:][-T:]
        x = inp + [pad_id] * (T - len(inp))
        y = tgt + [pad_id if variant == "remplit_y_avec_pad" else ignore] * (T - len(tgt))
        m = {"masque_n": n, "masque_n_moins_2": n - 2}.get(variant, n - 1)
        y = [ignore] * min(m, T) + y[min(m, T) :]
        if variant == "masque_fin":
            y = [ignore if v == EOS_PAD else v for v in y]
        xs.append(x)
        ys.append(y)
    return [xs, ys]


E2_BUGS = ["masque_n", "masque_n_moins_2", "masque_fin", "remplit_y_avec_pad", "garde_la_fin"]


# ------------------------------------------------------------------ E3 : entropie croisée


def ref_cross_entropy(logits, targets, ignore_index=-100):
    z = logits.reshape(-1, logits.shape[-1])
    t = targets.reshape(-1)
    keep = t != ignore_index
    if not bool(keep.any()):
        raise ValueError("aucune cible gardée")
    return torch.nn.functional.cross_entropy(z[keep], t[keep])


def _ce_inputs(d: dict):
    g = torch.Generator().manual_seed(d["seed"])
    z = torch.randn(d["B"], d["T"], d["V"], generator=g) * 2.0
    t = torch.tensor(d["cibles"])  # -100 aux positions ignorées
    return z, t


def _raw_ce(fn, d: dict) -> list[float]:
    """[perte avec ignore_index = -1] + [|gradient|₁ par position] + [perte avec le défaut]."""
    z, t = _ce_inputs(d)
    z1 = z.clone().requires_grad_(True)
    loss1 = fn(z1, torch.where(t == -100, -1, t), -1)
    loss1.backward()
    norms = z1.grad.abs().sum(dim=-1).reshape(-1)
    loss2 = fn(z.clone(), t)  # ignore_index par défaut : -100
    return [float(loss1.detach())] + [float(v) for v in norms] + [float(loss2.detach())]


def run_ce(fn, d: dict) -> list[int]:
    return [floor_milli(v) for v in _raw_ce(fn, d)]


def _ce_bugs() -> list:
    F = torch.nn.functional

    def all_positions(logits, targets, ignore_index=-100):
        z, t = logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)
        keep = t != ignore_index
        nll = F.cross_entropy(z, t.clamp(min=0), reduction="none")
        return (nll * keep).sum() / t.numel()  # divise par B·T au lieu de N

    def clamp_zero(logits, targets, ignore_index=-100):
        z, t = logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)
        return F.cross_entropy(z, t.clamp(min=0))  # les ignorées deviennent le token 0

    def hardcoded(logits, targets, ignore_index=-100):
        z, t = logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)
        keep = t != -100  # oublie le paramètre
        return F.cross_entropy(z[keep], t[keep])

    def no_default(logits, targets, ignore_index):
        return ref_cross_entropy(logits, targets, ignore_index)

    def summed(logits, targets, ignore_index=-100):
        z, t = logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)
        keep = t != ignore_index
        return F.cross_entropy(z[keep], t[keep], reduction="sum")

    return [all_positions, clamp_zero, hardcoded, no_default, summed]


# ------------------------------------------------------------------ E4, E5 : mini-GPT caché


def mini_lm(seed: int):
    """Mini-GPT (V = 11, ctx = 8, C = 8, 2 blocs, sans dropout) à poids tirés (échelle 0,3)."""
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
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in m.named_parameters():
            z = torch.randn(p.shape, generator=g) * 0.3
            if name.endswith(("ln_1.weight", "ln_2.weight", "ln_f.weight")):
                z = 1 + z
            elif name.startswith(("wte", "wpe")):
                z = z * 1.6
            p.copy_(z)
    return m


EVAL_CORRECT = """def evaluate_loss(model, batches):
    was_training = model.training
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for x, y in batches:
            k = int((y != -100).sum())
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(
                logits.flatten(0, 1), y.flatten(), ignore_index=-100
            )
            total += loss.item() * k
            n += k
    model.train(was_training)
    return total / n
"""

EVAL_BUGS = [
    ("            k = int((y != -100).sum())\n", "            k = y.numel()\n"),  # compte les -100
    (
        "            total += loss.item() * k\n            n += k\n",
        "            total += loss.item()\n            n += 1\n",
    ),  # moyenne des moyennes de lots
    ("    model.train(was_training)\n", ""),  # mode d'origine perdu
    (
        "logits.flatten(0, 1), y.flatten(), ignore_index=-100",
        "logits.flatten(0, 1), y.flatten().clamp(min=0)",
    ),  # les positions ignorées comptent comme le token 0
]


def _raw_eval(fn, d: dict) -> list[float]:
    m = mini_lm(d["seed"])
    m.train()  # la porte part du mode entraînement
    batches = [(torch.tensor(b["x"]), torch.tensor(b["y"])) for b in d["lots"]]
    loss = float(fn(m, batches))
    return [loss, float(m.training)]


def run_eval(fn, d: dict) -> list[int]:
    loss, mode = _raw_eval(fn, d)
    return [floor_milli(loss), int(mode)]


def ref_generate_ids(model, prompt_ids, max_new_tokens, eos):
    ctx = model.cfg.context_length
    ids, out = list(prompt_ids), []
    with torch.no_grad():
        for _ in range(max_new_tokens):
            nxt = int(model(torch.tensor([ids[-ctx:]]))[0, -1].argmax())
            if nxt == eos:
                break
            ids.append(nxt)
            out.append(nxt)
    return out


def _gen_bugs() -> list:
    def no_crop(model, prompt_ids, max_new_tokens, eos):
        ids, out = list(prompt_ids), []
        with torch.no_grad():
            for _ in range(max_new_tokens):
                nxt = int(model(torch.tensor([ids]))[0, -1].argmax())
                if nxt == eos:
                    break
                ids.append(nxt)
                out.append(nxt)
        return out

    def keep_eos(model, prompt_ids, max_new_tokens, eos):
        ctx, ids, out = model.cfg.context_length, list(prompt_ids), []
        with torch.no_grad():
            for _ in range(max_new_tokens):
                nxt = int(model(torch.tensor([ids[-ctx:]]))[0, -1].argmax())
                ids.append(nxt)
                out.append(nxt)
                if nxt == eos:
                    break
        return out

    def no_stop(model, prompt_ids, max_new_tokens, eos):
        ctx, ids, out = model.cfg.context_length, list(prompt_ids), []
        with torch.no_grad():
            for _ in range(max_new_tokens):
                nxt = int(model(torch.tensor([ids[-ctx:]]))[0, -1].argmax())
                ids.append(nxt)
                out.append(nxt)
        return out

    def crop_first(model, prompt_ids, max_new_tokens, eos):
        ctx, ids, out = model.cfg.context_length, list(prompt_ids), []
        with torch.no_grad():
            for _ in range(max_new_tokens):
                nxt = int(model(torch.tensor([ids[:ctx]]))[0, -1].argmax())
                if nxt == eos:
                    break
                ids.append(nxt)
                out.append(nxt)
        return out

    def first_position(model, prompt_ids, max_new_tokens, eos):
        ctx, ids, out = model.cfg.context_length, list(prompt_ids), []
        with torch.no_grad():
            for _ in range(max_new_tokens):
                nxt = int(model(torch.tensor([ids[-ctx:]]))[0, 0].argmax())
                if nxt == eos:
                    break
                ids.append(nxt)
                out.append(nxt)
        return out

    return [no_crop, keep_eos, no_stop, crop_first, first_position]


def run_gen(fn, d: dict) -> list:
    m = mini_lm(d["seed"]).eval()
    return [
        [int(v) for v in fn(m, list(p), d["max_new"], d["eos"])]
        for p in (d["prompt_A"], d["prompt_B"])
    ]


def _greedy_margin_ok(m, prompt: list[int], steps: int) -> bool:
    """Chaque argmax gagne d'au moins 0,05 : le résultat ne dépend pas du bruit flottant."""
    ids = list(prompt)
    with torch.no_grad():
        for _ in range(steps):
            z = m(torch.tensor([ids[-MINI["ctx"] :]]))[0, -1]
            top = torch.topk(z, 2).values
            if float(top[0] - top[1]) < 0.05:
                return False
            ids.append(int(z.argmax()))
    return True


# ------------------------------------------------------------------ E6 : correspondance exacte


def exact_counts(items: list[dict], tasks: list[str], variant=None) -> list:
    """[réussites par tâche (ordre de `tasks`)..., floor(1000·taux global)]."""

    def ok(p: str, r: str) -> bool:
        if variant == "casse":
            return p.strip().lower() == r.strip().lower()
        if variant == "sans_strip":
            return p == r
        if variant == "contient":
            return r.strip() in p
        return p.strip() == r.strip()

    hits = [ok(it["sortie"], it["attendu"]) for it in items]
    per = [sum(h for h, it in zip(hits, items, strict=True) if it["tache"] == t) for t in tasks]
    return per + [floor_milli(sum(hits) / len(items))]


E6_BUGS = ["casse", "sans_strip", "contient"]


def _e6_items(rng: random.Random, tasks: list[str]) -> list[dict]:
    from s2.s2_5_taches import make_item

    out = []
    for t in tasks:
        for _ in range(rng.randint(5, 8)):
            _, ref = make_item(t, rng)
            kind = rng.choice(["exact", "espaces", "casse", "suite", "coupee"])
            pred = {
                "exact": ref,
                "espaces": f"  {ref} \n",
                "casse": ref.swapcase(),
                "suite": f"{ref} {ref}",
                "coupee": ref[: max(1, len(ref) // 2)],
            }[kind]
            out.append({"tache": t, "sortie": pred, "attendu": ref})
    rng.shuffle(out)
    return out


# ------------------------------------------------------------------- génération


def _e1_items(rng: random.Random) -> list[dict]:
    from s2.s2_5_taches import TASKS, make_item

    task = rng.choice(sorted(TASKS))
    inp, resp = make_item(task, rng)
    ins, r2 = rng.choice(NO_INPUT)
    return [
        {"instruction": TASKS[task], "input": inp, "response": resp},
        {"instruction": ins, "input": "", "response": r2},
    ]


def _toy_example(rng: random.Random) -> tuple[list[int], int]:
    n_prompt = rng.randint(2, 4)
    n_resp = rng.randint(1, 3)
    ids = [rng.randint(1, 30) for _ in range(n_prompt + n_resp)] + [EOS_PAD]
    return ids, n_prompt


def generate(rng: random.Random) -> list[dict[str, Any]]:
    while True:
        items = _e1_items(rng)
        ref = token_counts(items)
        variants = [
            token_counts(items, space=False),
            token_counts(items, eos=False),
            token_counts(items, keep_input=True),
        ]
        if all(v != ref for v in variants):
            break
    e1 = {"exemples": items}

    while True:
        exs = [_toy_example(rng) for _ in range(3)]
        lens = sorted(len(ids) for ids, _ in exs)
        if lens[0] == lens[-1]:
            continue  # il faut du remplissage
        max_len = lens[-1] - 1 - rng.randint(0, 1)
        ref = collate_lists(exs, EOS_PAD, max_len)
        if all(collate_lists(exs, EOS_PAD, max_len, variant=v) != ref for v in E2_BUGS):
            break
    e2 = {
        "exemples": [{"ids": ids, "n_prompt": n} for ids, n in exs],
        "pad_id": EOS_PAD,
        "max_len": max_len,
    }

    ce_bugs = _ce_bugs()
    while True:
        B, T, V = rng.randint(2, 3), rng.randint(3, 5), rng.randint(5, 9)
        cibles = [[rng.randrange(V) for _ in range(T)] for _ in range(B)]
        cibles[0][0] = -100  # au moins une position ignorée par ligne, une ligne en fin de lot
        for row in cibles:
            for j in range(T):
                if rng.random() < 0.3:
                    row[j] = -100
        cibles[-1][-1] = -100
        d3 = {"seed": rng.randint(1, 10**6), "B": B, "T": T, "V": V, "cibles": cibles}
        if not _safe(_raw_ce(ref_cross_entropy, d3)):
            continue
        ref = run_ce(ref_cross_entropy, d3)
        if all(safe_call(lambda f=f, d3=d3: run_ce(f, d3)) != ref for f in ce_bugs):
            break

    good = _exec_fn(EVAL_CORRECT, "evaluate_loss")
    while True:
        lots = []
        for size in (1, rng.randint(2, 3)):
            T = rng.randint(4, MINI["ctx"])
            x = [[rng.randrange(MINI["V"]) for _ in range(T)] for _ in range(size)]
            y = [[rng.randrange(MINI["V"]) for _ in range(T)] for _ in range(size)]
            for row in y:
                cut = rng.randint(1, T - 2)
                row[:cut] = [-100] * cut  # prompt masqué
                if rng.random() < 0.5:
                    row[-1] = -100  # remplissage
            lots.append({"x": x, "y": y})
        d4 = {"seed": rng.randint(1, 10**6), "lots": lots}
        if not _safe(_raw_eval(good, d4)[:1]):
            continue
        ref = run_eval(good, d4)
        if all(
            safe_call(lambda s=s, d4=d4: run_eval(_exec_fn(s, "evaluate_loss"), d4)) != ref
            for s in (EVAL_CORRECT.replace(o, n, 1) for o, n in EVAL_BUGS)
        ):
            old, new = rng.choice(EVAL_BUGS)
            buggy = EVAL_CORRECT.replace(old, new, 1)
            break

    gen_bugs = _gen_bugs()
    while True:
        seed = rng.randint(1, 10**6)
        m = mini_lm(seed).eval()
        max_new = rng.randint(5, 7)
        a = [rng.randrange(MINI["V"]) for _ in range(rng.randint(2, 4))]
        b = [rng.randrange(MINI["V"]) for _ in range(MINI["ctx"] + rng.randint(1, 3))]
        if not (_greedy_margin_ok(m, a, max_new) and _greedy_margin_ok(m, b, max_new)):
            continue
        free_a = ref_generate_ids(m, a, max_new, eos=-1)  # sans arrêt
        free_b = ref_generate_ids(m, b, max_new, eos=-1)
        firsts = [j for j in range(1, max_new - 1) if free_a[j] not in free_a[:j]]
        if not firsts:
            continue
        eos = free_a[rng.choice(firsts)]
        if eos in free_b:
            continue  # B va jusqu'au bout, A s'arrête
        d5 = {"seed": seed, "prompt_A": a, "prompt_B": b, "max_new": max_new, "eos": eos}
        ref = run_gen(ref_generate_ids, d5)
        if all(safe_call(lambda f=f, d5=d5: run_gen(f, d5)) != ref for f in gen_bugs):
            break

    from s2.s2_5_taches import TASKS

    while True:
        tasks = rng.sample(sorted(TASKS), 3)
        items = _e6_items(rng, tasks)
        ref = exact_counts(items, tasks)
        rate = sum(ref[:3]) / len(items)
        if _safe([rate]) and all(exact_counts(items, tasks, v) != ref for v in E6_BUGS):
            break
    e6 = {"taches": tasks, "sorties": items}
    anki = rng.sample(range(len(ANKI_POOL)), 4)
    return [
        {
            "id": "E1",
            "type": "calcul",
            "etape": "Le format et la frontière du prompt",
            "titre": "Compter les tokens d'un exemple",
            "enonce": (
                "Pour chaque exemple (instruction, input, response), construis le texte comme "
                "`encode_example` : le prompt « Instruction: …\\nInput: …\\nResponse: » (sans la "
                "ligne Input quand input est vide), puis « ␣réponse », puis le token de fin de "
                "texte 50256. Avec le tokeniseur GPT-2 (tiktoken), donne pour chaque exemple le "
                "nombre de tokens du prompt et la longueur totale. "
                "`E1 = [n_prompt_A, longueur_A, n_prompt_B, longueur_B]`."
            ),
            "donnees": e1,
            "indices": [
                "tiktoken.get_encoding('gpt2').encode(texte) donne la liste des ids.",
                "La réponse s'encode avec l'espace qui la précède : ' ' + response.",
                "La longueur totale compte aussi le token de fin de texte.",
            ],
        },
        {
            "id": "E2",
            "type": "calcul",
            "etape": "Les lots : décalage, masque, remplissage",
            "titre": "Construire un lot masqué",
            "enonce": (
                "Trois exemples (ids, n_prompt) qui finissent par la fin de texte 50256. Construis "
                "le lot comme `collate(mask_prompt=True)` : T = (plus long exemple − 1), borné par "
                "max_len ; x = ids[:-1] tronqué puis complété par pad_id ; y = ids[1:] tronqué puis "
                "complété par -100 ; les n_prompt − 1 premières cibles de y valent -100. "
                "`E2 = [x, y]` (deux listes de lignes)."
            ),
            "donnees": e2,
            "indices": [
                "y[t] est le token qui suit x[:t+1] : c'est un token du prompt tant que t + 1 < n_prompt.",
                "La première fin de texte de chaque exemple reste une cible : elle apprend à s'arrêter.",
                "On tronque en gardant le DÉBUT ; le remplissage de y vaut -100, pas pad_id.",
            ],
        },
        {
            "id": "E3",
            "type": "code",
            "etape": "L'entropie croisée avec ignore_index",
            "titre": "Ajouter ignore_index à cross_entropy",
            "enonce": (
                "Dans `exercises/S2-5/porte_s2_5.py`, écris `cross_entropy(logits, targets, "
                "ignore_index=-100)` : logits (B, T, V), targets (B, T) -> moyenne de -log p(cible) "
                "sur les seules positions où targets != ignore_index (ValueError s'il n'y en a "
                "aucune). La porte l'appelle avec ignore_index = -1, rétropropage et compare la "
                "perte et la norme |gradient|₁ de chaque position ; puis elle l'appelle sans "
                "ignore_index sur des cibles marquées -100."
            ),
            "donnees": d3,
            "indices": [
                "Aplatis : (B·T, V) et (B·T,), puis un masque booléen keep = targets != ignore_index.",
                "La moyenne divise par le nombre de positions gardées, pas par B·T.",
                "Une position ignorée ne doit recevoir aucun gradient : retire-la avant le calcul.",
            ],
        },
        {
            "id": "E4",
            "type": "bug",
            "etape": "La perte d'évaluation par token",
            "titre": "evaluate_loss bogue",
            "enonce": (
                "Cette fonction mesure la perte moyenne par cible gardée sur plusieurs lots et doit "
                "rendre au modèle son mode d'origine ; elle contient exactement un bug. Copie-la "
                "dans `exercises/S2-5/porte_s2_5.py` (même nom ; `import torch`) et corrige-la. La "
                "porte l'appelle sur un mini-GPT caché, mis en mode entraînement, avec deux lots de "
                "tailles différentes, puis compare la perte et le mode du modèle après l'appel."
                "\n\n```python\n" + buggy + "```"
            ),
            "donnees": {"code_bogue": buggy, **d4},
            "indices": [
                "Deux lots de 3 et de 30 cibles ne pèsent pas pareil dans la moyenne.",
                "Seules les cibles différentes de -100 comptent, dans la perte comme dans le poids.",
                "Après l'appel, le modèle doit être dans le mode où on l'a trouvé.",
            ],
        },
        {
            "id": "E5",
            "type": "code",
            "etape": "Générer jusqu'à la fin de texte",
            "titre": "generate_ids",
            "enonce": (
                "Dans `exercises/S2-5/porte_s2_5.py`, écris `generate_ids(model, prompt_ids, "
                "max_new_tokens, eos)` : décodage glouton (argmax du dernier logit), au plus "
                "max_new_tokens tokens, arrêt dès que le modèle choisit eos (non renvoyé), et le "
                "modèle ne voit jamais plus que model.cfg.context_length tokens (les derniers). "
                "Renvoie la liste des nouveaux ids. La porte l'appelle sur un mini-GPT caché "
                "(V = 11, contexte 8) avec deux prompts, dont un plus long que le contexte."
            ),
            "donnees": d5,
            "indices": [
                "model(torch.tensor([ids])) donne (1, T, V) ; seul le dernier logit compte.",
                "Teste eos AVANT d'ajouter le token : il ne fait pas partie de la réponse.",
                "ids[-ctx:] garde les ctx derniers tokens.",
            ],
        },
        {
            "id": "E6",
            "type": "calcul",
            "etape": "Mesurer : correspondance exacte",
            "titre": "Compter les réponses justes",
            "enonce": (
                "Des sorties de modèle et les réponses attendues, pour trois consignes. Une sortie "
                "est juste si elle égale la réponse après retrait des espaces en bordure (la casse "
                "et la ponctuation comptent). Donne le nombre de justes par consigne, dans l'ordre "
                "de `taches`, puis floor(1000 · taux global). `E6 = [j1, j2, j3, taux_global]`."
            ),
            "donnees": e6,
            "indices": [
                "str.strip() retire espaces et retours à la ligne aux deux bouts, rien d'autre.",
                "« HELLO » et « hello » sont deux réponses différentes.",
                "Une sortie qui contient la réponse puis autre chose est fausse.",
            ],
        },
        {
            "id": "E7",
            "type": "expliquer",
            "etape": "Résultats et limites",
            "titre": "Explication notée",
            "enonce": (
                "Explique au tuteur (10 à 20 lignes), chiffres de CAP-S2-022 à l'appui : ce que fait "
                "GPT-2 de base devant une consigne, pourquoi on masque le prompt et ce que change "
                "l'ablation sans masque, pourquoi la première fin de texte reste une cible, quelles "
                "consignes sont apprises et lesquelles résistent (et une hypothèse sur la cause, liée "
                "aux tokens), ce qui se passe sur la consigne jamais vue et sur une consigne "
                "reformulée, et pourquoi la correspondance exacte est une mesure sévère. "
                'Grille /20 : exactitude 8, pourquoi 6, limites 4, clarté 2. Note ≥ 16 -> jeton `E7 = "..."`.'
            ),
            "donnees": {"sel_tuteur": new_salt(), "note_min": 16},
            "indices": [
                "CAP-S2-022, section 2 : GPT-2 de base, consigne par consigne.",
                "Sections 3 et 5 : le fine-tuning masqué puis sans masque, consigne « first » comprise.",
                "Section 4 : les consignes reformulées ; section 6 : le bilan.",
            ],
        },
        {
            "id": "E8",
            "type": "anki",
            "etape": "Révision J+1",
            "titre": "Cartes Anki J+1",
            "enonce": "Au moins un jour après le début de S2-5, sans notes : `E8 = [r1, r2, r3, r4]`.",
            "donnees": {"cartes": [ANKI_POOL[i][0] for i in anki], "idx": anki},
            "indices": [
                "Révise companions/anki/S2-5.csv.",
                "La réponse attendue est le début du dos de la carte, avant le tiret long.",
                "Les nombres sans guillemets ni espaces, les mots entre guillemets.",
            ],
        },
    ]


SKELETON = '''"""Porte S2-5 : ton code. Lance `uv run python porte.py check S2-5`."""

import torch  # noqa: F401


def cross_entropy(logits, targets, ignore_index=-100):
    """E3 : (B, T, V), (B, T) -> moyenne de -log p(cible) sur les positions gardées."""
    raise NotImplementedError


# E4 : colle ici evaluate_loss de l'énoncé, puis corrige le bug.


def generate_ids(model, prompt_ids, max_new_tokens, eos):
    """E5 : glouton, arrêt à eos (non renvoyé), contexte borné à model.cfg.context_length."""
    raise NotImplementedError
'''

ANSWERS_TEMPLATE = """# Porte S2-5 : réponses sans code.
# E1 = [0, 0, 0, 0]
# E2 = [[[0, 0], [0, 0]], [[0, 0], [0, 0]]]
# E6 = [0, 0, 0, 0]
# E7 = "jeton-du-tuteur"
# E8 = [0, 0, "", ""]
"""


def student_answers(gate: dict[str, Any], student_dir: Path) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    out: dict[str, Any] = {k: None for k in ex}
    code = student_dir / "porte_s2_5.py"
    if code.exists():
        mod = safe_call(lambda: load_student_module(code, "eleve_porte_s2_5"))
        if mod is not None:
            if hasattr(mod, "cross_entropy"):
                out["E3"] = safe_call(lambda: run_ce(mod.cross_entropy, ex["E3"]["donnees"]))
            if hasattr(mod, "evaluate_loss"):
                out["E4"] = safe_call(lambda: run_eval(mod.evaluate_loss, ex["E4"]["donnees"]))
            if hasattr(mod, "generate_ids"):
                out["E5"] = safe_call(lambda: run_gen(mod.generate_ids, ex["E5"]["donnees"]))
    toml_path = student_dir / "reponses.toml"
    if toml_path.exists():
        data = safe_call(lambda: tomllib.loads(toml_path.read_text(encoding="utf-8"))) or {}
        for k in ("E1", "E2", "E6", "E7", "E8"):
            if k in data:
                out[k] = data[k]
    return out
