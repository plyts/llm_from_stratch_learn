"""Porte du bloc S2-6 (GPU distant : budget, point de contrôle, reprise, secrets). Sa clé ouvre
S2-EXAM.

Réponses entières ; pertes comparées par floor(1000·x), tirages gardés loin des bords (marge
0,02), sur un modèle SANS dropout dont les poids sont tirés par la porte (pas l'initialisation de
PyTorch). La reprise avec dropout et l'écriture atomique sont vérifiées sur la machine de l'élève
(drapeaux 0/1) : aucun tirage aléatoire n'a besoin d'être identique d'une machine à l'autre. Chaque
bug connu doit changer la réponse sur les données tirées. Aucun GPU n'est demandé. Les faux jetons
de E6 sont assemblés à l'exécution : jamais écrits d'un seul tenant dans la porte.
"""

from __future__ import annotations

import math
import os
import random
import re
import tempfile
import time
import tomllib
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from ..core import far_from_edge, floor_milli, load_student_module, new_salt, safe_call

TITRE = "S2-6 Option Colab ou Kaggle : entraîner sur un GPU distant sans rien perdre"

ANKI_POOL = [
    ("Octets par paramètre entraînable pour poids, gradients et AdamW, en float32 ?", 16),
    ("Octets par paramètre dans un point de contrôle (poids + 2 moments), en float32 ?", 12),
    (
        "Fonction Python qui met un fichier à la place d'un autre en une seule opération ?",
        "os.replace",
    ),
    ("Argument de torch.load qui refuse d'exécuter du code venu du fichier ?", "weights_only"),
    ("Pas refaits après une coupure au pas 28, point de contrôle tous les 10 pas ?", 7),
    ("Premier pas qui diffère quand on reprend sans l'état de l'optimiseur (CAP-S2-028) ?", 22),
    ("Commande absente du carnet, parce qu'elle installerait PyTorch pour CPU ?", "uv sync"),
    ("Tokens par pas d'optimiseur dans la reproduction réduite (2¹⁷) ?", 131072),
    ("Micro-lots accumulés par pas avec --micro-batch 4, T = 1 024 et 2¹⁷ tokens par pas ?", 32),
    ("Id du token placé en tête de chaque document FineWeb-Edu ?", 50256),
    ("Pas d'optimiseur de la reproduction réduite ?", 1500),
]

VRAM_CHOICES = [4, 6, 8, 12, 16, 24]
GV, GC, LR = 13, 6, 0.05  # modèle caché : vocabulaire, largeur, pas d'AdamW
B, T = 2, 4


def _safe(vals: list[float]) -> bool:
    return all(math.isfinite(v) and far_from_edge(v) for v in vals)


def _exec_fn(src: str, name: str):
    ns: dict[str, Any] = {"random": random, "torch": torch}
    exec(compile(src, f"<{name}>", "exec"), ns)  # noqa: S102 - code généré par nous
    return ns[name]


# ------------------------------------------------------------------ E1 : budget mémoire


def budget_answer(cases: list[dict], variant: str | None = None) -> list[int]:
    """[total, tient (1/0)] par cas ; `variant` fabrique les erreurs connues."""
    out = []
    for cs in cases:
        n, v = cs["n_params"], cs["vram_gio"]
        t = n if cs["entrainables"] is None else cs["entrainables"]
        weights = 4 * (t if variant == "poids_entrainables" else n)
        grads = 4 * (n if variant == "grads_tous" else t)
        adam = (4 if variant == "un_moment" else 8) * (n if variant == "adam_tous" else t)
        total = weights + grads + adam
        cap = v * (10**9 if variant == "giga" else 2**30)
        out += [total, int(total <= cap)]
    return out


E1_BUGS = ["poids_entrainables", "grads_tous", "un_moment", "adam_tous", "giga"]


# ------------------------------------------------------------------ E2 : point de contrôle


def gate_model(seed: int, p: float) -> nn.Module:
    """Embedding (13, 6) -> Dropout(p) -> Linear (6 -> 13) ; poids tirés par la porte."""
    m = nn.Sequential(nn.Embedding(GV, GC), nn.Dropout(p), nn.Linear(GC, GV))
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for prm in m.parameters():
            prm.copy_(torch.randn(prm.shape, generator=g) * 0.5)
    return m


def gate_opt(m: nn.Module) -> torch.optim.Optimizer:
    return torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.01)


def _lots(d: dict) -> list[tuple[torch.Tensor, torch.Tensor]]:
    return [(torch.tensor(b["x"]), torch.tensor(b["y"])) for b in d["lots"]]


def _train(m: nn.Module, opt, lots) -> list[float]:
    m.train()
    out = []
    for x, y in lots:
        loss = F.cross_entropy(m(x).reshape(-1, GV), y.reshape(-1))  # (B·T, V), (B·T,)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        out.append(loss.item())
    return out


def ref_save_checkpoint(path, model, opt, step, extra=None, variant=None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = (
        None if variant == "sans_rng" else {"py": random.getstate(), "torch": torch.get_rng_state()}
    )
    payload = {
        "format": 1,
        "step": int(step) + (1 if variant == "pas_plus_un" else 0),
        "model": model.state_dict(),
        "optimizer": None if opt is None else opt.state_dict(),
        "rng": rng,
        "extra": {} if extra is None else extra,
    }
    if variant == "ecriture_directe":
        torch.save(payload, path)
        return
    tmp = path.with_name(path.name + ".tmp")
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    except BaseException:
        if variant != "tmp_restant":
            tmp.unlink(missing_ok=True)
        raise


def ref_load_checkpoint(path, model, opt=None, variant=None) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(payload["model"])
    if opt is not None and payload["optimizer"] is not None and variant != "sans_opt":
        opt.load_state_dict(payload["optimizer"])
    if payload["rng"] is not None:
        random.setstate(payload["rng"]["py"])
        torch.set_rng_state(payload["rng"]["torch"])
    return {"step": payload["step"], "extra": payload["extra"]}


def _failing_save(obj, f, *args, **kwargs):
    """torch.save qui écrit un début de fichier puis échoue (disque plein, machine coupée)."""
    if hasattr(f, "write"):
        f.write(b"ecriture interrompue")
    else:
        Path(f).write_bytes(b"ecriture interrompue")
    raise OSError("disque plein (simulé par la porte)")


def _raw_ckpt(save, load, d: dict) -> list:
    """[pas relu, 3 pertes après reprise, reprise bit à bit avec dropout (1/0), atomique (1/0)]."""
    k, lots = d["k"], _lots(d)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # 1. sans dropout : les pertes après reprise se comparent d'une machine à l'autre
        m = gate_model(d["seed"], 0.0)
        opt = gate_opt(m)
        _train(m, opt, lots[:k])
        save(tmp / "a" / "ckpt.pt", m, opt, k, {"note": "a"})
        m2 = gate_model(d["seed"] + 1, 0.0)
        opt2 = gate_opt(m2)
        step = int(load(tmp / "a" / "ckpt.pt", m2, opt2)["step"])
        losses = _train(m2, opt2, lots[k:])
        # 2. avec dropout : reprise identique bit à bit ? (comparée sur CETTE machine)
        torch.manual_seed(d["seed"])
        m = gate_model(d["seed"], 0.5)
        opt = gate_opt(m)
        _train(m, opt, lots[:k])
        save(tmp / "b.pt", m, opt, k)
        ref = _train(m, opt, lots[k:])
        torch.manual_seed(d["seed"] + 99)  # nouvelle session : autre état aléatoire
        m3 = gate_model(d["seed"] + 2, 0.5)
        opt3 = gate_opt(m3)
        load(tmp / "b.pt", m3, opt3)
        again = _train(m3, opt3, lots[k:])
        same = again == ref and all(
            torch.equal(p, q) for p, q in zip(m.parameters(), m3.parameters(), strict=True)
        )
        # 3. une sauvegarde qui échoue doit laisser l'ancien fichier intact, et lui seul
        folder = tmp / "c"
        save(folder / "ckpt.pt", m, opt, 1)
        real = torch.save
        torch.save = _failing_save
        try:
            save(folder / "ckpt.pt", m, opt, 2)
        except Exception:  # noqa: BLE001, S110 - l'échec est voulu
            pass
        finally:
            torch.save = real
        m4 = gate_model(0, 0.0)
        info = safe_call(lambda: load(folder / "ckpt.pt", m4, gate_opt(m4)))
        intact = (
            info is not None
            and int(info["step"]) == 1
            and sorted(p.name for p in folder.iterdir()) == ["ckpt.pt"]
        )
    return [step, losses, int(same), int(intact)]


def run_ckpt(save, load, d: dict) -> list[int]:
    step, losses, same, intact = _raw_ckpt(save, load, d)
    return [step, *[floor_milli(v) for v in losses], same, intact]


E2_BUGS = ["sans_rng", "sans_opt", "ecriture_directe", "tmp_restant", "pas_plus_un"]


def _ckpt_variant(variant: str):
    def save(path, model, opt, step, extra=None):
        ref_save_checkpoint(path, model, opt, step, extra, variant=variant)

    def load(path, model, opt=None):
        return ref_load_checkpoint(path, model, opt, variant=variant)

    return save, load


# ------------------------------------------------------------------ E3 : reprise


class Crash(RuntimeError):
    """Coupure simulée : la machine s'éteint au milieu d'un pas."""


class FakeClock:
    """Horloge factice : 0, 1, 2, … secondes, une unité par lecture."""

    def __init__(self) -> None:
        self.t = -1

    def __call__(self) -> float:
        self.t += 1
        return float(self.t)


def ref_train_resumable(
    model,
    opt,
    batch_fn,
    max_steps,
    ckpt_path,
    ckpt_every=10,
    deadline_s=None,
    clock=time.monotonic,
    variant=None,
):
    ckpt_path = Path(ckpt_path)
    step, losses = 0, []
    exists = ckpt_path.exists()
    if exists:
        info = ref_load_checkpoint(ckpt_path, model, opt)
        step = int(info["step"])
        if variant != "historique_perdu":
            losses = list(info["extra"].get("losses", []))
    resumed_from, saved_at = step, (step if exists else None)
    t0 = clock() if deadline_s is not None else 0.0
    stopped = "fin"
    try:
        while step < max_steps:
            if deadline_s is not None and variant != "sans_budget" and clock() - t0 >= deadline_s:
                stopped = "temps"
                break
            x, y = batch_fn(step)
            model.train()
            logits = model(x)  # (B, T, V)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.item())
            step += 1
            if variant == "horloge_apres" and deadline_s is not None:
                clock()
            if step % ckpt_every == 0 and variant != "sans_regulier":
                ref_save_checkpoint(ckpt_path, model, opt, step, {"losses": losses})
                saved_at = step
    except Crash:
        if variant == "sauve_a_la_coupure":
            ref_save_checkpoint(ckpt_path, model, opt, step, {"losses": losses})
        raise
    if saved_at != step and variant != "sans_sauvegarde_finale":
        ref_save_checkpoint(ckpt_path, model, opt, step, {"losses": losses})
    return {"step": step, "losses": losses, "stopped": stopped, "resumed_from": resumed_from}


E3_BUGS = [
    "historique_perdu",
    "sans_budget",
    "horloge_apres",
    "sans_regulier",
    "sauve_a_la_coupure",
    "sans_sauvegarde_finale",
]


def _raw_train(fn, d: dict) -> list:
    lots = _lots(d)
    n, every, cut = len(lots), d["tous_les"], d["coupure"]

    def batch_fn(step):
        return lots[step]

    def crashing(step):
        if step == cut:
            raise Crash(f"coupure simulée au pas {step + 1}")
        return lots[step]

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        m = gate_model(d["seed"], 0.0)
        crashed = 0
        try:
            fn(m, gate_opt(m), crashing, n, tmp / "a.pt", every)
        except Crash:
            crashed = 1
        m2 = gate_model(d["seed"] + 1, 0.0)
        r = fn(m2, gate_opt(m2), batch_fn, n, tmp / "a.pt", every)
        m3 = gate_model(d["seed"], 0.0)
        r1 = fn(m3, gate_opt(m3), batch_fn, n, tmp / "b.pt", every, d["budget_s"], FakeClock())
        m4 = gate_model(d["seed"] + 1, 0.0)
        r2 = fn(m4, gate_opt(m4), batch_fn, n, tmp / "b.pt", every, d["budget_s"], FakeClock())
    losses = list(r["losses"])
    return [
        crashed,
        int(r["resumed_from"]),
        int(r["step"]),
        len(losses),
        losses[-1],
        sum(losses) / len(losses),
        int(r1["step"]),
        int(r1["stopped"] == "temps"),
        int(r2["resumed_from"]),
        int(r2["step"]),
    ]


def run_train(fn, d: dict) -> list[int]:
    raw = _raw_train(fn, d)
    return raw[:4] + [floor_milli(raw[4]), floor_milli(raw[5])] + raw[6:]


def _train_variant(variant: str):
    def fn(model, opt, batch_fn, max_steps, ckpt_path, ckpt_every=10, deadline_s=None, clock=None):
        return ref_train_resumable(
            model,
            opt,
            batch_fn,
            max_steps,
            ckpt_path,
            ckpt_every,
            deadline_s,
            clock if clock is not None else time.monotonic,
            variant=variant,
        )

    return fn


# ------------------------------------------------------------------ E4 : lots par (pas, micro-lot)


BATCH_CORRECT = """def batch_at(tokens, step, micro, B, T, accum):
    span = B * T
    n_windows = (len(tokens) - 1) // span
    w = (step * accum + micro) % n_windows
    buf = tokens[w * span : w * span + span + 1]
    x = [buf[i * T : (i + 1) * T] for i in range(B)]
    y = [buf[i * T + 1 : (i + 1) * T + 1] for i in range(B)]
    return x, y
"""

BATCH_BUGS = [
    ("w = (step * accum + micro) % n_windows", "w = (step + micro) % n_windows"),  # accumulation
    (
        "w = (step * accum + micro) % n_windows",
        "w = (step * accum) % n_windows",
    ),  # micro-lot ignoré
    ("n_windows = (len(tokens) - 1) // span", "n_windows = len(tokens) // span"),  # cible manquante
    (  # cibles non décalées
        "    y = [buf[i * T + 1 : (i + 1) * T + 1] for i in range(B)]\n",
        "    y = [buf[i * T : (i + 1) * T] for i in range(B)]\n",
    ),
]


def run_batch(fn, d: dict) -> list:
    """[x, y] pour chaque (pas, micro-lot) de d["appels"], dans l'ordre (un appel revient deux fois)."""
    out = []
    for step, micro in d["appels"]:
        x, y = fn(list(d["tokens"]), step, micro, d["B"], d["T"], d["accum"])
        out.append([[int(v) for v in row] for row in x])
        out.append([[int(v) for v in row] for row in y])
    return out


# ------------------------------------------------------------------ E5 : plan de la reproduction


def repro_plan(d: dict, variant: str | None = None) -> list[int]:
    """[accumulation, pas au total, pas par session, sauvegardes, durée ms, sessions,
    reprise, pas perdus (atomique), pas perdus (écriture directe)]."""
    B, T, per_step = d["B"], d["T"], d["tokens_par_pas"]
    accum = per_step // (B if variant == "oubli_T" else B * T)
    total = d["tokens_total"] // (B * T if variant == "pas_en_micro_lots" else per_step)
    step_ms, save_ms, k, budget = d["pas_ms"], d["sauvegarde_ms"], d["tous_les"], d["budget_ms"]
    cost = 0 if variant == "sauvegarde_gratuite" else save_ms
    t = step = saves = last = 0
    while t < budget:  # vérifié AVANT chaque pas
        t += step_ms
        step += 1
        if step % k == 0:
            t += cost
            saves += 1
            last = step
    if last != step and variant != "sans_sauvegarde_finale":
        t += cost
        saves += 1
    sessions = total // step if variant == "sessions_arrondi_bas" else -(-total // step)
    crash = d["coupure_ms"]  # autre session, sans budget, coupée net
    u = done = ckpt = 0
    interrupted = False
    while u + step_ms <= crash:
        u += step_ms
        done += 1
        if done % k == 0:
            if u + save_ms > crash:
                interrupted = True
                break
            u += save_ms
            ckpt = done
    resume = done if (interrupted and variant == "sauvegarde_en_cours_comptee") else ckpt
    lost_atomic = done - resume
    lost_direct = done if (interrupted and variant != "ecriture_directe_sure") else lost_atomic
    return [accum, total, step, saves, t, sessions, resume, lost_atomic, lost_direct]


E5_BUGS = [
    "oubli_T",
    "pas_en_micro_lots",
    "sauvegarde_gratuite",
    "sans_sauvegarde_finale",
    "sessions_arrondi_bas",
    "sauvegarde_en_cours_comptee",
    "ecriture_directe_sure",
]


# ------------------------------------------------------------------ E6 : scan des secrets


PATTERNS = {
    "github": r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{22,})",
    "huggingface": r"\bhf_[A-Za-z0-9]{30,}",
    "cle_api": r"\bsk-[A-Za-z0-9_-]{20,}",
    "aws": r"\bAKIA[0-9A-Z]{16}\b",
    "chemin_prive": r"/home/[^/\s]+/|/Users/[^/\s]+/|[A-Za-z]:\\Users\\[^\\\s]+",
}


def build_text(d: dict) -> str:
    """Assemble le texte à scanner : chaque segment = texte + préfixe + corps (jamais stockés
    ensemble dans la porte)."""
    lines = []
    for segs in d["lignes"]:
        lines.append("".join(s.get("t", "") + s.get("p", "") + s.get("c", "") for s in segs))
    return "\n".join(lines) + "\n"


def ref_scan_secrets(text: str, variant: str | None = None) -> list[tuple[int, str]]:
    pats = {}
    for kind, pat in PATTERNS.items():
        if variant == "sans_windows" and kind == "chemin_prive":
            pat = r"/home/[^/\s]+/|/Users/[^/\s]+/"
        if variant == "sans_frontiere":
            pat = pat.replace(r"\b", "")
        pats[kind] = re.compile(pat)
    found = []
    start = 0 if variant == "zero_based" else 1
    if variant == "tri_par_type":
        for kind, pat in pats.items():
            for n, line in enumerate(text.splitlines(), start=start):
                if pat.search(line):
                    found.append((n, kind))
        return found
    for n, line in enumerate(text.splitlines(), start=start):
        for kind, pat in pats.items():
            hits = pat.findall(line)
            found += [(n, kind)] * (len(hits) if variant == "doublons" else min(1, len(hits)))
    return found if variant == "doublons" else sorted(set(found))


E6_BUGS = ["sans_windows", "sans_frontiere", "zero_based", "tri_par_type", "doublons"]


def run_scan(fn, d: dict) -> list:
    return [[int(n), str(kind)] for n, kind in fn(build_text(d))]


_ALNUM = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"


def _body(rng: random.Random, n: int, alphabet: str = _ALNUM) -> str:
    return "".join(rng.choice(alphabet) for _ in range(n))


def _scan_lines(rng: random.Random) -> list[list[dict]]:
    up = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    who = rng.choice(["eleve", "alex", "sam", "camille", "dominique"])
    lines = [
        [{"t": "epoch 3 | perte 2.41 | val 2.57"}],
        [{"t": "export GH_TOKEN="}, {"p": "gh" + "p_", "c": _body(rng, rng.randint(36, 40))}],
        [
            {"t": "a="},
            {"p": "gh" + "o_", "c": _body(rng, 36)},
            {"t": " b="},
            {"p": "gh" + "s_", "c": _body(rng, 38)},
        ],
        [
            {"t": "AWS="},
            {"p": "AK" + "IA", "c": _body(rng, 16, up)},
            {"t": " HF="},
            {"p": "h" + "f_", "c": _body(rng, rng.randint(30, 34))},
        ],
        [
            {"t": 'File "'},
            {"p": "C:" + "\\Users\\", "c": who + "\\llm\\python\\s2\\s2_6_distant.py"},
            {"t": '", line 42'},
        ],
        [{"t": "cwd="}, {"p": "/ho" + "me/", "c": who + "/llm"}],
        [{"t": "OPENAI="}, {"p": "s" + "k-", "c": _body(rng, rng.randint(20, 26))}],
        [{"t": "faux amis : hf_court sk-court akia" + "x" * 16 + " /home/partage"}],
        [{"t": "id"}, {"p": "gh" + "p_", "c": _body(rng, 36)}],  # pas de frontière de mot
        [{"t": "fin : aucune alerte attendue ici"}],
    ]
    rng.shuffle(lines)
    return lines


# ------------------------------------------------------------------- génération


def _lot(rng: random.Random) -> dict:
    return {
        "x": [[rng.randrange(GV) for _ in range(T)] for _ in range(B)],
        "y": [[rng.randrange(GV) for _ in range(T)] for _ in range(B)],
    }


def generate(rng: random.Random) -> list[dict[str, Any]]:
    while True:
        a = {
            "n_params": rng.randint(20, 400) * 10**6 + rng.randint(0, 999_999),
            "entrainables": None,
            "vram_gio": rng.choice(VRAM_CHOICES),
        }
        n_b = rng.randint(100, 800) * 10**6 + rng.randint(0, 999_999)
        b = {
            "n_params": n_b,
            "entrainables": rng.randint(2, 40) * 10**6 + rng.randint(0, 999_999),
            "vram_gio": rng.choice(VRAM_CHOICES),
        }
        v = rng.choice(VRAM_CHOICES)
        lo, hi = math.ceil(v * 10**9 / 16) + 1, (v * 2**30) // 16 - 1
        c = {"n_params": rng.randint(lo, hi), "entrainables": None, "vram_gio": v}
        cases = [a, b, c]
        rng.shuffle(cases)
        ref = budget_answer(cases)
        if all(budget_answer(cases, bug) != ref for bug in E1_BUGS):
            break
    e1 = {"cas": cases}

    while True:
        k = rng.randint(2, 4)
        d2 = {"seed": rng.randint(1, 10**6), "k": k, "lots": [_lot(rng) for _ in range(k + 3)]}
        raw = _raw_ckpt(ref_save_checkpoint, ref_load_checkpoint, d2)
        if raw[2] != 1 or raw[3] != 1 or not _safe(raw[1]):
            continue
        ref = run_ckpt(ref_save_checkpoint, ref_load_checkpoint, d2)
        if all(
            safe_call(lambda v=v, d2=d2: run_ckpt(*_ckpt_variant(v), d2)) != ref for v in E2_BUGS
        ):
            break

    while True:
        every = rng.choice([2, 3])
        budget = rng.choice([b for b in (2, 3, 4) if b % every])
        n = 2 * budget + rng.randint(1, 3)
        cuts = [s for s in range(every + 1, n) if s % every]
        d3 = {
            "seed": rng.randint(1, 10**6),
            "tous_les": every,
            "coupure": rng.choice(cuts),
            "budget_s": budget + 0.5,
            "lots": [_lot(rng) for _ in range(n)],
        }
        raw = _raw_train(_train_variant(None), d3)
        if not _safe(raw[4:6]):
            continue
        ref = run_train(_train_variant(None), d3)
        if all(
            safe_call(lambda v=v, d3=d3: run_train(_train_variant(v), d3)) != ref for v in E3_BUGS
        ):
            break

    good = _exec_fn(BATCH_CORRECT, "batch_at")
    while True:
        B4, T4, accum = rng.choice([2, 3]), rng.choice([3, 4, 5]), rng.choice([2, 3])
        n_w = rng.randint(6, 9)
        toks = [rng.randrange(1000) for _ in range(n_w * B4 * T4)]  # fenêtres pile : la dernière
        first = (rng.randint(0, 2), rng.randint(0, accum - 1))  # n'a pas de cible complète
        calls = [first, (rng.randint(3, 9), rng.randint(0, accum - 1)), (rng.randint(10, 30), 1)]
        calls.append(first)
        d4 = {"tokens": toks, "B": B4, "T": T4, "accum": accum, "appels": calls}
        ref = run_batch(good, d4)
        if all(
            safe_call(lambda s=s, d4=d4: run_batch(_exec_fn(s, "batch_at"), d4)) != ref
            for s in (BATCH_CORRECT.replace(o, n, 1) for o, n in BATCH_BUGS)
        ):
            old, new = rng.choice(BATCH_BUGS)
            buggy = BATCH_CORRECT.replace(old, new, 1)
            break

    while True:
        B5, T5 = rng.choice([2, 4, 8, 16]), rng.choice([256, 512, 1024])
        per_step = rng.choice([2**16, 2**17, 2**18])
        if per_step % (B5 * T5) or per_step // (B5 * T5) < 2:
            continue
        step_ms = rng.randint(30, 120) * 100
        save_ms = rng.randint(5, 30) * 1000
        k = rng.choice([25, 40, 50, 75, 100])
        j = rng.randint(2, 4)  # la coupure tombe pendant la j-ième sauvegarde
        start_save = j * k * step_ms + (j - 1) * save_ms
        d5 = {
            "B": B5,
            "T": T5,
            "tokens_par_pas": per_step,
            "tokens_total": rng.randint(800, 2000) * per_step,
            "pas_ms": step_ms,
            "sauvegarde_ms": save_ms,
            "tous_les": k,
            "budget_ms": rng.randint(60, 180) * 60_000,
            "coupure_ms": start_save + rng.randint(1, save_ms - 1),
        }
        ref = repro_plan(d5)
        if all(repro_plan(d5, bug) != ref for bug in E5_BUGS):
            break

    while True:
        d6 = {"lignes": _scan_lines(rng)}
        ref = run_scan(ref_scan_secrets, d6)
        if all(run_scan(lambda t, v=v: ref_scan_secrets(t, v), d6) != ref for v in E6_BUGS):
            break

    anki = rng.sample(range(len(ANKI_POOL)), 4)
    return [
        {
            "id": "E1",
            "type": "calcul",
            "etape": "Le matériel et le budget mémoire",
            "titre": "Ça tient dans la carte ?",
            "enonce": (
                "Pour chaque cas, compte les octets d'un entraînement en float32 avec AdamW : "
                "poids 4 octets par paramètre, puis, pour chaque paramètre ENTRAÎNABLE, gradient "
                "4 octets et deux moments d'AdamW 4 + 4 octets (`entrainables` vaut null quand tout "
                "le modèle est entraîné). Le cas tient si total ≤ vram_gio × 2³⁰ octets (Gio, pas "
                "Go). Les activations ne sont pas comptées. "
                "`E1 = [total_1, tient_1, total_2, tient_2, total_3, tient_3]` (tient : 1 ou 0)."
            ),
            "donnees": e1,
            "indices": [
                "Les poids comptent pour TOUS les paramètres, gelés compris.",
                "Gradients et moments n'existent que pour les paramètres entraînables : 12 octets.",
                "1 Gio = 2³⁰ = 1 073 741 824 octets, pas 10⁹.",
            ],
        },
        {
            "id": "E2",
            "type": "code",
            "etape": "Le point de contrôle complet et atomique",
            "titre": "save_checkpoint et load_checkpoint",
            "enonce": (
                "Dans `exercises/S2-6/porte_s2_6.py`, écris `save_checkpoint(path, model, opt, "
                "step, extra=None)` et `load_checkpoint(path, model, opt=None)`. Le fichier garde "
                "les poids, l'état de l'optimiseur, le pas, l'état des générateurs aléatoires "
                "(random et torch) et `extra` ; load restaure tout et renvoie un dict avec au moins "
                '`"step"` et `"extra"`. Les dossiers absents sont créés. L\'écriture est ATOMIQUE : '
                "appelle `torch.save` (sous ce nom) sur un fichier temporaire du même dossier, puis "
                "`os.replace` ; si torch.save échoue, l'ancien fichier reste intact et le temporaire "
                "est effacé. La porte vérifie : le pas relu et trois pertes après reprise (modèle "
                "caché sans dropout), la reprise bit à bit avec dropout, puis une sauvegarde qui "
                "échoue en cours d'écriture."
            ),
            "donnees": d2,
            "indices": [
                "model.state_dict(), opt.state_dict(), random.getstate(), torch.get_rng_state().",
                "Sans l'état des générateurs, les masques du dropout ne sont plus les mêmes.",
                "try: torch.save(payload, tmp); os.replace(tmp, path) / except: tmp.unlink(); raise.",
            ],
        },
        {
            "id": "E3",
            "type": "code",
            "etape": "La reprise identique",
            "titre": "train_resumable",
            "enonce": (
                "Dans le même fichier, écris `train_resumable(model, opt, batch_fn, max_steps, "
                "ckpt_path, ckpt_every=10, deadline_s=None, clock=time.monotonic)`. Si ckpt_path "
                "existe, reprends-y (pas, poids, optimiseur, générateurs, historique des pertes "
                'gardé dans extra["losses"]). Chaque pas : (x, y) = batch_fn(step), logits (B, T, V), '
                "entropie croisée, zero_grad, backward, step ; après le pas, sauve si step % "
                "ckpt_every == 0. Temps : si deadline_s n'est pas None, lis clock() une fois au "
                "départ, puis une fois avant chaque pas, et nulle part ailleurs ; si le temps "
                "écoulé ≥ deadline_s, arrête-toi. À la sortie normale (fin ou temps), sauve si ce "
                "n'est pas déjà fait. Une exception venue de batch_fn (la coupure simulée) remonte "
                "sans rien sauver : une machine qui s'éteint ne sauve rien. Renvoie "
                '{"step", "losses" (tout l\'historique), "stopped" ("fin" ou "temps"), '
                '"resumed_from"}.'
            ),
            "donnees": d3,
            "indices": [
                "La porte coupe au pas `coupure`, puis relance avec un modèle neuf : il doit "
                "repartir du dernier multiple de tous_les.",
                "Horloge factice 0, 1, 2, … : avec deadline 3,5, trois pas puis arrêt.",
                "L'historique des pertes voyage dans extra ; sans lui, la courbe repart de zéro.",
            ],
        },
        {
            "id": "E4",
            "type": "bug",
            "etape": "Les lots par (pas, micro-lot)",
            "titre": "batch_at bogue",
            "enonce": (
                "Cette fonction rend le lot (x, y) du micro-lot `micro` du pas `step` : B séquences "
                "de T tokens prises dans une fenêtre de B·T + 1 tokens consécutifs, y étant x décalé "
                "d'un token. Les fenêtres se lisent dans l'ordre (pas 0 micro 0, pas 0 micro 1, …, "
                "pas 1 micro 0, …) et l'on revient au début quand le fichier est épuisé. Le numéro "
                "de fenêtre ne dépend que de (pas, micro-lot) : c'est ce qui permet de reprendre au "
                "pas 20 avec les mêmes données, sans aucun état caché. Elle contient exactement un "
                "bug. Copie-la dans `exercises/S2-6/porte_s2_6.py` (même nom) et corrige-la. La "
                "porte l'appelle sur `tokens` (une liste) pour chaque couple (pas, micro-lot) de "
                "`appels`, dans l'ordre."
                "\n\n```python\n" + buggy + "```"
            ),
            "donnees": {"code_bogue": buggy, **d4},
            "indices": [
                "Avec accum = 2, liste les fenêtres lues par les pas 0, 1 et 2 : aucune ne doit "
                "revenir avant la fin du fichier, aucune ne doit être sautée.",
                "La dernière fenêtre utile a besoin de B·T + 1 tokens : un de plus pour la "
                "dernière cible.",
                "Vérifie x[0][1:] == y[0][:-1] sur un appel.",
            ],
        },
        {
            "id": "E5",
            "type": "calcul",
            "etape": "Le plan de la reproduction et la session",
            "titre": "Plan de la reproduction",
            "enonce": (
                "Hypothèses de l'exercice (pas_ms et sauvegarde_ms ne sont pas des mesures). "
                "Micro-lots de B séquences de T tokens, tokens_par_pas tokens par pas d'optimiseur, "
                "tokens_total tokens à voir. (a) Donne l'accumulation (micro-lots par pas) et le "
                "nombre de pas au total. (b) Une session part du pas 0 avec budget_ms : avant "
                "chaque pas, si le temps écoulé ≥ budget_ms, on s'arrête ; un pas dure pas_ms ; "
                "après chaque pas multiple de tous_les, une sauvegarde de sauvegarde_ms ; à "
                "l'arrêt, une dernière sauvegarde si le dernier pas n'est pas déjà sauvé (elle "
                "compte dans le temps). Donne les pas faits, les sauvegardes, la durée totale en "
                "ms, puis le nombre de sessions identiques pour finir (arrondi au-dessus). (c) Une "
                "autre session part du pas 0, sans budget, et est coupée net à coupure_ms : un pas "
                "ou une sauvegarde en cours à cet instant est perdu. Donne le pas de reprise et les "
                "pas perdus avec une écriture atomique, puis les pas perdus avec une écriture "
                "directe (une sauvegarde interrompue laisse alors un fichier illisible : on repart "
                "de zéro). `E5 = [accumulation, pas_total, pas_par_session, sauvegardes, duree_ms, "
                "sessions, reprise, perdus_atomique, perdus_direct]`."
            ),
            "donnees": d5,
            "indices": [
                "accumulation = tokens_par_pas / (B·T) ; pas au total = tokens_total / "
                "tokens_par_pas.",
                "Simule la session en dix lignes de Python : t += pas_ms, puis, si pas % "
                "tous_les == 0, t += sauvegarde_ms.",
                "Écriture atomique : la sauvegarde interrompue n'existe pas, on reprend à la "
                "précédente. Écriture directe : plus aucun point de contrôle lisible.",
            ],
        },
        {
            "id": "E6",
            "type": "code",
            "etape": "Rapatrier sans fuite",
            "titre": "scan_secrets",
            "enonce": (
                "Dans le même fichier, écris `scan_secrets(text)` : pour chaque ligne (numérotée à "
                "partir de 1) et chaque type dont l'expression régulière trouve au moins une "
                "occurrence (re.search), un couple (ligne, type) ; liste sans doublon, triée par "
                "ligne puis par type ; jamais la valeur trouvée. Types et expressions : "
                + " ; ".join(f"`{k}` : `{v}`" for k, v in PATTERNS.items())
                + ". La porte assemble un texte de journal et compare ta liste."
            ),
            "donnees": d6,
            "indices": [
                "enumerate(text.splitlines(), start=1).",
                "sorted(set(...)) trie par ligne, puis par nom de type.",
                "\\b exige une frontière de mot : « idghp_… » n'est pas un jeton GitHub ici.",
            ],
        },
        {
            "id": "E7",
            "type": "expliquer",
            "etape": "Résultats et limites",
            "titre": "Explication notée",
            "enonce": (
                "Explique au tuteur (10 à 20 lignes), chiffres de CAP-S2-028 à l'appui : ce que le "
                "budget mémoire compte et ce qu'il oublie ; pourquoi le point de contrôle fait 12 "
                "octets par paramètre et pourquoi l'écriture doit être atomique ; ce que montrent "
                "les deux variantes ratées de la reprise ; comment la reproduction réduite se "
                "compare à build-nanogpt (tokens par pas, pas, tokens au total, vocabulaire 50 257 "
                "contre 50 304) et pourquoi aucune perte finale n'est promise ; pourquoi les lots "
                "ne dépendent que de (pas, micro-lot) ; ce que la miniature vérifie et ce qu'elle "
                "ne prouve pas ; pourquoi le carnet n'exécute pas `uv sync` et n'a besoin d'aucun "
                "jeton ; ce que tu vérifies avant de publier une capture. "
                'Grille /20 : exactitude 8, pourquoi 6, limites 4, clarté 2. Note ≥ 16 -> jeton `E7 = "..."`.'
            ),
            "donnees": {"sel_tuteur": new_salt(), "note_min": 16},
            "indices": [
                "CAP-S2-028, sections 2 à 5 : le budget, le vrai fichier, la coupure et ses variantes.",
                "Section 9 : le plan de gpt2-reduit face à build-nanogpt, puis la miniature coupée "
                "et reprise.",
                "Sections 6, 8, 10 et 11 : le budget de temps, le carnet, l'attention fusionnée, et "
                "ce qui n'est mesuré que sur un GPU.",
            ],
        },
        {
            "id": "E8",
            "type": "anki",
            "etape": "Révision J+1",
            "titre": "Cartes Anki J+1",
            "enonce": "Au moins un jour après le début de S2-6, sans notes : `E8 = [r1, r2, r3, r4]`.",
            "donnees": {"cartes": [ANKI_POOL[i][0] for i in anki], "idx": anki},
            "indices": [
                "Révise companions/anki/S2-6.csv.",
                "La réponse attendue est le début du dos de la carte, avant le tiret long.",
                "Les nombres sans guillemets ni espaces, les mots entre guillemets.",
            ],
        },
    ]


SKELETON = '''"""Porte S2-6 : ton code. Lance `uv run python porte.py check S2-6`."""

import os  # noqa: F401
import random  # noqa: F401
import re  # noqa: F401
import time
from pathlib import Path  # noqa: F401

import torch  # noqa: F401


def save_checkpoint(path, model, opt, step, extra=None):
    """E2 : poids, optimiseur, pas, générateurs, extra ; torch.save sur un temporaire + os.replace."""
    raise NotImplementedError


def load_checkpoint(path, model, opt=None):
    """E2 : restaure tout (générateurs compris) ; renvoie {"step": ..., "extra": ...}."""
    raise NotImplementedError


def train_resumable(
    model, opt, batch_fn, max_steps, ckpt_path, ckpt_every=10, deadline_s=None, clock=time.monotonic
):
    """E3 : reprend au point de contrôle, sauve tous les ckpt_every pas et à la sortie normale."""
    raise NotImplementedError


# E4 : colle ici batch_at de l'énoncé, puis corrige le bug.


def scan_secrets(text):
    """E6 : [(ligne à partir de 1, type)] sans doublon, triés ; jamais la valeur."""
    raise NotImplementedError
'''

ANSWERS_TEMPLATE = """# Porte S2-6 : réponses sans code.
# E1 = [0, 0, 0, 0, 0, 0]
# E5 = [0, 0, 0, 0, 0, 0, 0, 0, 0]
# E7 = "jeton-du-tuteur"
# E8 = [0, 0, "", ""]
"""


def student_answers(gate: dict[str, Any], student_dir: Path) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    out: dict[str, Any] = {k: None for k in ex}
    code = student_dir / "porte_s2_6.py"
    if code.exists():
        mod = safe_call(lambda: load_student_module(code, "eleve_porte_s2_6"))
        if mod is not None:
            if hasattr(mod, "save_checkpoint") and hasattr(mod, "load_checkpoint"):
                out["E2"] = safe_call(
                    lambda: run_ckpt(mod.save_checkpoint, mod.load_checkpoint, ex["E2"]["donnees"])
                )
            if hasattr(mod, "train_resumable"):
                out["E3"] = safe_call(lambda: run_train(mod.train_resumable, ex["E3"]["donnees"]))
            if hasattr(mod, "batch_at"):
                out["E4"] = safe_call(lambda: run_batch(mod.batch_at, ex["E4"]["donnees"]))
            if hasattr(mod, "scan_secrets"):
                out["E6"] = safe_call(lambda: run_scan(mod.scan_secrets, ex["E6"]["donnees"]))
    toml_path = student_dir / "reponses.toml"
    if toml_path.exists():
        data = safe_call(lambda: tomllib.loads(toml_path.read_text(encoding="utf-8"))) or {}
        for k in ("E1", "E5", "E7", "E8"):
            if k in data:
                out[k] = data[k]
    return out
