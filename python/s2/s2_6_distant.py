"""S2-6 Option Colab ou Kaggle : entraîner sur un GPU distant sans rien perdre.

    matériel -> device ; mémoire -> ça tient ? ; tous les k pas : point de contrôle complet
    (modèle, optimiseur, pas, générateurs aléatoires) écrit de façon atomique ; coupure -> reprise
    identique bit à bit ; fin de session proche -> arrêt propre ; carnet prêt à lancer ;
    résultats rapatriés après un scan des secrets.

Une session gratuite de carnet distant peut s'arrêter à tout moment. On ne perd que les pas faits
depuis le dernier point de contrôle, et la reprise refait exactement le même calcul.

    uv run python python/s2/s2_6_distant.py rapport                # matériel et versions (JSON)
    uv run python python/s2/s2_6_distant.py carnet                 # écrit notebooks/S2_gpu_distant.ipynb
    uv run python python/s2/s2_6_distant.py scan fichier1 fichier2 # secrets et chemins privés
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from s2.s2_1_pretrain import cross_entropy  # noqa: E402

FORMAT = 1  # version du format de point de contrôle
NOTEBOOK = ROOT / "notebooks" / "S2_gpu_distant.ipynb"


# ------------------------------------------------------------------------- matériel


def environment_report() -> dict[str, Any]:
    """Versions et matériel, sérialisables en JSON. Aucun nom de machine ni chemin."""
    cuda = torch.cuda.is_available()
    report: dict[str, Any] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": f"{platform.system()} {platform.machine()}",
        "cpu_count": os.cpu_count() or 1,
        "cuda": cuda,
        "gpu": None,
        "vram_gib": None,
        "bf16": None,
    }
    if cuda:
        props = torch.cuda.get_device_properties(0)
        report["gpu"] = props.name
        report["vram_gib"] = round(props.total_memory / 2**30, 2)
        report["bf16"] = bool(torch.cuda.is_bf16_supported())
    return report


def pick_device(prefer: str = "auto") -> str:
    """ "auto" : cuda s'il existe, sinon cpu. "cuda" sans GPU : RuntimeError, jamais de repli muet."""
    if prefer == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if prefer == "cpu":
        return "cpu"
    if prefer == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA demandé mais aucun GPU visible : active un accélérateur GPU dans le carnet, "
                "ou vérifie que PyTorch est bien une version CUDA (torch.version.cuda)."
            )
        return "cuda"
    raise ValueError(f"device inconnu : {prefer!r} (auto, cpu ou cuda)")


def memory_budget(
    n_params: int, vram_gib: float, trainable: int | None = None, bytes_per_param: int = 4
) -> dict[str, Any]:
    """Octets pour poids, gradients et moments d'AdamW (2 × 4 octets par paramètre entraînable).

    Les activations ne sont PAS comptées : elles dépendent du lot et de la longueur ; c'est la
    marge qu'il faut laisser. fits = total ≤ vram_gib × 2³⁰.
    """
    t = n_params if trainable is None else trainable
    weights = n_params * bytes_per_param
    grads = t * bytes_per_param
    adam = t * 8
    total = weights + grads + adam
    return {
        "weights": weights,
        "grads": grads,
        "adam": adam,
        "total": total,
        "total_gib": total / 2**30,
        "fits": total <= vram_gib * 2**30,
    }


# ----------------------------------------------------------------- point de contrôle


def rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {"python": random.getstate(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    opt: torch.optim.Optimizer | None,
    step: int,
    extra: dict | None = None,
) -> None:
    """Modèle, optimiseur, pas, générateurs aléatoires et `extra`, écrits de façon ATOMIQUE.

    On écrit d'abord un fichier temporaire dans le même dossier, puis os.replace le met à la place
    de l'ancien en une seule opération. Une coupure pendant l'écriture laisse l'ancien point de
    contrôle intact, jamais un fichier à moitié écrit.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": FORMAT,
        "step": int(step),
        "model": model.state_dict(),
        "optimizer": opt.state_dict() if opt is not None else None,
        "rng": rng_state(),
        "extra": extra if extra is not None else {},
    }
    tmp = path.with_name(path.name + ".tmp")
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    opt: torch.optim.Optimizer | None = None,
    map_location: str = "cpu",
) -> dict[str, Any]:
    """Recharge tout ce que save_checkpoint a écrit ; renvoie {"step", "extra"}.

    weights_only=True : torch.load refuse d'exécuter du code venu du fichier. ValueError si le
    fichier n'est pas un point de contrôle de ce format.
    """
    payload = torch.load(path, map_location=map_location, weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != FORMAT:
        raise ValueError(f"{path} : pas un point de contrôle au format {FORMAT}")
    model.load_state_dict(payload["model"])
    if opt is not None and payload["optimizer"] is not None:
        opt.load_state_dict(payload["optimizer"])
    set_rng_state(payload["rng"])
    return {"step": payload["step"], "extra": payload["extra"]}


# ------------------------------------------------------------------------ reprise


def train_resumable(
    model: nn.Module,
    opt: torch.optim.Optimizer,
    batch_fn: Callable[[int], tuple[torch.Tensor, torch.Tensor]],
    max_steps: int,
    ckpt_path: str | Path,
    ckpt_every: int = 10,
    deadline_s: float | None = None,
    clock: Callable[[], float] = time.monotonic,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Entraîne jusqu'à max_steps pas en reprenant au point de contrôle s'il existe.

    batch_fn(step) -> (x, y) ne dépend que du numéro de pas : après une reprise, les mêmes lots
    reviennent dans le même ordre. Point de contrôle tous les ckpt_every pas et à la sortie normale.
    Une exception (coupure) remonte SANS sauvegarde : c'est ce qui arrive quand la machine s'éteint.
    Budget de temps : clock() est lue une fois au départ, puis avant chaque pas ; si le temps écoulé
    atteint deadline_s, on sauve et on s'arrête ("temps"). Renvoie {"step", "losses" (historique
    complet, sessions précédentes comprises), "stopped" ("fin" ou "temps"), "resumed_from"}.
    """
    ckpt_path = Path(ckpt_path)
    step, losses = 0, []
    if ckpt_path.exists():
        info = load_checkpoint(ckpt_path, model, opt)
        step, losses = info["step"], list(info["extra"].get("losses", []))
    resumed_from, saved_at = step, (step if ckpt_path.exists() else None)
    device = next(model.parameters()).device
    t0 = clock() if deadline_s is not None else 0.0
    stopped = "fin"
    while step < max_steps:
        if deadline_s is not None and clock() - t0 >= deadline_s:
            stopped = "temps"
            break
        x, y = batch_fn(step)
        model.train()
        loss = cross_entropy(model(x.to(device)), y.to(device))  # (B, T, V), (B, T) -> scalaire
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
        step += 1
        if step % ckpt_every == 0:
            save_checkpoint(ckpt_path, model, opt, step, {"losses": losses})
            saved_at = step
        if log:
            log(f"pas {step:5d} | perte {losses[-1]:.4f}")
    if saved_at != step:
        save_checkpoint(ckpt_path, model, opt, step, {"losses": losses})
    return {"step": step, "losses": losses, "stopped": stopped, "resumed_from": resumed_from}


# ------------------------------------------------------------------------- carnet


def colab_cells() -> list[tuple[str, str]]:
    """Le carnet du scénario S2 sur GPU distant : (type, source) par cellule."""
    files = "environnement.json tests_gpu.txt s2_6_gpu.txt s2_5_gpu.txt s2_4_gpu.txt"
    return [
        (
            "markdown",
            "# LLM from scratch — S2 sur un GPU distant (Colab ou Kaggle)\n\n"
            "Avant la première cellule, active un accélérateur GPU dans les réglages d'exécution "
            "du carnet. Ce carnet n'installe pas PyTorch : il garde celui du service, compilé pour "
            "CUDA. `uv sync` est volontairement absent : sur Linux, le verrou du dépôt installe "
            "PyTorch pour CPU.",
        ),
        ("code", "!nvidia-smi"),
        (
            "markdown",
            "## 1. Le dépôt, sans jeton\n\n"
            "Sur ton PC, dans le dépôt :\n\n"
            "    git archive --format=zip -o llm.zip HEAD\n\n"
            "Dépose `llm.zip` dans les fichiers du carnet. Aucun mot de passe ni jeton n'est "
            "nécessaire ; n'en colle jamais un dans une cellule.",
        ),
        (
            "code",
            'ZIP = "llm.zip"  # sur Kaggle : le chemin du fichier sous /kaggle/input/\n'
            "!unzip -q -o {ZIP} -d llm\n"
            "%cd llm",
        ),
        ("code", "!pip install -q tiktoken safetensors pytest"),
        (
            "code",
            "!python python/s2/s2_6_distant.py rapport | tee environnement.json\n"
            "!python scripts/telecharger_gpt2.py\n"
            "!python scripts/telecharger_sms.py",
        ),
        ("markdown", "## 2. Les tests GPU, puis les expériences"),
        ("code", "!python -m pytest tests -m gpu -q 2>&1 | tail -5 | tee tests_gpu.txt"),
        ("code", "!python python/s2/s2_6_experiences.py --device cuda 2>&1 | tee s2_6_gpu.txt"),
        ("code", "!python python/s2/s2_5_experiences.py --device cuda 2>&1 | tee s2_5_gpu.txt"),
        (
            "code",
            "!python python/s2/s2_4_experiences.py --device cuda --blocs 12 2>&1 | tee s2_4_gpu.txt",
        ),
        (
            "markdown",
            "## 3. Rapatrier sans fuite\n\n"
            "Le zip n'est créé que si le scan répond « aucun secret ni chemin privé ». "
            "Télécharge ensuite `resultats_gpu.zip` et garde-le pour ta capture "
            "CAP-S2-USER-GPU.",
        ),
        (
            "code",
            "!python python/s2/s2_6_distant.py scan "
            f"{files} benchmarks/results/*cuda*.csv && "
            f"zip -q resultats_gpu.zip {files} benchmarks/results/*cuda*.csv",
        ),
    ]


def make_notebook(cells: list[tuple[str, str]]) -> dict[str, Any]:
    """Carnet au format nbformat 4.4 : sources en listes de lignes, sorties vides."""

    def cell(kind: str, src: str) -> dict[str, Any]:
        c: dict[str, Any] = {"cell_type": kind, "metadata": {}, "source": src.splitlines(True)}
        if kind == "code":
            c["execution_count"] = None
            c["outputs"] = []
        return c

    return {
        "nbformat": 4,
        "nbformat_minor": 4,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "cells": [cell(k, s) for k, s in cells],
    }


def write_notebook(path: str | Path, nb: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ secrets


SECRET_PATTERNS = {
    "github": re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{22,})"),
    "huggingface": re.compile(r"\bhf_[A-Za-z0-9]{30,}"),
    "cle_api": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
    "aws": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "chemin_prive": re.compile(r"/home/[^/\s]+/|/Users/[^/\s]+/|[A-Za-z]:\\Users\\[^\\\s]+"),
}


def scan_secrets(text: str) -> list[tuple[int, str]]:
    """[(numéro de ligne à partir de 1, type)] triés ; jamais la valeur trouvée elle-même."""
    found = set()
    for n, line in enumerate(text.splitlines(), start=1):
        for kind, pat in SECRET_PATTERNS.items():
            if pat.search(line):
                found.add((n, kind))
    return sorted(found)


# --------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("rapport")
    p = sub.add_parser("carnet")
    p.add_argument("--sortie", default=str(NOTEBOOK))
    p.add_argument("--check", action="store_true", help="vérifie que le carnet est à jour")
    p = sub.add_parser("scan")
    p.add_argument("fichiers", nargs="+")
    args = ap.parse_args(argv)
    if args.cmd == "rapport":
        print(json.dumps(environment_report(), indent=1))
        return 0
    if args.cmd == "carnet":
        nb = make_notebook(colab_cells())
        text = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
        out = Path(args.sortie)
        if args.check:
            ok = out.exists() and out.read_text(encoding="utf-8") == text
            print(f"carnet {out.name} : {'à jour' if ok else 'PÉRIMÉ (relance sans --check)'}")
            return 0 if ok else 1
        write_notebook(out, nb)
        print(f"écrit : {out.name} ({len(nb['cells'])} cellules)")
        return 0
    total = 0
    for name in args.fichiers:
        text = Path(name).read_text(encoding="utf-8", errors="replace")
        for line, kind in scan_secrets(text):
            print(f"{name}:{line}: {kind}")
            total += 1
    print(
        "aucun secret ni chemin privé"
        if total == 0
        else f"{total} alerte(s) : à masquer avant publication"
    )
    return 0 if total == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
