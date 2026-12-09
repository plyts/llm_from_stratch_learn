#!/usr/bin/env python3
"""Vérification de l'environnement (module I-1).

Affiche les versions (OS, Python, PyTorch, Rust, Git, uv), le CPU, la RAM
totale et libre, le disque libre et le GPU détecté (CUDA), sans jamais
afficher de nom d'utilisateur, de nom de machine ni de chemin privé.

Usage :
    python scripts/check_env.py            # rapport lisible
    python scripts/check_env.py --json     # même contenu en JSON
    python scripts/check_env.py --strict   # code de sortie 1 si un minimum manque

Fonctionne sous Linux, Windows 11 (PowerShell) et Colab/Kaggle.
Les bibliothèques facultatives (torch, psutil) sont détectées si présentes.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import platform
import shutil
import subprocess
import sys
from typing import Any

MIN_PYTHON = (3, 11)
GIB = 1024**3


def parse_version(text: str) -> tuple[int, ...]:
    """'rustc 1.97.0 (abc 2026-07-07)' -> (1, 97, 0) ; '3.12.13' -> (3, 12, 13)."""
    for token in text.replace("+", " ").split():
        parts = token.split(".")
        if len(parts) >= 2 and all(p.isdigit() for p in parts[:2]):
            nums = []
            for p in parts:
                digits = "".join(ch for ch in p if ch.isdigit())
                if not digits:
                    break
                nums.append(int(digits))
            return tuple(nums)
    return ()


def run_cmd(cmd: list[str]) -> str | None:
    """Lance une commande et renvoie sa première ligne de sortie, ou None."""
    exe = shutil.which(cmd[0])
    if exe is None:
        return None
    try:
        out = subprocess.run(
            [exe, *cmd[1:]], capture_output=True, text=True, timeout=20, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    text = (out.stdout or out.stderr).strip()
    return text.splitlines()[0] if text else None


def memory_info() -> dict[str, float | None]:
    """RAM totale et disponible en Gio (psutil si présent, sinon /proc/meminfo)."""
    try:
        import psutil  # type: ignore

        vm = psutil.virtual_memory()
        return {"ram_total_gib": vm.total / GIB, "ram_available_gib": vm.available / GIB}
    except ImportError:
        pass
    if os.path.exists("/proc/meminfo"):
        vals: dict[str, int] = {}
        with open("/proc/meminfo", encoding="ascii") as fh:
            for line in fh:
                key, rest = line.split(":", 1)
                vals[key] = int(rest.split()[0]) * 1024
        return {
            "ram_total_gib": vals.get("MemTotal", 0) / GIB,
            "ram_available_gib": vals.get("MemAvailable", 0) / GIB,
        }
    return {"ram_total_gib": None, "ram_available_gib": None}


def cpu_info() -> dict[str, Any]:
    name = platform.processor() or None
    if os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.startswith("model name"):
                    name = line.split(":", 1)[1].strip()
                    break
    physical = None
    try:
        import psutil  # type: ignore

        physical = psutil.cpu_count(logical=False)
    except ImportError:
        pass
    return {"cpu_name": name, "cpu_physical_cores": physical, "cpu_logical_threads": os.cpu_count()}


def torch_info() -> dict[str, Any]:
    try:
        import torch  # type: ignore
    except ImportError:
        return {"torch": None}
    info: dict[str, Any] = {
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpus": [],
    }
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            free, total = torch.cuda.mem_get_info(i)
            info["gpus"].append(
                {
                    "index": i,
                    "name": p.name,
                    "compute_capability": f"{p.major}.{p.minor}",
                    "vram_total_gib": round(total / GIB, 2),
                    "vram_free_gib": round(free / GIB, 2),
                }
            )
        # Petite opération réelle sur le GPU pour prouver qu'il calcule.
        x = torch.ones(1024, 1024, device="cuda")
        info["cuda_matmul_check"] = float((x @ x)[0, 0].item())  # attendu : 1024.0
    return info


def collect() -> dict[str, Any]:
    disk = shutil.disk_usage(os.getcwd())
    report: dict[str, Any] = {
        "date_utc": _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "os": f"{platform.system()} {platform.release()}",
        "os_version": platform.version()[:80],
        "machine": platform.machine(),
        "python": platform.python_version(),
        "in_colab": "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ,
        "in_kaggle": "KAGGLE_KERNEL_RUN_TYPE" in os.environ,
        **cpu_info(),
        **memory_info(),
        "disk_free_gib": disk.free / GIB,
        "git": run_cmd(["git", "--version"]),
        "uv": run_cmd(["uv", "--version"]),
        "rustc": run_cmd(["rustc", "--version"]),
        "cargo": run_cmd(["cargo", "--version"]),
        "nvidia_smi": run_cmd(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]
        ),
        **torch_info(),
    }
    return report


def problems(rep: dict[str, Any]) -> list[str]:
    """Liste des minimums non satisfaits (I-1)."""
    out = []
    if parse_version(rep["python"])[:2] < MIN_PYTHON:
        out.append(f"Python >= {MIN_PYTHON[0]}.{MIN_PYTHON[1]} requis (trouvé {rep['python']})")
    if rep.get("torch") is None:
        out.append("PyTorch absent (uv sync)")
    if rep.get("git") is None:
        out.append("git absent")
    if rep.get("rustc") is None and not (rep["in_colab"] or rep["in_kaggle"]):
        out.append("Rust absent (https://rustup.rs) — nécessaire à partir de S4")
    return out


def render(rep: dict[str, Any]) -> str:
    def fmt(v: Any) -> str:
        if isinstance(v, float):
            return f"{v:.2f}"
        return "—" if v is None else str(v)

    lines = ["=== check_env.py — rapport d'environnement ==="]
    for key, val in rep.items():
        if key == "gpus":
            if not val:
                lines.append(f"{'gpus':<22}: aucun GPU CUDA détecté")
            for g in val:
                lines.append(
                    f"{'gpu[' + str(g['index']) + ']':<22}: {g['name']} | cc {g['compute_capability']}"
                    f" | VRAM {g['vram_total_gib']} Gio (libre {g['vram_free_gib']})"
                )
        else:
            lines.append(f"{key:<22}: {fmt(val)}")
    probs = problems(rep)
    lines.append("--- verdict ---")
    lines.extend(f"MANQUE : {p}" for p in probs)
    lines.append("OK : minimums I-1 satisfaits" if not probs else f"{len(probs)} problème(s)")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", action="store_true", help="sortie JSON")
    ap.add_argument("--strict", action="store_true", help="code 1 si un minimum manque")
    args = ap.parse_args(argv)
    rep = collect()
    if args.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False))
    else:
        print(render(rep))
    return 1 if (args.strict and problems(rep)) else 0


if __name__ == "__main__":
    sys.exit(main())
