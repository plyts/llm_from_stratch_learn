"""Solutions de référence de la porte I-1.

Verrou d'honneur : ce fichier est en clair pour que la CI prouve que la porte
s'ouvre. Ne le lis pas avant d'avoir réussi la porte.
"""

from __future__ import annotations

from typing import Any

from ..core import jeton_tuteur
from ..gates.i1 import ANKI_POOL, DTYPES, INSTALL_STEPS

# Ordre logique du module I-1 (ordre des sections du guide) = ordre de la clé.
ORDER = ["E5", "E1", "E6", "E2", "E3", "E4", "E7"]


def parse_version(text: str) -> tuple[int, int, int]:
    for word in text.split():
        parts = word.split(".")
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            nums = []
            for p in parts[:3]:
                digits = ""
                for ch in p:
                    if not ch.isdigit():
                        break
                    digits += ch
                nums.append(int(digits) if digits else 0)
            while len(nums) < 3:
                nums.append(0)
            return nums[0], nums[1], nums[2]
    raise ValueError(f"aucune version dans {text!r}")


def tensor_bytes(shape: list[int], dtype: str) -> int:
    n = 1
    for d in shape:
        n *= d
    return n * DTYPES[dtype]


def batch_max(libre_mio: int, reserve_mio: int, octets_par_exemple: int) -> int:
    dispo = (libre_mio - reserve_mio) * 1024 * 1024
    if dispo < octets_par_exemple:
        return 0
    b = 1
    while b * 2 * octets_par_exemple <= dispo:
        b *= 2
    return b


def reference_answers(gate: dict[str, Any]) -> dict[str, Any]:
    ex = {e["id"]: e for e in gate["exercices"]}
    n = ex["E3"]["donnees"]["n_params"]
    total = 16 * n
    shown = ex["E5"]["donnees"]["etapes"]
    inv = {v: k for k, v in shown.items()}
    return {
        "E1": [list(parse_version(t)) for t in ex["E1"]["donnees"]["entrees"]],
        "E2": [tensor_bytes(c["shape"], c["dtype"]) for c in ex["E2"]["donnees"]["entrees"]],
        "E3": [total // 2**20, total <= 6 * 2**30],
        "E4": [batch_max(*c) for c in ex["E4"]["donnees"]["entrees"]],
        "E5": "".join(inv[s] for s in INSTALL_STEPS),
        "E6": jeton_tuteur(gate["porte"], "E6", ex["E6"]["donnees"]["sel_tuteur"]),
        "E7": [ANKI_POOL[i][1] for i in ex["E7"]["donnees"]["idx"]],
    }


def write_reference_student(gate: dict[str, Any], dest) -> None:
    """Écrit un « élève parfait » (démonstrations et CI) dans le dossier `dest`."""
    from pathlib import Path

    dest = Path(dest)
    ref = reference_answers(gate)
    (dest / "porte_i1.py").write_text(
        "from portelib.solutions.i1 import batch_max, parse_version, tensor_bytes  # noqa: F401\n",
        encoding="utf-8",
    )

    def toml(v):
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, str):
            return f'"{v}"'
        if isinstance(v, list):
            return "[" + ", ".join(toml(x) for x in v) + "]"
        return str(v)

    (dest / "reponses.toml").write_text(
        "\n".join(f"{k} = {toml(ref[k])}" for k in ("E3", "E5", "E6", "E7")) + "\n",
        encoding="utf-8",
    )
