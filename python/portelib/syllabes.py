"""Bibliothèque de syllabes prononçables (FR/EN) pour les clés de passage.

La liste est publique : le secret est le tirage, fait avec `secrets` (aléa du
système, aucune graine conservée).
"""

from __future__ import annotations

import secrets

_CONSONNES = "bdfgklmnprstvz"
_VOYELLES = ["a", "e", "i", "o", "u", "ou", "an", "on"]


def _build() -> list[str]:
    out = [c + v for c in _CONSONNES for v in _VOYELLES]  # 14 * 8 = 112
    extra = [
        "bra",
        "cri",
        "dro",
        "fla",
        "glo",
        "kri",
        "plu",
        "pro",
        "sta",
        "tri",
        "vro",
        "zen",
        "max",
        "lux",
        "nox",
        "rex",
        "tok",
        "bit",
        "net",
        "hex",
        "log",
        "sum",
        "dot",
        "map",
        "key",
        "box",
        "jet",
        "fox",
        "sky",
        "pix",
        "neo",
        "ion",
        "orb",
        "arc",
        "elm",
        "oak",
        "ivy",
        "yak",
        "emu",
        "owl",
        "cha",
        "che",
        "chi",
        "cho",
        "chu",
        "gna",
        "gno",
        "lia",
        "rio",
        "tia",
        "kai",
        "rei",
        "sei",
        "tao",
        "mao",
        "nua",
        "bel",
        "cor",
        "dal",
        "fer",
        "gal",
        "hal",
        "jol",
        "kel",
        "mir",
        "nil",
        "pol",
        "ral",
        "sol",
        "tal",
        "vel",
        "wal",
        "xan",
        "yol",
        "zul",
        "bri",
        "cla",
        "dre",
        "fri",
        "gra",
        "ple",
        "spa",
        "sto",
        "tra",
    ]
    lib = sorted(set(out + extra))
    return lib


SYLLABES: list[str] = _build()


def tirer(n: int) -> list[str]:
    """Tire n syllabes distinctes avec un générateur cryptographique."""
    pool = list(SYLLABES)
    choix = []
    for _ in range(n):
        s = secrets.choice(pool)
        pool.remove(s)
        choix.append(s)
    return choix
