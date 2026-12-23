"""Crates Rust : licences permissives seulement, et chaque dépendance directe citée dans CREDITS.md."""

from __future__ import annotations

import json
import re
import subprocess

import pytest
from portelib import core

PERMISES = {"MIT", "Apache-2.0", "Zlib", "Unicode-3.0", "BSD-2-Clause", "BSD-3-Clause", "ISC"}
PERMISES |= {"0BSD", "Unlicense"}


def permise(expr: str) -> bool:
    """Au moins une branche « OR » dont tous les termes « AND » sont permis ("A/B" = "A OR B")."""
    expr = expr.replace("(", " ").replace(")", " ").replace("/", " OR ")
    return any(
        all(t.strip() in PERMISES for t in branche.split(" AND "))
        for branche in re.split(r"\s+OR\s+", expr.strip())
    )


@pytest.fixture(scope="module")
def metadata() -> dict:
    r = subprocess.run(
        ["cargo", "metadata", "--offline", "--locked", "--format-version", "1"],
        cwd=core.ROOT / "rust",
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout)


def test_regle():
    assert permise("MIT OR Apache-2.0") and permise("MIT/Apache-2.0") and permise("Zlib")
    assert permise("(MIT OR Apache-2.0) AND Unicode-3.0")
    assert permise("MIT OR Apache-2.0 OR LGPL-2.1-or-later")
    assert not permise("GPL-3.0") and not permise("MIT AND GPL-3.0") and not permise("")


def test_toutes_les_crates_ont_une_licence_permise(metadata):
    ws = set(metadata["workspace_members"])
    hors = [p for p in metadata["packages"] if p["id"] not in ws]
    assert hors, "porte-rs dépend de crates de crates.io"
    refus = [
        f"{p['name']} {p['version']} : {p['license']}"
        for p in hors
        if not permise(p["license"] or "")
    ]
    assert not refus, refus


def test_dependances_directes_dans_credits(metadata):
    """Une crate du dépôt qui dépend d'une autre crate du dépôt (s4a3 -> s4a2) n'a rien à citer :
    seules les crates venues d'ailleurs vont dans CREDITS.md."""
    ws = set(metadata["workspace_members"])
    internes = {p["name"] for p in metadata["packages"] if p["id"] in ws}
    directes = {
        d["name"]
        for p in metadata["packages"]
        if p["id"] in ws
        for d in p["dependencies"]
        if d["kind"] is None and d["name"] not in internes
    }
    assert directes, "porte-rs dépend de crates de crates.io"
    credits = (core.ROOT / "CREDITS.md").read_text(encoding="utf-8")
    absentes = sorted(n for n in directes if not re.search(rf"\b{re.escape(n)} \d", credits))
    assert not absentes, f"à citer dans CREDITS.md (nom puis version) : {absentes}"
