"""Le code de l'élève est chargé depuis un fichier : il doit pouvoir utiliser @dataclass (ERR-0013)."""

from portelib import impl
from portelib.core import load_student_module

CODE = "from __future__ import annotations\n\nfrom dataclasses import dataclass\n\n\n@dataclass\nclass Config:\n    n: int = 3\n"


def test_impl_load_accepte_une_dataclass(tmp_path, monkeypatch):
    f = tmp_path / "eleve_dc.py"
    f.write_text(CODE, encoding="utf-8")
    monkeypatch.setenv("IMPL", str(f))
    assert impl.load("inutilise").Config().n == 3


def test_load_student_module_accepte_une_dataclass(tmp_path):
    f = tmp_path / "porte_dc.py"
    f.write_text(CODE, encoding="utf-8")
    assert load_student_module(f, "eleve_porte_dc").Config(n=5).n == 5
