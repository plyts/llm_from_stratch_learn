import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_publications_conformes():
    spec = importlib.util.spec_from_file_location("chk", ROOT / "scripts" / "check_publications.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.problems() == []
