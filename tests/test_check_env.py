import json
import platform
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check_env  # noqa: E402


@pytest.mark.parametrize(
    "text,expected",
    [
        ("rustc 1.97.0 (2d8144b78 2026-07-07)", (1, 97, 0)),
        ("3.12.13", (3, 12, 13)),
        ("2.15.0+cpu", (2, 15, 0)),
        ("rien", ()),
    ],
)
def test_parse_version(text, expected):
    assert check_env.parse_version(text) == expected


def test_collect_has_required_keys():
    rep = check_env.collect()
    for k in ("python", "torch", "cuda_available", "ram_total_gib", "ram_available_gib", "rustc"):
        assert k in rep


def test_no_private_info_in_output():
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_env.py"), "--json"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    rep = json.loads(out)
    node = platform.node()
    if node:
        assert node not in out
    assert str(Path.home()) not in out
    assert rep["python"] == platform.python_version()


def test_strict_passes_here():
    rc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_env.py"), "--strict"]
    ).returncode
    assert rc == 0
