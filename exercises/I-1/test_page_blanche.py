"""Suite de tests de la page blanche I-1 : la même pour l'élève et pour la référence.

Élève      : uv run pytest exercises/I-1 -q
Référence  : IMPL=python/portelib/solutions/i1.py uv run pytest exercises/I-1 -q   (CI)
"""

import importlib.util
import os
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
IMPL = Path(os.environ.get("IMPL", HERE / "porte_i1.py"))
if not IMPL.is_absolute():
    IMPL = ROOT / IMPL


@pytest.fixture(scope="module")
def m():
    if not IMPL.exists():
        pytest.fail(f"fichier introuvable : {IMPL} (lance d'abord : uv run python porte.py init I-1)")
    import sys

    sys.path.insert(0, str(ROOT / "python"))
    pkg_root = ROOT / "python"
    if pkg_root in IMPL.parents:  # module de référence (imports relatifs) : import par nom
        name = ".".join(IMPL.relative_to(pkg_root).with_suffix("").parts)
        return importlib.import_module(name)
    spec = importlib.util.spec_from_file_location("impl_i1", IMPL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Python 3.12.13", (3, 12, 13)),
        ("rustc 1.97.0 (2d8144b78 2026-07-07)", (1, 97, 0)),
        ("2.15.0+cu132", (2, 15, 0)),
        ("git version 2.43.0.windows.1", (2, 43, 0)),
        ("NVIDIA driver 581.15", (581, 15, 0)),
        ("uv 0.11.32 (x86_64-pc-windows-msvc)", (0, 11, 32)),
    ],
)
def test_parse_version(m, text, expected):
    assert tuple(m.parse_version(text)) == expected


@pytest.mark.parametrize(
    "shape,dtype,expected",
    [
        ([50257, 768], "float32", 154_389_504),
        ([50257, 768], "bfloat16", 77_194_752),
        ([2, 3], "float64", 48),
        ([1024], "int8", 1024),
        ([8, 12, 64, 64], "float16", 786_432),
    ],
)
def test_tensor_bytes(m, shape, dtype, expected):
    assert m.tensor_bytes(shape, dtype) == expected


def test_tensor_bytes_matches_torch(m):
    torch = pytest.importorskip("torch")
    t = torch.zeros(3, 5, 7, dtype=torch.bfloat16)
    assert m.tensor_bytes([3, 5, 7], "bfloat16") == t.numel() * t.element_size()


@pytest.mark.parametrize(
    "args,expected",
    [
        ((1124, 100, 1024 * 1024), 1024),  # exactement 1024 exemples : bord inclus
        ((1123, 100, 1024 * 1024), 512),
        ((100, 100, 1), 0),  # rien de disponible
        ((612, 100, 3 * 1024 * 1024), 128),  # 512 Mio / 3 Mio = 170 -> 128
        ((100, 300, 1), 0),  # réserve > libre
        ((101, 100, 1024 * 1024), 1),
    ],
)
def test_batch_max(m, args, expected):
    assert m.batch_max(*args) == expected
