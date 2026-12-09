import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT))
# Aucune syllabe ne doit apparaître dans les sorties de test.
os.environ["PORTE_MASQUER"] = "1"

import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("porte_cli", ROOT / "porte.py")
_cli = importlib.util.module_from_spec(_spec)
sys.modules["porte_cli"] = _cli
_spec.loader.exec_module(_cli)
