"""Charge l'implémentation à tester : la référence par défaut, ou le fichier de l'élève (IMPL=...).

Ainsi la page blanche passe exactement la même suite de tests que la référence.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[2]


def load(default_module: str) -> ModuleType:
    path = os.environ.get("IMPL")
    if not path:
        return importlib.import_module(default_module)
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    spec = importlib.util.spec_from_file_location("impl_eleve_" + p.stem, p)
    if spec is None or spec.loader is None:
        raise ImportError(p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # @dataclass et pickle cherchent le module dans sys.modules
    spec.loader.exec_module(mod)
    return mod
