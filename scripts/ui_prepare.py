"""Prépare build/ui/ pour les tests d'interface : copie de guides/ + guides des blocs scellés,
déchiffrés en mémoire avec les clés de référence (jamais affichées). build/ est ignoré par git.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from portelib import core  # noqa: E402

UI = ROOT / "build" / "ui"


def main() -> int:
    shutil.rmtree(UI, ignore_errors=True)
    shutil.copytree(ROOT / "guides", UI / "guides")
    for name in ("captures", "companions"):
        (UI / name).symlink_to(ROOT / name, target_is_directory=True)
    n = 0
    for gate_id, nxt in core.NEXT_BLOCK.items():
        if not core.block_path(nxt).exists():
            continue
        key = core.reference_key(gate_id)
        with tempfile.TemporaryDirectory() as tmp:
            for name in core.open_block(nxt, key, Path(tmp)):
                if name.startswith("guides/") and name.endswith(".html"):
                    shutil.copy(Path(tmp) / name, UI / name)
                    n += 1
        del key
    print(f"build/ui prêt : {n} guide(s) scellé(s) ajouté(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
