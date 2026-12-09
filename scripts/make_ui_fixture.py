"""Fixture des tests d'interface : une porte et un bloc FACTICES, clé connue « ka-lo-test ».

Sert à prouver que le navigateur (WebCrypto + DecompressionStream + untar) ouvre un bloc scellé
par Python. Aucune vraie clé n'est utilisée.
"""

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from portelib import core, crypto  # noqa: E402

KEY = "ka-lo-test"

with tempfile.TemporaryDirectory() as tmp:
    src = Path(tmp)
    (src / "guides").mkdir()
    (src / "guides" / "I-2.html").write_text(
        "<!doctype html><h1>Bloc test déchiffré</h1>", encoding="utf-8"
    )
    (src / "exercises").mkdir()
    (src / "exercises" / "squelette.py").write_text(
        "def f():\n    raise NotImplementedError\n", encoding="utf-8"
    )
    archive = crypto.seal(core._tar_dir(src), KEY, aad="bloc/I-2")

fixture = {
    "key": KEY,
    "gates": {"I-1": {"bloc_suivant": "I-2", "cle": crypto.key_hash(KEY)}},
    "blocks": {"I-2": {"format": 1, "bloc": "I-2", "ouvert_par": "I-1", "archive": archive}},
}
out = ROOT / "tests" / "ui" / "fixture.json"
out.write_text(json.dumps(fixture, indent=1), encoding="utf-8")
print("écrit", out.relative_to(ROOT))
