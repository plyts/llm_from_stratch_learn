"""Fixture des tests d'interface : une porte et un bloc FACTICES, clé connue « ka-lo-test ».

Sert à prouver que le navigateur (WebCrypto + DecompressionStream + untar) ouvre un bloc scellé
par Python. Aucune vraie clé n'est utilisée.
"""

import json
import struct
import sys
import tempfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from portelib import core, crypto  # noqa: E402

KEY = "ka-lo-test"


def png(w: int, h: int, rgb: tuple[int, int, int]) -> bytes:
    """Une image PNG unie, écrite à la main (zlib) : la capture factice du bloc test."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        )

    rows = b"".join(b"\x00" + bytes(rgb) * w for _ in range(h))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


with tempfile.TemporaryDirectory() as tmp:
    src = Path(tmp)
    (src / "guides").mkdir()
    (src / "guides" / "I-2.html").write_text(
        "<!doctype html><html><head><title>test</title></head><body><h1>Bloc test déchiffré</h1>"
        '<figure class="cap"><img src="../captures/CAP-TEST-FIXTURE.png" alt="capture factice">'
        "</figure></body></html>",
        encoding="utf-8",
    )
    (src / "captures").mkdir()
    (src / "captures" / "CAP-TEST-FIXTURE.png").write_bytes(png(6, 4, (22, 163, 74)))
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
