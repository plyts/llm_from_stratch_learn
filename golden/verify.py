"""Vérifie les sommes SHA-256 des tenseurs dorés listés dans golden/SHA256SUMS."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    sums = HERE / "SHA256SUMS"
    lines = [ln for ln in sums.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    bad = 0
    for ln in lines:
        digest, name = ln.split(maxsplit=1)
        path = HERE / name.strip().lstrip("*")
        if not path.exists():
            print(f"ABSENT  {name}")
            bad += 1
            continue
        ok = hashlib.sha256(path.read_bytes()).hexdigest() == digest
        print(f"{'OK     ' if ok else 'ÉCHEC  '}{name}")
        bad += not ok
    print(f"{len(lines)} fichier(s) vérifié(s), {bad} problème(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
