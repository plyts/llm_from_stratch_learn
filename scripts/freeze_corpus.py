"""Fige le corpus de pré-entraînement de S2 dans data/corpus/ (texte du dépôt, licence MIT).

Lancé une seule fois, au commit qui introduit S2-1 : ensuite le corpus ne bouge plus, même si les
fichiers sources évoluent. Les expériences lisent data/corpus/*.txt et vérifient SHA256SUMS.

    uv run python scripts/freeze_corpus.py           # écrit (refuse d'écraser sans --force)
    uv run python scripts/freeze_corpus.py --check   # vérifie les sommes
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "corpus"

TEXTE = (
    sorted((ROOT / "publications").glob("*/*.md"))
    + [ROOT / "companions" / "glossaire" / "glossaire.md"]
    + [ROOT / "journal" / "ERREURS.md", ROOT / "rapport" / "RAPPORT_VALIDATION.md"]
    + [ROOT / "CHANGELOG.md", ROOT / "README.md"]
)
CODE = (
    sorted((ROOT / "python" / "install").glob("*.py"))
    + sorted((ROOT / "python" / "s1").glob("*.py"))
    + [ROOT / "golden" / "generate.py"]
)
SEP = "\n\n"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check() -> int:
    bad = 0
    for line in (OUT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        ok = sha((OUT / name).read_bytes()) == digest
        print(f"{'OK    ' if ok else 'ÉCHEC '} data/corpus/{name}")
        bad += not ok
    return 1 if bad else 0


def main() -> int:
    if "--check" in sys.argv:
        return check()
    if (OUT / "SHA256SUMS").exists() and "--force" not in sys.argv:
        print(
            "corpus déjà figé : --check pour vérifier, --force pour réécrire (change les résultats)"
        )
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = ["# Fichiers sources (chemin relatif, SHA-256 du source au moment du gel)"]
    sums = []
    for name, files in (("texte.txt", TEXTE), ("code.txt", CODE)):
        parts = []
        for f in files:
            raw = f.read_bytes()
            manifest.append(f"{name}  {sha(raw)}  {f.relative_to(ROOT).as_posix()}")
            parts.append(raw.decode("utf-8"))
        data = SEP.join(parts).encode("utf-8")
        (OUT / name).write_bytes(data)
        sums.append(f"{sha(data)}  {name}")
        print(f"{name} : {len(files)} fichiers, {len(data)} octets")
    (OUT / "MANIFEST.txt").write_text("\n".join(manifest) + "\n", encoding="utf-8")
    (OUT / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
