"""Télécharge le jeu « SMS Spam Collection » (UCI) et vérifie le SHA-256 du fichier de données.

    uv run python scripts/telecharger_sms.py           # télécharge si absent, puis vérifie
    uv run python scripts/telecharger_sms.py --check   # vérifie seulement (code 1 si absent ou faux)

Source : UCI Machine Learning Repository, jeu 228 (DOI 10.24432/C5CC84), licence CC BY 4.0.
Auteurs : Tiago A. Almeida et José María Gómez Hidalgo. 5 574 SMS en anglais, étiquetés ham ou spam.
On vérifie le fichier de données extrait de l'archive (pas l'archive : son emballage peut changer
sans que les données changent). Le fichier va dans data/sms/ (ignoré par git).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reseau  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
MEMBER = "SMSSpamCollection"
SHA256 = "7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d"
SIZE = 477_907
DEST = ROOT / "data" / "sms" / MEMBER


def check(path: Path = DEST) -> bool:
    if not path.exists():
        print(f"absent : {path.relative_to(ROOT)}")
        return False
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    ok = len(data) == SIZE and digest == SHA256
    print(
        f"{path.relative_to(ROOT)} : {len(data)} octets, SHA-256 {digest[:16]}… -> {'OK' if ok else 'FAUX'}"
    )
    return ok


def download(path: Path = DEST) -> None:
    print(f"téléchargement de {URL}")
    with reseau.ouvrir(URL, timeout=60) as r:
        archive = r.read()
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        data = z.read(MEMBER)
    digest = hashlib.sha256(data).hexdigest()
    if len(data) != SIZE or digest != SHA256:
        raise SystemExit(
            f"fichier refusé : {len(data)} octets, SHA-256 {digest} (attendu {SHA256})"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="vérifier sans télécharger")
    args = ap.parse_args()
    if args.check:
        return 0 if check() else 1
    if not (DEST.exists() and check()):
        download()
    return 0 if check() else 1


if __name__ == "__main__":
    sys.exit(main())
