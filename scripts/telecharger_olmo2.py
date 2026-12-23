"""Télécharge OLMo-2-0425-1B (poids, configuration, tokeniseur) et vérifie chaque SHA-256.

    uv run python scripts/telecharger_olmo2.py           # télécharge ce qui manque, puis vérifie
    uv run python scripts/telecharger_olmo2.py --check   # vérifie seulement (code 1 si absent ou faux)

Source : dépôt Hugging Face « allenai/OLMo-2-0425-1B », révision figée ci-dessous, licence Apache-2.0
(métadonnées de la fiche ; le dépôt n'a pas de fichier LICENSE). C'est le plus petit OLMo 2 publié :
16 blocs, 2048 dimensions, 16 têtes de 128 dimensions, sans GQA (16 têtes de clés/valeurs). S3-4 s'en
sert pour comparer notre OLMo à transformers sur de vrais poids.

Cinq fichiers, 5 946 840 225 octets en tout (5,9 Go, poids en float32), dans data/weights/olmo2-1B/
(ignoré par git). Le SHA-256 des deux fichiers de poids est celui que publie Hugging Face (stockage
LFS) ; ceux des trois autres ont été calculés sur la révision figée, dont l'empreinte git (blob) a
été comparée à celle que publie Hugging Face au téléchargement. Une coupure réseau n'oblige pas à
repartir de zéro : le fichier .part reprend là où il s'arrête (en-tête Range), en 4 essais au plus.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reseau  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPO = "allenai/OLMo-2-0425-1B"
REVISION = "a1847dff35000b4271fa70afc5db10fd29fedbdf"
DEST = ROOT / "data" / "weights" / "olmo2-1B"
# nom : (taille en octets, SHA-256)
FILES = {
    "config.json": (623, "3dc581384d61b3366fc34a95d12c20e595014ea62352469c17c3e3a77f32882a"),
    "model.safetensors.index.json": (
        14_873,
        "704e57695805a67b0c43220e60e31cf43948c387f39799b82b260bb4df8180e6",
    ),
    "tokenizer.json": (
        7_137_177,
        "73fd5254624f39a88e3faac6a8e11300fc3c735ed37880d4f4f08db898eaecca",
    ),
    "model-00002-of-00002.safetensors": (
        956_326_560,
        "5f80762572fe28aca49b01b98895d96ca529b9792fc10925a977a161ad768d30",
    ),
    "model-00001-of-00002.safetensors": (
        4_983_360_992,
        "c52e4ac8bf4867e698d908f9e8c2b84aa891b91dff066d46bf2a7cf453ad77fb",
    ),
}
CHUNK = 1 << 20


def url(name: str) -> str:
    return f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(CHUNK):
            h.update(block)
    return h.hexdigest()


def check_one(name: str, dest: Path = DEST) -> bool:
    path = dest / name
    size, sha = FILES[name]
    if not path.exists():
        print(f"absent : {path.relative_to(ROOT)}")
        return False
    got_size = path.stat().st_size
    if got_size != size:  # 5 Go : inutile de hacher un fichier tronqué
        print(f"{path.relative_to(ROOT)} : {got_size} octets au lieu de {size} -> FAUX")
        return False
    digest = sha256_file(path)
    ok = digest == sha
    print(
        f"{path.relative_to(ROOT)} : {got_size} octets, SHA-256 {digest[:16]}… "
        f"-> {'OK' if ok else 'FAUX'}"
    )
    return ok


def check(dest: Path = DEST) -> bool:
    return all([check_one(name, dest) for name in FILES])  # liste : tout afficher


def _fetch(name: str, part: Path, size: int) -> None:
    """Complète part depuis l'octet où il s'arrête (en-tête Range), jusqu'à size octets."""
    done = part.stat().st_size if part.exists() else 0
    if done >= size:
        return
    req = urllib.request.Request(url(name), headers={"Range": f"bytes={done}-"} if done else {})
    with reseau.ouvrir(req, timeout=60) as r:
        if done and r.status != 206:  # le serveur renvoie tout le fichier : on repart de zéro
            done = 0
        with part.open("ab" if done else "wb") as f:
            next_report = (done / size // 0.1 + 1) * 0.1
            while block := r.read(CHUNK):
                f.write(block)
                done += len(block)
                if size > 10 * CHUNK and done / size >= next_report:
                    print(f"  {done / size:4.0%}")
                    next_report += 0.1


def download(name: str, dest: Path = DEST, tries: int = 4) -> None:
    """Télécharge dans name.part, reprend après une coupure (4 essais), vérifie, puis renomme."""
    size, sha = FILES[name]
    path = dest / name
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    print(f"téléchargement de {REPO}@{REVISION[:7]} : {name} ({size / 1e6:.1f} Mo)")
    for attempt in range(1, tries + 1):
        try:
            _fetch(name, part, size)
            break
        except (OSError, http.client.HTTPException) as e:  # URLError, coupure, délai dépassé
            print(f"  essai {attempt}/{tries} interrompu : {e}")
            if attempt == tries:
                raise SystemExit(f"{name} : téléchargement impossible après {tries} essais") from e
            time.sleep(5 * attempt)
    done = part.stat().st_size
    if done != size or sha256_file(part) != sha:
        part.unlink()
        raise SystemExit(f"{name} refusé : {done} octets, SHA-256 différent de {sha}")
    part.replace(path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="vérifier sans télécharger")
    args = ap.parse_args()
    if args.check:
        return 0 if check() else 1
    for name in FILES:
        if not ((DEST / name).exists() and check_one(name)):
            download(name)
    return 0 if check() else 1


if __name__ == "__main__":
    sys.exit(main())
