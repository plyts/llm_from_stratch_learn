"""Télécharge Qwen3-0.6B (poids, configuration, tokeniseur) et vérifie chaque SHA-256.

    uv run python scripts/telecharger_qwen3.py           # télécharge ce qui manque, puis vérifie
    uv run python scripts/telecharger_qwen3.py --check   # vérifie seulement (code 1 si absent ou faux)

Source : dépôt Hugging Face « Qwen/Qwen3-0.6B », révision figée ci-dessous, licence Apache-2.0
(fichier LICENSE du dépôt et métadonnées de la fiche). C'est le plus petit Qwen3 publié : 28 blocs,
1024 dimensions, 16 têtes de requêtes de 128 dimensions et 8 têtes de clés/valeurs. S3-2 s'en sert
pour comparer notre Qwen3 à transformers sur de vrais poids, et pour le gabarit de conversation.

Quatre fichiers, 1 514 733 440 octets en tout, dans data/weights/qwen3-0.6B/ (ignoré par git).
Le SHA-256 des poids et du tokeniseur est celui que publie Hugging Face (stockage LFS) ; ceux des deux
fichiers JSON ont été calculés sur la révision figée, dont l'empreinte git a été vérifiée au
téléchargement.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reseau  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPO = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
DEST = ROOT / "data" / "weights" / "qwen3-0.6B"
# nom : (taille en octets, SHA-256)
FILES = {
    "model.safetensors": (
        1_503_300_328,
        "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
    ),
    "config.json": (726, "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd"),
    "tokenizer.json": (
        11_422_654,
        "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    ),
    "tokenizer_config.json": (
        9_732,
        "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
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
    digest = sha256_file(path)
    ok = got_size == size and digest == sha
    print(
        f"{path.relative_to(ROOT)} : {got_size} octets, SHA-256 {digest[:16]}… "
        f"-> {'OK' if ok else 'FAUX'}"
    )
    return ok


def check(dest: Path = DEST) -> bool:
    return all([check_one(name, dest) for name in FILES])  # liste : tout afficher


def download(name: str, dest: Path = DEST) -> None:
    size, sha = FILES[name]
    path = dest / name
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    h = hashlib.sha256()
    done, next_report = 0, 0.1
    print(f"téléchargement de {REPO}@{REVISION[:7]} : {name} ({size / 1e6:.1f} Mo)")
    with reseau.ouvrir(url(name), timeout=60) as r, part.open("wb") as f:
        while block := r.read(CHUNK):
            f.write(block)
            h.update(block)
            done += len(block)
            if size > 10 * CHUNK and done / size >= next_report:
                print(f"  {done / size:4.0%}")
                next_report += 0.1
    if done != size or h.hexdigest() != sha:
        part.unlink()
        raise SystemExit(f"{name} refusé : {done} octets, SHA-256 {h.hexdigest()} (attendu {sha})")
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
