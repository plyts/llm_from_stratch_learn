"""Télécharge les poids publiés de GPT-2 124M (safetensors) et son vocabulaire, vérifie leur SHA-256.

    uv run python scripts/telecharger_gpt2.py           # télécharge ce qui manque, puis vérifie
    uv run python scripts/telecharger_gpt2.py --check   # vérifie seulement (code 1 si absent ou faux)

Source : dépôt Hugging Face « openai-community/gpt2 », révision figée ci-dessous. Ce sont les
poids publiés par OpenAI en 2019 (licence MIT modifiée), convertis au format safetensors
(548 105 171 octets), et vocab.json (1 042 301 octets : le texte de chaque token, lu par le GPT-2
en Rust de S4a-4). Les fichiers vont dans data/weights/gpt2-124M/ (ignoré par git).
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reseau  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPO = "openai-community/gpt2"
REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
URL = f"https://huggingface.co/{REPO}/resolve/{REVISION}/model.safetensors"
SHA256 = "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
SIZE = 548_105_171
DEST = ROOT / "data" / "weights" / "gpt2-124M" / "model.safetensors"
VOCAB_URL = f"https://huggingface.co/{REPO}/resolve/{REVISION}/vocab.json"
VOCAB_SHA256 = "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783"
VOCAB_SIZE = 1_042_301
VOCAB = DEST.parent / "vocab.json"
# (adresse, SHA-256, taille, destination) de chaque fichier
FICHIERS = [(URL, SHA256, SIZE, DEST), (VOCAB_URL, VOCAB_SHA256, VOCAB_SIZE, VOCAB)]
CHUNK = 1 << 20


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(CHUNK):
            h.update(block)
    return h.hexdigest()


def check_one(path: Path, sha256: str, size: int) -> bool:
    if not path.exists():
        print(f"absent : {path.relative_to(ROOT)}")
        return False
    got = path.stat().st_size
    digest = sha256_file(path)
    ok = got == size and digest == sha256
    print(
        f"{path.relative_to(ROOT)} : {got} octets, SHA-256 {digest[:16]}… -> {'OK' if ok else 'FAUX'}"
    )
    return ok


def check() -> bool:
    """Vérifie chaque fichier (tous, même après un échec : le message dit lequel manque)."""
    return all([check_one(dest, sha, size) for _, sha, size, dest in FICHIERS])


def download(url: str, sha256: str, size: int, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    h = hashlib.sha256()
    done, next_report = 0, 0.1
    print(f"téléchargement de {REPO}@{REVISION[:7]} : {path.name} ({size / 1e6:.1f} Mo)")
    with reseau.ouvrir(url, timeout=60) as r, part.open("wb") as f:
        while block := r.read(CHUNK):
            f.write(block)
            h.update(block)
            done += len(block)
            if done / size >= next_report:
                print(f"  {done / size:4.0%}")
                next_report += 0.1
    if done != size or h.hexdigest() != sha256:
        part.unlink()
        raise SystemExit(
            f"fichier refusé : {done} octets, SHA-256 {h.hexdigest()} (attendu {sha256})"
        )
    part.replace(path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="vérifier sans télécharger")
    args = ap.parse_args()
    if args.check:
        return 0 if check() else 1
    for url, sha, size, dest in FICHIERS:
        if not (dest.exists() and check_one(dest, sha, size)):
            download(url, sha, size, dest)
    return 0 if check() else 1


if __name__ == "__main__":
    sys.exit(main())
