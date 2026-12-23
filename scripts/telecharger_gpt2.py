"""Télécharge les poids publiés de GPT-2 124M (safetensors) et vérifie leur SHA-256.

    uv run python scripts/telecharger_gpt2.py           # télécharge si absent, puis vérifie
    uv run python scripts/telecharger_gpt2.py --check   # vérifie seulement (code 1 si absent ou faux)

Source : dépôt Hugging Face « openai-community/gpt2 », révision figée ci-dessous. Ce sont les
poids publiés par OpenAI en 2019 (licence MIT modifiée), convertis au format safetensors.
548 105 171 octets. Le fichier va dans data/weights/ (ignoré par git).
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
CHUNK = 1 << 20


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(CHUNK):
            h.update(block)
    return h.hexdigest()


def check(path: Path = DEST) -> bool:
    if not path.exists():
        print(f"absent : {path.relative_to(ROOT)}")
        return False
    size = path.stat().st_size
    digest = sha256_file(path)
    ok = size == SIZE and digest == SHA256
    print(
        f"{path.relative_to(ROOT)} : {size} octets, SHA-256 {digest[:16]}… -> {'OK' if ok else 'FAUX'}"
    )
    return ok


def download(path: Path = DEST) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".safetensors.part")
    h = hashlib.sha256()
    done, next_report = 0, 0.1
    print(f"téléchargement de {REPO}@{REVISION[:7]} ({SIZE / 1e6:.1f} Mo)")
    with reseau.ouvrir(URL, timeout=60) as r, part.open("wb") as f:
        while block := r.read(CHUNK):
            f.write(block)
            h.update(block)
            done += len(block)
            if done / SIZE >= next_report:
                print(f"  {done / SIZE:4.0%}")
                next_report += 0.1
    if done != SIZE or h.hexdigest() != SHA256:
        part.unlink()
        raise SystemExit(
            f"fichier refusé : {done} octets, SHA-256 {h.hexdigest()} (attendu {SHA256})"
        )
    part.replace(path)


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
