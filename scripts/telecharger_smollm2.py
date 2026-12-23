"""Télécharge SmolLM2-135M (poids, configuration, tokeniseur) et vérifie chaque SHA-256.

    uv run python scripts/telecharger_smollm2.py           # télécharge ce qui manque, puis vérifie
    uv run python scripts/telecharger_smollm2.py --check   # vérifie seulement (code 1 si absent ou faux)

Source : dépôt Hugging Face « HuggingFaceTB/SmolLM2-135M », révision figée ci-dessous, licence
Apache-2.0. C'est un modèle de la famille Llama (architecture LlamaForCausalLM : RMSNorm, RoPE,
SwiGLU, attention à requêtes groupées) en petit : 30 blocs, 576 dimensions, 9 têtes de requêtes et
3 têtes de clés/valeurs. S3-1 s'en sert pour comparer notre Llama à transformers sur de vrais poids.
Les poids de Meta (Llama 3.2 1B) sont sous licence à accepter sur Hugging Face : étape optionnelle,
avec le compte de l'élève, jamais par un miroir tiers.

Trois fichiers, 271 165 812 octets en tout, dans data/weights/smollm2-135M/ (ignoré par git).
Le SHA-256 des poids est celui que publie Hugging Face (stockage LFS) ; ceux des deux fichiers JSON
ont été calculés sur la révision figée, dont l'empreinte git (etag) a été vérifiée au téléchargement.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reseau  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPO = "HuggingFaceTB/SmolLM2-135M"
REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
DEST = ROOT / "data" / "weights" / "smollm2-135M"
# nom : (taille en octets, SHA-256)
FILES = {
    "model.safetensors": (
        269_060_552,
        "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1",
    ),
    "config.json": (704, "1d556eab73b69c7f11f64c557a2f9c6f440bd4c6b89bb2584a6b498c92603843"),
    "tokenizer.json": (
        2_104_556,
        "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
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
