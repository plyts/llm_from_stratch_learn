"""Télécharge Qwen3.5-0.8B et la description (sans poids) de Qwen3-Next-80B, puis vérifie chaque SHA-256.

    uv run python scripts/telecharger_qwen35.py           # télécharge ce qui manque, puis vérifie
    uv run python scripts/telecharger_qwen35.py --check   # vérifie seulement (code 1 si absent ou faux)

Sources (révisions figées ci-dessous), toutes deux sous licence Apache-2.0 (fichier LICENSE du dépôt) :
  - « Qwen/Qwen3.5-0.8B » : le plus petit Qwen3.5 publié, de la même famille hybride que
    Qwen3-Next : 24 blocs, dont 18 « Gated DeltaNet » (attention linéaire à état fixe) et 6
    d'attention complète à porte (un sur quatre), 1024 dimensions, MLP dense. Le fichier contient
    aussi un encodeur d'images (« model.visual ») et une couche de prédiction multi-jetons
    (« mtp ») : S3-8 ne lit que le modèle de texte (« model.language_model »), comme
    Qwen3_5ForCausalLM de transformers. Quatre fichiers entiers, 1 759 804 389 octets.
  - « Qwen/Qwen3-Next-80B-A3B-Instruct » : 162,6 Go en bfloat16, qui ne tiennent sur aucune
    machine du cours. On n'en lit que config.json, l'index, et l'en-tête de chacun des 41 fichiers
    safetensors (nom, type et forme de chaque tenseur, environ 8 Mo, par requêtes HTTP « Range ») :
    de quoi comparer nos comptes et nos formes au vrai fichier sans un seul poids.

Sortie dans data/weights/qwen3.5-0.8B/ et data/weights/qwen3-next-80b/ (ignorés par git). Le SHA-256
des poids et du tokeniseur est celui que publie Hugging Face (stockage LFS) ; ceux des fichiers JSON
ont été calculés sur les révisions figées, dont l'empreinte git a été vérifiée au téléchargement ;
celui de entetes.json porte sur le fichier que ce script écrit (JSON trié, compact).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reseau  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CHUNK = 1 << 20
QWEN35 = {
    "repo": "Qwen/Qwen3.5-0.8B",
    "revision": "2fc06364715b967f1860aea9cf38778875588b17",
    "dest": ROOT / "data" / "weights" / "qwen3.5-0.8B",
    # nom : (taille en octets, SHA-256)
    "files": {
        "model.safetensors-00001-of-00001.safetensors": (
            1_746_942_600,
            "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696",
        ),
        "model.safetensors.index.json": (
            50_900,
            "d8a08838a613b025eb7952ed9db11696213e57e76a375661ef5c12f9dd5dcf4e",
        ),
        "config.json": (2_907, "b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204"),
        "tokenizer.json": (
            12_807_982,
            "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
        ),
    },
}
NEXT = {
    "repo": "Qwen/Qwen3-Next-80B-A3B-Instruct",
    "revision": "9c7f2fbe84465e40164a94cc16cd30b6999b0cc7",
    "dest": ROOT / "data" / "weights" / "qwen3-next-80b",
    "files": {
        "config.json": (1_154, "2d483c7cabad7c8704478ed4038fa7e7b2eff840bc00a118eccbe38e2b488303"),
        "model.safetensors.index.json": (
            7_200_097,
            "0e5274f538d750abdd7fd55a36bad64100f9e881d59c65f6a59f364d2f8b6dd7",
        ),
    },
}
ENTETES = "entetes.json"
ENTETES_SHA256 = "aa507c6cd8d25d48885a65c72325d0b73e239624e9fb420460cdf6e905707e04"


def url(src: dict, name: str) -> str:
    return f"https://huggingface.co/{src['repo']}/resolve/{src['revision']}/{name}"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(CHUNK):
            h.update(block)
    return h.hexdigest()


def check_one(src: dict, name: str) -> bool:
    path = src["dest"] / name
    size, sha = src["files"][name]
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


def check_entetes() -> bool:
    path = NEXT["dest"] / ENTETES
    if not path.exists():
        print(f"absent : {path.relative_to(ROOT)}")
        return False
    digest = sha256_file(path)
    ok = ENTETES_SHA256 is None or digest == ENTETES_SHA256
    print(f"{path.relative_to(ROOT)} : SHA-256 {digest[:16]}… -> {'OK' if ok else 'FAUX'}")
    return ok


def check() -> bool:
    oks = [check_one(src, name) for src in (QWEN35, NEXT) for name in src["files"]]
    return all([*oks, check_entetes()])  # liste : tout afficher


def download(src: dict, name: str) -> None:
    size, sha = src["files"][name]
    path = src["dest"] / name
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    h = hashlib.sha256()
    done, next_report = 0, 0.1
    print(f"téléchargement de {src['repo']}@{src['revision'][:7]} : {name} ({size / 1e6:.1f} Mo)")
    with reseau.ouvrir(url(src, name), timeout=60) as r, part.open("wb") as f:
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


def get_range(src: dict, name: str, start: int, end: int) -> bytes:
    for essai in range(4):
        try:
            req = urllib.request.Request(url(src, name), headers={"Range": f"bytes={start}-{end}"})
            with reseau.ouvrir(req, timeout=120) as r:
                data = r.read()
            if len(data) != end - start + 1:
                raise OSError(f"{len(data)} octets reçus, {end - start + 1} demandés")
            return data
        except OSError as e:
            if essai == 3:
                raise SystemExit(f"{name} : {e}") from e
            time.sleep(2**essai)
    raise AssertionError


def download_entetes() -> None:
    """En-tête de chaque fichier safetensors : 8 octets (taille n), puis n octets de JSON."""
    index = json.loads((NEXT["dest"] / "model.safetensors.index.json").read_text())
    shards = sorted(set(index["weight_map"].values()))
    out = {}
    for i, shard in enumerate(shards, 1):
        n = struct.unpack("<Q", get_range(NEXT, shard, 0, 7))[0]
        header = json.loads(get_range(NEXT, shard, 8, 8 + n - 1))
        header.pop("__metadata__", None)
        out[shard] = {k: [v["dtype"], v["shape"]] for k, v in header.items()}
        print(f"  en-tête {i}/{len(shards)} : {shard}, {len(header)} tenseurs")
    text = json.dumps(out, sort_keys=True, separators=(",", ":"))
    (NEXT["dest"] / ENTETES).write_text(text + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="vérifier sans télécharger")
    args = ap.parse_args()
    if args.check:
        return 0 if check() else 1
    for src in (QWEN35, NEXT):
        for name in src["files"]:
            if not ((src["dest"] / name).exists() and check_one(src, name)):
                download(src, name)
    if not ((NEXT["dest"] / ENTETES).exists() and check_entetes()):
        download_entetes()
    return 0 if check() else 1


if __name__ == "__main__":
    sys.exit(main())
