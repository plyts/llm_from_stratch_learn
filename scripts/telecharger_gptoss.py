"""Lit de vrais morceaux de gpt-oss-20b sans télécharger le modèle (environ 1 Go au lieu de 13,8 Go).

    uv run python scripts/telecharger_gptoss.py           # télécharge, puis vérifie
    uv run python scripts/telecharger_gptoss.py --check   # vérifie seulement (code 1 sinon)

Source : dépôt Hugging Face « openai/gpt-oss-20b », révision figée ci-dessous, licence Apache-2.0
(fichier LICENSE du dépôt et métadonnées de la fiche). Le modèle pèse 13,8 Go (trois fichiers
safetensors, experts en MXFP4) : décompressé en float32, il demanderait 84 Go de mémoire. S3-6 n'en
lit que :
  - config.json, model.safetensors.index.json et tokenizer.json (fichiers entiers) ;
  - tous les tenseurs des blocs 0 et 1, au format du fichier (experts en MXFP4 : octets « blocks » et
    « scales ») ;
  - les puits d'attention (sinks) et le routeur des 24 blocs, et la norme finale ;
  - les lignes de la table d'embedding des jetons des TEXTES ci-dessous.
Chaque tenseur est lu par requêtes HTTP « Range » : d'abord l'en-tête du fichier safetensors qui le
contient (position et type de chaque tenseur), puis ses octets, par morceaux de 64 Mio.

Sortie dans data/weights/gptoss-20b/ (ignoré par git) : config.json, model.safetensors.index.json,
tokenizer.json, extraits.safetensors. Les SHA-256 de config.json et de l'index sont ceux des fichiers
dont l'empreinte git a été contrôlée contre l'API Hugging Face ; celui de tokenizer.json est celui du
stockage LFS annoncé par l'API ; celui des extraits porte sur leurs octets, à la révision figée.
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
REPO = "openai/gpt-oss-20b"
REVISION = "6cee5e81ee83917806bbde320786a8fb61efebee"
DEST = ROOT / "data" / "weights" / "gptoss-20b"
FILES_SHA256 = {
    "config.json": "3a2a26ded679375b7928ddeca59764df7cea83220c1961035f6d6e232659e9ce",
    "model.safetensors.index.json": "0e085b977c4c9942f85938828e8c989ed7d5cdabf852e4da6a67c116cd502cd1",
    "tokenizer.json": "0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3",
}
EXTRAITS = "extraits.safetensors"
EXTRAITS_SHA256 = "3063ee31699da94a442a8dcbb03b81c23f24ad9c89fcf31336c4b8a817533ffe"
FULL_LAYERS = (0, 1)
N_LAYERS = 24
CHUNK = 64 * 2**20
CORPUS = ROOT / "data" / "corpus" / "texte.txt"
# Textes des tests et des expériences ; le dernier, tiré du corpus du projet, dépasse la fenêtre de
# 128 jetons des couches glissantes.
TEXTES = ["The capital of France is", "def fibonacci(n):", "Le chat dort sur le"]
LONG_CHARS = (2000, 3200)  # caractères du corpus
LONG_TOKENS = 200


def url(name: str) -> str:
    return f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"


def get(name: str, start: int | None = None, end: int | None = None) -> bytes:
    for essai in range(4):
        try:
            req = urllib.request.Request(url(name))
            if start is not None:
                req.add_header("Range", f"bytes={start}-{end}")
            with reseau.ouvrir(req, timeout=120) as r:
                data = r.read()
            if start is not None and len(data) != end - start + 1:
                raise OSError(f"{len(data)} octets reçus, {end - start + 1} demandés")
            return data
        except OSError as e:
            if essai == 3:
                raise SystemExit(f"{name} : {e}") from e
            time.sleep(2**essai)
    raise AssertionError


def long_text() -> str:
    a, b = LONG_CHARS
    return CORPUS.read_text(encoding="utf-8")[a:b]


def token_ids(tokenizer_path: Path) -> list[list[int]]:
    """Identifiants des TEXTES, puis des LONG_TOKENS premiers jetons du texte long."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_path))
    ids = [tok.encode(t, add_special_tokens=False).ids for t in TEXTES]
    ids.append(tok.encode(long_text(), add_special_tokens=False).ids[:LONG_TOKENS])
    return ids


def wanted(index: dict[str, str]) -> list[str]:
    names = [k for k in index if any(k.startswith(f"model.layers.{i}.") for i in FULL_LAYERS)]
    for i in range(N_LAYERS):
        if i not in FULL_LAYERS:
            names += [
                f"model.layers.{i}.self_attn.sinks",
                f"model.layers.{i}.mlp.router.weight",
                f"model.layers.{i}.mlp.router.bias",
            ]
    return sorted(names + ["model.norm.weight"])


def read_tensors(index: dict[str, str], names: list[str], rows: list[int]):
    import torch

    dtypes = {"BF16": torch.bfloat16, "U8": torch.uint8, "F32": torch.float32}
    headers: dict[str, tuple[int, dict]] = {}

    def header(shard: str):
        if shard not in headers:
            n = struct.unpack("<Q", get(shard, 0, 7))[0]
            headers[shard] = (n, json.loads(get(shard, 8, 7 + n)))
        return headers[shard]

    out = {}
    for name in names:
        shard = index[name]
        n, h = header(shard)
        meta = h[name]
        a, b = meta["data_offsets"]
        parts = [get(shard, 8 + n + s, 8 + n + min(s + CHUNK, b) - 1) for s in range(a, b, CHUNK)]
        t = torch.frombuffer(bytearray(b"".join(parts)), dtype=dtypes[meta["dtype"]])
        out[name] = t.view(meta["shape"]).clone()
        print(f"  {name} : {meta['dtype']} {meta['shape']} ({(b - a) / 2**20:.1f} Mio)")
    emb = "model.embed_tokens.weight"
    n, h = header(index[emb])
    meta = h[emb]
    width = meta["shape"][1] * 2  # bfloat16
    a = meta["data_offsets"][0]
    lignes = [get(index[emb], 8 + n + a + r * width, 8 + n + a + (r + 1) * width - 1) for r in rows]
    out["embed.ids"] = torch.tensor(rows, dtype=torch.int64)
    out["embed.rows"] = torch.frombuffer(bytearray(b"".join(lignes)), dtype=torch.bfloat16).view(
        len(rows), -1
    )
    print(f"  {emb} : {len(rows)} lignes sur {meta['shape'][0]}")
    return out


def digest(tensors: dict) -> str:
    import torch

    h = hashlib.sha256()
    for k in sorted(tensors):
        t = tensors[k].contiguous()
        h.update(k.encode())
        h.update(
            t.view(torch.uint8).numpy().tobytes()
            if t.dtype == torch.bfloat16
            else t.numpy().tobytes()
        )
    return h.hexdigest()


def check() -> bool:
    from safetensors.torch import load_file

    ok = True
    for name, sha in FILES_SHA256.items():
        p = DEST / name
        good = p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() == sha
        print(f"{p.relative_to(ROOT)} : {'SHA-256 OK' if good else 'absent ou faux'}")
        ok &= good
    p = DEST / EXTRAITS
    if not p.exists():
        print(f"absent : {p.relative_to(ROOT)}")
        return False
    d = digest(load_file(str(p)))
    good = d == EXTRAITS_SHA256
    print(f"{p.relative_to(ROOT)} : {'SHA-256 OK' if good else f'FAUX ({d})'}")
    return ok and good


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="vérifier sans télécharger")
    args = ap.parse_args()
    if args.check:
        return 0 if check() else 1
    from safetensors.torch import save_file

    DEST.mkdir(parents=True, exist_ok=True)
    print(f"lecture de {REPO}@{REVISION[:7]}")
    for name, sha in FILES_SHA256.items():
        p = DEST / name
        if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() == sha:
            continue
        data = get(name)
        if hashlib.sha256(data).hexdigest() != sha:
            raise SystemExit(f"{name} refusé : SHA-256 inattendu")
        p.write_bytes(data)
        print(f"  {name} : {len(data)} octets, SHA-256 OK")
    p = DEST / EXTRAITS
    if p.exists() and check():
        return 0
    index = json.loads((DEST / "model.safetensors.index.json").read_text())["weight_map"]
    rows = sorted({i for ids in token_ids(DEST / "tokenizer.json") for i in ids})
    tensors = read_tensors(index, wanted(index), rows)
    d = digest(tensors)
    if EXTRAITS_SHA256 is not None and d != EXTRAITS_SHA256:
        raise SystemExit(f"extraits refusés : SHA-256 {d} (attendu {EXTRAITS_SHA256})")
    save_file(tensors, str(p))
    print(f"  {EXTRAITS} : {p.stat().st_size / 2**20:.1f} Mio, SHA-256 des octets {d}")
    return 0 if check() else 1


if __name__ == "__main__":
    sys.exit(main())
