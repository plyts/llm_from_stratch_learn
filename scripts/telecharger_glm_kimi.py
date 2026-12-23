"""Lit de vrais morceaux de GLM-4.5-Air et de Kimi K2 sans télécharger les modèles (environ 1,3 Go).

    uv run python scripts/telecharger_glm_kimi.py           # télécharge, puis vérifie
    uv run python scripts/telecharger_glm_kimi.py --check   # vérifie seulement (code 1 sinon)

Sources (révisions figées ci-dessous) :
  - « zai-org/GLM-4.5-Air », licence MIT (métadonnées de la fiche) : 221 Go en bfloat16 ;
  - « zai-org/GLM-4.5 », licence MIT : config.json et l'index seulement (aucun poids) ;
  - « moonshotai/Kimi-K2-Base », licence MIT modifiée (fichier LICENSE du dépôt : mention « Kimi K2 »
    exigée au-delà de 100 millions d'utilisateurs mensuels ou de 20 millions de dollars de revenu
    mensuel) : 1,03 To, poids en FP8 par blocs de 128 × 128.
S3-7 n'en lit, pour chaque modèle, que :
  - config.json, model.safetensors.index.json et le tokeniseur (fichiers entiers) ;
  - tous les tenseurs du bloc 0 (dense : attention et MLP) ;
  - du bloc 1 (MoE) : normes, attention, routeur ; aucun expert ;
  - le biais de correction du routeur de chaque bloc MoE, et la norme finale ;
  - les lignes de la table d'embedding des jetons des TEXTES ci-dessous.
Chaque tenseur est lu par requêtes HTTP « Range » : l'en-tête du fichier safetensors qui le contient,
puis ses octets, par morceaux de 64 Mio. Pour Kimi K2, le motif de découpage du tokeniseur est lu
dans tokenization_kimi.py par analyse syntaxique (ast), sans exécuter ce fichier.

Sortie dans data/weights/glm45-air/, glm45/ et kimi-k2/ (ignorés par git). Les SHA-256 des
fichiers entiers sont ceux de leurs octets à la révision figée ; ceux des extraits portent sur leurs
octets, tenseur par tenseur.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import struct
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reseau  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CHUNK = 64 * 2**20
CORPUS = ROOT / "data" / "corpus" / "texte.txt"
EXTRAITS = "extraits.safetensors"
# Textes des tests et des expériences ; le dernier, tiré du corpus du projet, sert aux statistiques
# du routeur (200 jetons).
TEXTES = ["The capital of France is", "def fibonacci(n):", "Le chat dort sur le"]
LONG_CHARS = (2000, 3200)  # caractères du corpus
LONG_TOKENS = 200


@dataclass(frozen=True)
class Source:
    nom: str
    repo: str
    revision: str
    dest: Path
    files: dict[str, str]  # fichier entier -> SHA-256
    tokenizer: str
    n_layers: int  # blocs du fichier, couche de prédiction multi-jetons (MTP) comprise
    first_moe: int
    extraits_sha256: str | None
    extraits: bool = True  # faux : fichiers entiers seulement


GLM = Source(
    nom="GLM-4.5-Air",
    repo="zai-org/GLM-4.5-Air",
    revision="a24ceef6ce4f3536971efe9b778bdaa1bab18daa",
    dest=ROOT / "data" / "weights" / "glm45-air",
    files={
        "config.json": "e59f21d7be4b4b917d80bb3a2d1211356d29cf3aeff93372523daf7d0ffb839d",
        "model.safetensors.index.json": (
            "0c18a393dd882583f840b3306cb6f8104355a871680cfe88911ff78bd9ba530c"
        ),
        "tokenizer.json": "9340665016419c825c4bdabbcc9acc43b7ca2c68ce142724afa829abb1be5efd",
    },
    tokenizer="tokenizer.json",
    n_layers=47,
    first_moe=1,
    extraits_sha256="1346490443790f8800fd6d413c9c80026e2d26a6a679f0023e3b19574450666c",
)
# Le grand frère : configuration et index seulement (aucun tenseur lu), pour lire les deux
# configurations comme un diff et vérifier le compte de paramètres contre total_size.
GLM_BIG = Source(
    nom="GLM-4.5",
    repo="zai-org/GLM-4.5",
    revision="cbb2c7cfb52fa128a9660cb1a7a78e017899e115",
    dest=ROOT / "data" / "weights" / "glm45",
    files={
        "config.json": "a5dbd07371a8a51b0013a63a7a70543a7094af1a9598812b537133e6da78dda7",
        "model.safetensors.index.json": (
            "d529739c7c3aa46a13a0afd01f693cb1953b07460d0bce166855fde0b93e3ed8"
        ),
    },
    tokenizer="",
    n_layers=93,
    first_moe=3,
    extraits_sha256=None,
    extraits=False,
)
KIMI = Source(
    nom="Kimi-K2-Base",
    repo="moonshotai/Kimi-K2-Base",
    revision="ce72df012259dcc55d945e890f815fe7ef69159c",
    dest=ROOT / "data" / "weights" / "kimi-k2",
    files={
        "config.json": "8c13ae1049df55f29b3bdcae69a562433f243ff70dac251d819ecad8dbdf7439",
        "model.safetensors.index.json": (
            "c1f1d16c853f20467ae81361d2a92223650d39efa005f9c872a7cc14425ddcbc"
        ),
        "tiktoken.model": "b6c497a7469b33ced9c38afb1ad6e47f03f5e5dc05f15930799210ec050c5103",
        "tokenization_kimi.py": "10c22135c67b0bb5d1da82cc42c629bd9696d0edc7b69c97e90772ecd3baf8d7",
    },
    tokenizer="tiktoken.model",
    n_layers=61,
    first_moe=1,
    extraits_sha256="df08defea380fc1191161d54a6fa8dc5d9d3f9ae922b947a2fa8bdef75fa7f21",
)
SOURCES = (GLM, GLM_BIG, KIMI)


def url(src: Source, name: str) -> str:
    return f"https://huggingface.co/{src.repo}/resolve/{src.revision}/{name}"


def get(src: Source, name: str, start: int | None = None, end: int | None = None) -> bytes:
    for essai in range(4):
        try:
            req = urllib.request.Request(url(src, name))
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


def kimi_pattern(path: Path) -> str:
    """Le motif `pat_str` de la classe TikTokenTokenizer, lu par ast (le fichier n'est pas exécuté)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "pat_str" for t in node.targets
        ):
            call = node.value  # "|".join([...])
            sep = ast.literal_eval(call.func.value)
            return sep.join(ast.literal_eval(call.args[0]))
    raise ValueError("pat_str introuvable")


def kimi_encoding(dest: Path):
    """Le tokeniseur de Kimi K2 : tiktoken, vocabulaire de base seulement (aucun jeton spécial)."""
    import base64

    import tiktoken

    ranks = {}
    for line in (dest / "tiktoken.model").read_text().splitlines():
        if line:
            tok, rank = line.split()
            ranks[base64.b64decode(tok)] = int(rank)
    return tiktoken.Encoding(
        name="kimi-k2",
        pat_str=kimi_pattern(dest / "tokenization_kimi.py"),
        mergeable_ranks=ranks,
        special_tokens={},
    )


def token_ids(src: Source) -> list[list[int]]:
    """Identifiants des TEXTES, puis des LONG_TOKENS premiers jetons du texte long."""
    textes = [*TEXTES, long_text()]
    if src is KIMI:
        enc = kimi_encoding(src.dest)
        ids = [enc.encode_ordinary(t) for t in textes]
    else:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(src.dest / src.tokenizer))
        ids = [tok.encode(t, add_special_tokens=False).ids for t in textes]
    ids[-1] = ids[-1][:LONG_TOKENS]
    return ids


def wanted(src: Source, index: dict[str, str]) -> list[str]:
    names = [k for k in index if k.startswith("model.layers.0.")]
    p = f"model.layers.{src.first_moe}."
    names += [
        k for k in index if k.startswith(p) and ".experts." not in k and ".shared_experts." not in k
    ]
    for i in range(src.first_moe + 1, src.n_layers):
        k = f"model.layers.{i}.mlp.gate.e_score_correction_bias"
        if k in index:
            names.append(k)
    return sorted(names + ["model.norm.weight"])


def read_tensors(src: Source, index: dict[str, str], names: list[str], rows: list[int]):
    import torch

    dtypes = {
        "BF16": torch.bfloat16,
        "F32": torch.float32,
        "F8_E4M3": torch.float8_e4m3fn,
    }
    headers: dict[str, tuple[int, dict]] = {}

    def header(shard: str):
        if shard not in headers:
            n = struct.unpack("<Q", get(src, shard, 0, 7))[0]
            headers[shard] = (n, json.loads(get(src, shard, 8, 7 + n)))
        return headers[shard]

    out = {}
    for name in names:
        shard = index[name]
        n, h = header(shard)
        meta = h[name]
        a, b = meta["data_offsets"]
        parts = [
            get(src, shard, 8 + n + s, 8 + n + min(s + CHUNK, b) - 1) for s in range(a, b, CHUNK)
        ]
        t = torch.frombuffer(bytearray(b"".join(parts)), dtype=dtypes[meta["dtype"]])
        out[name] = t.view(meta["shape"]).clone()
        print(f"  {name} : {meta['dtype']} {meta['shape']} ({(b - a) / 2**20:.1f} Mio)")
    emb = "model.embed_tokens.weight"
    n, h = header(index[emb])
    meta = h[emb]
    assert meta["dtype"] == "BF16"
    width = meta["shape"][1] * 2
    a = meta["data_offsets"][0]
    lignes = [
        get(src, index[emb], 8 + n + a + r * width, 8 + n + a + (r + 1) * width - 1) for r in rows
    ]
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
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def check_source(src: Source) -> bool:
    from safetensors.torch import load_file

    ok = True
    for name, sha in src.files.items():
        p = src.dest / name
        good = p.exists() and (sha is None or hashlib.sha256(p.read_bytes()).hexdigest() == sha)
        print(f"{p.relative_to(ROOT)} : {'SHA-256 OK' if good else 'absent ou faux'}")
        ok &= good
    if not src.extraits:
        return ok
    p = src.dest / EXTRAITS
    if not p.exists():
        print(f"absent : {p.relative_to(ROOT)}")
        return False
    d = digest(load_file(str(p)))
    good = src.extraits_sha256 is not None and d == src.extraits_sha256
    print(f"{p.relative_to(ROOT)} : {'SHA-256 OK' if good else f'FAUX ({d})'}")
    return ok and good


def fetch(src: Source) -> bool:
    from safetensors.torch import save_file

    src.dest.mkdir(parents=True, exist_ok=True)
    print(f"lecture de {src.repo}@{src.revision[:7]}")
    for name, sha in src.files.items():
        p = src.dest / name
        if p.exists() and sha is not None and hashlib.sha256(p.read_bytes()).hexdigest() == sha:
            continue
        data = get(src, name)
        d = hashlib.sha256(data).hexdigest()
        if sha is not None and d != sha:
            raise SystemExit(f"{name} refusé : SHA-256 {d} inattendu")
        p.write_bytes(data)
        print(f"  {name} : {len(data)} octets, SHA-256 {d}")
    if not src.extraits:
        return check_source(src)
    p = src.dest / EXTRAITS
    if p.exists() and check_source(src):
        return True
    index = json.loads((src.dest / "model.safetensors.index.json").read_text())["weight_map"]
    rows = sorted({i for ids in token_ids(src) for i in ids})
    tensors = read_tensors(src, index, wanted(src, index), rows)
    d = digest(tensors)
    if src.extraits_sha256 is not None and d != src.extraits_sha256:
        raise SystemExit(f"extraits refusés : SHA-256 {d} (attendu {src.extraits_sha256})")
    save_file(tensors, str(p))
    print(f"  {EXTRAITS} : {p.stat().st_size / 2**20:.1f} Mio, SHA-256 des octets {d}")
    return check_source(src)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="vérifier sans télécharger")
    args = ap.parse_args()
    ok = True
    for src in SOURCES:
        ok &= check_source(src) if args.check else fetch(src)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
