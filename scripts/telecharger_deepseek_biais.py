"""Lit les vrais biais de routage de DeepSeek-V3 (58 couches × 256 experts) sans télécharger le modèle.

    uv run python scripts/telecharger_deepseek_biais.py           # télécharge, puis vérifie
    uv run python scripts/telecharger_deepseek_biais.py --check   # vérifie seulement (code 1 sinon)

Source : dépôt Hugging Face « deepseek-ai/DeepSeek-V3 », révision figée ci-dessous. Code sous licence
MIT, modèle sous « DeepSeek License Agreement » (fichiers LICENSE-CODE et LICENSE-MODEL du dépôt).
Le modèle pèse environ 1,37 To (163 fichiers safetensors, poids en FP8) : il ne tient sur aucune
machine du cours. S3-3 n'en lit que deux petits morceaux :
  - config.json (1 660 octets) ;
  - le tenseur `model.layers.{3..60}.mlp.gate.e_score_correction_bias` de chaque couche MoE
    (256 nombres float32, 1 Ko par couche), par requêtes HTTP « Range » : d'abord l'en-tête du
    fichier safetensors qui le contient (position et type de chaque tenseur), puis ses 1 024 octets.

Sortie dans data/weights/deepseek-v3-biais/ (ignoré par git) :
  config.json, e_score_correction_bias.safetensors (tenseurs « e_score_correction_bias » (58, 256)
  et « layer » (58,)). Le SHA-256 de config.json est vérifié (empreinte git contrôlée contre l'API
  Hugging Face) ; celui des biais porte sur leurs octets float32, calculé à la révision figée.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reseau  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPO = "deepseek-ai/DeepSeek-V3"
REVISION = "e815299b0bcbac849fa540c768ef21845365c9eb"
DEST = ROOT / "data" / "weights" / "deepseek-v3-biais"
CONFIG_SHA256 = "cbf0b95dc614de208a109bb5fd4e7eed11385e9c68411d2c17db5319443035d9"
BIAS_SHA256 = "36bab59b0a51ffe5b8a0273202a9c39b43a627cabb98f8a912e82eb2412f83ff"
MOE_LAYERS = range(3, 61)  # first_k_dense_replace = 3, num_hidden_layers = 61
BIAS_FILE = "e_score_correction_bias.safetensors"


def url(name: str) -> str:
    return f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"


def get(name: str, start: int | None = None, end: int | None = None) -> bytes:
    req = urllib.request.Request(url(name))
    if start is not None:
        req.add_header("Range", f"bytes={start}-{end}")
    with reseau.ouvrir(req, timeout=60) as r:
        data = r.read()
    if start is not None and len(data) != end - start + 1:
        raise SystemExit(f"{name} : {len(data)} octets reçus, {end - start + 1} demandés")
    return data


def read_biases() -> list[bytes]:
    index = json.loads(get("model.safetensors.index.json"))["weight_map"]
    headers: dict[str, tuple[int, dict]] = {}
    out = []
    for layer in MOE_LAYERS:
        key = f"model.layers.{layer}.mlp.gate.e_score_correction_bias"
        shard = index[key]
        if shard not in headers:
            n = struct.unpack("<Q", get(shard, 0, 7))[0]
            headers[shard] = (n, json.loads(get(shard, 8, 7 + n)))
        n, header = headers[shard]
        meta = header[key]
        if meta["dtype"] != "F32" or meta["shape"] != [256]:
            raise SystemExit(f"{key} : {meta['dtype']} {meta['shape']} (attendu F32 [256])")
        a, b = meta["data_offsets"]
        out.append(get(shard, 8 + n + a, 8 + n + b - 1))
        print(f"  couche {layer:2d} : {shard}, {b - a} octets")
    return out


def check() -> bool:
    import torch
    from safetensors.torch import load_file

    ok = True
    cfg = DEST / "config.json"
    if not cfg.exists() or hashlib.sha256(cfg.read_bytes()).hexdigest() != CONFIG_SHA256:
        print(f"config.json absent ou faux : {cfg.relative_to(ROOT)}")
        ok = False
    else:
        print(f"{cfg.relative_to(ROOT)} : SHA-256 OK")
    path = DEST / BIAS_FILE
    if not path.exists():
        print(f"absent : {path.relative_to(ROOT)}")
        return False
    t = load_file(str(path))
    b = t["e_score_correction_bias"]
    good = (
        b.shape == (58, 256)
        and b.dtype == torch.float32
        and t["layer"].tolist() == list(MOE_LAYERS)
        and hashlib.sha256(b.numpy().tobytes()).hexdigest() == BIAS_SHA256
    )
    print(f"{path.relative_to(ROOT)} : {tuple(b.shape)} -> {'OK' if good else 'FAUX'}")
    return ok and good


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="vérifier sans télécharger")
    args = ap.parse_args()
    if args.check:
        return 0 if check() else 1
    import torch
    from safetensors.torch import save_file

    DEST.mkdir(parents=True, exist_ok=True)
    print(f"lecture de {REPO}@{REVISION[:7]} : config.json et 58 biais de routage")
    cfg = get("config.json")
    if hashlib.sha256(cfg).hexdigest() != CONFIG_SHA256:
        raise SystemExit("config.json refusé : SHA-256 inattendu")
    raw = read_biases()
    bias = torch.frombuffer(bytearray(b"".join(raw)), dtype=torch.float32).view(58, 256).clone()
    digest = hashlib.sha256(bias.numpy().tobytes()).hexdigest()
    if digest != BIAS_SHA256:
        raise SystemExit(f"biais refusés : SHA-256 {digest} (attendu {BIAS_SHA256})")
    (DEST / "config.json").write_bytes(cfg)
    layers = torch.tensor(list(MOE_LAYERS), dtype=torch.int64)
    save_file({"e_score_correction_bias": bias, "layer": layers}, str(DEST / BIAS_FILE))
    return 0 if check() else 1


if __name__ == "__main__":
    sys.exit(main())
