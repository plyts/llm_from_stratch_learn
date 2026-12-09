"""S2-3 Poids OpenAI : lire le fichier publié de GPT-2 et le charger dans notre GPTModel (S1-6).

Le fichier publié (format safetensors) suit la convention du code d'origine d'OpenAI :
  - les couches linéaires sont des « Conv1D » : y = x @ W + b avec W de forme (entrée, sortie),
    alors que nn.Linear calcule y = x @ W.T + b avec W de forme (sortie, entrée) -> transposer ;
  - chaque bloc garde un tampon « attn.bias » : le masque causal (1, 1, ctx, ctx), pas un paramètre ;
  - pas de lm_head : la tête de sortie réutilise wte (poids liés).
Les noms des paramètres sont déjà ceux de notre GPTModel (h.0.attn.c_attn.weight, ...).

    from s2.s2_3_weights import from_pretrained
    model = from_pretrained("data/weights/gpt2-124M/model.safetensors")   # 124 439 808 paramètres
"""

from __future__ import annotations

import json
import re
import struct
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from s1.s1_6_gpt import GPTConfig, GPTModel  # noqa: E402

DEFAULT_PATH = ROOT / "data" / "weights" / "gpt2-124M" / "model.safetensors"

# (d_model, n_layers, n_heads) des quatre tailles publiées ; têtes de 64 dimensions partout.
GPT2_SIZES = {
    "gpt2": (768, 12, 12),  # 124M
    "gpt2-medium": (1024, 24, 16),  # 355M
    "gpt2-large": (1280, 36, 20),  # 774M
    "gpt2-xl": (1600, 48, 25),  # 1558M
}

# Poids rangés (entrée, sortie) dans le fichier : à transposer pour nn.Linear.
CONV1D = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")
# Tampons du code d'origine : masque causal et constante de masquage, recalculés par notre modèle.
_BUFFER = re.compile(r"h\.\d+\.attn\.(bias|masked_bias)")


def gpt2_config(name: str = "gpt2", dropout: float = 0.0) -> GPTConfig:
    """Configuration d'une taille publiée. dropout = 0 pour comparer et générer."""
    C, L, h = GPT2_SIZES[name]  # KeyError si la taille n'existe pas
    return GPTConfig(
        vocab_size=50257, context_length=1024, d_model=C, n_heads=h, n_layers=L, dropout=dropout
    )


def read_header(path: str | Path) -> tuple[int, dict[str, tuple[str, list[int]]]]:
    """Lit l'en-tête d'un fichier safetensors sans charger les données.

    Format : 8 octets (longueur n de l'en-tête, entier non signé little-endian), puis n octets de
    JSON {nom: {dtype, shape, data_offsets}}, puis les données brutes. Renvoie (n, {nom: (dtype, shape)}).
    """
    with Path(path).open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return n, {k: (v["dtype"], list(v["shape"])) for k, v in header.items()}


def _strip(name: str) -> str:
    return name.removeprefix("transformer.")  # préfixe des fichiers sauvés par transformers


def config_from_hf(shapes: Mapping[str, Sequence[int]], head_dim: int = 64) -> GPTConfig:
    """Déduit la configuration des formes : V et C de wte, ctx de wpe, L du nombre de blocs.

    Le nombre de têtes ne se lit pas dans les formes (c_attn fait (C, 3C) quel que soit h) :
    on le déduit de head_dim, 64 pour toutes les tailles de GPT-2.
    """
    s = {_strip(k): tuple(v) for k, v in shapes.items()}
    V, C = s["wte.weight"]
    ctx = s["wpe.weight"][0]
    L = len({k.split(".")[1] for k in s if k.startswith("h.")})
    return GPTConfig(
        vocab_size=V, context_length=ctx, d_model=C, n_heads=C // head_dim, n_layers=L, dropout=0.0
    )


def convert_hf(sd: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Format du fichier publié -> noms et formes de notre GPTModel.

    Retire le préfixe « transformer. », ignore les tampons de masque et un lm_head éventuel,
    transpose les quatre poids Conv1D par bloc, et pose lm_head.weight = wte.weight.
    """
    out: dict[str, torch.Tensor] = {}
    for name, t in sd.items():
        k = _strip(name)
        if _BUFFER.fullmatch(k) or k == "lm_head.weight":
            continue
        out[k] = t.T if k.endswith(CONV1D) else t  # (entrée, sortie) -> (sortie, entrée)
    out["lm_head.weight"] = out["wte.weight"]  # tête liée : pas de lm_head dans le fichier
    return out


@torch.no_grad()
def load_gpt2_weights(model: GPTModel, sd: Mapping[str, torch.Tensor]) -> GPTModel:
    """Copie les poids dans le modèle, tout ou rien : clés et formes vérifiées avant toute copie."""
    ours = convert_hf(sd)
    target = model.state_dict()
    missing = sorted(set(target) - set(ours))
    extra = sorted(set(ours) - set(target))
    if missing or extra:
        raise KeyError(f"clés manquantes {missing}, clés en trop {extra}")
    for k, t in ours.items():
        if tuple(t.shape) != tuple(target[k].shape):
            raise ValueError(
                f"{k} : forme {tuple(t.shape)} dans le fichier, {tuple(target[k].shape)} attendue"
            )
    params = dict(model.named_parameters(remove_duplicate=False))
    for k, t in ours.items():
        params[k].copy_(t)  # copie : le modèle ne partage pas la mémoire du fichier
    return model


def from_pretrained(path: str | Path = DEFAULT_PATH, device: str = "cpu") -> GPTModel:
    """Construit GPTModel à la bonne taille, charge les poids publiés, passe en mode eval."""
    from safetensors.torch import load_file

    _, header = read_header(path)
    cfg = config_from_hf({k: s for k, (_, s) in header.items()})
    model = GPTModel(cfg)
    load_gpt2_weights(model, load_file(str(path)))
    return model.to(device).eval()
