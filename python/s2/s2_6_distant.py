"""S2-6 Option Colab ou Kaggle : reproduction réduite de GPT-2 124M sur un GPU distant.

Partie 1, ne rien perdre : matériel -> device ; mémoire -> ça tient ? ; tous les k pas, point de
contrôle complet (modèle, optimiseur, pas, générateurs aléatoires) écrit de façon atomique ;
coupure -> reprise identique bit à bit ; fin de session proche -> arrêt propre ; carnet prêt à
lancer ; résultats rapatriés après un scan des secrets.

Partie 2, la reproduction façon Karpathy, réduite pour un GPU gratuit : FineWeb-Edu (un fichier
figé, 2,15 Go) -> tokens GPT-2 uint16 ; lots qui ne dépendent que du numéro de pas ; GPT-2 124M ;
AdamW (0,9 ; 0,95), weight decay sur les matrices, lr échauffé puis cosinus, rognage à 1,0,
accumulation de micro-lots, précision mixte, attention fusionnée ; 1 500 pas de 2¹⁷ tokens.
Exécutée par l'élève : l'IA n'a pas de GPU.

    uv run python python/s2/s2_6_distant.py rapport                # matériel et versions (JSON)
    uv run python python/s2/s2_6_distant.py carnet                 # écrit notebooks/S2_gpu_distant.ipynb
    uv run python python/s2/s2_6_distant.py scan fichier1 fichier2 # secrets et chemins privés
    uv run python python/s2/s2_6_distant.py preparer               # FineWeb-Edu -> tokens
    uv run python python/s2/s2_6_distant.py entrainer --budget-min 150   # reprend tout seul
    uv run python python/s2/s2_6_distant.py openai                 # GPT-2 d'OpenAI, même validation
    uv run python python/s2/s2_6_distant.py echantillons           # textes du point de contrôle
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import dataclasses
import hashlib
import json
import math
import os
import platform
import random
import re
import sys
import time
import urllib.request
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import tiktoken
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from s1.s1_4_attention import CausalSelfAttention  # noqa: E402
from s1.s1_6_gpt import GPTConfig, GPTModel  # noqa: E402

from s2.s2_1_pretrain import cross_entropy, lr_at  # noqa: E402

FORMAT = 1  # version du format de point de contrôle
NOTEBOOK = ROOT / "notebooks" / "S2_gpu_distant.ipynb"


# ------------------------------------------------------------------------- matériel


def environment_report() -> dict[str, Any]:
    """Versions et matériel, sérialisables en JSON. Aucun nom de machine ni chemin."""
    cuda = torch.cuda.is_available()
    report: dict[str, Any] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": f"{platform.system()} {platform.machine()}",
        "cpu_count": os.cpu_count() or 1,
        "cuda": cuda,
        "gpu": None,
        "vram_gib": None,
        "bf16": None,
    }
    if cuda:
        props = torch.cuda.get_device_properties(0)
        report["gpu"] = props.name
        report["vram_gib"] = round(props.total_memory / 2**30, 2)
        report["bf16"] = torch.cuda.get_device_capability(0)[0] >= 8  # natif : Ampere et +
    return report


def pick_device(prefer: str = "auto") -> str:
    """ "auto" : cuda s'il existe, sinon cpu. "cuda" sans GPU : RuntimeError, jamais de repli muet."""
    if prefer == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if prefer == "cpu":
        return "cpu"
    if prefer == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA demandé mais aucun GPU visible : active un accélérateur GPU dans le carnet, "
                "ou vérifie que PyTorch est bien une version CUDA (torch.version.cuda)."
            )
        return "cuda"
    raise ValueError(f"device inconnu : {prefer!r} (auto, cpu ou cuda)")


def memory_budget(
    n_params: int, vram_gib: float, trainable: int | None = None, bytes_per_param: int = 4
) -> dict[str, Any]:
    """Octets pour poids, gradients et moments d'AdamW (2 × 4 octets par paramètre entraînable).

    Les activations ne sont PAS comptées : elles dépendent du lot et de la longueur ; c'est la
    marge qu'il faut laisser. fits = total ≤ vram_gib × 2³⁰.
    """
    t = n_params if trainable is None else trainable
    weights = n_params * bytes_per_param
    grads = t * bytes_per_param
    adam = t * 8
    total = weights + grads + adam
    return {
        "weights": weights,
        "grads": grads,
        "adam": adam,
        "total": total,
        "total_gib": total / 2**30,
        "fits": total <= vram_gib * 2**30,
    }


# ----------------------------------------------------------------- point de contrôle


def rng_state() -> dict[str, Any]:
    """État des générateurs : {"python": random, "torch": CPU, et "cuda": tous les GPU s'il y en a}."""
    state: dict[str, Any] = {"python": random.getstate(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict[str, Any]) -> None:
    """Remet les générateurs dans l'état rendu par rng_state (la clé "cuda" seulement si un GPU est là)."""
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    opt: torch.optim.Optimizer | None,
    step: int,
    extra: dict | None = None,
) -> None:
    """Modèle, optimiseur, pas, générateurs aléatoires et `extra`, écrits de façon ATOMIQUE.

    On écrit d'abord un fichier temporaire dans le même dossier, puis os.replace le met à la place
    de l'ancien en une seule opération. Une coupure pendant l'écriture laisse l'ancien point de
    contrôle intact, jamais un fichier à moitié écrit.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": FORMAT,
        "step": int(step),
        "model": model.state_dict(),
        "optimizer": opt.state_dict() if opt is not None else None,
        "rng": rng_state(),
        "extra": extra if extra is not None else {},
    }
    tmp = path.with_name(path.name + ".tmp")
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    opt: torch.optim.Optimizer | None = None,
    map_location: str = "cpu",
) -> dict[str, Any]:
    """Recharge tout ce que save_checkpoint a écrit ; renvoie {"step", "extra"}.

    weights_only=True : torch.load refuse d'exécuter du code venu du fichier. ValueError si le
    fichier n'est pas un point de contrôle de ce format.
    """
    payload = torch.load(path, map_location=map_location, weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != FORMAT:
        raise ValueError(f"{path} : pas un point de contrôle au format {FORMAT}")
    model.load_state_dict(payload["model"])
    if opt is not None and payload["optimizer"] is not None:
        opt.load_state_dict(payload["optimizer"])
    set_rng_state(payload["rng"])
    return {"step": payload["step"], "extra": payload["extra"]}


# ------------------------------------------------------------------------ reprise


def train_resumable(
    model: nn.Module,
    opt: torch.optim.Optimizer,
    batch_fn: Callable[[int], tuple[torch.Tensor, torch.Tensor]],
    max_steps: int,
    ckpt_path: str | Path,
    ckpt_every: int = 10,
    deadline_s: float | None = None,
    clock: Callable[[], float] = time.monotonic,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Entraîne jusqu'à max_steps pas en reprenant au point de contrôle s'il existe.

    batch_fn(step) -> (x, y) ne dépend que du numéro de pas : après une reprise, les mêmes lots
    reviennent dans le même ordre. Point de contrôle tous les ckpt_every pas et à la sortie normale.
    Une exception (coupure) remonte SANS sauvegarde : c'est ce qui arrive quand la machine s'éteint.
    Budget de temps : clock() est lue une fois au départ, puis avant chaque pas ; si le temps écoulé
    atteint deadline_s, on sauve et on s'arrête ("temps"). Renvoie {"step", "losses" (historique
    complet, sessions précédentes comprises), "stopped" ("fin" ou "temps"), "resumed_from"}.
    """
    ckpt_path = Path(ckpt_path)
    step, losses = 0, []
    if ckpt_path.exists():
        info = load_checkpoint(ckpt_path, model, opt)
        step, losses = info["step"], list(info["extra"].get("losses", []))
    resumed_from, saved_at = step, (step if ckpt_path.exists() else None)
    device = next(model.parameters()).device
    t0 = clock() if deadline_s is not None else 0.0
    stopped = "fin"
    while step < max_steps:
        if deadline_s is not None and clock() - t0 >= deadline_s:
            stopped = "temps"
            break
        x, y = batch_fn(step)
        model.train()
        loss = cross_entropy(model(x.to(device)), y.to(device))  # (B, T, V), (B, T) -> scalaire
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
        step += 1
        if step % ckpt_every == 0:
            save_checkpoint(ckpt_path, model, opt, step, {"losses": losses})
            saved_at = step
        if log:
            log(f"pas {step:5d} | perte {losses[-1]:.4f}")
    if saved_at != step:
        save_checkpoint(ckpt_path, model, opt, step, {"losses": losses})
    return {"step": step, "losses": losses, "stopped": stopped, "resumed_from": resumed_from}


# ======================================================= reproduction réduite de GPT-2 124M

EOT = 50256  # <|endoftext|> : sépare les documents
FINEWEB = {  # un seul fichier de l'échantillon « 10BT », figé (révision, taille, SHA-256)
    "repo": "HuggingFaceFW/fineweb-edu",
    "revision": "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
    "file": "sample/10BT/000_00000.parquet",
    "size": 2_152_819_114,
    "sha256": "b1ba7b2ce4cb5ea6ef42dca40263eabb85f37700d01693a68e9b30a31d78e871",
    "licence": "ODC-By 1.0",
}
DATA_DIR = ROOT / "data" / "fineweb_edu"


@dataclass(frozen=True)
class ReproPreset:
    d_model: int
    n_layers: int
    n_heads: int
    context_length: int
    micro_batch: int  # B d'un micro-lot (ce qui tient en mémoire)
    tokens_per_step: int  # tokens par pas d'optimiseur = B × T × accumulation
    max_steps: int
    warmup: int
    max_lr: float
    min_lr: float
    weight_decay: float
    eval_every: int
    eval_batches: int  # séquences de validation = eval_batches × micro_batch du préréglage
    ckpt_every: int
    seed: int = 1337


REPRO_PRESETS = {
    # GPT-2 124M ; 2¹⁷ tokens par pas × 1 500 pas ≈ 197 M tokens : une version réduite
    "gpt2-reduit": ReproPreset(
        768, 12, 12, 1024, 8, 2**17, 1500, 100, 6e-4, 6e-5, 0.1, 100, 20, 50
    ),
    # la même chaîne en miniature, quelques secondes sur CPU (tests, expériences)
    "fumee": ReproPreset(32, 2, 2, 16, 2, 64, 10, 2, 3e-3, 3e-4, 0.1, 4, 2, 3),
}


def grad_accum_steps(p: ReproPreset, micro_batch: int | None = None) -> int:
    """Micro-lots par pas : tokens_per_step / (B × T), qui doit tomber juste."""
    per = (p.micro_batch if micro_batch is None else micro_batch) * p.context_length
    if p.tokens_per_step % per:
        raise ValueError(f"{p.tokens_per_step} tokens par pas : pas un multiple de B × T = {per}")
    return p.tokens_per_step // per


# ---------------------------------------------------------------------------- données


def fineweb_url() -> str:
    """https://huggingface.co/datasets/{repo}/resolve/{revision}/{file}, d'après FINEWEB."""
    f = FINEWEB
    return f"https://huggingface.co/datasets/{f['repo']}/resolve/{f['revision']}/{f['file']}"


def verify_file(path: str | Path, size: int, sha256: str) -> bool:
    """True si le fichier existe, a la taille annoncée et ce SHA-256 (lu par blocs de 1 Mio)."""
    path = Path(path)
    if not path.exists() or path.stat().st_size != size:
        return False
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest() == sha256


def download_fineweb(dest_dir: str | Path = DATA_DIR, log: Callable[[str], None] = print) -> Path:
    """Télécharge le fichier parquet figé (2,15 Go), vérifie taille et SHA-256, puis le met en place
    d'un coup (os.replace). Déjà présent et intact : rien à faire."""
    f = FINEWEB
    dest = Path(dest_dir) / Path(f["file"]).name
    if verify_file(dest, f["size"], f["sha256"]):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    done, shown = 0, 0
    with urllib.request.urlopen(fineweb_url()) as r, part.open("wb") as out:
        while block := r.read(1 << 22):
            out.write(block)
            done += len(block)
            if done - shown >= 1 << 28:
                shown = done
                log(f"téléchargé {done / 2**30:.2f} / {f['size'] / 2**30:.2f} Gio")
    if not verify_file(part, f["size"], f["sha256"]):
        part.unlink(missing_ok=True)
        raise RuntimeError("FineWeb-Edu : taille ou SHA-256 inattendus ; relance le téléchargement")
    os.replace(part, dest)
    return dest


def iter_parquet_texts(path: str | Path, batch_rows: int = 1024) -> Iterator[str]:
    """Les textes d'un fichier parquet (colonne « text »), par paquets : rien n'est lu en entier."""
    import pyarrow.parquet as pq

    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_rows, columns=["text"]):
        yield from batch.column(0).to_pylist()


def encode_documents(texts: Iterable[str], enc=None, batch: int = 256) -> Iterator[list[int]]:
    """Chaque document -> [<|endoftext|>] + ses tokens GPT-2. encode_ordinary : une chaîne
    « <|endoftext|> » écrite dans un texte reste du texte."""
    enc = enc or tiktoken.get_encoding("gpt2")
    buf: list[str] = []
    for t in texts:
        buf.append(t)
        if len(buf) == batch:
            yield from ([EOT, *ids] for ids in enc.encode_ordinary_batch(buf))
            buf = []
    if buf:
        yield from ([EOT, *ids] for ids in enc.encode_ordinary_batch(buf))


def write_token_files(
    docs: Iterable[list[int]], out_dir: str | Path, n_val: int, n_train: int, source: str = ""
) -> dict[str, Any]:
    """Les n_val premiers tokens -> val.bin, les n_train suivants -> train.bin (uint16, 2 octets par
    token : 50 257 < 2¹⁶). Coupe nette, même au milieu d'un document. ValueError si la source
    s'épuise avant. Chaque fichier est écrit à côté puis mis en place d'un coup."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    it = iter(docs)
    pending = np.empty(0, dtype=np.uint16)
    for name, n in (("val.bin", n_val), ("train.bin", n_train)):
        tmp = out / (name + ".tmp")
        written = 0
        with tmp.open("wb") as f:
            while written < n:
                if len(pending) == 0:
                    doc = next(it, None)
                    if doc is None:
                        f.close()
                        tmp.unlink()
                        raise ValueError(f"pas assez de tokens pour {name} : {written} / {n}")
                    a = np.asarray(doc, dtype=np.int64)
                    if a.size and (a.min() < 0 or a.max() >= 2**16):
                        raise ValueError("id de token hors de [0, 65535]")
                    pending = a.astype(np.uint16)
                take = min(n - written, len(pending))
                pending[:take].tofile(f)
                pending, written = pending[take:], written + take
        os.replace(tmp, out / name)
    meta = {"n_val": n_val, "n_train": n_train, "dtype": "uint16", "source": source}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n", "utf-8")
    return meta


def read_tokens(path: str | Path) -> np.ndarray:
    """Tout le fichier en mémoire (2 octets par token : 400 Mo pour 200 M tokens)."""
    return np.fromfile(path, dtype=np.uint16)


def batch_at(tokens, step: int, micro: int, B: int, T: int, accum: int):
    """Le micro-lot `micro` du pas `step` : (x, y) (B, T) entiers longs, y = x décalé d'un token.

    Fenêtre numéro (step × accum + micro) modulo le nombre de fenêtres complètes de B·T + 1 tokens.
    Ne dépend que de (step, micro) : après une reprise, les mêmes données reviennent.
    """
    span = B * T
    n_windows = (len(tokens) - 1) // span
    if n_windows < 1:
        raise ValueError(f"{len(tokens)} tokens : pas assez pour un lot de {B} × {T}")
    w = (step * accum + micro) % n_windows
    buf = torch.from_numpy(np.asarray(tokens[w * span : w * span + span + 1], dtype=np.int64))
    return buf[:-1].view(B, T), buf[1:].view(B, T)


# ----------------------------------------------------------------- modèle et optimiseur


class FusedCausalSelfAttention(CausalSelfAttention):
    """Même calcul et mêmes poids que S1-4, mais F.scaled_dot_product_attention : PyTorch choisit
    un noyau selon la carte et le type de nombres ; les noyaux fusionnés ne gardent pas la matrice
    (B, h, T, T) pour la rétropropagation."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, T, C) -> (B, T, C) ; ValueError si T > context_length ; dropout de l'attention en
        entraînement seulement."""
        B, T, C = x.shape
        if T > self.context_length:
            raise ValueError(f"séquence de {T} tokens > context_length = {self.context_length}")
        q, k, v = self.c_attn(x).split(C, dim=2)  # 3 × (B, T, C)
        q, k, v = (t.view(B, T, self.n_heads, self.head_dim).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
        )  # (B, h, T, hd)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.c_proj(y))


def fuse_attention_(model: nn.Module) -> int:
    """Passe chaque attention de S1-4 à la version fusionnée (mêmes paramètres). Renvoie le nombre."""
    n = 0
    for mod in model.modules():
        if type(mod) is CausalSelfAttention:
            mod.__class__ = FusedCausalSelfAttention
            n += 1
    return n


def make_model(p: ReproPreset, fused: bool = False) -> GPTModel:
    """GPTModel de S1-6 (init GPT-2, poids liés), dropout 0 comme pour un pré-entraînement court."""
    cfg = GPTConfig(
        vocab_size=50257,
        context_length=p.context_length,
        d_model=p.d_model,
        n_heads=p.n_heads,
        n_layers=p.n_layers,
        dropout=0.0,
    )
    m = GPTModel(cfg)
    if fused:
        fuse_attention_(m)
    return m


def param_groups(model: nn.Module, weight_decay: float) -> list[dict[str, Any]]:
    """Weight decay sur les tenseurs de dimension ≥ 2 (matrices, plongements) ; jamais sur les
    biais ni les LayerNorm. model.parameters() ne rend qu'une fois le poids partagé wte/lm_head."""
    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def make_optimizer(model: nn.Module, p: ReproPreset, device: str = "cpu") -> torch.optim.AdamW:
    """AdamW sur param_groups, lr = p.max_lr, betas (0,9 ; 0,95), eps 1e-8, fused seulement sur cuda."""
    return torch.optim.AdamW(
        param_groups(model, p.weight_decay),
        lr=p.max_lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=device == "cuda",
    )


def amp_dtype_for(device: str) -> torch.dtype | None:
    """Précision mixte : None sur CPU ; bf16 si la carte le calcule nativement (capacité ≥ 8,
    Ampere et après), sinon fp16 avec GradScaler."""
    if device != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


def _autocast(device: str, dtype: torch.dtype | None):
    """Contexte de précision mixte ; aucun effet quand dtype vaut None."""
    if dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type=device, dtype=dtype)


# ------------------------------------------------------------------------- la boucle


def _loss(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Entropie croisée moyenne des logits (B, T, V) contre les cibles (B, T)."""
    logits = model(x)  # (B, T, V)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))


@torch.no_grad()
def evaluate_tokens(
    model: nn.Module,
    tokens,
    p: ReproPreset,
    device: str = "cpu",
    micro_batch: int | None = None,
    amp: torch.dtype | None = None,
) -> float:
    """Perte moyenne sur les eval_batches × micro_batch premières séquences de validation (toujours
    les mêmes, quel que soit le micro-lot qui les traverse), en mode eval."""
    T = p.context_length
    n_seq = min(p.eval_batches * p.micro_batch, (len(tokens) - 1) // T)
    b = micro_batch or p.micro_batch
    was = model.training
    model.eval()
    total = 0.0
    try:
        for i in range(0, n_seq, b):
            k = min(b, n_seq - i)
            buf = torch.from_numpy(np.asarray(tokens[i * T : (i + k) * T + 1], dtype=np.int64))
            x, y = buf[:-1].view(k, T).to(device), buf[1:].view(k, T).to(device)
            with _autocast(device, amp):
                total += _loss(model, x, y).item() * k
    finally:
        model.train(was)
    return total / n_seq


def pretrain(
    p: ReproPreset,
    train_tokens,
    val_tokens,
    ckpt_path: str | Path,
    device: str = "cpu",
    micro_batch: int | None = None,
    deadline_s: float | None = None,
    clock: Callable[[], float] = time.monotonic,
    log: Callable[..., None] | None = None,
    fused: bool = False,
) -> dict[str, Any]:
    """Pré-entraînement façon Karpathy, avec reprise : accumulation de micro-lots, lr échauffé puis
    cosinus (lr_at de S2-1), norme du gradient rognée à 1,0, précision mixte sur GPU, évaluation
    tous les eval_every pas, point de contrôle atomique tous les ckpt_every pas et à l'arrêt.

    Comme train_resumable : clock() lue au départ puis avant chaque pas ; une exception remonte
    sans sauvegarde. Renvoie {"step", "history" {"train": [[pas, perte, lr, norme]],
    "val": [[pas, perte]]}, "stopped", "resumed_from", "model"}.
    """
    B = p.micro_batch if micro_batch is None else micro_batch
    T, accum = p.context_length, grad_accum_steps(p, micro_batch)
    amp = amp_dtype_for(device)
    torch.manual_seed(p.seed)
    model = make_model(p, fused=fused).to(device)
    opt = make_optimizer(model, p, device)
    scaler = torch.amp.GradScaler("cuda", enabled=amp == torch.float16)
    ckpt_path = Path(ckpt_path)
    step, hist = 0, {"train": [], "val": []}
    exists = ckpt_path.exists()
    if exists:
        info = load_checkpoint(ckpt_path, model, opt)
        step, hist = info["step"], info["extra"]["history"]
        if scaler.is_enabled() and "scaler" in info["extra"]:
            scaler.load_state_dict(info["extra"]["scaler"])
    resumed_from, saved_at = step, (step if exists else None)

    def save() -> None:
        extra: dict[str, Any] = {"history": hist, "preset": dataclasses.asdict(p)}
        if scaler.is_enabled():
            extra["scaler"] = scaler.state_dict()
        save_checkpoint(ckpt_path, model, opt, step, extra)

    t0 = clock() if deadline_s is not None else 0.0
    stopped = "fin"
    model.train()
    while step < p.max_steps:
        if deadline_s is not None and clock() - t0 >= deadline_s:
            stopped = "temps"
            break
        tic = time.perf_counter()
        lr = lr_at(step, p.max_lr, p.min_lr, p.warmup, p.max_steps)
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss_acc = torch.zeros((), device=device)
        for micro in range(accum):
            x, y = batch_at(train_tokens, step, micro, B, T, accum)
            with _autocast(device, amp):
                loss = _loss(model, x.to(device), y.to(device)) / accum  # moyenne sur le pas
            scaler.scale(loss).backward()  # les gradients s'additionnent d'un micro-lot à l'autre
            loss_acc += loss.detach()
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        step += 1
        loss_val = loss_acc.item()  # synchronise le GPU : le chrono est juste
        tps = accum * B * T / (time.perf_counter() - tic)
        hist["train"].append([step, loss_val, lr, float(norm)])
        val = None
        if step % p.eval_every == 0 or step == p.max_steps:
            val = evaluate_tokens(model, val_tokens, p, device, B, amp)
            hist["val"].append([step, val])
        if log:
            log(step, loss_val, lr, float(norm), val, tps)
        if step % p.ckpt_every == 0:
            save()
            saved_at = step
    if saved_at != step:
        save()
    return {
        "step": step,
        "history": hist,
        "stopped": stopped,
        "resumed_from": resumed_from,
        "model": model,
    }


# ------------------------------------------------------------------------- carnet


def colab_cells() -> list[tuple[str, str]]:
    """Le carnet du scénario S2 sur GPU distant : (type, source) par cellule."""
    files = (
        "environnement.json tests_gpu.txt s2_6_gpu.txt s2_5_gpu.txt s2_4_gpu.txt "
        "preparation.txt reproduction_gpu.txt openai_gpu.txt echantillons_gpu.txt"
    )
    cli = "!python python/s2/s2_6_distant.py"
    return [
        (
            "markdown",
            "# LLM from scratch — S2 sur un GPU distant (Colab ou Kaggle)\n\n"
            "Avant la première cellule, active un accélérateur GPU dans les réglages d'exécution "
            "du carnet. Ce carnet n'installe pas PyTorch : il garde celui du service, compilé pour "
            "CUDA. `uv sync` est volontairement absent : sur Linux, le verrou du dépôt installe "
            "PyTorch pour CPU.",
        ),
        ("code", "!nvidia-smi"),
        (
            "markdown",
            "## 1. Le dépôt, sans jeton\n\n"
            "Sur ton PC, dans le dépôt :\n\n"
            "    git archive --format=zip -o llm.zip HEAD\n\n"
            "Dépose `llm.zip` dans les fichiers du carnet. Aucun mot de passe ni jeton n'est "
            "nécessaire ; n'en colle jamais un dans une cellule.",
        ),
        (
            "code",
            'ZIP = "llm.zip"  # sur Kaggle : le chemin du fichier sous /kaggle/input/\n'
            "!unzip -q -o {ZIP} -d llm\n"
            "%cd llm",
        ),
        ("code", "!pip install -q tiktoken safetensors pytest pyarrow"),
        (
            "code",
            f"{cli} rapport | tee environnement.json\n"
            "!python scripts/telecharger_gpt2.py\n"
            "!python scripts/telecharger_sms.py",
        ),
        ("markdown", "## 2. Partie A : les tests GPU, puis les expériences de S2"),
        ("code", "!python -m pytest tests -m gpu -q 2>&1 | tail -5 | tee tests_gpu.txt"),
        ("code", "!python python/s2/s2_6_experiences.py --device cuda 2>&1 | tee s2_6_gpu.txt"),
        ("code", "!python python/s2/s2_5_experiences.py --device cuda 2>&1 | tee s2_5_gpu.txt"),
        (
            "code",
            "!python python/s2/s2_4_experiences.py --device cuda --blocs 12 2>&1 | tee s2_4_gpu.txt",
        ),
        (
            "markdown",
            "## 3. Partie B : reproduction réduite de GPT-2 124M, façon Karpathy\n\n"
            "GPT-2 124M pré-entraîné de zéro sur FineWeb-Edu : 1 500 pas de 2¹⁷ tokens "
            "(≈ 197 M tokens). La durée dépend de la carte : le script mesure les tokens par "
            "seconde et affiche le temps restant. Le point de contrôle, les tokens et le journal "
            "vont sur ton Google Drive (Colab) ou dans /kaggle/working (Kaggle) : si la session "
            "est coupée, ouvre une nouvelle session, refais les cellules 1, puis relance la "
            "cellule d'entraînement : elle reprend au dernier point de contrôle.",
        ),
        (
            "code",
            "import os\n"
            "\n"
            "try:  # Colab : le Drive survit à la session\n"
            "    from google.colab import drive\n"
            "\n"
            '    drive.mount("/content/drive")\n'
            '    DOSSIER = "/content/drive/MyDrive/llm_s2_6"\n'
            "except ImportError:  # Kaggle : garde la sortie de la session (Save Version)\n"
            '    DOSSIER = "/kaggle/working/llm_s2_6"\n'
            "os.makedirs(DOSSIER, exist_ok=True)\n"
            "print(DOSSIER)",
        ),
        (
            "code",
            "# télécharge 2,15 Go (vérifiés par SHA-256), puis écrit 200 M tokens ; déjà fait : rien\n"
            f"{cli} preparer --dossier {{DOSSIER}}/donnees --brut fineweb_brut "
            "2>&1 | tee -a preparation.txt",
        ),
        (
            "code",
            "# MANQUE DE MÉMOIRE : --micro-batch 4, puis 2 (même nombre de tokens par pas).\n"
            "# --budget-min : un peu moins que le temps qu'il te reste dans la session.\n"
            f"{cli} entrainer --device cuda --micro-batch 8 --budget-min 150 "
            "--donnees {DOSSIER}/donnees --ckpt {DOSSIER}/ckpt.pt "
            "--journal {DOSSIER}/journal.csv 2>&1 | tee -a reproduction_gpu.txt",
        ),
        (
            "code",
            "# le point de comparaison : GPT-2 124M d'OpenAI sur les mêmes tokens de validation\n"
            f"{cli} openai --device cuda --donnees {{DOSSIER}}/donnees 2>&1 | tee openai_gpu.txt\n"
            f"{cli} echantillons --device cuda --ckpt {{DOSSIER}}/ckpt.pt "
            "2>&1 | tee echantillons_gpu.txt\n"
            "!cp {DOSSIER}/journal.csv benchmarks/results/s2_6_reproduction_cuda.csv",
        ),
        (
            "markdown",
            "## 4. Rapatrier sans fuite\n\n"
            "Le zip n'est créé que si le scan répond « aucun secret ni chemin privé ». "
            "Télécharge ensuite `resultats_gpu.zip` et garde-le pour ta capture "
            "CAP-S2-USER-GPU.",
        ),
        (
            "code",
            f"{cli} scan {files} benchmarks/results/*cuda*.csv && "
            f"zip -q resultats_gpu.zip {files} benchmarks/results/*cuda*.csv",
        ),
    ]


def make_notebook(cells: list[tuple[str, str]]) -> dict[str, Any]:
    """Carnet au format nbformat 4.4 : sources en listes de lignes, sorties vides."""

    def cell(kind: str, src: str) -> dict[str, Any]:
        c: dict[str, Any] = {"cell_type": kind, "metadata": {}, "source": src.splitlines(True)}
        if kind == "code":
            c["execution_count"] = None
            c["outputs"] = []
        return c

    return {
        "nbformat": 4,
        "nbformat_minor": 4,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "cells": [cell(k, s) for k, s in cells],
    }


def write_notebook(path: str | Path, nb: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ secrets


SECRET_PATTERNS = {
    "github": re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{22,})"),
    "huggingface": re.compile(r"\bhf_[A-Za-z0-9]{30,}"),
    "cle_api": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
    "aws": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "chemin_prive": re.compile(r"/home/[^/\s]+/|/Users/[^/\s]+/|[A-Za-z]:\\Users\\[^\\\s]+"),
}


def scan_secrets(text: str) -> list[tuple[int, str]]:
    """[(numéro de ligne à partir de 1, type)] triés ; jamais la valeur trouvée elle-même."""
    found = set()
    for n, line in enumerate(text.splitlines(), start=1):
        for kind, pat in SECRET_PATTERNS.items():
            if pat.search(line):
                found.add((n, kind))
    return sorted(found)


# --------------------------------------------------------------------------- CLI


JOURNAL_HEADER = ["pas", "perte", "lr", "norme", "val", "tokens_par_s"]


def trim_journal(path: Path, first_step: int) -> None:
    """Garde les lignes des pas < first_step : les pas refaits après une coupure ne comptent qu'une
    fois. Crée le fichier (en-tête seul) s'il n'existe pas."""
    rows = [JOURNAL_HEADER]
    if path.exists():
        with path.open(encoding="utf-8", newline="") as f:
            rows += [r for r in list(csv.reader(f))[1:] if r and int(r[0]) < first_step]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)
    os.replace(tmp, path)


def _cmd_preparer(args) -> int:
    out = Path(args.dossier)
    meta_path = out / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (meta["n_val"], meta["n_train"]) == (args.val, args.tokens):
            print(f"déjà prêt : {meta}")
            return 0
    t0 = time.perf_counter()
    path = Path(args.parquet) if args.parquet else download_fineweb(args.brut)
    print(f"source : {path.name} ({path.stat().st_size:,} octets)")
    f = FINEWEB
    source = f"{f['repo']}@{f['revision'][:12]}/{f['file']}" if not args.parquet else path.name
    docs = encode_documents(iter_parquet_texts(path))
    meta = write_token_files(docs, out, args.val, args.tokens, source=source)
    print(f"écrit : val {meta['n_val']:,} tokens, train {meta['n_train']:,} tokens")
    print(f"durée : {time.perf_counter() - t0:.0f} s")
    return 0


def _cmd_entrainer(args) -> int:
    preset = REPRO_PRESETS[args.preset]
    device = pick_device(args.device)
    if device == "cuda":
        torch.set_float32_matmul_precision("high")  # TF32 pour les matmuls float32 restants
    data = Path(args.donnees)
    train, val = read_tokens(data / "train.bin"), read_tokens(data / "val.bin")
    B = args.micro_batch or preset.micro_batch
    accum = grad_accum_steps(preset, args.micro_batch)
    journal = (
        Path(args.journal)
        if args.journal
        else (ROOT / "benchmarks" / "results" / f"s2_6_reproduction_{device}.csv")
    )
    print(
        f"préréglage {args.preset} | device {device} | précision {amp_dtype_for(device)} | "
        f"micro-lot {B} × {preset.context_length} × {accum} = {preset.tokens_per_step:,} tokens "
        f"par pas | {preset.max_steps} pas | attention {args.attention}"
    )
    print(f"tokens : train {len(train):,} | val {len(val):,}")
    first = [True]

    def log(step, loss, lr, norm, val_loss, tps):
        if first[0]:
            first[0] = False
            trim_journal(journal, step)
        with journal.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [
                    step,
                    f"{loss:.4f}",
                    f"{lr:.3e}",
                    f"{norm:.4f}",
                    "" if val_loss is None else f"{val_loss:.4f}",
                    f"{tps:.0f}",
                ]
            )
        if step <= 5 or step % 10 == 0 or val_loss is not None:
            rest = (preset.max_steps - step) * preset.tokens_per_step / tps / 60
            extra = "" if val_loss is None else f" | val {val_loss:.4f}"
            print(
                f"pas {step:5d}/{preset.max_steps} | perte {loss:.4f} | lr {lr:.2e} | "
                f"norme {norm:.3f} | {tps:,.0f} tokens/s | reste ≈ {rest:.0f} min{extra}",
                flush=True,
            )

    res = pretrain(
        preset,
        train,
        val,
        args.ckpt,
        device=device,
        micro_batch=args.micro_batch,
        deadline_s=None if args.budget_min is None else args.budget_min * 60,
        log=log,
        fused=args.attention == "fusionnee",
    )
    if res["resumed_from"]:
        print(f"repris au pas {res['resumed_from']}")
    if res["stopped"] == "temps":
        print(f"budget de temps atteint au pas {res['step']} : point de contrôle sauvé.")
        print("Relance la même commande (même session ou suivante) pour continuer.")
    else:
        print(f"fin : pas {res['step']} / {preset.max_steps}")
    if res["history"]["val"]:
        s, v = res["history"]["val"][-1]
        print(f"dernière perte de validation : {v:.4f} au pas {s} (perplexité {math.exp(v):.1f})")
    return 0


def _cmd_openai(args) -> int:
    from s2.s2_3_weights import from_pretrained

    preset = REPRO_PRESETS[args.preset]
    device = pick_device(args.device)
    val = read_tokens(Path(args.donnees) / "val.bin")
    model = from_pretrained(device=device)
    loss = evaluate_tokens(model, val, preset, device, args.micro_batch, amp_dtype_for(device))
    n = min(preset.eval_batches * preset.micro_batch, (len(val) - 1) // preset.context_length)
    print(
        f"GPT-2 124M d'OpenAI (poids publiés), {n} séquences de validation de {preset.context_length}"
    )
    print(f"perte {loss:.4f} (perplexité {math.exp(loss):.1f})")
    return 0


def _cmd_echantillons(args) -> int:
    from s2.s2_2_decoding import generate

    preset = REPRO_PRESETS[args.preset]
    device = pick_device(args.device)
    model = make_model(preset).to(device)
    info = load_checkpoint(args.ckpt, model, None)
    model.eval()
    enc = tiktoken.get_encoding("gpt2")
    g = torch.Generator(device=device).manual_seed(42)
    print(f"point de contrôle : pas {info['step']} ; top-k 50, température 1, graine 42")
    for prompt in ("Hello, I'm a language model,", "The Earth orbits", "Photosynthesis is"):
        idx = torch.tensor([enc.encode(prompt)], device=device)  # (1, T)
        with torch.no_grad():
            out = generate(model, idx, args.tokens, preset.context_length, top_k=50, generator=g)
        print(repr(enc.decode(out[0].tolist())))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("rapport")
    p = sub.add_parser("carnet")
    p.add_argument("--sortie", default=str(NOTEBOOK))
    p.add_argument("--check", action="store_true", help="vérifie que le carnet est à jour")
    p = sub.add_parser("scan")
    p.add_argument("fichiers", nargs="+")
    p = sub.add_parser("preparer", help="FineWeb-Edu -> tokens GPT-2 uint16 (val puis train)")
    p.add_argument("--dossier", default=str(DATA_DIR), help="où écrire val.bin, train.bin")
    p.add_argument("--brut", default=str(DATA_DIR), help="où télécharger le fichier parquet")
    p.add_argument("--parquet", help="fichier parquet déjà présent (aucun téléchargement)")
    p.add_argument("--tokens", type=int, default=200_000_000, help="tokens d'entraînement")
    p.add_argument("--val", type=int, default=2**20, help="tokens de validation")
    p = sub.add_parser("entrainer", help="pré-entraînement avec reprise automatique")
    p.add_argument("--preset", choices=sorted(REPRO_PRESETS), default="gpt2-reduit")
    p.add_argument("--donnees", default=str(DATA_DIR))
    p.add_argument("--ckpt", default=str(DATA_DIR / "ckpt.pt"))
    p.add_argument("--device", default="auto")
    p.add_argument("--micro-batch", type=int)
    p.add_argument("--budget-min", type=float, help="arrêt propre après ce nombre de minutes")
    p.add_argument("--journal", help="CSV des pas (par défaut benchmarks/results/)")
    p.add_argument("--attention", choices=["fusionnee", "manuelle"], default="fusionnee")
    for name in ("openai", "echantillons"):
        p = sub.add_parser(name)
        p.add_argument("--preset", choices=sorted(REPRO_PRESETS), default="gpt2-reduit")
        p.add_argument("--device", default="auto")
        p.add_argument("--micro-batch", type=int)
        p.add_argument("--donnees", default=str(DATA_DIR))
        p.add_argument("--ckpt", default=str(DATA_DIR / "ckpt.pt"))
        p.add_argument("--tokens", type=int, default=40, help="tokens générés par exemple")
    args = ap.parse_args(argv)
    handlers = {
        "preparer": _cmd_preparer,
        "entrainer": _cmd_entrainer,
        "openai": _cmd_openai,
        "echantillons": _cmd_echantillons,
    }
    if args.cmd in handlers:
        return handlers[args.cmd](args)
    if args.cmd == "rapport":
        print(json.dumps(environment_report(), indent=1))
        return 0
    if args.cmd == "carnet":
        nb = make_notebook(colab_cells())
        text = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
        out = Path(args.sortie)
        if args.check:
            ok = out.exists() and out.read_text(encoding="utf-8") == text
            print(f"carnet {out.name} : {'à jour' if ok else 'PÉRIMÉ (relance sans --check)'}")
            return 0 if ok else 1
        write_notebook(out, nb)
        print(f"écrit : {out.name} ({len(nb['cells'])} cellules)")
        return 0
    total = 0
    for name in args.fichiers:
        text = Path(name).read_text(encoding="utf-8", errors="replace")
        for line, kind in scan_secrets(text):
            print(f"{name}:{line}: {kind}")
            total += 1
    print(
        "aucun secret ni chemin privé"
        if total == 0
        else f"{total} alerte(s) : à masquer avant publication"
    )
    return 0 if total == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
