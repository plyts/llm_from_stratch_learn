"""S2-1 Pré-entraînement d'un petit GPT sur le corpus figé du dépôt (data/corpus/).

Le même script tourne sur CPU (l'IA, dans le cloud) et sur le GPU de l'élève :

    uv run python python/s2/s2_1_train.py --preset cpu                   # ~10 min sur 4 vCPU
    uv run python python/s2/s2_1_train.py --preset cpu --device cuda     # même modèle, sur GPU
    uv run python python/s2/s2_1_train.py --preset gpu --device cuda     # modèle plus large

Sorties : historique CSV dans benchmarks/results/, échantillons avant/après sur la sortie standard,
point de contrôle dans build/checkpoints/ (ignoré par git).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import platform
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import tiktoken  # noqa: E402
import torch  # noqa: E402
from s1.s1_2_data import create_dataloader  # noqa: E402
from s1.s1_6_gpt import GPTConfig, GPTModel, generate_greedy  # noqa: E402

from s2 import s2_1_pretrain as pt  # noqa: E402

CORPUS = ROOT / "data" / "corpus"
EOT = 50256  # <|endoftext|> : sépare les deux fichiers du corpus


@dataclass
class Preset:
    d_model: int
    n_layers: int
    n_heads: int
    context_length: int
    batch_size: int
    steps: int
    eval_every: int
    eval_batches: int
    max_lr: float = 1e-3
    min_lr: float = 1e-4
    warmup: int = 30
    weight_decay: float = 0.1
    dropout: float = 0.1


PRESETS = {
    # ~11,5 M paramètres (dont 9,6 M pour wte) ; 630 pas × 1 024 tokens ≈ 10 époques du train
    "cpu": Preset(192, 4, 4, 128, 8, steps=630, eval_every=25, eval_batches=10),
    # ~30 M paramètres ; non exécuté par l'IA (pas de GPU) : à lancer par l'élève
    "gpu": Preset(384, 6, 6, 256, 16, steps=400, eval_every=20, eval_batches=10),
    # quelques secondes : vérifie que le script tourne de bout en bout (utilisé par les tests)
    "fumee": Preset(32, 1, 2, 32, 2, steps=3, eval_every=2, eval_batches=1, warmup=1),
}

PROMPTS = ["La perte d'entraînement", "def forward(self, x):"]


def check_corpus() -> None:
    for line in (CORPUS / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if hashlib.sha256((CORPUS / name).read_bytes()).hexdigest() != digest:
            raise SystemExit(f"data/corpus/{name} ne correspond plus à SHA256SUMS : corpus modifié")


def split_corpus(train_ratio: float = 0.9) -> tuple[torch.Tensor, torch.Tensor]:
    """Chaque fichier (texte, code) est coupé à 90 % par position ; train et val ont les deux genres."""
    check_corpus()
    enc = tiktoken.get_encoding("gpt2")
    train, val = [], []
    for name in ("texte.txt", "code.txt"):
        # disallowed_special=() : la chaîne « <|endoftext|> » écrite dans le code reste du texte
        ids = enc.encode((CORPUS / name).read_text(encoding="utf-8"), disallowed_special=())
        cut = int(train_ratio * len(ids))
        train += ids[:cut] + [EOT]
        val += ids[cut:] + [EOT]
    return torch.tensor(train), torch.tensor(val)


def samples(model: GPTModel, enc, device: torch.device, n_tokens: int = 24) -> list[str]:
    model.eval()
    out = []
    for p in PROMPTS:
        idx = torch.tensor([enc.encode(p)], device=device)
        ids = generate_greedy(model, idx, n_tokens, model.cfg.context_length)[0].tolist()
        out.append(enc.decode(ids))
    return out


def run(
    preset_name: str, device_name: str, csv_path: Path | None, ckpt: Path | None, seed: int = 0
):
    p = PRESETS[preset_name]
    device = pt.pick_device(device_name)
    torch.manual_seed(seed)
    enc = tiktoken.get_encoding("gpt2")
    train_ids, val_ids = split_corpus()
    T = p.context_length
    train_dl = create_dataloader(train_ids, p.batch_size, T, stride=T, shuffle=True, seed=seed)
    val_dl = create_dataloader(val_ids, p.batch_size, T, stride=T, shuffle=False, drop_last=False)
    cfg = GPTConfig(
        vocab_size=50257,
        context_length=T,
        d_model=p.d_model,
        n_heads=p.n_heads,
        n_layers=p.n_layers,
        dropout=p.dropout,
    )
    model = GPTModel(cfg).to(device)
    n_params = sum(t.numel() for t in model.parameters())
    print(
        f"device {device} | {platform.processor() or platform.machine()} | torch {torch.__version__}"
    )
    print(f"preset {preset_name} : {asdict(p)}")
    print(f"paramètres : {n_params:,} | tokens train {len(train_ids):,} | val {len(val_ids):,}")
    print(f"batches par époque : train {len(train_dl)} | val {len(val_dl)}")
    print("\néchantillons AVANT entraînement (glouton) :")
    for s in samples(model, enc, device):
        print("  " + repr(s))

    opt = torch.optim.AdamW(model.parameters(), lr=p.max_lr, weight_decay=p.weight_decay)
    sched = dict(max_lr=p.max_lr, min_lr=p.min_lr, warmup=p.warmup, total=p.steps)
    t0 = time.perf_counter()
    rows = []

    def log(row):
        row = dict(row, seconds=round(time.perf_counter() - t0, 2))
        rows.append(row)
        print(
            f"pas {row['step']:4d} | tokens {row['tokens_seen']:8d} | lr {row['lr']:.2e} | "
            f"train {row['train_loss']:.3f} | val {row['val_loss']:.3f} | {row['seconds']:.0f} s"
        )

    pt.train(
        model, opt, train_dl, val_dl, p.steps, p.eval_every, p.eval_batches, sched=sched, log=log
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    tokens = rows[-1]["tokens_seen"]
    print(
        f"\n{p.steps} pas, {tokens:,} tokens en {dt:.1f} s (évaluations comprises) : {tokens / dt:,.0f} tokens/s"
    )
    if device.type == "cuda":
        print(f"mémoire GPU max allouée : {torch.cuda.max_memory_allocated() / 2**20:,.0f} Mio")
    last = rows[-1]
    print(
        f"perplexité finale : train {pt.perplexity(last['train_loss']):.1f} | val {pt.perplexity(last['val_loss']):.1f}"
    )
    print("\néchantillons APRÈS entraînement (glouton) :")
    for s in samples(model, enc, device):
        print("  " + repr(s))
    if csv_path is not None:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]) + ["device"])
            w.writeheader()
            for r in rows:
                w.writerow(dict(r, device=str(device)))
        print(
            f"historique : {csv_path.relative_to(ROOT) if csv_path.is_relative_to(ROOT) else csv_path}"
        )
    if ckpt is not None:
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        pt.save_checkpoint(ckpt, model, opt, p.steps)
        print(f"point de contrôle : {ckpt.name}")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--preset", choices=sorted(PRESETS), default="cpu")
    ap.add_argument("--device", default="auto", help="auto, cpu ou cuda")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    tag = f"{args.preset}_{pt.pick_device(args.device).type}"
    csv_path = ROOT / "benchmarks" / "results" / f"s2_1_pretrain_{tag}.csv"
    ckpt = ROOT / "build" / "checkpoints" / f"s2_1_{tag}.pt"
    run(args.preset, args.device, csv_path, ckpt, args.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
