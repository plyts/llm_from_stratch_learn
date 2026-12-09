"""S2-4 Fine-tuning de classification : GPT-2 lit un SMS et répond « ham » (0) ou « spam » (1).

Trois changements suffisent pour faire d'un modèle de langue un classifieur :
  1. la tête : lm_head (V logits, un par token du vocabulaire) devient une couche (2, C) + biais ;
  2. la lecture : on prend les 2 logits au DERNIER TOKEN RÉEL de chaque message, le seul qui a
     vu tout le message (masque causal) ; le lot est complété à droite, donc ce n'est pas -1 ;
  3. le gel : on n'entraîne que les derniers blocs, ln_f et la tête ; le reste garde ce qu'il
     a appris en pré-entraînement.

    from s2.s2_4_classify import read_sms, dedupe, stratified_split, make_batches, ...
"""

from __future__ import annotations

import random
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from s2.s2_1_pretrain import cross_entropy  # noqa: E402

LABELS = ("ham", "spam")  # indice = étiquette
PAD_ID = 50256  # <|endoftext|> de GPT-2, utilisé comme remplissage
DATA_PATH = ROOT / "data" / "sms" / "SMSSpamCollection"

Row = tuple[int, str]  # (étiquette, texte)
Batch = tuple[torch.Tensor, torch.Tensor, torch.Tensor]  # ids (B, T), lengths (B,), labels (B,)


# --------------------------------------------------------------------------- données


def read_sms(path: str | Path = DATA_PATH) -> list[Row]:
    """Une ligne = « étiquette<TAB>texte ». Le texte est gardé tel quel (espaces, tabulations)."""
    rows = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        label, sep, text = line.partition("\t")
        if not sep or label not in LABELS:
            raise ValueError(f"ligne {n} illisible : {line[:40]!r}")
        rows.append((LABELS.index(label), text))
    return rows


def dedupe(rows: Sequence[Row]) -> list[Row]:
    """Garde la première occurrence de chaque texte. Un texte vu avec deux étiquettes est retiré :
    on ne sait pas laquelle croire. Sans cette étape, un même SMS peut tomber à la fois dans
    l'entraînement et dans le test : le test mesure alors la mémoire, pas la généralisation."""
    labels: dict[str, set[int]] = {}
    for y, t in rows:
        labels.setdefault(t, set()).add(y)
    seen, out = set(), []
    for y, t in rows:
        if t not in seen and len(labels[t]) == 1:
            seen.add(t)
            out.append((y, t))
    return out


def stratified_split(
    rows: Sequence[Row], fracs: tuple[float, float, float] = (0.7, 0.1, 0.2), seed: int = 0
) -> tuple[list[Row], list[Row], list[Row]]:
    """Découpe chaque classe séparément (mêmes proportions de spam partout).

    Pour une classe de n exemples mélangés : train = [0, round(n·f0)), val = [.., round(n·(f0+f1))),
    test = le reste. L'entrée n'est pas modifiée.
    """
    if abs(sum(fracs) - 1.0) > 1e-9:
        raise ValueError(f"les fractions doivent faire 1, pas {sum(fracs)}")
    rng = random.Random(seed)
    parts: tuple[list[Row], list[Row], list[Row]] = ([], [], [])
    for label in sorted({y for y, _ in rows}):
        cls = [r for r in rows if r[0] == label]
        rng.shuffle(cls)
        a = round(len(cls) * fracs[0])
        b = round(len(cls) * (fracs[0] + fracs[1]))
        parts[0].extend(cls[:a])
        parts[1].extend(cls[a:b])
        parts[2].extend(cls[b:])
    for p in parts:
        rng.shuffle(p)
    return parts


def balance(rows: Sequence[Row], seed: int = 0) -> list[Row]:
    """Sous-échantillonne chaque classe à la taille de la plus petite, puis mélange."""
    rng = random.Random(seed)
    by: dict[int, list[Row]] = {}
    for r in rows:
        by.setdefault(r[0], []).append(r)
    k = min(len(v) for v in by.values())
    out = [r for label in sorted(by) for r in rng.sample(by[label], k)]
    rng.shuffle(out)
    return out


def encode_batch(
    texts: Sequence[str], encode: Callable[[str], list[int]], max_len: int, pad_id: int = PAD_ID
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tokenise, tronque à max_len (on garde le début), complète à droite par pad_id.

    Renvoie ids (B, T) avec T = la plus longue séquence du lot (≤ max_len) et lengths (B,).
    """
    seqs = [encode(t)[:max_len] for t in texts]
    if any(len(s) == 0 for s in seqs):
        raise ValueError("message vide : pas de dernier token à lire")
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)  # (B, T)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    lengths = torch.tensor([len(s) for s in seqs], dtype=torch.long)  # (B,)
    return ids, lengths


def make_batches(
    rows: Sequence[Row],
    encode: Callable[[str], list[int]],
    batch_size: int,
    max_len: int,
    pad_id: int = PAD_ID,
    shuffle: bool = False,
    seed: int = 0,
) -> list[Batch]:
    """Lots (ids (B, T), lengths (B,), labels (B,)) ; chaque lot a son propre T."""
    rows = list(rows)
    if shuffle:
        random.Random(seed).shuffle(rows)
    out = []
    for i in range(0, len(rows), batch_size):
        chunk = rows[i : i + batch_size]
        ids, lengths = encode_batch([t for _, t in chunk], encode, max_len, pad_id)
        out.append((ids, lengths, torch.tensor([y for y, _ in chunk], dtype=torch.long)))
    return out


# --------------------------------------------------------------------------- modèle


def add_classifier_head(model: nn.Module, n_classes: int = 2) -> nn.Linear:
    """Remplace lm_head (V, C) par une tête (n_classes, C) + biais. wte n'est pas touché : la
    liaison wte/lm_head disparaît avec l'ancienne tête."""
    C = model.wte.weight.shape[1]
    head = nn.Linear(C, n_classes, bias=True).to(model.wte.weight.device)
    nn.init.normal_(head.weight, mean=0.0, std=0.02)
    nn.init.zeros_(head.bias)
    model.lm_head = head
    return head


def freeze_for_classification(model: nn.Module, n_trainable_blocks: int = 1) -> int:
    """Gèle tout, puis rend entraînables les n derniers blocs, ln_f et la tête.

    Renvoie le nombre de paramètres entraînables. n = 0 : ln_f et la tête seulement.
    """
    for p in model.parameters():
        p.requires_grad_(False)
    blocks = list(model.h)[len(model.h) - n_trainable_blocks :] if n_trainable_blocks > 0 else []
    for mod in [*blocks, model.ln_f, model.lm_head]:
        for p in mod.parameters():
            p.requires_grad_(True)
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def class_logits(model: nn.Module, ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Logits de classe au dernier token réel. ids (B, T), lengths (B,) -> (B, K).

    Grâce au masque causal, la position t ne voit que 0..t : le remplissage à droite ne change
    rien aux positions réelles. La position lengths-1 a vu tout le message ; la position -1 est
    un token de remplissage dès que le message est plus court que le lot.
    """
    B, T = ids.shape
    if int(lengths.min()) < 1 or int(lengths.max()) > T:
        raise ValueError(f"longueurs hors de [1, {T}] : {lengths.tolist()}")
    logits = model(ids)  # (B, T, K)
    rows = torch.arange(B, device=ids.device)  # (B,)
    return logits[rows, lengths.to(ids.device) - 1]  # (B, K)


# --------------------------------------------------------------------------- mesures


def confusion_matrix(preds: torch.Tensor, labels: torch.Tensor, n_classes: int = 2) -> torch.Tensor:
    """cm[vérité, prédiction] : nombre d'exemples. (K, K) entiers."""
    idx = labels.long().cpu() * n_classes + preds.long().cpu()  # (N,) case aplatie
    return torch.bincount(idx, minlength=n_classes * n_classes).view(n_classes, n_classes)


def scores(cm: torch.Tensor, positive: int = 1) -> dict[str, float]:
    """Exactitude, précision, rappel et F1 de la classe `positive` ; 0/0 compte pour 0."""
    total = int(cm.sum())
    tp = int(cm[positive, positive])
    pred_pos = int(cm[:, positive].sum())  # tout ce qu'on a déclaré positif
    true_pos = int(cm[positive].sum())  # tous les vrais positifs
    precision = tp / pred_pos if pred_pos else 0.0
    recall = tp / true_pos if true_pos else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = int(cm.diag().sum()) / total if total else 0.0
    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1}


@torch.no_grad()
def evaluate_classifier(model: nn.Module, batches: Sequence[Batch]) -> dict:
    """Perte moyenne PAR EXEMPLE (pas par lot), scores et matrice de confusion ; mode rétabli."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    loss_sum, n, preds, labels = 0.0, 0, [], []
    try:
        for ids, lengths, y in batches:
            ids, lengths, y = ids.to(device), lengths.to(device), y.to(device)
            z = class_logits(model, ids, lengths)  # (B, K)
            loss_sum += float(cross_entropy(z, y)) * len(y)  # moyenne du lot × taille du lot
            n += len(y)
            preds.append(z.argmax(-1).cpu())
            labels.append(y.cpu())
    finally:
        model.train(was_training)
    cm = confusion_matrix(torch.cat(preds), torch.cat(labels), n_classes=z.shape[-1])
    return {"loss": loss_sum / n, **scores(cm), "confusion": cm}


def train_classifier(
    model: nn.Module,
    train_batches: Sequence[Batch],
    val_batches: Sequence[Batch],
    epochs: int,
    lr: float,
    weight_decay: float = 0.0,
    log: Callable[[str], None] | None = None,
) -> list[dict]:
    """AdamW sur les seuls paramètres entraînables ; une évaluation à la fin de chaque époque.

    Renvoie [{"epoch", "train_loss" (moyenne des lots de l'époque), "val" (evaluate_classifier)}].
    Le modèle est laissé en mode eval.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    device = next(model.parameters()).device
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for ids, lengths, y in train_batches:
            ids, lengths, y = ids.to(device), lengths.to(device), y.to(device)
            loss = cross_entropy(class_logits(model, ids, lengths), y)  # scalaire
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item()
        val = evaluate_classifier(model, val_batches)
        history.append({"epoch": epoch, "train_loss": total / len(train_batches), "val": val})
        if log:
            log(
                f"époque {epoch:2d} | perte train {total / len(train_batches):.4f} | "
                f"val : perte {val['loss']:.4f}, exactitude {val['accuracy']:.4f}, F1 {val['f1']:.4f}"
            )
    model.eval()
    return history


@torch.no_grad()
def predict(
    model: nn.Module, encode: Callable[[str], list[int]], text: str, max_len: int
) -> tuple[int, float]:
    """(étiquette prédite, probabilité de « spam ») pour un message."""
    was_training = model.training
    model.eval()
    try:
        device = next(model.parameters()).device
        ids, lengths = encode_batch([text], encode, max_len)
        probs = torch.softmax(class_logits(model, ids.to(device), lengths.to(device))[0], -1)
    finally:
        model.train(was_training)
    return int(probs.argmax()), float(probs[1])
