"""S2-5 Fine-tuning d'instructions : apprendre à GPT-2 à suivre une consigne courte.

    (consigne, entrée, réponse)
      -> « Instruction: …\\nInput: …\\nResponse: réponse<|endoftext|> »    texte
      -> ids (n,) dont les n_prompt premiers forment le prompt              tokens
      -> x = ids[:-1], y = ids[1:]  (B, T), y = -100 sur le prompt et le remplissage
      -> entropie croisée moyennée sur les seules positions gardées         scalaire

GPT-2 pré-entraîné sait continuer un texte, pas obéir. On lui montre des exemples tous écrits au
même format, et on ne le note que sur ce qu'il doit produire : la réponse et le token de fin de
texte. Les cibles du prompt et du remplissage valent ignore_index (-100) : elles n'entrent ni dans
la moyenne ni dans le gradient. À l'inférence, on donne le prompt seul et on génère jusqu'au
token de fin de texte.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence

import torch
from torch import nn

EOS = 50256  # <|endoftext|> de GPT-2 : fin de la réponse, et remplissage des lots
IGNORE = -100  # valeur par défaut de ignore_index dans PyTorch

Batch = tuple[torch.Tensor, torch.Tensor]
Example = tuple[list[int], int]  # (ids, longueur du prompt en tokens)


# ----------------------------------------------------------------------------- format


def format_prompt(instruction: str, inp: str) -> str:
    """Le prompt seul ; la ligne « Input: » disparaît quand il n'y a pas d'entrée."""
    if inp:
        return f"Instruction: {instruction}\nInput: {inp}\nResponse:"
    return f"Instruction: {instruction}\nResponse:"


def encode_example(
    encode: Callable[[str], list[int]],
    instruction: str,
    inp: str,
    response: str,
    eos: int = EOS,
) -> Example:
    """(ids du prompt + ids de « ␣réponse » + [eos], nombre de tokens du prompt).

    La réponse est précédée d'une espace, comme un mot qui suit « Response: » dans un texte.
    On encode prompt et réponse séparément : la frontière entre les deux tombe ainsi sur un
    token connu, n_prompt, sans avoir à la retrouver dans l'encodage du texte entier.
    """
    prompt = encode(format_prompt(instruction, inp))
    return prompt + encode(" " + response) + [eos], len(prompt)


# ------------------------------------------------------------------------------- lots


def collate(
    examples: Sequence[Example],
    pad_id: int = EOS,
    ignore_index: int = IGNORE,
    mask_prompt: bool = True,
    max_len: int | None = None,
) -> Batch:
    """Lot (x, y) de forme (B, T), T = plus long exemple moins 1, borné par max_len.

    x[b] = ids[:-1] complété par pad_id ; y[b] = ids[1:] complété par ignore_index.
    y[b, t] est le token qui suit x[b, :t+1]. Il appartient au prompt quand t + 1 < n_prompt :
    avec mask_prompt, les n_prompt - 1 premières cibles valent donc ignore_index. La première
    fin de texte (celle de la réponse) reste une cible : c'est elle qui apprend au modèle à
    s'arrêter. Les suivantes ne sont que du remplissage.
    """
    if not examples:
        raise ValueError("lot vide")
    for ids, n_prompt in examples:
        if len(ids) < 2 or not 1 <= n_prompt < len(ids):
            raise ValueError(f"exemple invalide : {len(ids)} tokens, prompt de {n_prompt}")
    T = max(len(ids) for ids, _ in examples) - 1
    if max_len is not None:
        T = min(T, max_len)
    B = len(examples)
    x = torch.full((B, T), pad_id, dtype=torch.long)  # (B, T)
    y = torch.full((B, T), ignore_index, dtype=torch.long)  # (B, T)
    for b, (ids, n_prompt) in enumerate(examples):
        inp, tgt = ids[:-1][:T], ids[1:][:T]  # décalage d'un token, puis troncature
        x[b, : len(inp)] = torch.tensor(inp, dtype=torch.long)
        y[b, : len(tgt)] = torch.tensor(tgt, dtype=torch.long)
        if mask_prompt:
            y[b, : n_prompt - 1] = ignore_index
    return x, y


# ---------------------------------------------------------------------------- perte


def cross_entropy(
    logits: torch.Tensor, targets: torch.Tensor, ignore_index: int = IGNORE
) -> torch.Tensor:
    """Entropie croisée moyenne sur les positions où targets != ignore_index.

    logits (..., V), targets (...) entiers -> scalaire. Même calcul qu'en S2-1 (log-sum-exp
    stabilisé), restreint aux N positions gardées : la moyenne divise par N, pas par B·T, et
    les positions ignorées reçoivent un gradient exactement nul. N = 0 est une erreur : une
    moyenne vide vaudrait NaN et empoisonnerait les poids sans bruit.
    """
    z = logits.reshape(-1, logits.shape[-1])  # (B·T, V)
    t = targets.reshape(-1)  # (B·T,)
    keep = t != ignore_index  # (B·T,) booléens
    if not bool(keep.any()):
        raise ValueError("aucune cible gardée : toutes valent ignore_index")
    z, t = z[keep], t[keep]  # (N, V), (N,)
    m = z.max(dim=-1, keepdim=True).values.detach()  # (N, 1)
    lse = m.squeeze(-1) + torch.log(torch.exp(z - m).sum(dim=-1))  # (N,)
    picked = z.gather(-1, t.unsqueeze(-1)).squeeze(-1)  # (N,)
    return (lse - picked).mean()


@torch.no_grad()
def evaluate_loss(model: nn.Module, batches: Iterable[Batch], ignore_index: int = IGNORE) -> float:
    """Perte moyenne par token gardé sur tous les lots (pas moyenne des moyennes de lots).

    Deux lots de 3 et 300 cibles ne pèsent pas pareil : on additionne perte × N puis on divise
    par le total des N. Le mode d'origine du modèle est rétabli.
    """
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    total, n = 0.0, 0
    try:
        for x, y in batches:
            k = int((y != ignore_index).sum())
            if k == 0:
                continue
            loss = cross_entropy(model(x.to(device)), y.to(device), ignore_index)
            total += loss.item() * k
            n += k
    finally:
        model.train(was_training)
    if n == 0:
        raise ValueError("aucune cible gardée dans ces lots")
    return total / n


# ------------------------------------------------------------------------ entraînement


def train_instructions(
    model: nn.Module,
    batches: Sequence[Batch],
    epochs: int,
    lr: float,
    weight_decay: float = 0.0,
    val_batches: Sequence[Batch] | None = None,
    ignore_index: int = IGNORE,
    log: Callable[[str], None] | None = None,
) -> list[dict]:
    """AdamW sur les paramètres entraînables, `epochs` passes sur `batches`.

    Renvoie [{"epoch", "train_loss" (moyenne des pertes des lots), "val_loss" (si val_batches)}].
    Le modèle est laissé en mode eval.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    device = next(model.parameters()).device
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for x, y in batches:
            x, y = x.to(device), y.to(device)
            loss = cross_entropy(model(x), y, ignore_index)  # scalaire
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item()
        entry = {"epoch": epoch, "train_loss": total / len(batches)}
        if val_batches is not None:
            entry["val_loss"] = evaluate_loss(model, val_batches, ignore_index)
        history.append(entry)
        if log:
            val = f" | perte val {entry['val_loss']:.4f}" if "val_loss" in entry else ""
            log(f"époque {epoch:2d} | perte train {entry['train_loss']:.4f}{val}")
    model.eval()
    return history


# --------------------------------------------------------------------------- génération


@torch.no_grad()
def generate_ids(
    model: nn.Module, prompt_ids: Sequence[int], max_new_tokens: int, eos: int = EOS
) -> list[int]:
    """Décodage glouton (argmax) : au plus max_new_tokens tokens, arrêt à eos (non renvoyé).

    Si le modèle a un cfg.context_length, on ne lui montre que les derniers tokens qui tiennent
    dans son contexte. Le mode d'origine du modèle est rétabli.
    """
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    ctx = getattr(getattr(model, "cfg", None), "context_length", None)
    ids, out = list(prompt_ids), []
    try:
        for _ in range(max_new_tokens):
            window = ids[-ctx:] if ctx else ids
            logits = model(torch.tensor([window], dtype=torch.long, device=device))  # (1, T, V)
            nxt = int(logits[0, -1].argmax())
            if nxt == eos:
                break
            ids.append(nxt)
            out.append(nxt)
    finally:
        model.train(was_training)
    return out


def exact_match(pred: str, ref: str) -> bool:
    """Égalité exacte après retrait des espaces en bordure ; la casse et la ponctuation comptent."""
    return pred.strip() == ref.strip()


def respond(
    model: nn.Module,
    encode: Callable[[str], list[int]],
    decode: Callable[[list[int]], str],
    instruction: str,
    inp: str,
    max_new_tokens: int = 32,
    eos: int = EOS,
) -> str:
    """Réponse texte du modèle à une consigne, espaces de bordure retirées."""
    prompt_ids = encode(format_prompt(instruction, inp))
    return decode(generate_ids(model, prompt_ids, max_new_tokens, eos)).strip()
