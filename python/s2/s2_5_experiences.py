"""S2-5 Expériences : GPT-2 124M apprend à suivre huit consignes courtes (jeu synthétique).

    uv run python python/s2/s2_5_experiences.py                  # tout, sur CPU (~20 min)
    uv run python python/s2/s2_5_experiences.py --device cuda    # sur ta RTX 3050
    uv run python python/s2/s2_5_experiences.py --epochs 5       # plus d'époques

Demande les poids (scripts/telecharger_gpt2.py). Le jeu est généré par s2_5_taches (graine 0).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import platform
import random
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import tiktoken  # noqa: E402

from s2 import s2_5_instructions as c  # noqa: E402
from s2.s2_3_weights import from_pretrained  # noqa: E402
from s2.s2_5_taches import TASKS, make_dataset  # noqa: E402

BATCH, EVAL_BATCH = 8, 32
LR, WD, EPOCHS = 1e-4, 0.1, 3
PARAPHRASES = {  # mêmes entrées que le test, consigne reformulée (jamais vue telle quelle)
    "upper": "Rewrite this text using only capital letters.",
    "last": "Which word comes at the end?",
}


def title(s: str) -> None:
    print(f"\n=== {s} ===", flush=True)


def encode_all(tok, items):
    return [
        c.encode_example(tok.encode, e["instruction"], e["input"], e["response"]) for e in items
    ]


def batches_of(examples, size, mask_prompt=True):
    return [
        c.collate(examples[i : i + size], mask_prompt=mask_prompt)
        for i in range(0, len(examples), size)
    ]


def score(model, tok, items, max_new, first_line=False, show=0):
    """{tâche: taux de correspondance exacte} et quelques sorties ; first_line = lecture indulgente."""
    hits: dict[str, list[bool]] = {}
    shown = []
    for e in items:
        out = c.respond(model, tok.encode, tok.decode, e["instruction"], e["input"], max_new)
        pred = out.split("\n")[0] if first_line else out
        hits.setdefault(e["task"], []).append(c.exact_match(pred, e["response"]))
        if len(shown) < show and e["task"] not in {s[0] for s in shown}:
            shown.append((e["task"], e["input"], e["response"], out))
    rates = {k: sum(v) / len(v) for k, v in hits.items()}
    rates["global"] = sum(sum(v) for v in hits.values()) / sum(len(v) for v in hits.values())
    return rates, shown


def fmt_rates(rates: dict, order) -> str:
    return " | ".join(f"{k} {rates[k]:.2f}" for k in order if k in rates)


def show_outputs(shown) -> None:
    for task, inp, ref, out in shown:
        print(f"  [{task}] entrée {inp!r} | attendu {ref!r} | sortie {out[:70]!r}")


def train(device, train_ex, val_b, epochs, mask_prompt, seed=0):
    torch.manual_seed(seed)
    m = from_pretrained(device=device)
    order = list(range(len(train_ex)))
    random.Random(seed).shuffle(order)  # un seul ordre, le même pour les deux variantes
    tb = batches_of([train_ex[i] for i in order], BATCH, mask_prompt)
    t = time.perf_counter()
    hist = c.train_instructions(
        m, tb, epochs=epochs, lr=LR, weight_decay=WD, val_batches=val_b, log=print
    )
    return m, hist, time.perf_counter() - t, tb


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    args = ap.parse_args()
    dev = args.device
    torch.manual_seed(0)
    tok = tiktoken.get_encoding("gpt2")
    data = make_dataset(seed=0)
    order = list(TASKS) + ["global"]

    title("1. Le jeu synthétique")
    print({k: len(v) for k, v in data.items()})
    seen = set()
    for e in data["train"]:
        if e["task"] not in seen:
            seen.add(e["task"])
            print(f"  [{e['task']}] {e['instruction']!r} | {e['input']!r} -> {e['response']!r}")
    train_ex = encode_all(tok, data["train"])
    tot = [len(ids) for ids, _ in train_ex]
    prm = [n for _, n in train_ex]
    rsp = [len(ids) - n for ids, n in train_ex]  # réponse + fin de texte
    print(
        f"tokens par exemple : médiane {statistics.median(tot)}, max {max(tot)} | prompt : médiane "
        f"{statistics.median(prm)} | réponse + fin : médiane {statistics.median(rsp)}, max {max(rsp)}"
    )
    all_items = data["train"] + data["val"] + data["test"] + data["held_out"]
    max_new = max(len(tok.encode(" " + e["response"])) for e in all_items) + 1
    print(f"max_new_tokens à la génération : {max_new} (plus longue réponse + 1)")
    for mask in (True, False):
        b = batches_of(train_ex, BATCH, mask)
        kept = sum(int((y != -100).sum()) for _, y in b)
        total = sum(y.numel() for _, y in b)
        print(
            f"lots d'entraînement, masque du prompt {'oui' if mask else 'non'} : {kept} cibles "
            f"gardées sur {total} positions ({kept / total:.1%})"
        )
    val_b = batches_of(encode_all(tok, data["val"]), EVAL_BATCH, True)

    title("2. GPT-2 de base, sans fine-tuning")
    base = from_pretrained(device=dev)
    print(f"perte val (réponse seule) : {c.evaluate_loss(base, val_b):.4f}")
    r, shown = score(base, tok, data["test"], max_new, show=3)
    print("exact :", fmt_rates(r, order))
    r1, _ = score(base, tok, data["test"], max_new, first_line=True)
    print("exact sur la 1re ligne :", fmt_rates(r1, order))
    show_outputs(shown)
    rh, _ = score(base, tok, data["held_out"], max_new, first_line=True)
    print(f"consigne jamais vue (first), 1re ligne : {rh['global']:.2f}")
    del base

    results = {}
    for name, mask in (("masque", True), ("sans_masque", False)):
        title(
            f"{'3' if mask else '5'}. Fine-tuning complet, "
            f"{'prompt masqué (-100)' if mask else 'SANS masque : le prompt compte dans la perte'}"
        )
        m, hist, secs, tb = train(dev, train_ex, val_b, args.epochs, mask)
        n_par = sum(p.numel() for p in m.parameters())
        print(
            f"{len(tb)} lots de {BATCH} par époque, {args.epochs} époques, {n_par:,} paramètres "
            f"entraînés, {secs:.0f} s"
        )
        r, shown = score(m, tok, data["test"], max_new, show=8)
        print("test, exact :", fmt_rates(r, order))
        show_outputs(shown)
        rh, sh = score(m, tok, data["held_out"], max_new, show=1)
        print(f"consigne jamais vue (first) : {rh['global']:.2f}")
        show_outputs(sh)
        for e in data["held_out"][:5]:
            out = c.respond(m, tok.encode, tok.decode, e["instruction"], e["input"], max_new)
            print(f"  first | {e['input']!r} -> {out!r}")
        results[name] = (r, rh, m)
        if mask:
            title("4. Consignes reformulées (mêmes entrées que le test)")
            for task, ins in PARAPHRASES.items():
                items = [{**e, "instruction": ins} for e in data["test"] if e["task"] == task]
                rp, sp = score(m, tok, items, max_new, show=1)
                print(
                    f"{task} : {ins!r} -> exact {rp['global']:.2f} (consigne d'origine : {r[task]:.2f})"
                )
                show_outputs(sp)
        else:
            del m

    title("6. Bilan masque contre sans masque (test, correspondance exacte)")
    for name in results:
        r, rh, _ = results[name]
        print(f"{name:12s} : global {r['global']:.3f} | consigne jamais vue {rh['global']:.2f}")

    title("7. Banc")
    m = results["masque"][2]
    when = dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M")
    machine = f"{platform.system()} {platform.machine()} {dev}"
    rows = []
    opt = torch.optim.AdamW(m.parameters(), lr=LR)
    steps = batches_of(train_ex[:96], BATCH)
    m.train()
    warm = 2 if len(steps) > 2 else 0  # pas de chauffe, non chronométrés
    t, n_tok = time.perf_counter(), 0
    for i, (x, y) in enumerate(steps):
        if i == warm:
            t, n_tok = time.perf_counter(), 0
        loss = c.cross_entropy(m(x.to(dev)), y.to(dev))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        n_tok += x.numel()
    secs = time.perf_counter() - t
    ms = secs / (len(steps) - warm) * 1000
    print(
        f"pas d'entraînement complet, lots de {BATCH} : {ms:.1f} ms ({n_tok / secs:.0f} tokens/s)"
    )
    rows += [("pas_ms", BATCH, ms), ("tokens_par_s_entrainement", BATCH, n_tok / secs)]
    m.eval()
    t, n_new = time.perf_counter(), 0
    for e in data["test"][:40]:
        prompt = tok.encode(c.format_prompt(e["instruction"], e["input"]))
        n_new += len(c.generate_ids(m, prompt, max_new)) + 1  # + la fin de texte produite
    secs = time.perf_counter() - t
    print(f"génération gloutonne sans cache : {n_new / secs:.1f} tokens/s (40 consignes du test)")
    rows.append(("tokens_par_s_generation", 1, n_new / secs))
    out = ROOT / "benchmarks" / "results" / f"s2_5_instructions_{dev}.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["date", "machine", "mesure", "B", "valeur"])
        for name, b, v in rows:
            wr.writerow([when, machine, name, b, f"{v:.1f}"])
    print(f"écrit : {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
