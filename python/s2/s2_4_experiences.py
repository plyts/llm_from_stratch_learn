"""S2-4 Expériences : GPT-2 124M devient un détecteur de spam (jeu SMS Spam Collection, UCI).

    uv run python python/s2/s2_4_experiences.py                  # tout, sur CPU (~20 min)
    uv run python python/s2/s2_4_experiences.py --device cuda    # sur ta RTX 3050
    uv run python python/s2/s2_4_experiences.py --blocs 12       # tout le réseau entraîné (GPU conseillé)

Demande les poids (scripts/telecharger_gpt2.py) et le jeu (scripts/telecharger_sms.py).
Aucun SMS du jeu n'est affiché : les exemples de prédiction sont des messages écrits pour l'occasion.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import platform
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import tiktoken  # noqa: E402

from s2 import s2_4_classify as c  # noqa: E402
from s2.s2_3_weights import from_pretrained  # noqa: E402

MAX_LEN, BATCH, EVAL_BATCH = 128, 8, 32
LR, WD, EPOCHS = 5e-5, 0.1, 4
MESSAGES = [  # écrits pour l'expérience, absents du jeu de données
    "Congratulations! You have been selected to receive a free cruise. Reply YES now to claim.",
    "Are we still meeting for lunch tomorrow at noon?",
    "URGENT: your account will be suspended today. Call this number to keep it active.",
    "Can you send me the slides from this morning's lecture?",
    "Félicitations, vous avez gagné un smartphone ! Répondez OUI pour le recevoir.",
    "Félicitations pour ton examen, on fête ça samedi ?",
]


def title(s: str) -> None:
    print(f"\n=== {s} ===", flush=True)


def fmt(r: dict) -> str:
    return (
        f"exactitude {r['accuracy']:.4f} | précision {r['precision']:.4f} | "
        f"rappel {r['recall']:.4f} | F1 {r['f1']:.4f} | perte {r['loss']:.4f}"
    )


def sorted_batches(rows, tok, size):
    """Pour l'évaluation, l'ordre ne compte pas : trier par longueur réduit le remplissage."""
    rows = sorted(rows, key=lambda r: len(tok.encode(r[1])))
    return c.make_batches(rows, tok.encode, size, MAX_LEN)


def fresh_model(device: str, n_blocks: int, seed: int = 0):
    torch.manual_seed(seed)  # même tête initiale pour toutes les variantes
    m = from_pretrained(device=device)
    c.add_classifier_head(m, 2)
    n = c.freeze_for_classification(m, n_blocks)
    return m, n


def last_position(model, ids, lengths):
    """Variante de lecture : position -1 du lot, un token de remplissage si le message est court."""
    return model(ids)[:, -1]


def run(name, device, n_blocks, train_b, val_b, read=None):
    m, n = fresh_model(device, n_blocks)
    print(
        f"[{name}] paramètres entraînables : {n:,} sur {sum(p.numel() for p in m.parameters()):,}"
    )
    original = c.class_logits
    if read is not None:
        c.class_logits = read  # train_classifier et evaluate_classifier lisent c.class_logits
    t = time.perf_counter()
    try:
        hist = c.train_classifier(
            m,
            train_b,
            val_b,
            epochs=EPOCHS,
            lr=LR,
            weight_decay=WD,
            log=lambda s: print("  " + s, flush=True),
        )
    finally:
        c.class_logits = original
    secs = time.perf_counter() - t
    print(f"[{name}] durée : {secs:.0f} s ({EPOCHS} époques, validation comprise)")
    return m, hist, secs, n


@torch.no_grad()
def spam_probs(model, batches, device, read=None):
    read = read or c.class_logits
    model.eval()
    ps, ys = [], []
    for ids, lengths, y in batches:
        z = read(model, ids.to(device), lengths.to(device))
        ps.append(torch.softmax(z, -1)[:, 1].cpu())
        ys.append(y)
    return torch.cat(ps), torch.cat(ys)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", default="cpu")
    ap.add_argument(
        "--blocs", type=int, default=1, help="blocs entraînés pour la variante principale"
    )
    args = ap.parse_args()
    dev = args.device
    tok = tiktoken.get_encoding("gpt2")

    title("1. Le jeu de données")
    raw = c.read_sms()
    uniq = c.dedupe(raw)
    n_spam = sum(y for y, _ in raw)
    print(f"brut : {len(raw)} SMS, {n_spam} spam ({n_spam / len(raw):.1%})")
    print(
        f"après dédoublonnage : {len(uniq)} SMS ({len(raw) - len(uniq)} doublons retirés), "
        f"{sum(y for y, _ in uniq)} spam ({sum(y for y, _ in uniq) / len(uniq):.1%})"
    )
    tr0, _, te0 = c.stratified_split(raw, seed=0)
    leak = len({t for _, t in te0} & {t for _, t in tr0})
    print(
        f"sans dédoublonnage, le même découpage mettrait {leak} textes du test aussi dans l'entraînement"
    )
    tr, va, te = c.stratified_split(uniq, seed=0)
    for name, part in (("train", tr), ("val", va), ("test", te)):
        s = sum(y for y, _ in part)
        print(f"  {name:5s} : {len(part):4d} SMS dont {s:3d} spam ({s / len(part):.1%})")
    trb = c.balance(tr, seed=0)
    print(
        f"train équilibré (ham sous-échantillonné) : {len(trb)} SMS, {sum(y for y, _ in trb)} spam"
    )
    lens = sorted(len(tok.encode(t)) for _, t in uniq)
    q = lambda p: lens[min(len(lens) - 1, int(p * len(lens)))]  # noqa: E731
    print(
        f"longueur en tokens : médiane {q(0.5)}, 90 % ≤ {q(0.9)}, 99 % ≤ {q(0.99)}, max {lens[-1]} ; "
        f"{sum(n > MAX_LEN for n in lens)} SMS tronqués à {MAX_LEN}"
    )

    train_b = c.make_batches(trb, tok.encode, BATCH, MAX_LEN, shuffle=True, seed=0)
    val_b = sorted_batches(va, tok, EVAL_BATCH)
    test_b = sorted_batches(te, tok, EVAL_BATCH)

    title("2. Lignes de base sur le test (rien appris)")
    y_test = torch.tensor([y for y, _ in te])
    base = c.scores(c.confusion_matrix(torch.zeros_like(y_test), y_test))
    print(
        f"« toujours ham »        : exactitude {base['accuracy']:.4f} | rappel spam {base['recall']:.4f} | F1 {base['f1']:.4f}"
    )
    m0, _ = fresh_model(dev, args.blocs)
    r0 = c.evaluate_classifier(m0, test_b)
    print(f"GPT-2 + tête au hasard  : {fmt(r0)}")
    del m0

    title("3. Où lire la réponse dans un lot complété à droite")
    m0, _ = fresh_model(dev, args.blocs)
    sample = [te[i][1] for i in range(4)]
    ids, lengths = c.encode_batch(sample, tok.encode, MAX_LEN)
    with torch.no_grad():
        real = c.class_logits(m0, ids.to(dev), lengths.to(dev)).cpu()
        last = m0(ids.to(dev))[:, -1].cpu()
        alone = torch.stack(
            [m0(torch.tensor([tok.encode(t)[:MAX_LEN]], device=dev))[0, -1].cpu() for t in sample]
        )
    print(f"lot de 4 SMS du test, T = {ids.shape[1]}, longueurs {lengths.tolist()}")
    print(f"écart max (dernier token réel  vs chaque SMS seul) : {(real - alone).abs().max():.2e}")
    print(f"écart max (position -1 du lot  vs chaque SMS seul) : {(last - alone).abs().max():.2e}")
    del m0

    title(
        f"4. Fine-tuning : {args.blocs} bloc(s) + ln_f + tête (lr {LR}, weight decay {WD}, lots de {BATCH})"
    )
    main_m, h1, s1, n1 = run("principal", dev, args.blocs, train_b, val_b)
    r_test = c.evaluate_classifier(main_m, test_b)
    print(f"test : {fmt(r_test)}")
    cm = r_test["confusion"]
    print(
        f"matrice de confusion (lignes = vérité, colonnes = prédiction) : ham [{cm[0, 0]}, {cm[0, 1]}] ; spam [{cm[1, 0]}, {cm[1, 1]}]"
    )
    print(
        f"faux positifs (ham classés spam) : {int(cm[0, 1])} ; faux négatifs (spam manqués) : {int(cm[1, 0])}"
    )

    title("5. Seuil de décision : choisi sur la validation, appliqué au test")
    pv, yv = spam_probs(main_m, val_b, dev)
    pt, yt = spam_probs(main_m, test_b, dev)
    best = None
    for s in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        rv = c.scores(c.confusion_matrix((pv >= s).long(), yv))
        rt = c.scores(c.confusion_matrix((pt >= s).long(), yt))
        print(
            f"  seuil {s:.1f} | val : précision {rv['precision']:.3f} rappel {rv['recall']:.3f} F1 {rv['f1']:.3f}"
            f" | test : précision {rt['precision']:.3f} rappel {rt['recall']:.3f} F1 {rt['f1']:.3f}"
        )
        if best is None or rv["f1"] > best[1]:
            best = (s, rv["f1"], rt["f1"])
    print(
        f"meilleur seuil sur la validation : {best[0]:.1f} (F1 val {best[1]:.3f}) -> F1 test {best[2]:.3f}"
    )

    title("6. Messages écrits pour l'occasion")
    for text in MESSAGES:
        label, p = c.predict(main_m, tok.encode, text, MAX_LEN)
        print(f"  {c.LABELS[label]:4s} (p spam = {p:.3f}) : {text}")
    del main_m

    title("7. Variantes (même tête de départ, mêmes lots, même nombre d'époques)")
    m_head, h0, s0, n0 = run("tête + ln_f seulement", dev, 0, train_b, val_b)
    r_head = c.evaluate_classifier(m_head, test_b)
    del m_head
    m_pos, hp, sp, np_ = run(
        "lecture en position -1", dev, args.blocs, train_b, val_b, read=last_position
    )
    pt2, yt2 = spam_probs(m_pos, test_b, dev, read=last_position)
    r_pos = c.scores(c.confusion_matrix((pt2 >= 0.5).long(), yt2))
    del m_pos
    print("\nrésumé sur le test (seuil 0,5) :")
    print(f"  {'variante':38s} {'entraînables':>13s} {'durée':>7s} {'exactitude':>10s} {'F1':>7s}")
    for name, n_tr, secs, r in (
        (f"{args.blocs} bloc(s) + ln_f + tête, dernier réel", n1, s1, r_test),
        ("tête + ln_f seulement, dernier réel", n0, s0, r_head),
        (f"{args.blocs} bloc(s) + ln_f + tête, position -1", np_, sp, r_pos),
    ):
        print(f"  {name:38s} {n_tr:>13,} {secs:6.0f}s {r['accuracy']:10.4f} {r['f1']:7.4f}")
    print("\nvalidation par époque (exactitude / F1) :")
    for e in range(EPOCHS):
        print(
            f"  époque {e + 1} | principal {h1[e]['val']['accuracy']:.4f} / {h1[e]['val']['f1']:.4f}"
            f" | tête seule {h0[e]['val']['accuracy']:.4f} / {h0[e]['val']['f1']:.4f}"
            f" | position -1 {hp[e]['val']['accuracy']:.4f} / {hp[e]['val']['f1']:.4f}"
        )

    title("8. Banc d'essai")
    rows_csv = []
    when = dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M")
    machine = (
        f"IA cloud Linux CPU, Python {platform.python_version()}" if dev == "cpu" else f"{dev}"
    )
    for n_blocks in (0, 1, 12):
        m, _ = fresh_model(dev, n_blocks)
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=LR)
        m.train()
        steps = train_b[:12]
        warm = 2 if len(steps) > 2 else 0  # pas de chauffe, non chronométrés
        t = time.perf_counter()
        for i, (ids, lengths, y) in enumerate(steps):
            if i == warm:
                t = time.perf_counter()  # 2 pas de chauffe
            loss = c.cross_entropy(c.class_logits(m, ids.to(dev), lengths.to(dev)), y.to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        ms = (time.perf_counter() - t) / (len(steps) - warm) * 1000
        print(
            f"pas d'entraînement, {n_blocks:2d} bloc(s) entraîné(s), lots de {BATCH} : {ms:7.1f} ms"
        )
        rows_csv.append((when, machine, f"pas_ms_{n_blocks}_blocs", BATCH, ms))
        del m, opt
    m, _ = fresh_model(dev, 1)
    t = time.perf_counter()
    c.evaluate_classifier(m, test_b)
    secs = time.perf_counter() - t
    print(
        f"inférence sur le test : {len(te) / secs:.1f} SMS/s (lots de {EVAL_BATCH} triés par longueur)"
    )
    rows_csv.append((when, machine, "inference_sms_par_s", EVAL_BATCH, len(te) / secs))
    out = ROOT / "benchmarks" / "results" / f"s2_4_classify_{dev}.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["date", "machine", "mesure", "B", "valeur"])
        for r in rows_csv:
            wr.writerow([*r[:4], f"{r[4]:.1f}"])
    print(f"écrit : {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
