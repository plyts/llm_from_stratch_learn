"""S2-6 Expériences : budget mémoire, point de contrôle, coupure, reprise, carnet distant, et la
reproduction GPT-2 en miniature.

    uv run python python/s2/s2_6_experiences.py                 # CPU, quelques minutes
    uv run python python/s2/s2_6_experiences.py --device cuda   # RTX 3050 ou carnet Colab/Kaggle

N'utilise que le corpus de S2-1 (data/corpus) : pas de téléchargement. Les points de contrôle
sont écrits dans un dossier temporaire, effacé à la fin.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import dataclasses
import datetime as dt
import json
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from s1.s1_6_gpt import GPTConfig, GPTModel, count_gpt_params  # noqa: E402

from s2 import s2_6_distant as c  # noqa: E402
from s2.s2_1_train import PRESETS, split_corpus  # noqa: E402
from s2.s2_3_weights import gpt2_config  # noqa: E402
from s2.s2_4_classify import add_classifier_head, freeze_for_classification  # noqa: E402

VRAM_GIB = 6.0  # la RTX 3050 Laptop de l'élève
SMALL = GPTConfig(vocab_size=50257, context_length=32, d_model=64, n_heads=2, n_layers=2)
B_SMALL, LR, WD = 4, 1e-3, 0.1
STEPS, EVERY, CRASH_AT = 40, 10, 27
# Préréglage local de ce script (pas un préréglage du carnet) : la boucle de la reproduction,
# assez petite pour le CPU et le corpus de S2-1 (environ 45 000 tokens).
MINI = c.ReproPreset(64, 2, 2, 32, 4, 256, 120, 10, 3e-3, 3e-4, 0.1, 30, 8, 30)
MINI_CRASH = 77  # lecture d'horloge qui coupe : avant le pas 76, dernier point de contrôle au 60


def title(s: str) -> None:
    print(f"\n=== {s} ===", flush=True)


class Crash(RuntimeError):
    """La machine distante s'éteint : on lève une exception au milieu d'un pas."""


def make_batch_fn(ids: torch.Tensor, B: int, T: int):
    """batch_fn(step) -> (x, y) (B, T) : ne dépend QUE du numéro de pas (graine 1000 + step)."""

    def fn(step: int):
        g = torch.Generator().manual_seed(1000 + step)
        starts = torch.randint(0, len(ids) - T - 1, (B,), generator=g)
        x = torch.stack([ids[s : s + T] for s in starts])  # (B, T)
        y = torch.stack([ids[s + 1 : s + T + 1] for s in starts])  # (B, T), décalé d'un token
        return x, y

    return fn


def crashing(fn, at: int):
    def wrapped(step: int):
        if step == at:
            raise Crash(f"coupure simulée au pas {step + 1}")
        return fn(step)

    return wrapped


def fresh(cfg: GPTConfig, seed: int, dev: str):
    torch.manual_seed(seed)
    m = GPTModel(cfg).to(dev)
    return m, torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)


@contextlib.contextmanager
def patched(name: str, value):
    """Remplace c.<name> le temps d'une variante (pour montrer ce qu'on perd sans lui)."""
    old = getattr(c, name)
    setattr(c, name, value)
    try:
        yield
    finally:
        setattr(c, name, old)


def max_diff(a: torch.nn.Module, b: torch.nn.Module) -> float:
    return max(
        (p - q).abs().max().item() for p, q in zip(a.parameters(), b.parameters(), strict=True)
    )


def same_weights(a: torch.nn.Module, b: torch.nn.Module) -> bool:
    return all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters(), strict=True))


def median_ms(fn, n: int) -> float:
    times = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t) * 1000)
    return statistics.median(times)


def sync(dev: str) -> None:
    if dev == "cuda":
        torch.cuda.synchronize()


def step_ms(model, opt, fn, dev: str, n: int, warm: int) -> float:
    """Durée médiane d'un pas complet (avant, perte, arrière, AdamW), après `warm` pas de chauffe."""
    model.train()

    def one(i: int) -> None:
        x, y = fn(i)
        loss = c.cross_entropy(model(x.to(dev)), y.to(dev))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sync(dev)

    for i in range(warm):
        one(i)
    k = iter(range(warm, warm + n))
    return median_ms(lambda: one(next(k)), n)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", default="cpu", help="auto, cpu ou cuda")
    args = ap.parse_args()

    title("1. Matériel")
    print(json.dumps(c.environment_report(), indent=1))
    dev = c.pick_device(args.device)
    print(f"device choisi : {dev}")
    if not torch.cuda.is_available():
        try:
            c.pick_device("cuda")
        except RuntimeError as e:
            print(f"pick_device('cuda') sans GPU -> RuntimeError : {e}")

    title(f"2. Budget mémoire de l'entraînement (float32, AdamW) pour {VRAM_GIB:g} Gio")
    print("poids 4 o/param ; gradients 4 o et moments d'AdamW 8 o par paramètre ENTRAÎNABLE")
    print("activations NON comptées : la marge doit les contenir (et le contexte CUDA)")
    cases = []
    for name in ("cpu", "gpu"):
        p = PRESETS[name]
        cfg = GPTConfig(
            vocab_size=50257,
            context_length=p.context_length,
            d_model=p.d_model,
            n_heads=p.n_heads,
            n_layers=p.n_layers,
        )
        n = count_gpt_params(cfg)
        cases.append((f"S2-1 préréglage {name}, complet", n, None))
    torch.manual_seed(0)
    clf = GPTModel(gpt2_config())  # mêmes formes que les poids publiés ; aucun téléchargement
    add_classifier_head(clf, 2)
    n_clf = sum(t.numel() for t in clf.parameters())
    for blocks in (1, 12):
        trainable = freeze_for_classification(clf, blocks)
        cases.append((f"S2-4 classification, {blocks} bloc(s)", n_clf, trainable))
    del clf
    for size, label in (
        ("gpt2", "S2-5 GPT-2 124M, complet"),
        ("gpt2-medium", "GPT-2 medium 355M, complet"),
        ("gpt2-large", "GPT-2 large 774M, complet"),
    ):
        cases.append((label, count_gpt_params(gpt2_config(size)), None))
    print(
        f"{'cas':34s} {'paramètres':>13s} {'entraînables':>13s} "
        f"{'total Gio':>9s} {'marge Gio':>9s}  tient ?"
    )
    for label, n, t in cases:
        b = c.memory_budget(n, VRAM_GIB, trainable=t)
        tr = n if t is None else t
        print(
            f"{label:34s} {n:13,d} {tr:13,d} {b['total_gib']:9.2f} "
            f"{VRAM_GIB - b['total_gib']:9.2f}  {'oui' if b['fits'] else 'NON'}"
        )

    title("3. Pic mémoire mesuré d'un pas d'entraînement (GPT-2 124M, poids aléatoires)")
    if dev != "cuda":
        print("NON MESURÉ ici : pas de GPU. Lance ce script avec --device cuda (RTX 3050 ou")
        print("carnet distant) : le tableau donne le pic réel, activations comprises.")
    else:
        torch.manual_seed(0)
        big = GPTModel(gpt2_config()).to(dev)
        big_opt = torch.optim.AdamW(big.parameters(), lr=1e-5)
        base = c.memory_budget(count_gpt_params(gpt2_config()), VRAM_GIB)["total_gib"]
        print(f"poids + gradients + AdamW (calcul) : {base:.2f} Gio")
        for B, T in ((8, 64), (8, 128), (4, 512), (2, 1024)):
            x = loss = None
            try:
                x = torch.randint(0, 50257, (B, T), device=dev)
                for _ in range(2):  # le 2e pas a les moments d'AdamW déjà alloués
                    torch.cuda.reset_peak_memory_stats()
                    loss = c.cross_entropy(big(x), x)
                    big_opt.zero_grad(set_to_none=True)
                    loss.backward()
                    big_opt.step()
                    torch.cuda.synchronize()
                peak = torch.cuda.max_memory_allocated() / 2**30
                print(f"B={B:2d} T={T:4d} : pic {peak:.2f} Gio")
            except torch.cuda.OutOfMemoryError:
                print(f"B={B:2d} T={T:4d} : MANQUE DE MÉMOIRE (torch.cuda.OutOfMemoryError)")
            finally:
                x = loss = None  # libère le graphe avant le cas suivant
                big_opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
        del big, big_opt
        torch.cuda.empty_cache()

    train_ids, _ = split_corpus()
    rows: list[tuple[str, str, float]] = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        title("4. Un vrai point de contrôle (modèle du préréglage cpu de S2-1)")
        p = PRESETS["cpu"]
        cfg = GPTConfig(
            vocab_size=50257,
            context_length=p.context_length,
            d_model=p.d_model,
            n_heads=p.n_heads,
            n_layers=p.n_layers,
        )
        m, opt = fresh(cfg, 0, dev)
        fn = make_batch_fn(train_ids, p.batch_size, p.context_length)
        s21_step = step_ms(m, opt, fn, dev, n=5, warm=1)  # l'optimiseur a maintenant son état
        n = sum(t.numel() for t in m.parameters())
        path = tmp / "s2_1.pt"
        save = median_ms(lambda: c.save_checkpoint(path, m, opt, 6, {"losses": []}), 5)
        size = path.stat().st_size
        load = median_ms(lambda: c.load_checkpoint(path, m, opt), 5)
        sd = m.state_dict()
        print(f"paramètres : {n:,} | clés du state_dict : {len(sd)}")
        shared = "lm_head.weight" in sd and (
            sd["lm_head.weight"].data_ptr() == sd["wte.weight"].data_ptr()
        )
        print(f"lm_head.weight dans le state_dict, même mémoire que wte.weight : {shared}")
        print(f"estimation poids + 2 moments (12 o/param) : {12 * n:,} octets")
        print(f"fichier réel : {size:,} octets ({size / 2**20:.1f} Mio)")
        print("les gradients ne sont pas sauvés : zero_grad(set_to_none=True) les recalcule")
        print(f"sauvegarde : {save:.1f} ms | chargement : {load:.1f} ms (médianes sur 5)")
        print(f"un pas d'entraînement de ce modèle : {s21_step:.1f} ms (médiane sur 5)")
        n124 = count_gpt_params(gpt2_config())
        print(
            f"GPT-2 124M : {n124:,} × 12 o = {12 * n124:,} octets "
            f"({12 * n124 / 2**30:.2f} Gio), CALCULÉ, non écrit sur disque"
        )
        rows += [
            ("s2_1_cpu", "taille_mio", size / 2**20),
            ("s2_1_cpu", "sauvegarde_ms", save),
            ("s2_1_cpu", "chargement_ms", load),
            ("s2_1_cpu", "pas_ms", s21_step),
        ]
        del m, opt

        title(f"5. Coupure au pas {CRASH_AT + 1}, reprise : identique bit à bit ?")
        print(
            f"petit GPT : C={SMALL.d_model}, {SMALL.n_layers} blocs, T={SMALL.context_length}, "
            f"dropout {SMALL.dropout}, B={B_SMALL} ; {STEPS} pas ; point de contrôle tous les "
            f"{EVERY} pas"
        )
        fn = make_batch_fn(train_ids, B_SMALL, SMALL.context_length)

        def run(tag: str, crash: bool):
            ck = tmp / f"{tag}.pt"
            m, opt = fresh(SMALL, 0, dev)
            if crash:
                try:
                    c.train_resumable(m, opt, crashing(fn, CRASH_AT), STEPS, ck, EVERY)
                except Crash as e:
                    print(f"[{tag}] {e} ; fichier sur disque : pas {torch.load(ck)['step']}")
                m, opt = fresh(SMALL, 123, dev)  # nouvelle session : autre graine, autre init
            res = c.train_resumable(m, opt, fn, STEPS, ck, EVERY)
            return m, res

        ref, r_ref = run("reference", crash=False)
        twin, r_twin = run("temoin", crash=False)
        variants = {"témoin (sans coupure)": (twin, r_twin)}
        variants["reprise complète"] = run("complete", crash=True)
        with patched("set_rng_state", lambda state: None):
            variants["sans les générateurs"] = run("sans_rng", crash=True)
        orig_load = c.load_checkpoint
        with patched("load_checkpoint", lambda p, mod, o=None, **k: orig_load(p, mod, None, **k)):
            variants["sans l'optimiseur"] = run("sans_opt", crash=True)
        k = EVERY * (CRASH_AT // EVERY)
        print(
            f"\n{'variante':24s} {'reprise':>7s} {f'perte pas {k + 1}':>13s} "
            f"{f'perte pas {STEPS}':>13s} {'1er pas ≠':>9s} {'max |Δpoids|':>12s}  bit à bit ?"
        )
        print(
            f"{'référence':24s} {'-':>7s} {r_ref['losses'][k]:13.6f} "
            f"{r_ref['losses'][-1]:13.6f} {'-':>9s} {0.0:12.2e}  -"
        )
        for name, (mod, res) in variants.items():
            diff = [
                i + 1
                for i, (a, b) in enumerate(zip(res["losses"], r_ref["losses"], strict=True))
                if a != b
            ]
            exact = not diff and same_weights(mod, ref)
            print(
                f"{name:24s} {res['resumed_from']:7d} {res['losses'][k]:13.6f} "
                f"{res['losses'][-1]:13.6f} {(diff[0] if diff else '-'):>9} "
                f"{max_diff(mod, ref):12.2e}  {'oui' if exact else 'NON'}"
            )
        print(f"pas refaits après la coupure : {CRASH_AT - k} (du pas {k + 1} au pas {CRASH_AT})")

        title("6. Fin de session : budget de temps réel, puis reprise")
        budget = 1.5
        ck = tmp / "temps.pt"
        m, opt = fresh(SMALL, 0, dev)
        r1 = c.train_resumable(m, opt, fn, 100_000, ck, ckpt_every=50, deadline_s=budget)
        print(f"session 1 : {r1['step']} pas en {budget} s, arrêt = {r1['stopped']!r}")
        m, opt = fresh(SMALL, 123, dev)
        r2 = c.train_resumable(m, opt, fn, 100_000, ck, ckpt_every=50, deadline_s=budget)
        print(
            f"session 2 : reprise au pas {r2['resumed_from']}, {r2['step'] - r2['resumed_from']} "
            f"pas de plus, arrêt = {r2['stopped']!r}"
        )
        m2, opt2 = fresh(SMALL, 0, dev)
        r3 = c.train_resumable(m2, opt2, fn, r2["step"], tmp / "direct.pt", ckpt_every=50)
        exact = r3["losses"] == r2["losses"] and same_weights(m, m2)
        print(
            f"même nombre de pas d'une traite : identique bit à bit ? {'oui' if exact else 'NON'}"
        )

        title("7. Coût des points de contrôle (petit GPT)")
        m, opt = fresh(SMALL, 0, dev)
        small_step = step_ms(m, opt, fn, dev, n=30, warm=3)
        path = tmp / "petit.pt"
        small_save = median_ms(lambda: c.save_checkpoint(path, m, opt, 33, {"losses": []}), 5)
        print(f"un pas : {small_step:.2f} ms | une sauvegarde : {small_save:.2f} ms (médianes)")
        print(f"fichier : {path.stat().st_size / 2**20:.1f} Mio")
        print("surcoût = sauvegarde / (k × pas), calculé à partir des deux médianes :")
        for name, st, sv in (
            ("petit GPT", small_step, small_save),
            ("S2-1 cpu", s21_step, save),
        ):
            over = " | ".join(f"k={k:3d} : {100 * sv / (k * st):5.1f} %" for k in (1, 10, 50, 100))
            print(f"  {name:9s} {over}")
        rows += [("petit", "pas_ms", small_step), ("petit", "sauvegarde_ms", small_save)]

    title("8. Carnet distant et scan des secrets")
    nb = c.make_notebook(c.colab_cells())
    text = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
    kinds = [cell["cell_type"] for cell in nb["cells"]]
    print(
        f"cellules : {len(kinds)} ({kinds.count('code')} de code, {kinds.count('markdown')} texte)"
    )
    ok = c.NOTEBOOK.exists() and c.NOTEBOOK.read_text(encoding="utf-8") == text
    print(f"{c.NOTEBOOK.relative_to(ROOT)} à jour : {'oui' if ok else 'NON'}")
    print(f"alertes dans le carnet : {len(c.scan_secrets(text))}")
    fake = "ligne sans rien\njeton = " + "ghp_" + "A1" * 18 + "\n"  # faux jeton construit ici
    print(f"faux jeton de démonstration -> {c.scan_secrets(fake)} (la valeur n'est jamais rendue)")
    alerts = []
    for f in sorted((ROOT / "captures" / "raw").glob("*.txt")):
        alerts += [(f.name, n, kind) for n, kind in c.scan_secrets(f.read_text(encoding="utf-8"))]
    n_files = len(list((ROOT / "captures" / "raw").glob("*.txt")))
    print(f"captures/raw : {n_files} fichiers, {len(alerts)} alerte(s)")
    for name, n, kind in alerts:
        print(f"  {name}:{n}: {kind}")

    title("9. La reproduction GPT-2 en miniature : le code du carnet, sur le corpus de S2-1")
    big = c.REPRO_PRESETS["gpt2-reduit"]
    n124 = count_gpt_params(
        GPTConfig(
            vocab_size=50257,
            context_length=big.context_length,
            d_model=big.d_model,
            n_heads=big.n_heads,
            n_layers=big.n_layers,
        )
    )
    ours, karpathy = big.tokens_per_step * big.max_steps, 2**19 * 19073
    print(
        f"gpt2-reduit : {n124:,d} paramètres, T = {big.context_length}, "
        f"{big.tokens_per_step:,d} tokens par pas × {big.max_steps} pas = {ours:,d} tokens"
    )
    print(
        f"build-nanogpt (Karpathy) : 524,288 tokens par pas × 19,073 pas = {karpathy:,d} tokens, "
        f"soit {karpathy / ours:.1f} fois plus"
    )
    print(
        "micro-lots accumulés par pas selon --micro-batch : "
        + " | ".join(f"{mb} -> {c.grad_accum_steps(big, mb)}" for mb in (1, 2, 4, 8, 16))
    )
    print("durée d'un pas sur le GPU distant : NON MESURÉE ici (le carnet la journalise)")

    docs: list[str] = []
    for name in ("texte.txt", "code.txt"):
        text = (ROOT / "data" / "corpus" / name).read_text(encoding="utf-8")
        docs += [d for d in text.split("\n\n") if d.strip()]
    encoded = list(c.encode_documents(docs))
    n_tok = sum(len(d) for d in encoded)
    n_val = 4096
    print(
        f"corpus S2-1 découpé en {len(docs)} documents (paragraphes), {n_tok:,d} tokens, "
        f"chacun précédé de <|endoftext|> ({c.EOT})"
    )
    with tempfile.TemporaryDirectory() as tmp9:
        tmp9 = Path(tmp9)
        meta = c.write_token_files(encoded, tmp9, n_val, n_tok - n_val, source="data/corpus")
        val_t, train_t = c.read_tokens(tmp9 / "val.bin"), c.read_tokens(tmp9 / "train.bin")
        print(
            f"val.bin {len(val_t):,d} tokens ({(tmp9 / 'val.bin').stat().st_size:,d} octets), "
            f"train.bin {len(train_t):,d} tokens ; meta.json : {json.dumps(meta)}"
        )
        print(
            f"préréglage MINI (local) : d={MINI.d_model}, {MINI.n_layers} blocs, "
            f"T={MINI.context_length}, micro-lot {MINI.micro_batch}, accumulation "
            f"{c.grad_accum_steps(MINI)}, {MINI.max_steps} pas, lr max {MINI.max_lr:g}"
        )

        t0 = time.perf_counter()
        ref = c.pretrain(MINI, train_t, val_t, tmp9 / "a.pt", device=dev)
        dur = time.perf_counter() - t0
        tr = {s: loss for s, loss, _lr, _n in ref["history"]["train"]}
        va = dict(ref["history"]["val"])
        print(f"{'pas':>4s} {'perte train':>11s} {'perte val':>9s}")
        for s in (1, *sorted(va)):
            v = f"{va[s]:9.3f}" if s in va else f"{'':9s}"
            print(f"{s:4d} {tr[s]:11.3f} {v}")
        print(f"durée : {dur:.1f} s sur {dev} ({dur / MINI.max_steps * 1000:.0f} ms par pas)")

        class Clock:
            n = 0

            def __call__(self) -> float:
                self.n += 1
                if self.n == MINI_CRASH:
                    raise Crash("coupure simulée")
                return 0.0

        try:
            c.pretrain(
                MINI, train_t, val_t, tmp9 / "b.pt", device=dev, deadline_s=1e9, clock=Clock()
            )
        except Crash:
            info = torch.load(tmp9 / "b.pt", weights_only=True)
            print(
                f"coupure avant le pas {MINI_CRASH - 1} : point de contrôle au pas {info['step']}"
            )
        res = c.pretrain(MINI, train_t, val_t, tmp9 / "b.pt", device=dev)
        same = res["history"] == ref["history"] and same_weights(res["model"], ref["model"])
        print(
            f"reprise au pas {res['resumed_from']}, fin au pas {res['step']} : historique et "
            f"poids identiques bit à bit à la course d'une traite ? {'oui' if same else 'NON'}"
        )
        rows += [
            ("miniature", "perte_val_finale", va[MINI.max_steps]),
            ("miniature", "pas_ms", dur / MINI.max_steps * 1000),
        ]

    title("10. Attention fusionnée (scaled_dot_product_attention) contre attention de S1-4")
    att = dataclasses.replace(MINI, d_model=128, n_heads=4, context_length=256)
    torch.manual_seed(0)
    manual = c.make_model(att).to(dev)
    fused = copy.deepcopy(manual)
    print(f"attentions remplacées : {c.fuse_attention_(fused)} (mêmes paramètres)")
    x = torch.randint(0, 50257, (4, att.context_length), device=dev)
    with torch.no_grad():
        diff = (manual(x) - fused(x)).abs().max().item()
    print(f"écart max des logits (float32) : {diff:.2e}")
    timings = {}
    for name, m in (("manuelle", manual), ("fusionnée", fused)):

        def fwd_bwd(m=m) -> None:
            m.zero_grad(set_to_none=True)
            m(x).float().logsumexp(-1).mean().backward()
            sync(dev)

        fwd_bwd()
        timings[name] = median_ms(fwd_bwd, 10)
    print(
        f"avant + arrière, lot 4 × {att.context_length} : manuelle {timings['manuelle']:.1f} ms | "
        f"fusionnée {timings['fusionnée']:.1f} ms (médianes de 10, {dev})"
    )
    rows += [("attention", "manuelle_ms", timings["manuelle"])]
    rows += [("attention", "fusionnee_ms", timings["fusionnée"])]
    del manual, fused

    title("11. Pic mémoire de la reproduction selon le micro-lot (gpt2-reduit, T = 1024)")
    if dev != "cuda":
        print("NON MESURÉ ici : pas de GPU. Sur le carnet ou la RTX 3050, ce tableau dit quel")
        print("--micro-batch tient : poids + gradients + AdamW + activations, précision mixte.")
    else:
        amp = c.amp_dtype_for(dev)
        toks = torch.randint(0, 50257, (2**20,), dtype=torch.int64)
        for mb in (1, 2, 4, 8, 16):
            torch.manual_seed(0)
            model = c.make_model(big, fused=True).to(dev)
            opt = c.make_optimizer(model, big, dev)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                xb, yb = c.batch_at(toks, 0, 0, mb, big.context_length, 1)
                with c._autocast(dev, amp):
                    loss = c._loss(model, xb.to(dev), yb.to(dev))
                loss.backward()
                opt.step()
                sync(dev)
                peak = torch.cuda.max_memory_allocated() / 2**30
                print(f"micro-lot {mb:2d} : pic {peak:.2f} Gio ({amp})")
                rows.append(("gpt2-reduit", f"pic_gio_micro_{mb}", peak))
            except torch.OutOfMemoryError:
                print(f"micro-lot {mb:2d} : mémoire insuffisante")
            finally:
                del model, opt
                loss = xb = yb = None
                torch.cuda.empty_cache()

    when = dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M")
    machine = f"{platform.system()} {platform.machine()} {dev}"
    out = ROOT / "benchmarks" / "results" / f"s2_6_distant_{dev}.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["date", "machine", "modele", "mesure", "valeur"])
        for model_name, name, v in rows:
            wr.writerow([when, machine, model_name, name, f"{v:.2f}"])
    print(f"\nécrit : {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
