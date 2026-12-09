"""S2-3 : expériences avec les poids publiés de GPT-2 124M (sorties réelles).

Prérequis :
    uv run python scripts/telecharger_gpt2.py                          # 548 Mo, SHA-256 vérifié
    uv run python python/s2/s2_1_train.py --preset cpu --device cpu    # pour la comparaison (exp. 4)

uv run python python/s2/s2_3_experiences.py                  # expériences (CPU)
uv run python python/s2/s2_3_experiences.py --bench          # + benchmarks/results/s2_3_gpt2_<device>.csv
uv run python python/s2/s2_3_experiences.py --device cuda    # sur GPU NVIDIA (non exécuté par l'IA)
"""

from __future__ import annotations

import csv
import datetime as dt
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import psutil  # noqa: E402
import tiktoken  # noqa: E402
import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

from s2 import s2_1_train as tr  # noqa: E402
from s2 import s2_2_decoding as dec  # noqa: E402
from s2 import s2_2_experiences as x22  # noqa: E402
from s2 import s2_3_weights as wt  # noqa: E402

PATH = wt.DEFAULT_PATH
PROMPTS = ["La perte d'entraînement", "def forward(self, x):", "The meaning of life is"]
SETTINGS = x22.SETTINGS[:3]  # glouton, T=0,7 top-k=40, T=1,0 top-p=0,9


def titre(t: str) -> None:
    print(f"\n## {t}")


def val_par_genre() -> dict[str, torch.Tensor]:
    """Même coupe que S2-1 (90 % / 10 % par fichier), genres séparés."""
    tr.check_corpus()
    enc = tiktoken.get_encoding("gpt2")
    out = {}
    for name in ("texte.txt", "code.txt"):
        ids = enc.encode((tr.CORPUS / name).read_text(encoding="utf-8"), disallowed_special=())
        out[name.removesuffix(".txt")] = torch.tensor(ids[int(0.9 * len(ids)) :])
    return out


@torch.no_grad()
def perte(model, ids: torch.Tensor, T: int, device: str) -> tuple[float, int]:
    """Perte moyenne sur des fenêtres disjointes de T tokens (chaque token prédit une seule fois)."""
    n = (len(ids) - 1) // T
    x = ids[: n * T].view(n, T).to(device)
    y = ids[1 : n * T + 1].view(n, T).to(device)
    logits = model(x)
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
    return float(loss), n * T


def main() -> int:
    device = sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv else "cpu"
    if not PATH.exists():
        raise SystemExit("poids absents : lance d'abord  uv run python scripts/telecharger_gpt2.py")
    enc = tiktoken.get_encoding("gpt2")

    titre("1. Le fichier publié, vu de l'intérieur")
    n, header = wt.read_header(PATH)
    masques = [k for k in header if k.endswith(".attn.bias") and "c_attn" not in k]
    params = {k: v for k, v in header.items() if k not in masques}
    el = lambda s: int(torch.tensor(s).prod()) if s else 1  # noqa: E731
    n_par = sum(el(s) for _, s in params.values())
    n_mask = sum(el(header[k][1]) for k in masques)
    dtypes = {d for d, _ in header.values()}
    print(f"  en-tête JSON : {n} octets | {len(header)} tenseurs | types {sorted(dtypes)}")
    print(f"  paramètres : {len(params)} tenseurs, {n_par:,} nombres")
    print(
        f"  masques attn.bias : {len(masques)} tenseurs {header[masques[0]][1]}, {n_mask:,} nombres"
    )
    total = 8 + n + 4 * (n_par + n_mask)
    print(
        f"  8 + {n} + 4 x ({n_par:,} + {n_mask:,}) = {total:,} octets | fichier : {PATH.stat().st_size:,}"
    )
    conv = [k for k in params if k.endswith(wt.CONV1D)]
    carres = [k for k in conv if header[k][1][0] == header[k][1][1]]
    print(
        f"  poids Conv1D à transposer : {len(conv)} ; dont carrés (transposition oubliable) : {len(carres)}"
    )
    print(
        f"  exemple : h.0.attn.c_attn.weight {header['h.0.attn.c_attn.weight'][1]} -> (2304, 768)"
    )
    print(f"  pas de lm_head dans le fichier : {'lm_head.weight' not in header}")

    titre("2. Chargement")
    rss0 = psutil.Process().memory_info().rss
    t0 = time.perf_counter()
    model = wt.from_pretrained(PATH, device=device)
    t_load = time.perf_counter() - t0
    rss1 = psutil.Process().memory_info().rss
    nb = sum(p.numel() for p in model.parameters())
    print(
        f"  {nb:,} paramètres, float32 : {nb * 4 / 2**20:.1f} Mio | chargé en {t_load:.2f} s ({device})"
    )
    print(f"  mémoire du processus : +{(rss1 - rss0) / 2**20:.0f} Mio après chargement")
    print(
        f"  tête liée : lm_head.weight is wte.weight = {model.lm_head.weight is model.wte.weight}"
    )

    titre("3. Le piège de la matrice carrée : attn.c_proj (768 x 768) non transposé")
    sd = load_file(str(PATH))
    vals = val_par_genre()
    texte = vals["texte"]
    ok, _ = perte(model, texte, 128, device)
    piege = wt.GPTModel(wt.gpt2_config("gpt2"))
    faux = wt.convert_hf(sd)
    for i in range(12):
        k = f"h.{i}.attn.c_proj.weight"
        faux[k] = faux[k].T  # on « oublie » la transposition : les formes restent bonnes
    piege.load_state_dict(faux)
    piege.to(device).eval()
    ko, _ = perte(piege, texte, 128, device)
    print(
        f"  aucune erreur au chargement ; perte sur la validation texte (T = 128) : {ok:.3f} -> {ko:.3f}"
    )
    try:
        bad = dict(sd)
        bad["h.0.attn.c_attn.weight"] = bad["h.0.attn.c_attn.weight"].T  # déjà (2304, 768)
        wt.load_gpt2_weights(wt.GPTModel(wt.gpt2_config("gpt2")), bad)
    except ValueError as e:
        print(f"  c_attn rectangulaire mal orienté -> refusé : {e}")
    del piege, faux, sd

    titre("4. Comparaison avec transformers (même fichier, code indépendant)")
    import transformers

    ref = transformers.GPT2LMHeadModel(transformers.GPT2Config(attn_implementation="eager"))
    ref.transformer.load_state_dict(load_file(str(PATH)), strict=False)
    ref.to(device).eval()
    phrase = torch.tensor([enc.encode("Hello, I'm a language model, and")], device=device)
    for nom, x in (
        (f"phrase du test ({phrase.shape[1]} tokens)", phrase),
        ("validation texte (1 024 tokens)", texte[:1024].view(1, -1).to(device)),
    ):
        with torch.no_grad():
            a, b = model(x), ref(x).logits
        diff, top = float((a - b).abs().max()), float(b.abs().max())
        print(
            f"  {nom} : écart max {diff:.2e} pour |logit| max {top:.1f} (relatif {diff / top:.1e}) | "
            f"argmax identiques : {float((a.argmax(-1) == b.argmax(-1)).float().mean()):.1%}"
        )
    del ref
    gd = load_file(str(ROOT / "golden" / "S2-3" / "openai_format.safetensors"))
    V, ctx, C, h, L = (int(v) for v in gd["cfg"])
    tiny = transformers.GPT2LMHeadModel(
        transformers.GPT2Config(
            vocab_size=V,
            n_positions=ctx,
            n_embd=C,
            n_layer=L,
            n_head=h,
            resid_pdrop=0.0,
            embd_pdrop=0.0,
            attn_pdrop=0.0,
            bos_token_id=None,
            eos_token_id=None,
            attn_implementation="eager",
        )
    ).eval()
    tiny.transformer.load_state_dict(
        {k[3:]: v for k, v in gd.items() if k.startswith("hf.")}, strict=False
    )
    with torch.no_grad():
        ecart = float((tiny(gd["idx"]).logits - gd["out"]).abs().max())
    print(
        f"  tenseur doré golden/S2-3 (calcul à la main, float64) contre transformers : écart max {ecart:.1e}"
    )

    titre("5. Notre corpus : GPT-2 124M contre le modèle de S2-1 (perte, perplexité)")
    s21 = x22.load_model().to(device)
    for genre, ids in vals.items():
        l21, n21 = perte(s21, ids, 128, device)
        l128, _ = perte(model, ids, 128, device)
        l1024, n1024 = perte(model, ids, 1024, device)
        print(f"  {genre} ({len(ids)} tokens de validation) :")
        print(
            f"    S2-1, 11,5 M, T = 128    : perte {l21:.3f} | perplexité {torch.tensor(l21).exp():7.1f} ({n21} tokens)"
        )
        print(
            f"    GPT-2 124M, T = 128      : perte {l128:.3f} | perplexité {torch.tensor(l128).exp():7.1f} ({n21} tokens)"
        )
        print(
            f"    GPT-2 124M, T = 1 024    : perte {l1024:.3f} | perplexité {torch.tensor(l1024).exp():7.1f} ({n1024} tokens)"
        )
    del s21

    titre("6. Mêmes débuts que S2-2, avec GPT-2 (60 tokens, graine 0)")
    ctx = model.cfg.context_length
    for prompt in PROMPTS:
        idx = torch.tensor([enc.encode(prompt)], device=device)
        for name, kw in SETTINGS:
            g = torch.Generator(device=device).manual_seed(0)
            out = dec.generate(model, idx, 60, ctx, generator=g, **kw)
            print(f"  [{name}] {enc.decode(out[0].tolist())!r}")

    titre("7. Répétition : part des 4-grammes déjà vus (5 suites de 100 tokens par réglage)")
    for prompt in (PROMPTS[0], PROMPTS[2]):
        idx = torch.tensor([enc.encode(prompt)], device=device)
        print(f"  début : {prompt!r}")
        for name, kw in SETTINGS:
            reps, distinct = [], set()
            for seed in range(5):
                g = torch.Generator(device=device).manual_seed(seed)
                out = dec.generate(model, idx, 100, ctx, generator=g, **kw)
                gen = out[0, idx.shape[1] :].tolist()
                reps.append(x22.repetition(gen))
                distinct.add(tuple(gen))
            print(
                f"    {name:18s} : répétition moyenne {sum(reps) / len(reps):.3f} | suites distinctes {len(distinct)}/5"
            )

    if "--bench" in sys.argv:
        bench(model, device, t_load)
    return 0


def chrono(fn, device: str, n: int = 5) -> float:
    fn()
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    if device == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n


def bench(model, device: str, t_load: float) -> None:
    titre(f"8. Banc d'essai GPT-2 124M ({device}, float32)")
    machine = f"IA cloud Linux CPU {os.cpu_count()} vCPU, Python {platform.python_version()}"
    if device == "cuda":
        machine = f"GPU {torch.cuda.get_device_name(0)}"
    now = dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M")
    rows = [[now, machine, "chargement_s", "", "", f"{t_load:.3f}"]]
    g = torch.Generator().manual_seed(3)
    for B, T in ((1, 128), (1, 1024), (8, 128)):
        x = torch.randint(0, 50257, (B, T), generator=g).to(device)
        with torch.no_grad():
            s = chrono(lambda x=x: model(x), device)
        print(f"  forward B = {B}, T = {T:4d} : {s * 1e3:8.1f} ms")
        rows.append([now, machine, "forward_ms", B, T, f"{s * 1e3:.1f}"])
    idx = torch.tensor([[464, 3616, 286, 1204, 318]], device=device)  # « The meaning of life is »
    n_new = 50
    s = chrono(lambda: dec.generate(model, idx, n_new, 1024, temperature=0.0), device, n=2)
    print(f"  génération gloutonne, {n_new} tokens, sans cache : {n_new / s:6.1f} tokens/s")
    rows.append([now, machine, "generation_tokens_par_s", 1, n_new, f"{n_new / s:.1f}"])
    out = ROOT / "benchmarks" / "results" / f"s2_3_gpt2_{device}.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["date", "machine", "mesure", "B", "T", "valeur"])
        w.writerows(rows)
    print(f"  écrit : {out.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
