"""S3-5 : expériences avec notre Mistral et notre Gemma 3 (sorties réelles, modèles miniatures).

Pas de vrais poids : Mistral 7B pèse 14,5 Go en bfloat16, et les dépôts de Gemma 3 demandent
d'accepter une licence. Les nombres « calculés » viennent des configurations (formules vérifiées
par les tests) ; les nombres « mesurés » viennent de modèles miniatures à poids aléatoires,
comparés aux classes de transformers instanciées avec la même configuration.

uv run python python/s3/s3_5_experiences.py            # expériences (CPU ; pic mesuré 0,46 Gio)
uv run python python/s3/s3_5_experiences.py --bench    # + benchmarks/results/s3_5_mistral_gemma3_cpu.csv
"""

from __future__ import annotations

import csv
import datetime as dt
import math
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

from s3 import s3_4_olmo as OL  # noqa: E402
from s3 import s3_5_mistral_gemma3 as MG  # noqa: E402

S, F = MG.SLIDING, MG.FULL
# config.json de mistralai/Mistral-7B-v0.1, révision 27d67f1 (licence Apache-2.0)
MISTRAL_7B = {
    "model_type": "mistral",
    "vocab_size": 32000,
    "hidden_size": 4096,
    "intermediate_size": 14336,
    "num_hidden_layers": 32,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "max_position_embeddings": 32768,
    "rms_norm_eps": 1e-05,
    "rope_theta": 10000.0,
    "sliding_window": 4096,
    "tie_word_embeddings": False,
    "hidden_act": "silu",
}
MISTRAL_7B_TOTAL_SIZE = 14_483_464_192  # model.safetensors.index.json, même révision (bfloat16)


def nb(n: float) -> str:
    return f"{n:,.0f}".replace(",", " ")


def gio(n: float) -> str:
    return f"{n / 2**30:.2f} Gio"


def titre(t: str) -> None:
    print(f"\n## {t}", flush=True)


def rms(t: torch.Tensor) -> float:
    return float(t.detach().float().pow(2).mean().sqrt())


def perturb(model: torch.nn.Module, seed: int) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn(p.shape, generator=g) * 0.2)


def hf_twin(cfg, seed: int):
    """La classe transformers instanciée avec la même configuration, poids aléatoires."""
    import transformers

    common = dict(
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.d_model,
        intermediate_size=cfg.hidden_dim,
        num_hidden_layers=cfg.n_layers,
        num_attention_heads=cfg.n_heads,
        num_key_value_heads=cfg.n_kv_heads,
        max_position_embeddings=cfg.context_length,
        rms_norm_eps=cfg.rms_eps,
        tie_word_embeddings=cfg.tie_embeddings,
        bos_token_id=None,
        eos_token_id=None,
        pad_token_id=None,
        attn_implementation="eager",
    )
    if isinstance(cfg, MG.MistralConfig):
        h = transformers.MistralConfig(
            rope_theta=cfg.rope_theta, sliding_window=cfg.sliding_window, **common
        )
        cls = transformers.MistralForCausalLM
    else:
        h = transformers.Gemma3TextConfig(
            head_dim=cfg.head_dim,
            query_pre_attn_scalar=cfg.query_pre_attn_scalar,
            sliding_window=cfg.sliding_window,
            layer_types=list(cfg.layer_types),
            rope_parameters={
                F: {"rope_type": "default", "rope_theta": cfg.rope_theta},
                S: {"rope_type": "default", "rope_theta": cfg.rope_theta_local},
            },
            final_logit_softcapping=cfg.final_softcap,
            **common,
        )
        cls = transformers.Gemma3ForCausalLM
    torch.manual_seed(seed)
    ref = cls(h).eval()
    perturb(ref, seed)
    return ref


def twins(cfg, seed: int):
    ref = hf_twin(cfg, seed)
    ours = (MG.MistralModel if isinstance(cfg, MG.MistralConfig) else MG.Gemma3Model)(cfg).eval()
    MG.load_hf_weights(ours, ref.state_dict())
    return ours, ref


def mini_mistral(**kw) -> MG.MistralConfig:
    base = dict(
        vocab_size=97,
        d_model=64,
        n_layers=3,
        n_heads=4,
        n_kv_heads=2,
        hidden_dim=128,
        rms_eps=1e-5,
        context_length=4096,
        sliding_window=4,
    )
    base.update(kw)
    return MG.MistralConfig(**base)


def mini_gemma(**kw) -> MG.Gemma3Config:
    base = dict(
        vocab_size=97,
        d_model=48,
        n_layers=6,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        hidden_dim=96,
        context_length=4096,
        sliding_window=8,
        query_pre_attn_scalar=16,
    )
    base.update(kw)
    return MG.Gemma3Config(**base)


def ids(B: int, T: int, V: int, seed: int) -> torch.Tensor:
    return torch.randint(0, V, (B, T), generator=torch.Generator().manual_seed(seed))


# ------------------------------------------------------------------ sections


def section_configs() -> None:
    titre("1. Mistral 7B (config.json publié) et Gemma3TextConfig (défauts de transformers 5.27)")
    mis = MG.config_from_hf(MISTRAL_7B)
    gem = MG.Gemma3Config()
    lignes = [
        ("d_model", mis.d_model, gem.d_model),
        ("couches", mis.n_layers, gem.n_layers),
        ("têtes q / kv", f"{mis.n_heads} / {mis.n_kv_heads}", f"{gem.n_heads} / {gem.n_kv_heads}"),
        ("head_dim", mis.head_dim, gem.head_dim),
        ("n_heads × head_dim", mis.n_heads * mis.head_dim, gem.n_heads * gem.head_dim),
        ("largeur MLP", mis.hidden_dim, gem.hidden_dim),
        ("vocabulaire", mis.vocab_size, gem.vocab_size),
        ("fenêtre W", mis.sliding_window, gem.sliding_window),
        ("couches locales / globales", f"{mis.n_layers} / 0", _types(gem)),
        ("RoPE theta (global / local)", f"{mis.rope_theta:g}", _thetas(gem)),
        ("échelle des scores", f"1/√{mis.head_dim}", f"1/√{gem.query_pre_attn_scalar:g}"),
        ("tête liée", mis.tie_embeddings, gem.tie_embeddings),
    ]
    print(f"  {'':28s} {'Mistral-7B-v0.1':>16s} {'Gemma3TextConfig()':>20s}")
    for nom, a, b in lignes:
        print(f"  {nom:28s} {str(a):>16s} {str(b):>20s}")
    import transformers

    hcfg = transformers.MistralConfig(**{k: v for k, v in MISTRAL_7B.items() if k != "model_type"})
    with torch.device("meta"):
        n_hf = sum(p.numel() for p in transformers.MistralForCausalLM(hcfg).parameters())
        n_hf_g = sum(
            p.numel()
            for p in transformers.Gemma3ForCausalLM(transformers.Gemma3TextConfig()).parameters()
        )
    n = MG.count_params(mis)
    print(
        f"  Mistral 7B : {nb(n)} paramètres ; total_size de l'index / 2 (bfloat16) = "
        f"{nb(MISTRAL_7B_TOTAL_SIZE / 2)} ; transformers (meta) = {nb(n_hf)}"
    )
    ng = MG.count_params(gem)
    emb = gem.vocab_size * gem.d_model
    print(
        f"  Gemma3TextConfig() : {nb(ng)} paramètres (transformers, meta : {nb(n_hf_g)}),"
        f" dont table d'embedding {nb(emb)} ({emb / ng:.1%}) — liée : comptée une fois"
    )
    emb_m = mis.vocab_size * mis.d_model
    print(f"  Mistral 7B : embeddings + tête {nb(2 * emb_m)} ({2 * emb_m / n:.1%})")


def _types(cfg) -> str:
    return f"{cfg.layer_types.count(S)} / {cfg.layer_types.count(F)}"


def _thetas(cfg) -> str:
    return f"{cfg.rope_theta:g} / {cfg.rope_theta_local:g}"


def section_logits() -> None:
    titre("2. Nos logits contre transformers (miniatures, poids aléatoires, CPU, float32)")
    cas = [
        ("Mistral GQA, W = 4", mini_mistral()),
        ("Mistral MQA, W = 1", mini_mistral(n_kv_heads=1, sliding_window=1)),
        ("Mistral sans fenêtre", mini_mistral(sliding_window=None)),
        ("Gemma 3, 5 locales + 1 globale", mini_gemma()),
        ("Gemma 3, tête non liée", mini_gemma(tie_embeddings=False)),
        ("Gemma 3, plafond final 5", mini_gemma(final_softcap=5.0)),
    ]
    for i, (nom, cfg) in enumerate(cas):
        m, ref = twins(cfg, seed=20 + i)
        x = ids(2, 64, cfg.vocab_size, seed=i)
        with torch.no_grad():
            a, b = m(x), ref(x).logits
        print(
            f"  {nom:32s} T = 64  écart max {float((a - b).abs().max()):.2e}"
            f"  (|logit| max {float(b.abs().max()):.1f})"
        )
    g = load_file(ROOT / "golden" / "S3-5" / "gemma3_mini.safetensors")
    V, C, L, h, kv, hd, H, ctx, W, qpas = (int(v) for v in g["cfg"])
    th, thl, eps = (float(v) for v in g["hyper"])
    cfg = MG.Gemma3Config(
        vocab_size=V,
        d_model=C,
        n_layers=L,
        n_heads=h,
        n_kv_heads=kv,
        head_dim=hd,
        hidden_dim=H,
        rope_theta=th,
        rope_theta_local=thl,
        rms_eps=eps,
        context_length=ctx,
        sliding_window=W,
        layer_types=tuple(S if int(s) else F for s in g["sliding"]),
        query_pre_attn_scalar=qpas,
    )
    m = MG.load_hf_weights(
        MG.Gemma3Model(cfg).eval(), {k[3:]: v for k, v in g.items() if k.startswith("hf.")}
    )
    with torch.no_grad():
        e = float((m(g["idx"]) - g["out"]).abs().max())
    print(f"  tenseur doré golden/S3-5 (mini-Gemma 3, float64 à la main) : écart max {e:.2e}")


def section_champ_receptif() -> None:
    titre("3. Champ réceptif mesuré : changer UN jeton à distance d de la dernière position")
    print(
        "  écart max des logits de la dernière position (0 exactement : le jeton est hors de portée)"
    )
    for nom, cfg in (
        ("Mistral mini, 3 couches, W = 4", mini_mistral()),
        ("Gemma 3 mini, W = 8, 5 locales + 1 globale", mini_gemma()),
        ("Gemma 3 mini, W = 8, 6 locales", mini_gemma(layer_types=(S,) * 6)),
    ):
        m, _ = twins(cfg, seed=3)
        T = 64
        x = ids(1, T, cfg.vocab_size, seed=5)
        with torch.no_grad():
            base = m(x)[0, -1]
            sortie = []
            for d in (1, 9, 10, 42, 43, 63):
                y = x.clone()
                y[0, T - 1 - d] = (y[0, T - 1 - d] + 1) % cfg.vocab_size
                sortie.append(f"d={d}: {float((m(y)[0, -1] - base).abs().max()):.1e}")
        rf = MG.receptive_field(cfg)
        print(f"  {nom} (champ calculé {rf if rf == math.inf else nb(rf)})")
        print("    " + "  ".join(sortie))
    print(
        f"  Mistral 7B : 32 couches × (W - 1 = 4 095) = {nb(MG.receptive_field(MG.MistralConfig()))}"
    )


def decode(model, cache, prefix: torch.Tensor, n: int):
    """Décodage glouton pas à pas ; note les adresses du tampon k de la couche 0."""
    ptrs = set()
    with torch.no_grad():
        nxt = model(prefix, cache=cache)[:, -1].argmax(-1, keepdim=True)
        out = [nxt]
        t0 = time.perf_counter()
        for _ in range(n - 1):
            ptrs.add(cache.layers[0][0].data_ptr())
            nxt = model(nxt, cache=cache)[:, -1].argmax(-1, keepdim=True)
            out.append(nxt)
        s = time.perf_counter() - t0
    return torch.cat(out, dim=1), ptrs, s


def section_cache() -> None:
    titre("4. Le cache circulaire : mémoire fixe, aucune réallocation (mesuré)")
    cfg = mini_mistral(n_layers=4, sliding_window=64, d_model=128, hidden_dim=256)
    m, _ = twins(cfg, seed=7)
    prefix = ids(1, 16, cfg.vocab_size, seed=7)
    n = 600
    res = {}
    for nom, cache in (("anneau (S3-5)", MG.RingKVCache()), ("fenêtre (S3-4)", OL.WindowKVCache())):
        toks, ptrs, s = decode(m, cache, prefix, n)
        res[nom] = toks
        print(
            f"  {nom:15s} {n} jetons après 16 : cache {cache.nbytes()} octets, "
            f"{len(ptrs)} adresse(s) distincte(s) du tampon k (couche 0), {n / s:.0f} jetons/s"
        )
    sans = MG.generate(m, prefix, n, use_cache=False)[:, 16:]
    print(
        "  mêmes jetons : anneau = fenêtre S3-4 : "
        f"{torch.equal(res['anneau (S3-5)'], res['fenêtre (S3-4)'])}, "
        f"anneau = sans cache : {torch.equal(res['anneau (S3-5)'], sans)}"
    )
    print(
        f"  formule : {MG.kv_cache_bytes(cfg, 16 + n, bytes_per=4)} octets (4 couches × 63 cases)"
    )
    titre("5. Taille du cache KV (calculée, bfloat16, un seul texte)")
    mis = MG.MistralConfig()
    plein = MG.MistralConfig(sliding_window=None)
    print(f"  {'Mistral 7B':34s} {'T = 4 096':>12s} {'T = 8 192':>12s} {'T = 32 768':>12s}")
    for nom, c in (("sans fenêtre", plein), ("fenêtre 4 096, anneau", mis)):
        vals = "".join(f"{gio(MG.kv_cache_bytes(c, T)):>12s}" for T in (4096, 8192, 32768))
        print(f"  {nom:34s} {vals}")
    g = MG.Gemma3Config()
    L = g.n_layers
    variantes = (
        ("toutes globales", (F,) * L),
        ("3 locales : 1 globale", OL.olmo3_layer_types(L)),
        ("5 locales : 1 globale (défaut)", g.layer_types),
        ("toutes locales", (S,) * L),
    )
    print(
        f"  {'Gemma3TextConfig(), W = 4 096':34s} {'T = 8 192':>12s} {'T = 32 768':>12s} "
        f"{'T = 131 072':>12s}"
    )
    for nom, types in variantes:
        c = MG.Gemma3Config(layer_types=types)
        vals = "".join(f"{gio(MG.kv_cache_bytes(c, T)):>12s}" for T in (8192, 32768, 131072))
        print(f"  {nom:34s} {vals}")
    inv_l = MG.rope_inv_freq(g.head_dim, g.rope_theta_local)
    inv_g = MG.gemma_inv_freq(g.head_dim, g.rope_theta)
    inv_8 = MG.gemma_inv_freq(g.head_dim, g.rope_theta, {"rope_type": "linear", "factor": 8.0})
    print(
        "  plus longue période RoPE (2π / plus petite fréquence) : locales θ = 1e4 → "
        f"{nb(2 * math.pi / float(inv_l[-1]))} positions ; globales θ = 1e6 → "
        f"{nb(2 * math.pi / float(inv_g[-1]))} ; linéaire × 8 → {nb(2 * math.pi / float(inv_8[-1]))}"
    )


def section_normes() -> None:
    titre("6. Normes sandwich : la taille de la mise à jour ne dépend plus des poids (mesuré)")
    cfg = mini_gemma()
    m, _ = twins(cfg, seed=11)
    blk = m.layers[0]
    x = torch.randn(1, 32, cfg.d_model, generator=torch.Generator().manual_seed(1))
    cos, sin = MG.rope_cos_sin(torch.arange(32), m.inv_freq[S])
    pos = torch.arange(32)
    o0, d0 = blk.self_attn.o_proj.weight.clone(), blk.mlp.down_proj.weight.clone()
    print("  poids o_proj et down_proj × c ; RMS de ce que chaque branche ajoute au flux")
    print(
        f"  {'c':>6s} {'attn : pré-norme seule':>24s} {'sandwich':>10s} {'MLP : pré-norme seule':>23s}"
        f" {'sandwich':>10s}"
    )
    with torch.no_grad():
        for c in (1.0, 10.0, 100.0):
            blk.self_attn.o_proj.weight.copy_(o0 * c)
            blk.mlp.down_proj.weight.copy_(d0 * c)
            a = blk.self_attn(blk.input_layernorm(x), cos, sin, pos)
            f = blk.mlp(blk.pre_feedforward_layernorm(x))
            print(
                f"  {c:6g} {rms(a):24.3f} {rms(blk.post_attention_layernorm(a)):10.3f}"
                f" {rms(f):23.3f} {rms(blk.post_feedforward_layernorm(f)):10.3f}"
            )
        blk.self_attn.o_proj.weight.copy_(o0)
        blk.mlp.down_proj.weight.copy_(d0)
    w_a = blk.post_attention_layernorm.weight
    print(f"  (gain 1 + w de post_attention_layernorm : RMS {rms(1 + w_a):.3f})")

    titre("7. Gains en bfloat16 : stocker 1 + w ou w (mesuré)")
    g = 1 + 0.01 * torch.randn(100_000, generator=torch.Generator().manual_seed(0))
    llama = g.bfloat16().float()  # Llama stocke le gain lui-même
    gemma = 1 + (g - 1).bfloat16().float()  # Gemma stocke l'écart w, ajoute 1 en float32
    for nom, v in (("gain stocké (Llama)", llama), ("écart w stocké (Gemma)", gemma)):
        e = (v - g).abs()
        print(
            f"  {nom:24s} erreur max {float(e.max()):.1e}, moyenne {float(e.mean()):.1e},"
            f" {len(torch.unique(v))} valeurs distinctes sur 100 000"
        )
    print(
        "  (gains tirés autour de 1, écart-type 0,01 ; bfloat16 : 7 bits de mantisse stockés,"
        " pas de 2^-7 juste au-dessus de 1)"
    )
    p_l = torch.nn.Parameter(torch.ones(4))
    p_g = torch.nn.Parameter(torch.zeros(4))
    opt = torch.optim.AdamW([p_l, p_g], lr=1e-2, weight_decay=0.1)
    for _ in range(1000):
        opt.zero_grad()
        (0 * (p_l.sum() + p_g.sum())).backward()
        opt.step()
    print(
        f"  AdamW, décroissance 0,1, lr 1e-2, gradient nul, 1 000 pas : gain Llama "
        f"{p_l[0].item():.3f}, gain Gemma 1 + w = {1 + p_g[0].item():.3f}"
    )
    x = torch.linspace(-6, 6, 100_001)
    d = (torch.nn.functional.gelu(x, approximate="tanh") - torch.nn.functional.gelu(x)).abs()
    print(
        f"  GeGLU : |gelu tanh − gelu exacte| ≤ {float(d.max()):.1e} sur [−6, 6], atteint en "
        f"x = {float(x[d.argmax()]):.2f}"
    )


def bench() -> None:
    titre("8. Banc d'essai CPU (miniatures, float32) : décodage avec les trois caches")
    machine = f"IA cloud Linux CPU {os.cpu_count()} vCPU, Python {platform.python_version()}"
    now = dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M")
    rows = []
    base = dict(d_model=256, n_layers=6, n_heads=8, n_kv_heads=2, hidden_dim=768, vocab_size=512)
    torch.manual_seed(0)
    for T in (256, 1024):
        for nom, cfg in (
            ("mistral_W128", mini_mistral(sliding_window=128, **base)),
            ("gemma3_W128", mini_gemma(sliding_window=128, head_dim=32, **base)),
        ):
            m = (MG.MistralModel if nom.startswith("mistral") else MG.Gemma3Model)(cfg).eval()
            x = ids(1, T, cfg.vocab_size, seed=1)
            with torch.no_grad():
                m(x)
                t0 = time.perf_counter()
                for _ in range(3):
                    m(x)
                s = (time.perf_counter() - t0) / 3
            print(f"  forward {nom:13s} B = 1, T = {T:4d} : {s * 1e3:8.1f} ms")
            rows.append([now, machine, f"forward_ms_{nom}", 1, T, f"{s * 1e3:.1f}"])
    n = 1000
    cfg = mini_mistral(sliding_window=128, **base)
    m = MG.MistralModel(cfg).eval()
    plein = MG.MistralModel(mini_mistral(sliding_window=None, **base)).eval()
    plein.load_state_dict(m.state_dict())
    prefix = ids(1, 16, cfg.vocab_size, seed=2)
    for nom, model, cache in (
        ("anneau_W128", m, MG.RingKVCache()),
        ("fenetre_S3_4_W128", m, OL.WindowKVCache()),
        ("global_sans_fenetre", plein, MG.RingKVCache()),
    ):
        _, ptrs, s = decode(model, cache, prefix, n)
        print(
            f"  décodage {nom:20s} {n} jetons : {n / s:7.1f} jetons/s, cache final "
            f"{cache.nbytes() / 2**20:6.2f} Mio, {len(ptrs)} adresse(s) du tampon k"
        )
        rows.append([now, machine, f"decodage_{nom}_tokens_par_s", 1, 16 + n, f"{n / s:.1f}"])
        rows.append([now, machine, f"cache_{nom}_mio", 1, 16 + n, f"{cache.nbytes() / 2**20:.2f}"])
    out = ROOT / "benchmarks" / "results" / "s3_5_mistral_gemma3_cpu.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["date", "machine", "mesure", "B", "T", "valeur"])
        w.writerows(rows)
    print(f"  écrit : {out.relative_to(ROOT)}")


def main() -> int:
    torch.manual_seed(0)
    torch.set_grad_enabled(False)
    import transformers

    transformers.utils.logging.set_verbosity_error()
    section_configs()
    section_logits()
    section_champ_receptif()
    section_cache()
    with torch.enable_grad():
        section_normes()
    if "--bench" in sys.argv:
        bench()
    return 0


if __name__ == "__main__":
    sys.exit(main())
