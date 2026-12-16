"""S3-6 : expériences avec notre GPT-OSS (sorties réelles ; vrais poids des blocs 0 et 1).

Les nombres « calculés » viennent de la configuration de gpt-oss-20b (formules vérifiées par les
tests). Les nombres « mesurés » viennent des vrais tenseurs lus par scripts/telecharger_gptoss.py
(puits et routeurs des 24 couches, blocs 0 et 1 entiers, experts en MXFP4) sur de vrais textes, ou
de modèles miniatures comparés à transformers. Le modèle complet (20,9 milliards de paramètres) ne
tient pas en mémoire : rien ici ne prétend mesurer gpt-oss-20b en entier.

uv run python scripts/telecharger_gptoss.py               # une fois, environ 1 Go
uv run python python/s3/s3_6_experiences.py               # expériences (CPU)
uv run python python/s3/s3_6_experiences.py --bench       # + benchmarks/results/s3_6_gpt_oss_cpu.csv
"""

from __future__ import annotations

import csv
import datetime as dt
import importlib.util
import math
import os
import platform
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

from s3 import s3_6_gpt_oss as GO  # noqa: E402
from s3.s3_1_llama import apply_rope, repeat_kv  # noqa: E402

S, F = GO.SLIDING, GO.FULL
GPTOSS = ROOT / "data" / "weights" / "gptoss-20b"
TOTAL_SIZE = 13_761_264_768  # model.safetensors.index.json de gpt-oss-20b, révision 6cee5e8


def nb(n: float) -> str:
    return f"{n:,.0f}".replace(",", " ")


def gio(n: float) -> str:
    return f"{n / 2**30:.2f} Gio"


def titre(t: str) -> None:
    print(f"\n## {t}", flush=True)


def telechargeur():
    spec = importlib.util.spec_from_file_location("tg", ROOT / "scripts" / "telecharger_gptoss.py")
    tg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tg)
    return tg


def tests_module():
    """Les jumeaux transformers des tests (hf_config, twins, cfg, ids) : une seule définition."""
    if str(ROOT / "tests") not in sys.path:
        sys.path.insert(0, str(ROOT / "tests"))
    import test_s3_6_gpt_oss

    return test_s3_6_gpt_oss


# ------------------------------------------------------------------ 1. la configuration


def section_config() -> None:
    titre("1. gpt-oss-20b : paramètres, actifs, octets du fichier, cache KV (calculés)")
    c = GO.GptOssConfig()
    tot, act = GO.count_params(c), GO.active_params(c)
    C, h, kv, hd, E = c.d_model, c.n_heads, c.n_kv_heads, c.head_dim, c.n_experts
    attn = C * h * hd + 2 * C * kv * hd + h * hd * C + (h * hd + 2 * kv * hd + C) + h
    experts = c.n_layers * E * GO._per_expert(c)
    print(f"  paramètres            : {nb(tot)}")
    print(f"  dont experts          : {nb(experts)} ({experts / tot:.1%})")
    print(f"  dont attention        : {nb(c.n_layers * attn)} ({c.n_layers * attn / tot:.1%})")
    print(f"  embedding + tête      : {nb(2 * c.vocab_size * C)} (non liés)")
    print(f"  routeurs              : {nb(c.n_layers * (E * C + E))}")
    print(f"  actifs par jeton      : {nb(act)} ({act / tot:.1%}) : {c.top_k} experts sur {E}")
    fichier = GO.checkpoint_bytes(c)
    print(f"  octets du fichier     : {nb(fichier)} (total_size de l'index : {nb(TOTAL_SIZE)})")
    print(f"  tout en bfloat16      : {gio(2 * tot)} ; tout en float32 : {gio(4 * tot)}")
    mat = c.n_layers * E * 3 * C * c.hidden_dim
    print(
        f"  matrices des experts  : {gio(2 * mat)} en bfloat16 -> {gio(mat // 2 + mat // 32)} "
        f"en MXFP4 ({8 * (mat // 2 + mat // 32) / mat:.2f} bits par nombre)"
    )
    print("  cache KV en bfloat16, un texte (anneau : 127 cases par couche glissante)")
    toutes_globales = GO.GptOssConfig(layer_types=(F,) * 24)
    for T in (4096, 32768, 131072):
        a, b = GO.kv_cache_bytes(c, T), GO.kv_cache_bytes(toutes_globales, T)
        print(f"    T = {T:6d} : {gio(a)} (24 couches globales : {gio(b)}, × {b / a:.2f})")


# ------------------------------------------------------------------ 2. les vrais puits


def section_puits(ex) -> None:
    titre("4. Les vrais puits des 24 couches (64 têtes chacune, mesurés dans le fichier)")
    print("  couche  type        min     médiane   max     exp(médiane)")
    for i in range(24):
        s = ex[f"model.layers.{i}.self_attn.sinks"].float()
        kind = "glissante" if i % 2 == 0 else "globale"
        med = s.median().item()
        print(
            f"  {i:6d}  {kind:9s} {s.min().item():7.2f}  {med:7.2f}  {s.max().item():7.2f}"
            f"  {math.exp(med):10.2f}"
        )
    gl = torch.stack([ex[f"model.layers.{i}.self_attn.sinks"].float() for i in range(0, 24, 2)])
    gb = torch.stack([ex[f"model.layers.{i}.self_attn.sinks"].float() for i in range(1, 24, 2)])
    print(
        f"  médiane des couches glissantes : {gl.median().item():.2f} ; "
        f"des couches globales : {gb.median().item():.2f}"
    )
    print("  biais des routeurs (32 par couche) : écart max - min, couches 0, 1, 12, 23")
    for i in (0, 1, 12, 23):
        b = ex[f"model.layers.{i}.mlp.router.bias"].float()
        print(f"    couche {i:2d} : de {b.min().item():6.2f} à {b.max().item():6.2f}")


# ------------------------------------------------------------------ 3. blocs 0 et 1 sur du texte


def reduced(ex):
    keep = ex["embed.ids"].tolist()
    c = GO.GptOssConfig(vocab_size=len(keep), n_layers=2)
    sd = {k: v for k, v in ex.items() if k.startswith(("model.layers.0.", "model.layers.1."))}
    sd["model.norm.weight"] = ex["model.norm.weight"]
    sd["model.embed_tokens.weight"] = ex["embed.rows"]
    sd["lm_head.weight"] = torch.zeros(len(keep), 2880, dtype=torch.bfloat16)
    m = GO.GptOssModel(c).eval()
    GO.load_hf_weights(m, sd)
    return m, {t: i for i, t in enumerate(keep)}


def attention_probs(attn: GO.Attention, x, cos, sin, pos) -> torch.Tensor:
    """Les poids d'attention (B, h, T, T) de cette couche, puits compris (somme < 1)."""
    B, T, _ = x.shape
    hd = attn.head_dim
    q = attn.q_proj(x).view(B, T, attn.n_heads, hd).transpose(1, 2)
    k = attn.k_proj(x).view(B, T, attn.n_kv_heads, hd).transpose(1, 2)
    q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    k = repeat_kv(k, attn.n_heads // attn.n_kv_heads)
    sc = (q @ k.transpose(-2, -1)) * attn.scaling
    sc = sc.masked_fill(~GO.window_mask(pos, pos, attn.window), float("-inf"))
    return GO.sink_softmax(sc, attn.sinks)


def section_vrais_blocs(ex) -> None:
    titre("6. Vrais blocs 0 (glissant) et 1 (global) sur du vrai texte (mesuré)")
    import transformers

    transformers.utils.logging.set_verbosity_error()
    tg = telechargeur()
    textes = tg.token_ids(GPTOSS / "tokenizer.json")
    m, remap = reduced(ex)
    long = torch.tensor([[remap[i] for i in textes[-1]]])
    T = long.shape[1]
    print(f"  texte long : {T} jetons (fenêtre glissante : 128)")

    # même calcul que transformers ? (le test le vérifie aussi, à 1e-5 relatif)
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssRotaryEmbedding

    hc = tests_module().hf_config(m.cfg)  # la même configuration, côté transformers
    with torch.device("meta"):
        ref = transformers.GptOssModel(hc)
    shared = {k: v for k, v in m.state_dict().items() if k != "lm_head.weight"}
    ref.load_state_dict(shared, assign=True)
    ref.rotary_emb = GptOssRotaryEmbedding(hc)
    ref.eval()
    h, router_logits = m.trunk(long)
    r = ref(long).last_hidden_state
    print(
        f"  écart max à transformers (état caché final) : {(h - r).abs().max().item():.2e} "
        f"pour |h| max {r.abs().max().item():.1f}"
    )
    del ref, shared, r

    # masse absorbée par les puits, tête par tête
    captured = {}

    def hook(mod, args):
        captured[id(mod)] = args

    hs = [blk.self_attn.register_forward_pre_hook(hook) for blk in m.layers]
    counts = {"gate": 0, "up": 0, "n": 0}
    original = GO.clamped_swiglu

    def counting(gu, alpha, limit):
        counts["gate"] += int((gu[..., 0::2] > limit).sum())
        counts["up"] += int((gu[..., 1::2].abs() > limit).sum())
        counts["n"] += gu[..., 0::2].numel()
        return original(gu, alpha, limit)

    GO.clamped_swiglu = counting
    try:
        m.trunk(long)
    finally:
        GO.clamped_swiglu = original
        for hk in hs:
            hk.remove()
    for i, blk in enumerate(m.layers):
        x, cos, sin, pos = captured[id(blk.self_attn)][:4]
        p = attention_probs(blk.self_attn, x, cos, sin, pos)[0]  # (h, T, T)
        sink = 1 - p.sum(-1)  # (h, T)
        par_tete = sink.mean(-1)
        top = par_tete.topk(3)
        kind = "glissante" if blk.self_attn.window else "globale"
        print(
            f"  couche {i} ({kind}) : part moyenne absorbée par le puits {sink.mean().item():.3f} ; "
            f"têtes les plus « vides » {top.indices.tolist()} "
            f"({', '.join(f'{v:.2f}' for v in top.values.tolist())})"
        )
        print(
            f"    positions 0-15 : {sink[:, :16].mean().item():.3f} ; "
            f"positions 128-{T - 1} : {sink[:, 128:].mean().item():.3f} ; "
            f"poids moyen sur le jeton 0 (positions ≥ 1) : {p[:, 1:, 0].mean().item():.3f}"
        )
    print(
        f"  SwiGLU borné, experts réellement appelés : porte > 7 pour {counts['gate']} valeurs, "
        f"|up| > 7 pour {counts['up']}, sur {nb(counts['n'])}"
    )

    # routage réel
    for i, logits in enumerate(router_logits):
        idx = logits.topk(4, dim=-1).indices
        w = logits.topk(4, dim=-1).values.softmax(-1)
        load = torch.bincount(idx.flatten(), minlength=32)
        print(
            f"  couche {i} : {int((load > 0).sum())} experts sur 32 utilisés par {T} jetons ; "
            f"le plus chargé {int(load.max())} fois (uniforme : {4 * T / 32:.0f}) ; "
            f"poids du 1er choisi en moyenne {w[:, 0].mean().item():.2f}"
        )
        loss = GO.load_balancing_loss([logits], 32, 4).item()
        print(f"    perte d'équilibrage de la couche : {loss:.3f} (4,000 si P uniforme)")
    both = GO.load_balancing_loss(router_logits, 32, 4).item()
    print(f"  perte des deux couches mises en commun : {both:.3f} ; × 0,9 = {0.9 * both:.3f}")


# ------------------------------------------------------------------ 4. YaRN


def section_yarn() -> None:
    titre("2. YaRN de gpt-oss-20b : quelles paires sont gardées, divisées, entre les deux")
    c = GO.GptOssConfig()
    inv, af = GO.rope_tables(c)
    base = 1.0 / c.rope_theta ** (torch.arange(0, 64, 2).float() / 64)
    ratio = (base / inv).tolist()
    tours = (4096 * base / (2 * math.pi)).tolist()
    gardees = [i for i, r in enumerate(ratio) if abs(r - 1) < 1e-6]
    divisees = [i for i, r in enumerate(ratio) if abs(r - 32) < 1e-4]
    rampe = [i for i in range(32) if i not in gardees and i not in divisees]
    print(f"  32 paires ; gardées : {gardees[0]}..{gardees[-1]} ({len(gardees)})")
    print(f"  divisées par 32 : {divisees[0]}..{divisees[-1]} ({len(divisees)})")
    print(f"  sur la rampe : {rampe}")
    for i in (0, gardees[-1], rampe[0], rampe[-1], 31):
        print(
            f"    paire {i:2d} : {tours[i]:9.2f} tours en 4 096 positions, "
            f"longueur d'onde {2 * math.pi / base[i].item():12.1f} -> "
            f"{2 * math.pi / inv[i].item():12.1f} positions (÷ {1 / ratio[i]:.4f})"
        )
    print(f"  facteur d'attention : {af:.4f} sur cos et sin, donc × {af**2:.4f} sur chaque score")


# ------------------------------------------------------------------ 5. MXFP4


def section_mxfp4(ex) -> None:
    titre("5. MXFP4 : les vrais experts du bloc 0 (mesuré)")
    blocks = ex["model.layers.0.mlp.experts.down_proj_blocks"]
    scales = ex["model.layers.0.mlp.experts.down_proj_scales"]
    codes = torch.cat([(blocks & 0x0F).flatten(), (blocks >> 4).flatten()]).long()
    freq = torch.bincount(codes, minlength=16).double() / codes.numel()
    print("  fréquence de chaque code FP4 (down_proj, 32 experts) :")
    for half in (range(8), range(8, 16)):
        print("    " + "  ".join(f"{GO.FP4_VALUES[i]:+4.1f}:{freq[i].item():5.1%}" for i in half))
    e = scales.flatten().long() - 127
    vals, cnt = torch.unique(e, return_counts=True)
    print(
        f"  exposants des blocs : de 2^{int(vals.min())} à 2^{int(vals.max())} ; le plus "
        f"fréquent 2^{int(vals[cnt.argmax()])} ({cnt.max().item() / e.numel():.1%} des blocs)"
    )
    print(
        f"  codes « -0 » (8) : {freq[8].item():.1%} : le signe des petits poids négatifs est gardé"
    )
    n_blocs = n_octets = blocs_egaux = octets_egaux = 0
    for name in ("gate_up_proj", "down_proj"):
        bl = ex[f"model.layers.0.mlp.experts.{name}_blocks"]
        sc = ex[f"model.layers.0.mlp.experts.{name}_scales"]
        for e in range(bl.shape[0]):  # expert par expert : peu de mémoire
            b2, s2 = GO.mxfp4_encode(GO.mxfp4_decode(bl[e], sc[e]))
            n_blocs, blocs_egaux = n_blocs + sc[e].numel(), blocs_egaux + int((s2 == sc[e]).sum())
            n_octets, octets_egaux = (
                n_octets + bl[e].numel(),
                octets_egaux + int((b2 == bl[e]).sum()),
            )
    print(
        f"  décoder puis ré-encoder les 64 matrices d'experts du bloc 0 : exposants identiques "
        f"{nb(blocs_egaux)} / {nb(n_blocs)}, octets identiques {nb(octets_egaux)} / {nb(n_octets)}"
    )
    # et si on quantifiait une matrice stockée en bfloat16 ? (q_proj du bloc 0)
    q = ex["model.layers.0.self_attn.q_proj.weight"].float()
    qb, qs = GO.mxfp4_encode(q)
    qq = GO.mxfp4_decode(qb, qs)
    err = ((qq - q).pow(2).mean().sqrt() / q.pow(2).mean().sqrt()).item()
    print(
        f"  q_proj du bloc 0 (gardée en bfloat16 par OpenAI) passée en MXFP4 : erreur RMS "
        f"relative {err:.3f} ; {q.numel() * 2 / 2**20:.1f} Mio -> "
        f"{(qb.numel() + qs.numel()) / 2**20:.1f} Mio"
    )
    g = torch.Generator().manual_seed(0)
    gauss = torch.randn(4096, 2880, generator=g)
    gb, gs = GO.mxfp4_encode(gauss)
    gq = GO.mxfp4_decode(gb, gs)
    errg = ((gq - gauss).pow(2).mean().sqrt() / gauss.pow(2).mean().sqrt()).item()
    print(f"  même mesure sur une gaussienne de même taille : {errg:.3f}")


# ------------------------------------------------------------------ 6. miniatures


def section_miniatures() -> None:
    titre("3. Miniatures contre transformers (poids aléatoires, mesuré)")
    import transformers

    transformers.utils.logging.set_verbosity_error()
    T = tests_module()
    for nom, kw in (
        ("base", {}),
        ("RoPE ordinaire", {"rope_scaling": None}),
        ("bornes actives (0,5)", {"swiglu_limit": 0.5}),
        ("toutes globales", {"layer_types": (F, F, F, F)}),
    ):
        m, ref = T.twins(T.cfg(**kw), seed=21)
        x = T.ids(2, 12, seed=21)
        a, b = m(x), ref(x).logits
        print(
            f"  {nom:22s} : écart max {(a - b).abs().max().item():.2e} (|logit| max {b.abs().max().item():.1f})"
        )
    m, ref = T.twins(T.cfg(), seed=5)
    idx = T.ids(1, 3, seed=5)
    ours = GO.generate(m, idx, 12)
    theirs = ref.generate(idx, max_new_tokens=12, do_sample=False, min_new_tokens=12)
    print(
        f"  génération gloutonne, 12 jetons : {ours[0].tolist()} ; égale : {torch.equal(ours, theirs)}"
    )
    cache = GO.RingKVCache()
    m(T.ids(1, 40, seed=3), cache=cache)
    print(
        f"  cache après 40 jetons : {cache.nbytes()} octets = kv_cache_bytes "
        f"{GO.kv_cache_bytes(m.cfg, 40, bytes_per=4)} (2 couches de 3 cases, 2 de 40)"
    )


# ------------------------------------------------------------------ 7. banc d'essai


def bench() -> None:
    titre("7. Banc d'essai CPU (miniatures, float32)")
    machine = f"IA cloud Linux CPU {os.cpu_count()} vCPU, Python {platform.python_version()}"
    now = dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M")
    rows = []
    base = dict(
        vocab_size=512,
        d_model=256,
        n_layers=4,
        n_heads=8,
        n_kv_heads=2,
        head_dim=32,
        hidden_dim=256,
        n_experts=8,
        sliding_window=128,
        rope_theta=1e4,
        rope_scaling={**GO.YARN_20B, "factor": 4.0, "original_max_position_embeddings": 1024},
        context_length=4096,
    )
    torch.manual_seed(0)
    for k in (1, 2, 4, 8):
        m = GO.GptOssModel(GO.GptOssConfig(top_k=k, **base)).eval()
        x = torch.randint(0, 512, (1, 512), generator=torch.Generator().manual_seed(1))
        m(x)
        t0 = time.perf_counter()
        for _ in range(3):
            m(x)
        s = (time.perf_counter() - t0) / 3
        print(f"  forward T = 512, {k} expert(s) sur 8 par jeton : {s * 1e3:7.1f} ms")
        rows.append([now, machine, f"forward_ms_top{k}_sur_8", 1, 512, f"{s * 1e3:.1f}"])
    m = GO.GptOssModel(GO.GptOssConfig(top_k=2, **base)).eval()
    n = 600
    prefix = torch.randint(0, 512, (1, 16), generator=torch.Generator().manual_seed(2))
    for nom, cfg_kw in (("alterne_W128", {}), ("toutes_globales", {"layer_types": (F,) * 4})):
        mm = GO.GptOssModel(GO.GptOssConfig(top_k=2, **base, **cfg_kw)).eval()
        mm.load_state_dict(m.state_dict())
        cache = GO.RingKVCache()
        t0 = time.perf_counter()
        step = mm(prefix, cache=cache)[:, -1:].argmax(-1)
        for _ in range(n - 1):
            step = mm(step, cache=cache)[:, -1:].argmax(-1)
        s = time.perf_counter() - t0
        print(
            f"  décodage {nom:16s} {n} jetons : {n / s:6.1f} jetons/s, cache final "
            f"{cache.nbytes() / 2**20:5.2f} Mio"
        )
        rows.append([now, machine, f"decodage_{nom}_tokens_par_s", 1, 16 + n, f"{n / s:.1f}"])
        rows.append([now, machine, f"cache_{nom}_mio", 1, 16 + n, f"{cache.nbytes() / 2**20:.2f}"])
    out = ROOT / "benchmarks" / "results" / "s3_6_gpt_oss_cpu.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["date", "machine", "mesure", "B", "T", "valeur"])
        w.writerows(rows)
    print(f"  écrit : {out.relative_to(ROOT)}")


def main() -> int:
    torch.manual_seed(0)
    torch.set_grad_enabled(False)
    section_config()
    section_yarn()
    section_miniatures()
    if not (GPTOSS / "extraits.safetensors").exists():
        print("\nextraits absents : uv run python scripts/telecharger_gptoss.py (sections 4, 5, 6)")
        return 1
    ex = load_file(str(GPTOSS / "extraits.safetensors"))
    section_puits(ex)
    section_mxfp4(ex)
    section_vrais_blocs(ex)
    del ex
    if "--bench" in sys.argv:
        bench()
    pic = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    print(f"\npic de mémoire résidente du processus : {pic:.2f} Gio")
    return 0


if __name__ == "__main__":
    sys.exit(main())
