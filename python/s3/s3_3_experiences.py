"""S3-3 : expériences avec notre DeepSeek-V3 (sorties réelles, CPU).

Prérequis :
    uv run python scripts/telecharger_deepseek_biais.py   # config.json et biais réels (61 Ko)

uv run python python/s3/s3_3_experiences.py                  # expériences (CPU)
uv run python python/s3/s3_3_experiences.py --bench          # + benchmarks/results/s3_3_deepseek_<device>.csv
uv run python python/s3/s3_3_experiences.py --device cuda    # sur GPU NVIDIA (non exécuté par l'IA)

Le vrai modèle ne tient pas en mémoire : les calculs de modèle se font sur des configurations
miniatures (poids aléatoires, ou entraînés quelques minutes sur le petit corpus du dépôt) ; les
chiffres du vrai DeepSeek-V3 viennent de son config.json et de ses biais de routage.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

from s3 import s3_3_deepseek as DS  # noqa: E402

REEL = ROOT / "data" / "weights" / "deepseek-v3-biais"
CORPUS = ROOT / "data" / "corpus"


def nb(n: float) -> str:
    """Entier avec espaces des milliers : 671 026 419 200."""
    return f"{n:,.0f}".replace(",", " ")


def titre(t: str) -> None:
    print(f"\n## {t}")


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


def mini_cfg(**kw) -> DS.DeepSeekV3Config:
    base = dict(
        vocab_size=29, d_model=32, n_layers=3, n_heads=4, q_lora_rank=12, kv_lora_rank=10,
        qk_nope_head_dim=8, qk_rope_head_dim=4, v_head_dim=6, d_ff=40, moe_d_ff=12,
        n_routed_experts=8, n_shared_experts=1, top_k=2, n_group=4, topk_group=2,
        first_k_dense=1, norm_topk_prob=True, routed_scaling_factor=2.5, rope_theta=1e4,
        rope_interleave=True, rms_eps=1e-6, context_length=64, tie_embeddings=False,
    )  # fmt: skip
    base.update(kw)
    return DS.DeepSeekV3Config(**base)


def hf_twin(cfg: DS.DeepSeekV3Config, seed: int):
    import transformers

    hcfg = transformers.DeepseekV3Config(
        vocab_size=cfg.vocab_size, hidden_size=cfg.d_model, intermediate_size=cfg.d_ff,
        moe_intermediate_size=cfg.moe_d_ff, num_hidden_layers=cfg.n_layers,
        num_attention_heads=cfg.n_heads, num_key_value_heads=cfg.n_heads,
        q_lora_rank=cfg.q_lora_rank, kv_lora_rank=cfg.kv_lora_rank,
        qk_nope_head_dim=cfg.qk_nope_head_dim, qk_rope_head_dim=cfg.qk_rope_head_dim,
        v_head_dim=cfg.v_head_dim, n_routed_experts=cfg.n_routed_experts,
        n_shared_experts=cfg.n_shared_experts, num_experts_per_tok=cfg.top_k,
        n_group=cfg.n_group, topk_group=cfg.topk_group, first_k_dense_replace=cfg.first_k_dense,
        norm_topk_prob=cfg.norm_topk_prob, routed_scaling_factor=cfg.routed_scaling_factor,
        rope_theta=cfg.rope_theta, rope_interleave=cfg.rope_interleave,
        rms_norm_eps=cfg.rms_eps, max_position_embeddings=cfg.context_length,
        tie_word_embeddings=False, bos_token_id=None, eos_token_id=None, pad_token_id=None,
        attn_implementation="eager",
    )  # fmt: skip
    torch.manual_seed(seed)
    ref = transformers.DeepseekV3ForCausalLM(hcfg).eval()
    with torch.no_grad():
        for p in ref.parameters():
            p.add_(torch.randn_like(p) * 0.2)
        for name, b in ref.named_buffers():
            if name.endswith("e_score_correction_bias"):
                b.copy_(torch.randn_like(b) * 0.1)
    return ref


# ------------------------------------------------------------------ 1-2 le vrai DeepSeek-V3


def vrai_modele(cfg: DS.DeepSeekV3Config) -> None:
    titre("1. DeepSeek-V3 compté depuis son config.json (révision e815299)")
    C, V = cfg.d_model, cfg.vocab_size
    total, active = DS.count_params(cfg), DS.active_params(cfg)
    n_moe = cfg.n_layers - cfg.first_k_dense
    blk = DS.MLAttention(DS.DeepSeekV3Config(**{**cfg.__dict__, "n_layers": 1}))
    attn = sum(p.numel() for p in blk.parameters())
    del blk
    expert = 3 * C * cfg.moe_d_ff
    parts = [
        ("embeddings (entrée)", V * C),
        ("tête de sortie", V * C),
        (f"attention MLA ({cfg.n_layers} blocs)", cfg.n_layers * attn),
        (f"MLP denses ({cfg.first_k_dense} blocs)", cfg.first_k_dense * 3 * C * cfg.d_ff),
        (
            f"experts routés ({n_moe} × {cfg.n_routed_experts})",
            n_moe * cfg.n_routed_experts * expert,
        ),
        (f"experts partagés ({n_moe})", n_moe * cfg.n_shared_experts * expert),
        (f"routeurs ({n_moe})", n_moe * cfg.n_routed_experts * C),
    ]
    rest = total - sum(n for _, n in parts)
    for nom, n in parts + [("RMSNorm", rest)]:
        print(f"  {nom:32s} {nb(n):>17s}  ({n / total:6.2%})")
    print(f"  total                            {nb(total):>17s}  (annoncé : 671 milliards)")
    print(f"  activés par jeton                {nb(active):>17s}  (annoncé : 36,6 milliards)")
    print(f"  part activée : {active / total:.2%} ; un expert routé : {nb(expert)} paramètres")
    print(f"  attention d'un bloc : {nb(attn)} ; un expert : {expert / attn:.2f} attention")


def cache_reel(cfg: DS.DeepSeekV3Config) -> None:
    titre("2. Cache par jeton : MLA contre une attention qui garderait k et v par tête")
    r, rp, h = cfg.kv_lora_rank, cfg.qk_rope_head_dim, cfg.n_heads
    per_mha = h * (cfg.qk_head_dim + cfg.v_head_dim)
    print(
        f"  valeurs par jeton et par bloc : MLA {r} + {rp} = {r + rp} ; k et v par tête {nb(per_mha)}"
    )
    for T in (1, 4096, 32768, 131072):
        mla = DS.mla_cache_bytes(cfg, T)
        mha = DS.mha_cache_bytes(cfg, T)
        print(
            f"  {nb(T):>7s} jetons, bfloat16 : MLA {nb(mla / 2**20):>7s} Mio"
            f"  k et v par tête {nb(mha / 2**20):>9s} Mio  (rapport {mha / mla:.2f})"
        )


# ------------------------------------------------------------------ 3-4 code, absorption


CAS = {
    "base": {},
    "q_sans_lora": {"q_lora_rank": None},
    "rope_moities": {"rope_interleave": False},
    "sans_normalisation": {"norm_topk_prob": False},
    "un_groupe": {"n_group": 1, "topk_group": 1},
    "deux_partages": {"n_shared_experts": 2, "first_k_dense": 0},
}


def contre_transformers() -> None:
    titre("3. Notre code contre DeepseekV3ForCausalLM (mini-config, poids aléatoires, float32)")
    for nom, kw in CAS.items():
        cfg = mini_cfg(**kw)
        ref = hf_twin(cfg, seed=16)
        ours = DS.DeepSeekV3Model(cfg).eval()
        DS.load_hf_weights(ours, DS.convert_hf(ref.state_dict()))
        idx = torch.randint(0, cfg.vocab_size, (3, 11), generator=torch.Generator().manual_seed(17))
        theirs = ref(idx).logits
        gaps = [(ours(idx, absorb=a) - theirs).abs().max().item() for a in (False, True)]
        print(
            f"  {nom:20s} écart max naïve {gaps[0]:.2e}, absorbée {gaps[1]:.2e}"
            f"  (|logit| max {theirs.abs().max().item():.1f})"
        )
    g = load_file(str(ROOT / "golden" / "S3-3" / "deepseek_mini.safetensors"))
    V, C, L, h, qr, r, nope, rope, v, H, Hm, E, S, K, G, TG, dense, ctx = g["cfg"].tolist()
    theta, eps, scale = g["hyper"].tolist()
    cfg = DS.DeepSeekV3Config(
        vocab_size=V, d_model=C, n_layers=L, n_heads=h, q_lora_rank=qr, kv_lora_rank=r,
        qk_nope_head_dim=nope, qk_rope_head_dim=rope, v_head_dim=v, d_ff=H, moe_d_ff=Hm,
        n_routed_experts=E, n_shared_experts=S, top_k=K, n_group=G, topk_group=TG,
        first_k_dense=dense, routed_scaling_factor=scale, rope_theta=theta, rms_eps=eps,
        context_length=ctx,
    )  # fmt: skip
    model = DS.DeepSeekV3Model(cfg).eval()
    DS.load_hf_weights(model, {k.removeprefix("w."): t for k, t in g.items() if k.startswith("w.")})
    gaps = [(model(g["idx"], absorb=a) - g["out"]).abs().max().item() for a in (False, True)]
    print(
        f"  tenseur doré golden/S3-3 (float64 à la main) : naïve {gaps[0]:.2e}, absorbée {gaps[1]:.2e}"
    )


def absorption(device: str) -> list[list]:
    titre("4. Absorption : même résultat, autre coût (une attention MLA, un pas de décodage)")
    cfg = DS.DeepSeekV3Config(
        vocab_size=100, d_model=1024, n_layers=1, n_heads=16, q_lora_rank=384, kv_lora_rank=256,
        qk_nope_head_dim=64, qk_rope_head_dim=32, v_head_dim=64, first_k_dense=1,
        context_length=16384,
    )  # fmt: skip
    torch.manual_seed(0)
    attn = DS.MLAttention(cfg).to(device).eval()
    inv = DS.rope_inv_freq(cfg.qk_rope_head_dim, cfg.rope_theta).to(device)
    print(
        f"  d_model {cfg.d_model}, {cfg.n_heads} têtes, latent {cfg.kv_lora_rank}, "
        f"rope {cfg.qk_rope_head_dim}, nope {cfg.qk_nope_head_dim}, v {cfg.v_head_dim}"
    )
    rows = []
    for S in (256, 1024, 4096, 16384):
        x = torch.randn(1, S, cfg.d_model, device=device)
        cos, sin = DS.rope_angles(torch.arange(S, device=device), inv)
        with torch.no_grad():
            # le préfixe n'est que mis en cache (latent normé, clé RoPE) : pas d'attention S × S
            _, _, c_kv, k_rot = attn.latents(x[:, :-1], cos[:-1], sin[:-1])
            prefix = (c_kv, k_rot)
            out = {}
            for absorb in (False, True):

                def step(a=absorb, pre=prefix, x=x, cos=cos, sin=sin):
                    c = DS.MLACache()
                    c.layers = [pre]
                    return attn(x[:, -1:], cos[-1:], sin[-1:], cache=c, layer=0, absorb=a)

                out[absorb] = step()
                out[(absorb, "t")] = chrono(step, device)
        gap = (out[True] - out[False]).abs().max().item()
        tn, ta = out[(False, "t")] * 1e3, out[(True, "t")] * 1e3
        print(
            f"  cache de {nb(S):>6s} jetons : naïve {tn:7.2f} ms, absorbée {ta:6.2f} ms  (écart {gap:.1e})"
        )
        rows += [
            ["pas_decodage_naive_ms", 1, S, f"{tn:.2f}"],
            ["pas_decodage_absorbee_ms", 1, S, f"{ta:.2f}"],
        ]
    return rows


# ------------------------------------------------------------------ 5 routeur


def routeur() -> None:
    titre(
        "5. Le routeur de DeepSeek-V3 (256 experts, 8 groupes, 4 gardés, 8 choisis) sur des scores tirés au hasard"
    )
    g = torch.Generator().manual_seed(5)
    logits = torch.randn(4096, 256, generator=g)
    zero = torch.zeros(256)
    w, idx = DS.route(
        logits, zero, top_k=8, n_group=8, topk_group=4, norm_topk_prob=True, scaling=2.5
    )
    _, free = DS.route(
        logits, zero, top_k=8, n_group=1, topk_group=1, norm_topk_prob=True, scaling=2.5
    )
    diff = (idx.sort(-1).values != free.sort(-1).values).any(-1).float().mean().item()
    print(f"  jetons dont la limite à 4 groupes change le choix : {diff:.1%}")
    groups = (idx // 32).sort(-1).values
    n_groups = torch.tensor([len(set(r.tolist())) for r in groups]).float()
    print(
        f"  groupes touchés par jeton : {n_groups.mean():.2f} en moyenne, au plus {int(n_groups.max())}"
    )
    print(
        f"  somme des poids : {w.sum(-1).min().item():.4f} à {w.sum(-1).max().item():.4f} (facteur 2,5)"
    )
    bias = torch.randn(256, generator=g) * 0.05
    a = DS.route(logits, bias, top_k=8, n_group=8, topk_group=4, norm_topk_prob=True, scaling=2.5)[
        1
    ]
    b = DS.route(
        logits, bias + 4.95, top_k=8, n_group=8, topk_group=4, norm_topk_prob=True, scaling=2.5
    )[1]
    same = (a.sort(-1).values == b.sort(-1).values).all().item()
    print(f"  biais + 4,95 pour tous les experts : mêmes choix pour les 4 096 jetons : {same}")
    neg = torch.full((256,), -2.0)
    scores = logits.sigmoid() + neg
    gs = scores.view(-1, 8, 32).topk(2, -1).values.sum(-1)
    kept = gs.topk(4, -1).indices
    mask = torch.zeros(4096, 8, dtype=torch.bool).scatter_(1, kept, True).repeat_interleave(32, 1)
    wrong = (
        scores.masked_fill(~mask, 0.0).topk(8, -1).indices
    )  # variante fausse : 0 au lieu de -inf
    bad = (~mask.gather(1, wrong)).any(-1).float().mean().item()
    print(
        f"  biais -2 partout, groupes écartés mis à 0 au lieu de -inf : {bad:.0%} des jetons routés hors des groupes gardés"
    )


# ------------------------------------------------------------------ 6 équilibrage


def corpus():
    a = (CORPUS / "texte.txt").read_bytes()
    c = (CORPUS / "code.txt").read_bytes()
    sa, sc = int(len(a) * 0.9), int(len(c) * 0.9)
    tr = torch.tensor(list(a[:sa] + c[:sc]), dtype=torch.long)
    va = torch.tensor(list(a[sa:] + c[sc:]), dtype=torch.long)
    return tr, va


def lot(src, B, T, g):
    i = torch.randint(0, len(src) - T - 1, (B,), generator=g)
    return torch.stack([src[j : j + T] for j in i]), torch.stack(
        [src[j + 1 : j + T + 1] for j in i]
    )


def entrainer(mode: str, steps: int, alpha: float = 0.0, gamma: float = 0.0):
    cfg = DS.DeepSeekV3Config(
        vocab_size=256, d_model=64, n_layers=2, n_heads=4, q_lora_rank=None, kv_lora_rank=32,
        qk_nope_head_dim=16, qk_rope_head_dim=8, v_head_dim=16, d_ff=128, moe_d_ff=64,
        n_routed_experts=8, n_shared_experts=1, top_k=2, n_group=1, topk_group=1,
        first_k_dense=0, routed_scaling_factor=1.0, context_length=128,
    )  # fmt: skip
    tr, va = corpus()
    torch.manual_seed(0)
    m = DS.DeepSeekV3Model(cfg)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    g, ge = torch.Generator().manual_seed(1), torch.Generator().manual_seed(2)
    xe, ye = lot(va, 32, 64, ge)
    window = [torch.zeros(8) for _ in m.moe_layers()]
    t0 = time.perf_counter()
    for s in range(steps):
        if s == steps - 100:
            window = [torch.zeros(8) for _ in m.moe_layers()]  # charge des 100 derniers pas
        x, y = lot(tr, 16, 64, g)
        loss = F.cross_entropy(m(x).view(-1, 256), y.view(-1))
        if mode == "perte":
            for layer in m.moe_layers():
                loss = loss + DS.sequence_balance_loss(layer.last_scores.view(16, 64, 8), 2, alpha)
        opt.zero_grad()
        loss.backward()
        opt.step()
        for acc, layer in zip(window, m.moe_layers(), strict=True):
            load = DS.expert_load(layer.last_indices, 8)
            acc += load.float()
            if mode == "biais":
                b = layer.gate.e_score_correction_bias
                with torch.no_grad():
                    b.copy_(DS.update_bias(b, load, gamma))
    m.eval()
    with torch.no_grad():
        val = F.cross_entropy(m(xe).view(-1, 256), ye.view(-1)).item()
    ratios = [(a.max() / a.mean()).item() for a in window]
    biais = [layer.gate.e_score_correction_bias.clone() for layer in m.moe_layers()]
    return ratios, val, time.perf_counter() - t0, window, biais


def equilibrage() -> None:
    titre(
        "6. Équilibrage : petit MoE (8 experts, 2 choisis, 2 blocs) entraîné 600 pas sur le corpus du dépôt"
    )
    print(
        "  octets de texte et de code, lots 16 × 64, AdamW 3e-3 ; charge = 100 derniers pas d'entraînement"
    )
    print(
        "  mode                      charge max / moyenne (bloc 0, bloc 1)   perte de validation   durée"
    )
    runs = [
        ("aucun", "aucun", {}),
        ("perte, alpha = 0,1", "perte", {"alpha": 0.1}),
        ("biais, gamma = 0,001", "biais", {"gamma": 0.001}),
        ("biais, gamma = 0,01", "biais", {"gamma": 0.01}),
    ]
    for nom, mode, kw in runs:
        ratios, val, sec, window, biais = entrainer(mode, 600, **kw)
        print(
            f"  {nom:24s}  {ratios[0]:5.2f}   {ratios[1]:5.2f}{'':26s}{val:6.3f}{'':12s}{sec:5.1f} s"
        )
        if mode == "aucun":
            print(f"      bloc 1, jetons par expert : {[int(v) for v in window[1].tolist()]}")
        if mode == "biais" and kw["gamma"] == 0.01:
            print(f"      biais appris, bloc 1 : {[round(v, 2) for v in biais[1].tolist()]}")
    print(
        "  une seule graine par mode : les écarts de perte de validation ne sont pas significatifs ici"
    )


# ------------------------------------------------------------------ 7 vrais biais


def vrais_biais() -> None:
    titre("7. Les vrais biais de routage de DeepSeek-V3 (58 blocs MoE × 256 experts)")
    t = load_file(str(REEL / "e_score_correction_bias.safetensors"))
    b, layers = t["e_score_correction_bias"], t["layer"].tolist()
    mean, spread, std = b.mean(1), b.max(1).values - b.min(1).values, b.std(1)
    print("  bloc   moyenne   écart max-min   écart-type")
    for i in (0, 1, 2, 10, 20, 27, 40, 50, 57):
        print(f"  {layers[i]:4d}   {mean[i]:7.3f}   {spread[i]:13.4f}   {std[i]:10.4f}")
    print(f"  moyenne par bloc : de {mean.min():.3f} à {mean.max():.3f}")
    print(f"  écart max-min dans un bloc : de {spread.min():.4f} à {spread.max():.4f}")
    lo, hi = int(spread.argmin()), int(spread.argmax())
    print(f"  (le plus serré : bloc {layers[lo]} ; le plus étalé : bloc {layers[hi]})")


# ------------------------------------------------------------------ 8 banc


def bench(device: str, rows_abs: list[list]) -> None:
    titre(f"8. Banc d'essai ({device}, float32)")
    machine = f"IA cloud Linux CPU {os.cpu_count()} vCPU, Python {platform.python_version()}"
    if device == "cuda":
        machine = f"GPU {torch.cuda.get_device_name(0)}"
    now = dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M")
    cfg = DS.DeepSeekV3Config(
        vocab_size=1024, d_model=256, n_layers=4, n_heads=8, q_lora_rank=96, kv_lora_rank=64,
        qk_nope_head_dim=32, qk_rope_head_dim=16, v_head_dim=32, d_ff=512, moe_d_ff=128,
        n_routed_experts=16, n_shared_experts=1, top_k=4, n_group=4, topk_group=2,
        first_k_dense=1, context_length=1024,
    )  # fmt: skip
    torch.manual_seed(0)
    model = DS.DeepSeekV3Model(cfg).to(device).eval()
    print(
        f"  petit modèle : {nb(DS.count_params(cfg))} paramètres, {nb(DS.active_params(cfg))} activés"
    )
    rows = [[now, machine, *r] for r in rows_abs]
    g = torch.Generator().manual_seed(3)
    for B, T in ((1, 128), (1, 512), (8, 128)):
        x = torch.randint(0, cfg.vocab_size, (B, T), generator=g).to(device)
        with torch.no_grad():
            s = chrono(lambda x=x: model(x), device, n=3)
        print(f"  forward B = {B}, T = {T:4d} : {s * 1e3:8.1f} ms")
        rows.append([now, machine, "forward_ms", B, T, f"{s * 1e3:.1f}"])
    idx = torch.randint(0, cfg.vocab_size, (1, 200), generator=g).to(device)
    n_new = 32
    for nom, kw in (
        ("generation_cache_absorbee_tokens_par_s", {"use_cache": True, "absorb": True}),
        ("generation_cache_naive_tokens_par_s", {"use_cache": True, "absorb": False}),
        ("generation_sans_cache_tokens_par_s", {"use_cache": False}),
    ):
        s = chrono(lambda kw=kw: DS.generate(model, idx, n_new, **kw), device, n=2)
        print(f"  {nom} (préfixe 200) : {n_new / s:6.1f}")
        rows.append([now, machine, nom, 1, 200, f"{n_new / s:.1f}"])
    out = ROOT / "benchmarks" / "results" / f"s3_3_deepseek_{device}.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["date", "machine", "mesure", "B", "T", "valeur"])
        w.writerows(rows)
    print(f"  écrit : {out.relative_to(ROOT)}")


def main() -> int:
    device = "cuda" if "--device" in sys.argv and "cuda" in sys.argv else "cpu"
    torch.set_grad_enabled(False)
    if not (REEL / "config.json").exists():
        print("config.json absent : uv run python scripts/telecharger_deepseek_biais.py")
        return 1
    cfg = DS.config_from_hf(
        json.loads((REEL / "config.json").read_text()), ignore_rope_scaling=True
    )
    vrai_modele(cfg)
    cache_reel(cfg)
    contre_transformers()
    rows_abs = absorption(device)
    routeur()
    with torch.enable_grad():
        equilibrage()
    vrais_biais()
    if "--bench" in sys.argv:
        bench(device, rows_abs)
    import resource

    pic = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # Linux : ru_maxrss en Kio
    print(f"\npic de mémoire résidente du processus : {pic:.2f} Gio")
    return 0


if __name__ == "__main__":
    sys.exit(main())
