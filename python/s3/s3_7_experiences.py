"""S3-7 : expériences avec GLM-4.5 et Kimi K2 (sorties réelles ; vrais morceaux des fichiers).

Les nombres « calculés » viennent des vrais config.json (formules vérifiées par les tests contre
transformers et contre total_size des vrais index). Les nombres « mesurés » viennent des vrais
tenseurs lus par scripts/telecharger_glm_kimi.py (blocs 0, attention et routeur des blocs 1, biais
de correction de tous les blocs MoE) sur de vrais textes, ou de modèles miniatures comparés à
transformers. Les modèles complets (107 et 1 026 milliards de paramètres) ne tiennent pas en
mémoire : rien ici ne prétend mesurer GLM-4.5-Air ou Kimi K2 en entier.

uv run python scripts/telecharger_glm_kimi.py               # une fois, environ 1,3 Go
uv run python python/s3/s3_7_experiences.py                 # expériences (CPU)
uv run python python/s3/s3_7_experiences.py --bench         # + benchmarks/results/s3_7_glm_kimi_cpu.csv
"""

from __future__ import annotations

import csv
import datetime as dt
import json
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

from s3 import s3_3_deepseek as DS  # noqa: E402
from s3 import s3_7_glm_kimi as GK  # noqa: E402
from s3.s3_1_llama import RMSNorm, rope_cos_sin, rope_inv_freq  # noqa: E402

W = ROOT / "data" / "weights"
GLM_AIR, GLM_BIG, KIMI, DSV3 = W / "glm45-air", W / "glm45", W / "kimi-k2", W / "deepseek-v3-biais"


def nb(n: float) -> str:
    return f"{n:,.0f}".replace(",", " ")


def titre(t: str) -> None:
    print(f"\n## {t}", flush=True)


def rjson(p: Path) -> dict:
    return json.loads(p.read_text())


def tests_module():
    """Jumeaux transformers et réductions des tests (une seule définition)."""
    if str(ROOT / "tests") not in sys.path:
        sys.path.insert(0, str(ROOT / "tests"))
    import test_s3_7_glm_kimi

    return test_s3_7_glm_kimi


# ------------------------------------------------------------------ 1. diffs de configuration


def section_diffs() -> None:
    titre("1. Deux nouvelles architectures lues comme des diffs de config.json (vrais fichiers)")
    air, big = rjson(GLM_AIR / "config.json"), rjson(GLM_BIG / "config.json")
    dsv3, kimi = rjson(DSV3 / "config.json"), rjson(KIMI / "config.json")
    for nom, a, b in (("GLM-4.5-Air -> GLM-4.5", air, big), ("DeepSeek-V3 -> Kimi K2", dsv3, kimi)):
        d = GK.config_diff(a, b)
        print(f"  {nom} : {len(d)} clés changent")
        for k, (x, y) in d.items():
            if k in ("auto_map", "transformers_version", "torch_dtype", "quantization_config"):
                continue
            print(f"    {k:32s} {str(x)[:38]:38s} -> {str(y)[:38]}")


# ------------------------------------------------------------------ 2. comptes


def section_comptes() -> None:
    titre("2. Paramètres, actifs, contenu du fichier (calculés, comparés aux vrais index)")
    for nom, path in (("GLM-4.5-Air", GLM_AIR), ("GLM-4.5", GLM_BIG)):
        c = GK.glm_config_from_hf(rjson(path / "config.json"))
        tot, act = GK.glm_count_params(c), GK.glm_active_params(c)
        numel = GK.glm_checkpoint_numel(c)
        total = rjson(path / "model.safetensors.index.json")["metadata"]["total_size"]
        print(
            f"  {nom:12s} : {nb(tot)} paramètres, {nb(act)} actifs ({act / tot:.1%}) ; "
            f"fichier {nb(numel)} nombres, total_size {nb(total)} : égal {numel == total}"
        )
    c = GK.kimi_config_from_hf(rjson(KIMI / "config.json"))
    tot, act = DS.count_params(c), DS.active_params(c)
    b = GK.fp8_checkpoint_bytes(c)
    total = rjson(KIMI / "model.safetensors.index.json")["metadata"]["total_size"]
    extra = c.n_layers * 56 * 2
    print(
        f"  {'Kimi K2':12s} : {nb(tot)} paramètres, {nb(act)} actifs ({act / tot:.1%}) ; "
        f"fichier {nb(b)} octets + {nb(extra)} (tampons inv_freq) = {nb(b + extra)}, "
        f"total_size {nb(total)} : égal {b + extra == total}"
    )
    print(f"    en bfloat16 il faudrait {nb(2 * tot)} octets : FP8 en garde {b / (2 * tot):.1%}")
    d = DS.config_from_hf(rjson(DSV3 / "config.json"), ignore_rope_scaling=True)
    print(
        f"  {'DeepSeek-V3':12s} : {nb(DS.count_params(d))} paramètres, {nb(DS.active_params(d))} actifs"
    )
    air = GK.GlmConfig()
    kv_glm = 2 * air.n_layers * air.n_kv_heads * air.head_dim * 2
    kv_kimi = c.n_layers * (c.kv_lora_rank + c.qk_rope_head_dim) * 2
    print(
        f"  cache par jeton (bfloat16) : GLM-4.5-Air (GQA, 8 têtes kv) {nb(kv_glm)} octets ; "
        f"Kimi K2 (MLA, 576 nombres) {nb(kv_kimi)} octets"
    )


# ------------------------------------------------------------------ 3. RoPE partiel


def section_rope() -> None:
    titre("3. RoPE partiel de GLM (calculé)")
    c = GK.GlmConfig()
    inv = GK.glm_inv_freq(c)
    print(
        f"  tête de {c.head_dim}, {c.rotary_dim} coordonnées tournent ({inv.numel()} paires), "
        f"{c.head_dim - c.rotary_dim} ne bougent jamais ; θ = {c.rope_theta:.0f}"
    )
    lam = 2 * math.pi / inv.double()
    print(
        f"  longueurs d'onde : de {lam[0].item():.2f} à {lam[-1].item():,.0f} positions".replace(
            ",", " "
        )
    )
    full = rope_inv_freq(c.head_dim, c.rope_theta)
    print(
        f"  sur toute la tête (θ^(-2i/128)), la plus basse fréquence serait {full[-1].item():.3e} ; "
        f"ici {inv[-1].item():.3e} (θ^(-2i/64) : presque la même plage, deux fois moins de paires)"
    )
    torch.manual_seed(0)
    q, k = torch.randn(c.head_dim), torch.randn(c.head_dim)

    def score(m, n):
        cq, sq = rope_cos_sin(torch.tensor([m]), inv)
        ck, sk = rope_cos_sin(torch.tensor([n]), inv)
        a = GK.apply_partial_rope(q.view(1, 1, 1, -1), cq, sq)
        b = GK.apply_partial_rope(k.view(1, 1, 1, -1), ck, sk)
        return (a * b).sum().item(), (a[..., 64:] * b[..., 64:]).sum().item()

    for m, n in ((5, 2), (1005, 1002), (5, 4)):
        s, fixe = score(m, n)
        print(f"  q à {m:4d}, k à {n:4d} : score {s:8.4f} dont partie fixe {fixe:8.4f}")


# ------------------------------------------------------------------ 6. routeurs réels


def _glm_router_inputs(glm_x, T):
    """Entrée du routeur du bloc 1 de GLM-4.5-Air sur le texte long : vrai bloc 0, vraie attention
    du bloc 1, vraies normes."""
    tg = T._tg()
    raw, c1, sd = T._glm_reduit(glm_x)
    c = GK.glm_config_from_hf(raw)
    ours = GK.GlmModel(c1).eval()
    GK.glm_load_hf_weights(ours, sd)
    p = "model.layers.1."
    attn = GK.GlmAttention(c).eval()
    attn.load_state_dict(
        {
            k.removeprefix(p + "self_attn."): v.float()
            for k, v in glm_x.items()
            if k.startswith(p + "self_attn.")
        }
    )
    n1, n2 = RMSNorm(c.d_model, c.rms_eps), RMSNorm(c.d_model, c.rms_eps)
    n1.weight.data = glm_x[p + "input_layernorm.weight"].float()
    n2.weight.data = glm_x[p + "post_attention_layernorm.weight"].float()
    t = tg.token_ids(tg.GLM)[-1]
    x = torch.tensor([[T._remap(glm_x)[i] for i in t]])
    h0 = ours.trunk(x, final_norm=False)
    cos, sin = rope_cos_sin(torch.arange(x.shape[1]), GK.glm_inv_freq(c))
    u = h0 + attn(n1(h0), cos, sin)
    r = GK.Router(c)
    r.load_state_dict(
        {
            "weight": glm_x[p + "mlp.gate.weight"].float(),
            "e_score_correction_bias": glm_x[p + "mlp.gate.e_score_correction_bias"],
        }
    )
    return c, n2(u), r


def _kimi_router_inputs(kimi_x, T):
    tg = T._tg()
    c = GK.kimi_config_from_hf(rjson(KIMI / "config.json"))
    keep = kimi_x["embed.ids"].numel()
    c1 = GK.KimiConfig(**{**c.__dict__, "n_layers": 1, "vocab_size": keep})
    sd = GK.convert_fp8_checkpoint(
        {k: v for k, v in kimi_x.items() if k.startswith("model.layers.0.")}
    )
    sd["model.norm.weight"] = kimi_x["model.norm.weight"].float()
    sd["model.embed_tokens.weight"] = kimi_x["embed.rows"].float()
    sd["lm_head.weight"] = torch.zeros(keep, c.d_model)
    ours = GK.KimiModel(c1).eval()
    DS.load_hf_weights(ours, DS.convert_hf(sd))
    p = "model.layers.1."
    l1 = GK.convert_fp8_checkpoint({k: v for k, v in kimi_x.items() if k.startswith(p)})
    attn = DS.MLAttention(c).eval()
    attn.load_state_dict(
        {k.removeprefix(p + "self_attn."): v for k, v in l1.items() if ".self_attn." in k}
    )
    attn.scale = ours.layers[0].self_attn.scale
    n1, n2 = RMSNorm(c.d_model, c.rms_eps), RMSNorm(c.d_model, c.rms_eps)
    n1.weight.data = l1[p + "input_layernorm.weight"]
    n2.weight.data = l1[p + "post_attention_layernorm.weight"]
    t = tg.token_ids(tg.KIMI)[-1]
    x = torch.tensor([[T._remap(kimi_x)[i] for i in t]])
    h0 = ours.trunk(x, final_norm=False)
    cos, sin = DS.rope_angles(torch.arange(x.shape[1]), ours.inv_freq)
    af = ours.attention_factor
    u = h0 + attn(n1(h0), cos * af, sin * af)
    r = GK.Router(c)
    r.load_state_dict(
        {
            "weight": l1[p + "mlp.gate.weight"],
            "e_score_correction_bias": kimi_x[p + "mlp.gate.e_score_correction_bias"].float(),
        }
    )
    return c, n2(u), r


def section_routeurs(glm_x, kimi_x) -> None:
    titre("6. Vrais routeurs du bloc 1 sur un vrai texte de 200 jetons (mesuré)")
    T = tests_module()
    for nom, (c, z, r) in (
        ("GLM-4.5-Air", _glm_router_inputs(glm_x, T)),
        ("Kimi K2", _kimi_router_inputs(kimi_x, T)),
    ):
        scores, w, idx = r(z)
        logits = torch.nn.functional.linear(z.reshape(-1, c.d_model).float(), r.weight.float())
        u = GK.expert_usage(idx, c.n_routed_experts)
        n = idx.shape[0]
        print(
            f"  {nom} : {n} jetons × {c.top_k} = {n * c.top_k} choix parmi {c.n_routed_experts} experts ; "
            f"{u['inutilises']} experts jamais choisis ; charge max {u['charge'].max().item()} "
            f"= {u['max_sur_moyenne']:.2f} × la moyenne"
        )
        print(
            f"    somme des poids routés par jeton : {w.sum(-1).mean().item():.4f} "
            f"(= routed_scaling_factor {c.routed_scaling_factor})"
        )
        bias = r.e_score_correction_bias
        _, idx0 = GK.route_ungrouped(
            logits, torch.zeros_like(bias), c.top_k, c.norm_topk_prob, c.routed_scaling_factor
        )
        same = (idx.sort(-1).values == idx0.sort(-1).values).all(-1)
        print(
            f"    sans le biais de correction : {int((~same).sum())} jetons sur {n} changent "
            f"d'au moins un expert (biais de {bias.min().item():+.3f} à {bias.max().item():+.3f})"
        )
        for g, tg_ in ((8, 4), (4, 2)):
            _, idxg = DS.route(logits, bias, c.top_k, g, tg_, c.norm_topk_prob, 1.0)
            diff = (idx.sort(-1).values != idxg.sort(-1).values).any(-1)
            print(
                f"    contrefactuel {g} groupes dont {tg_} (le modèle n'a pas été entraîné ainsi) : "
                f"{int(diff.sum())} jetons sur {n} changeraient d'expert"
            )


def section_biais(glm_x, kimi_x) -> None:
    titre("7. Biais de correction de tous les blocs MoE (vrais tenseurs, mesuré)")
    for nom, x, first, last in (("GLM-4.5-Air", glm_x, 1, 46), ("Kimi K2", kimi_x, 1, 60)):
        b = torch.stack(
            [
                x[f"model.layers.{i}.mlp.gate.e_score_correction_bias"].float()
                for i in range(first, last + 1)
            ]
        )
        etendue = b.max(1).values - b.min(1).values
        print(
            f"  {nom} : {b.shape[0]} blocs × {b.shape[1]} experts ; étendue par bloc de "
            f"{etendue.min().item():.3f} à {etendue.max().item():.3f} ; moyenne globale {b.mean().item():.3f}"
        )


# ------------------------------------------------------------------ 4. YaRN de MLA


def section_yarn() -> None:
    titre("4. YaRN de MLA : la marche de Kimi K2 et la rampe de DeepSeek-V3 (calculé)")
    k2 = GK.KimiConfig()
    inv, af, scale = GK.mla_rope_tables(k2)
    base = rope_inv_freq(k2.qk_rope_head_dim, k2.rope_theta)
    ratio = (inv / base).tolist()
    kept = sum(1 for r in ratio if r == 1.0)
    div = sum(1 for r in ratio if abs(r - 1 / 32) < 1e-6)
    d = k2.qk_rope_head_dim * math.log(4096 / (2 * math.pi)) / (2 * math.log(k2.rope_theta))
    print(
        f"  Kimi K2 : d(1 tour) = {d:.2f} -> floor {math.floor(d)}, ceil {math.ceil(d)} ; "
        f"{kept} paires gardées, {div} divisées par 32, {32 - kept - div} entre les deux"
    )
    m = GK.yarn_get_mscale(32.0)
    print(
        f"  mscale(32) = {m:.4f} ; facteur de cos et sin {af} ; échelle du softmax "
        f"{scale:.6f} = 192^-0,5 × {m:.4f}² (sans YaRN : {192**-0.5:.6f})"
    )
    dsv3 = GK.KimiConfig(
        rope_theta=1e4, rope_scaling={**k2.rope_scaling, "factor": 40.0, "beta_fast": 32.0}
    )
    inv2, _, scale2 = GK.mla_rope_tables(dsv3)
    base2 = rope_inv_freq(64, 1e4)
    r2 = (inv2 / base2).tolist()
    ramp = [i for i, r in enumerate(r2) if 1 / 40 + 1e-6 < r < 1 - 1e-6]
    print(
        f"  DeepSeek-V3 (beta 32 / 1, facteur 40, θ 10 000) : paires {ramp[0]} à {ramp[-1]} sur la rampe "
        f"({len(ramp)}) ; échelle du softmax {scale2:.6f}"
    )


# ------------------------------------------------------------------ 8. FP8


def section_fp8(kimi_x) -> None:
    titre("8. FP8 e4m3 du vrai fichier de Kimi K2 (mesuré)")
    from transformers.integrations.finegrained_fp8 import _dequantize_fp8_weight

    for name in (
        "model.layers.0.self_attn.kv_a_proj_with_mqa",
        "model.layers.0.self_attn.q_b_proj",
        "model.layers.0.mlp.down_proj",
        "model.layers.1.self_attn.o_proj",
    ):
        w, s = kimi_x[name + ".weight"], kimi_x[name + ".weight_scale_inv"]
        d = GK.fp8_dequant(w, s)
        same_tf = torch.equal(d, _dequantize_fp8_weight(w, s, [128, 128], torch.float32))
        q, s2 = GK.fp8_quant(d)
        same = torch.equal(q.view(torch.uint8), w.view(torch.uint8)) and torch.equal(s2, s)
        codes = w.view(torch.uint8)
        sat = ((codes & 0x7F) == 0x7E).float().mean().item()
        zero = ((codes & 0x7F) == 0).float().mean().item()
        print(
            f"  {name.removeprefix('model.'):38s} {tuple(w.shape)} : {s.numel()} échelles ; "
            f"= transformers {same_tf} ; ré-encodé à l'octet {same} ; ±448 {sat:.4%} ; zéros {zero:.2%}"
        )
    inv = kimi_x["model.layers.0.self_attn.rotary_emb.inv_freq"].float()
    th = torch.tensor([50000.0 ** (-i / 56) for i in range(56)])
    print(
        f"  tampon rotary_emb.inv_freq du fichier : {inv.numel()} valeurs bfloat16, "
        f"écart max à θ^(-i/56) {((inv - th).abs() / th).max().item():.2e} (relatif) ; jamais lu"
    )


# ------------------------------------------------------------------ 9. vrais blocs 0


def section_blocs(glm_x, kimi_x) -> None:
    titre("9. Vrais blocs 0 contre transformers (mesuré)")
    T = tests_module()
    for nom, fn, x in (
        ("GLM-4.5-Air", T.test_vrai_bloc_0_glm_air_egal_a_transformers, glm_x),
        ("Kimi K2", T.test_vrai_bloc_0_kimi_k2_egal_a_transformers, kimi_x),
    ):
        t0 = time.perf_counter()
        fn(x)  # les assertions du test : écart relatif ≤ 1e-5 sur 2 textes
        print(
            f"  {nom} : bloc 0 + norme finale = transformers à 1e-5 près ({time.perf_counter() - t0:.1f} s)"
        )
    tg = T._tg()
    raw, c1, sd = T._glm_reduit(glm_x)
    m = GK.GlmModel(c1).eval()
    GK.glm_load_hf_weights(m, sd)
    ids = torch.tensor([[T._remap(glm_x)[i] for i in tg.token_ids(tg.GLM)[-1]]])
    h = m.trunk(ids, final_norm=False)
    e = m.embed_tokens(ids)
    print(
        f"  GLM-4.5-Air, texte long : norme moyenne de l'embedding {e.norm(dim=-1).mean().item():.3f}, "
        f"après le bloc 0 {h.norm(dim=-1).mean().item():.3f}"
    )


# ------------------------------------------------------------------ 5. miniatures


def section_miniatures() -> None:
    titre("5. Miniatures contre transformers (poids aléatoires, mesuré)")
    import transformers

    transformers.utils.logging.set_verbosity_error()
    T = tests_module()
    for nom, kw in (
        ("GLM-4.5 (QK-norm)", {}),
        ("GLM-4.5-Air", {"use_qk_norm": False}),
        ("RoPE complet", {"partial_rotary_factor": 1.0}),
    ):
        m, ref = T.glm_twins(T.gcfg(**kw), seed=21)
        x = T.ids(2, 12, 37, seed=21)
        a, b = m(x), ref(x).logits
        print(
            f"  {nom:20s} : écart max {(a - b).abs().max().item():.2e} (|logit| max {b.abs().max().item():.1f})"
        )
    for nom, s in (("Kimi, marche", T.kcfg().rope_scaling), ("Kimi, sans YaRN", None)):
        m, ref = T.kimi_twins(T.kcfg(rope_scaling=s), seed=21)
        x = T.ids(2, 40, 41, seed=21)
        a, b = m(x), ref(x).logits
        print(
            f"  {nom:20s} : écart max {(a - b).abs().max().item():.2e} (|logit| max {b.abs().max().item():.1f})"
        )
    m, ref = T.glm_twins(T.gcfg(), seed=5)
    idx = T.ids(1, 3, 37, seed=5)
    ours = GK.generate(m, idx, 12)
    theirs = ref.generate(
        idx,
        attention_mask=torch.ones_like(idx),
        max_new_tokens=12,
        do_sample=False,
        min_new_tokens=12,
    )
    print(
        f"  GLM, génération gloutonne de 12 jetons : {ours[0].tolist()} ; égale : {torch.equal(ours, theirs)}"
    )


# ------------------------------------------------------------------ 10. banc d'essai


def bench() -> None:
    titre("10. Banc d'essai CPU (float32)")
    machine = f"IA cloud Linux CPU {os.cpu_count()} vCPU, Python {platform.python_version()}"
    now = dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M")
    rows = []
    base = dict(
        vocab_size=512,
        d_model=256,
        n_layers=4,
        n_heads=8,
        n_kv_heads=2,
        head_dim=64,
        d_ff=512,
        moe_d_ff=128,
        n_routed_experts=16,
        n_shared_experts=1,
        first_k_dense=1,
        routed_scaling_factor=2.5,
        rope_theta=1e4,
        use_qk_norm=True,
        context_length=4096,
    )
    x = torch.randint(0, 512, (1, 512), generator=torch.Generator().manual_seed(1))
    for nom, kw in (
        ("top2_1groupe", dict(top_k=2)),
        ("top8_1groupe", dict(top_k=8)),
        ("top8_4groupes_dont_2", dict(top_k=8, n_group=4, topk_group=2)),
    ):
        torch.manual_seed(0)
        m = GK.GlmModel(GK.GlmConfig(**base, **kw)).eval()
        m(x)
        t0 = time.perf_counter()
        for _ in range(3):
            m(x)
        s = (time.perf_counter() - t0) / 3
        print(f"  mini-GLM, forward T = 512, {nom:22s} : {s * 1e3:7.1f} ms")
        rows.append([now, machine, f"forward_ms_{nom}", 1, 512, f"{s * 1e3:.1f}"])
    g = torch.Generator().manual_seed(2)
    w = torch.randn(2048, 7168, generator=g)  # forme d'un expert de Kimi K2 (moe_d_ff × d_model)
    q, s = GK.fp8_quant(w)
    for nom, fn in (
        ("fp8_quant", lambda: GK.fp8_quant(w)),
        ("fp8_dequant", lambda: GK.fp8_dequant(q, s)),
    ):
        fn()
        t0 = time.perf_counter()
        for _ in range(3):
            fn()
        dur = (time.perf_counter() - t0) / 3
        print(
            f"  {nom:12s} 2048 × 7168 : {dur * 1e3:7.1f} ms ({w.numel() / dur / 1e6:6.1f} M poids/s)"
        )
        rows.append([now, machine, f"{nom}_ms_2048x7168", 1, w.numel(), f"{dur * 1e3:.1f}"])
    err = (GK.fp8_dequant(q, s) - w).abs()
    print(
        f"  aller-retour FP8 (poids gaussiens) : erreur relative médiane "
        f"{(err / w.abs().clamp_min(1e-12)).median().item():.4f}, erreur absolue max {err.max().item():.4f}"
    )
    out = ROOT / "benchmarks" / "results" / "s3_7_glm_kimi_cpu.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["date", "machine", "mesure", "B", "T", "valeur"])
        wr.writerows(rows)
    print(f"  écrit : {out.relative_to(ROOT)}")


def main() -> int:
    torch.manual_seed(0)
    torch.set_grad_enabled(False)
    section_diffs()
    section_comptes()
    section_rope()
    section_yarn()
    section_miniatures()
    if (
        not (GLM_AIR / "extraits.safetensors").exists()
        or not (KIMI / "extraits.safetensors").exists()
    ):
        print("\nextraits absents : uv run python scripts/telecharger_glm_kimi.py (sections 6 à 9)")
        return 1
    glm_x = load_file(str(GLM_AIR / "extraits.safetensors"))
    kimi_x = load_file(str(KIMI / "extraits.safetensors"))
    section_routeurs(glm_x, kimi_x)
    section_biais(glm_x, kimi_x)
    section_fp8(kimi_x)
    section_blocs(glm_x, kimi_x)
    del glm_x, kimi_x
    if "--bench" in sys.argv:
        bench()
    pic = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    print(f"\npic de mémoire résidente du processus : {pic:.2f} Gio")
    return 0


if __name__ == "__main__":
    sys.exit(main())
