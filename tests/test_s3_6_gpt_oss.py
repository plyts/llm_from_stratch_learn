"""S3-6 GPT-OSS : puits d'attention, alternance fenêtre / globale, YaRN, routeur top-k, experts MXFP4.

Écrits AVANT le code (tests d'abord). La même suite tourne sur la page blanche :
    uv run python porte.py test S3-6

gpt-oss-20b garde le squelette du Llama de S3-1 (RMSNorm, RoPE, têtes groupées) et change :
  - l'attention : des biais sur q, k, v, o, et un « puits » appris par tête, une colonne de plus dans
    le softmax qui peut absorber une part de l'attention ;
  - les couches : une glissante (fenêtre de 128 jetons), une globale, en alternance ;
  - RoPE : YaRN (facteur 32 au-delà de 4 096 positions d'entraînement), qui garde les hautes
    fréquences, divise les basses par le facteur et multiplie cos et sin par 0,1 ln(32) + 1 ;
  - le MLP : 32 experts, 4 par jeton, choisis sur les logits du routeur (avec biais) puis pondérés par
    un softmax sur ces 4 seuls ; un SwiGLU borné (alpha 1,702, bornes ± 7, « up + 1 ») avec biais ;
  - le fichier : les poids des experts en MXFP4 (4 bits par nombre, un exposant commun par bloc de 32).

Oracles indépendants de notre code :
  - des propriétés (puits à −∞ = softmax ordinaire, décalage commun sans effet, cache par morceaux =
    calcul complet, sortie qui ne dépend que des experts choisis, octets du fichier = total_size) ;
  - le tenseur doré golden/S3-6 (mini-GPT-OSS, logits calculés à la main en float64) ;
  - la bibliothèque transformers (GptOssForCausalLM, son routeur, ses experts, sa fonction YaRN, sa
    perte d'équilibrage, son décodage MXFP4), sur des modèles miniatures à poids aléatoires ;
  - les vrais poids des blocs 0 et 1 de gpt-oss-20b (licence Apache-2.0), contre transformers
    (tests marqués « poids » : uv run python scripts/telecharger_gptoss.py, environ 1 Go). Le modèle
    complet ne tient pas en mémoire : 20,9 milliards de paramètres, 84 Go en float32.
"""

import json
import math
from pathlib import Path

import pytest
import torch
from portelib.impl import load
from s3 import s3_5_mistral_gemma3 as MG  # le cache circulaire de S3-5
from safetensors.torch import load_file

GO = load("s3.s3_6_gpt_oss")
S, F = "sliding_attention", "full_attention"
ROOT = Path(__file__).resolve().parents[1]
GPTOSS = ROOT / "data" / "weights" / "gptoss-20b"
YARN_20B = {
    "rope_type": "yarn",
    "factor": 32.0,
    "original_max_position_embeddings": 4096,
    "beta_fast": 32.0,
    "beta_slow": 1.0,
    "truncate": False,
}
GPT_OSS_20B = {  # config.json de openai/gpt-oss-20b, révision 6cee5e8 (SHA-256 3a2a26de…)
    "architectures": ["GptOssForCausalLM"],
    "attention_bias": True,
    "attention_dropout": 0.0,
    "eos_token_id": 200002,
    "experts_per_token": 4,
    "head_dim": 64,
    "hidden_act": "silu",
    "hidden_size": 2880,
    "initial_context_length": 4096,
    "initializer_range": 0.02,
    "intermediate_size": 2880,
    "layer_types": [S, F] * 12,
    "max_position_embeddings": 131072,
    "model_type": "gpt_oss",
    "num_attention_heads": 64,
    "num_experts_per_tok": 4,
    "num_hidden_layers": 24,
    "num_key_value_heads": 8,
    "num_local_experts": 32,
    "output_router_logits": False,
    "pad_token_id": 199999,
    "quantization_config": {
        "modules_to_not_convert": [
            "model.layers.*.self_attn",
            "model.layers.*.mlp.router",
            "model.embed_tokens",
            "lm_head",
        ],
        "quant_method": "mxfp4",
    },
    "rms_norm_eps": 1e-05,
    "rope_scaling": {
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "factor": 32.0,
        "original_max_position_embeddings": 4096,
        "rope_type": "yarn",
        "truncate": False,
    },
    "rope_theta": 150000,
    "router_aux_loss_coef": 0.9,
    "sliding_window": 128,
    "swiglu_limit": 7.0,
    "tie_word_embeddings": False,
    "transformers_version": "4.55.0.dev0",
    "use_cache": True,
    "vocab_size": 201088,
}
GPT_OSS_20B_TOTAL_SIZE = 13_761_264_768  # model.safetensors.index.json, même révision


# ------------------------------------------------------------------ jumeaux transformers


def cfg(**kw):
    """Mini-GPT-OSS : 4 couches glissante / globale en alternance, fenêtre de 4 jetons, 4 experts dont
    2 par jeton, YaRN de facteur 4 au-delà de 16 positions."""
    base = dict(
        vocab_size=31,
        d_model=24,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        head_dim=8,
        hidden_dim=12,
        n_experts=4,
        top_k=2,
        sliding_window=4,
        rope_theta=1e4,
        rope_scaling={**YARN_20B, "factor": 4.0, "original_max_position_embeddings": 16},
        rms_eps=1e-5,
        context_length=64,
        swiglu_alpha=1.702,
        swiglu_limit=7.0,
        attention_bias=True,
        aux_loss_coef=0.9,
    )
    base.update(kw)
    return GO.GptOssConfig(**base)


def hf_config(c):
    import transformers  # dépendance de dev (uv sync) : absente -> échec, jamais un saut

    rope = {"rope_type": "default", "rope_theta": c.rope_theta}
    if c.rope_scaling:
        rope.update(c.rope_scaling)
    return transformers.GptOssConfig(
        vocab_size=c.vocab_size,
        hidden_size=c.d_model,
        intermediate_size=c.hidden_dim,
        num_hidden_layers=c.n_layers,
        num_attention_heads=c.n_heads,
        num_key_value_heads=c.n_kv_heads,
        head_dim=c.head_dim,
        num_local_experts=c.n_experts,
        num_experts_per_tok=c.top_k,
        sliding_window=c.sliding_window,
        layer_types=list(c.layer_types),
        rope_parameters=rope,
        rms_norm_eps=c.rms_eps,
        max_position_embeddings=c.context_length,
        swiglu_alpha=c.swiglu_alpha,
        swiglu_limit=c.swiglu_limit,
        attention_bias=c.attention_bias,
        router_aux_loss_coef=c.aux_loss_coef,
        tie_word_embeddings=False,
        pad_token_id=None,
        bos_token_id=None,
        eos_token_id=None,
        attn_implementation="eager",
        experts_implementation="eager",  # la boucle sur les experts (grouped_mm exige 16 octets)
    )


def hf_twin(c, seed=0):
    """GptOssForCausalLM avec la même configuration ; tous les poids tirés à une échelle qui compte
    (l'initialisation de transformers, écart-type 0,02, rendrait experts et puits négligeables)."""
    import transformers

    torch.manual_seed(seed)
    ref = transformers.GptOssForCausalLM(hf_config(c))
    with torch.no_grad():
        for name, p in ref.named_parameters():
            if name.endswith("norm.weight"):
                p.copy_(1 + 0.2 * torch.randn_like(p))
            else:
                p.copy_(0.4 * torch.randn_like(p))
    return ref.eval()


def twins(c, seed=0):
    ref = hf_twin(c, seed)
    m = GO.GptOssModel(c).eval()
    GO.load_hf_weights(m, ref.state_dict())
    return m, ref


def ids(B, T, V=31, seed=0):
    return torch.randint(0, V, (B, T), generator=torch.Generator().manual_seed(seed))


def close(a, b, tol=1e-5):
    """Écart relatif au plus grand |b| : la tolérance du dépôt en float32."""
    return (a - b).abs().max().item() <= tol * max(1.0, b.abs().max().item())


# ------------------------------------------------------------------ 4.1 attention à puits


def test_puits_softmax_avec_une_colonne_de_plus():
    torch.manual_seed(0)
    scores, sinks = torch.randn(2, 3, 5, 6), torch.randn(3)
    p = GO.sink_softmax(scores, sinks)
    assert p.shape == scores.shape
    s = sinks.view(1, 3, 1, 1)
    attendu = scores.exp() / (scores.exp().sum(-1, keepdim=True) + s.exp())
    assert torch.allclose(p, attendu, atol=1e-6)
    puits = 1 - p.sum(-1)  # la part absorbée par le puits : jamais rendue
    assert (puits > 0).all() and (puits < 1).all()


def test_puits_a_moins_infini_egal_softmax_ordinaire():
    torch.manual_seed(1)
    scores = torch.randn(1, 2, 4, 4)
    p = GO.sink_softmax(scores, torch.full((2,), float("-inf")))
    assert torch.allclose(p, scores.softmax(-1), atol=1e-7)


def test_puits_decalage_commun_sans_effet_et_cases_masquees():
    torch.manual_seed(2)
    scores, sinks = torch.randn(1, 2, 4, 4), torch.randn(2)
    mask = torch.ones(4, 4, dtype=torch.bool).tril()
    sc = scores.masked_fill(~mask, float("-inf"))
    p = GO.sink_softmax(sc, sinks)
    assert torch.allclose(GO.sink_softmax(sc + 30.0, sinks + 30.0), p, atol=1e-6)
    assert (p[..., ~mask] == 0).all()  # une case masquée ne reçoit rien
    assert torch.isfinite(GO.sink_softmax(sc + 1e4, sinks)).all()  # stable : max soustrait


def test_puits_grand_absorbe_tout():
    c = cfg()
    torch.manual_seed(3)
    a = GO.Attention(c, 1).eval()  # couche globale
    x = torch.randn(1, 5, c.d_model)
    inv, af = GO.rope_tables(c)
    cos, sin = GO.rope_cos_sin_scaled(torch.arange(5), inv, af)
    with torch.no_grad():
        a.sinks.fill_(60.0)
        out = a(x, cos, sin, torch.arange(5))
    assert torch.allclose(out, a.o_proj.bias.expand_as(out), atol=1e-5)  # reste le biais de o_proj


def test_attention_biais_echelle_et_puits_tete_par_tete():
    c = cfg(d_model=32)  # 4 têtes × 8 = 32 : o_proj peut être l'identité
    torch.manual_seed(4)
    a = GO.Attention(c, 1).eval()
    assert a.scaling == c.head_dim**-0.5
    for lin in (a.q_proj, a.k_proj, a.v_proj, a.o_proj):
        assert lin.bias is not None
    assert a.sinks.shape == (c.n_heads,)
    x = torch.randn(1, 6, c.d_model)
    inv, af = GO.rope_tables(c)
    cos, sin = GO.rope_cos_sin_scaled(torch.arange(6), inv, af)
    with torch.no_grad():
        a.o_proj.weight.copy_(torch.eye(32))
        a.o_proj.bias.zero_()
        before = a(x, cos, sin, torch.arange(6))
        a.sinks[2] += 3.0  # le puits de la tête 2 seulement
        after = a(x, cos, sin, torch.arange(6))
    hd = c.head_dim
    changed = [
        (after - before)[..., h * hd : (h + 1) * hd].abs().max().item() > 1e-6 for h in range(4)
    ]
    assert changed == [False, False, True, False]


def test_sans_biais_d_attention():
    c = cfg(attention_bias=False)
    a = GO.Attention(c, 0)
    assert all(lin.bias is None for lin in (a.q_proj, a.k_proj, a.v_proj, a.o_proj))


# ------------------------------------------------------------------ 4.2 alternance fenêtre / globale


def test_motif_alterne_glissante_en_premier():
    assert GO.gpt_oss_layer_types(4) == (S, F, S, F)
    assert GO.gpt_oss_layer_types(24) == tuple(GPT_OSS_20B["layer_types"])
    assert GO.GptOssConfig().layer_types == tuple(GPT_OSS_20B["layer_types"])
    assert cfg(layer_types=(F, F, F, F)).layer_types == (F,) * 4
    with pytest.raises(ValueError):
        cfg(layer_types=(S, F))  # une entrée par couche


def test_fenetre_seulement_sur_les_couches_glissantes():
    c = cfg()
    assert [GO.Attention(c, i).window for i in range(4)] == [4, None, 4, None]


def test_cache_kv_formule_et_anneau_de_s3_5():
    c = cfg()
    m = GO.GptOssModel(c).eval()
    cache = MG.RingKVCache()
    with torch.no_grad():
        m(ids(1, 10), cache=cache)
    # 2 couches glissantes de W - 1 = 3 cases, 2 globales de 10 jetons ; k et v ; float32
    assert (
        cache.nbytes() == GO.kv_cache_bytes(c, 10, bytes_per=4) == (2 * 3 + 2 * 10) * 2 * 2 * 8 * 4
    )
    court = MG.RingKVCache()
    with torch.no_grad():
        m(ids(1, 2), cache=court)
    assert court.nbytes() == GO.kv_cache_bytes(c, 2, bytes_per=4)
    # gpt-oss-20b, bfloat16, 131 072 jetons : 12 couches de 127 cases, 12 couches de 131 072
    big = GO.GptOssConfig()
    per = 2 * 8 * 64 * 2
    assert GO.kv_cache_bytes(big, 131072) == per * (12 * 127 + 12 * 131072)


@pytest.mark.parametrize("seed", [0, 1])
def test_cache_par_morceaux_egal_au_calcul_complet(seed):
    m, ref = twins(cfg(), seed)
    x = ids(2, 13, seed=seed)
    with torch.no_grad():
        full = m(x)
        cache = MG.RingKVCache()
        parts = torch.cat([m(x[:, a:b], cache=cache) for a, b in ((0, 5), (5, 6), (6, 13))], 1)
        theirs = ref(x).logits
    # tolérance relative de close() : les logits montent à 7,5 avec ces poids, et le chemin
    # « cache » somme dans un autre ordre (1,3e-5 absolu mesuré, 2e-6 relatif ; ERR-0030)
    assert close(parts, full) and close(parts, theirs)
    assert torch.equal(parts.argmax(-1), full.argmax(-1))


def test_generation_egale_a_transformers_avec_son_cache():
    m, ref = twins(cfg(), seed=5)
    idx = ids(1, 3, seed=5)
    with torch.no_grad():
        ours = GO.generate(m, idx, 12)
        theirs = ref.generate(idx, max_new_tokens=12, do_sample=False, min_new_tokens=12)
    assert torch.equal(ours, theirs)
    assert len(set(ours[0, 3:].tolist())) > 2  # une suite qui varie


# ------------------------------------------------------------------ 4.3 YaRN


@pytest.mark.parametrize(
    "hd,theta,factor,orig,truncate",
    [(64, 150000.0, 32.0, 4096, False), (64, 150000.0, 32.0, 4096, True), (8, 1e4, 4.0, 16, False)],
)
def test_yarn_egal_a_transformers(hd, theta, factor, orig, truncate):
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    rope = {
        "rope_type": "yarn",
        "rope_theta": theta,
        "factor": factor,
        "original_max_position_embeddings": orig,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "truncate": truncate,
    }
    hc = hf_config(cfg(head_dim=hd, n_heads=2, n_kv_heads=1, context_length=int(orig * factor)))
    hc.rope_parameters = rope
    inv_ref, af_ref = ROPE_INIT_FUNCTIONS["yarn"](hc, "cpu")
    inv, af = GO.yarn_inv_freq(hd, theta, factor, orig, 32.0, 1.0, truncate)
    assert torch.equal(inv, inv_ref)
    assert af == af_ref


def test_yarn_garde_les_hautes_frequences_divise_les_basses():
    inv, af = GO.yarn_inv_freq(64, 150000.0, 32.0, 4096, 32.0, 1.0, False)
    base = 1.0 / 150000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64)
    assert inv[0] == base[0]  # plus de 32 tours dans 4 096 positions : inchangée
    assert torch.allclose(inv[-1], base[-1] / 32, rtol=1e-6)  # moins d'un tour : interpolée
    ratio = base / inv
    assert (ratio[1:] >= ratio[:-1] - 1e-6).all() and ratio.min() >= 1 - 1e-6
    assert ratio.max() <= 32 + 1e-4
    assert af == pytest.approx(0.1 * math.log(32) + 1)  # 1,3466 : cos et sin multipliés


def test_yarn_facteur_1_egal_rope_ordinaire():
    inv, af = GO.yarn_inv_freq(16, 1e4, 1.0, 64, 32.0, 1.0, False)
    base = 1.0 / 1e4 ** (torch.arange(0, 16, 2, dtype=torch.float32) / 16)
    assert torch.allclose(inv, base, rtol=1e-6) and af == 1.0


def test_cos_sin_multiplies_par_le_facteur_d_attention():
    c = cfg()
    inv, af = GO.rope_tables(c)
    assert af == pytest.approx(0.1 * math.log(4) + 1)
    cos, sin = GO.rope_cos_sin_scaled(torch.arange(7), inv, af)
    ang = torch.arange(7, dtype=torch.float32)[:, None] * inv[None, :]
    ang = torch.cat([ang, ang], dim=-1)
    assert torch.allclose(cos, ang.cos() * af) and torch.allclose(sin, ang.sin() * af)
    inv0, af0 = GO.rope_tables(cfg(rope_scaling=None))  # RoPE ordinaire
    assert af0 == 1.0 and torch.allclose(inv0, 1.0 / 1e4 ** (torch.arange(0, 8, 2).float() / 8))


# ------------------------------------------------------------------ 4.4 routeur top-k


def test_routeur_topk_sur_les_logits_puis_softmax_sur_les_k():
    c = cfg()
    torch.manual_seed(6)
    r = GO.Router(c)
    with torch.no_grad():
        r.weight.normal_()
        r.bias.normal_()
    x = torch.randn(9, c.d_model)
    logits, w, idx = r(x)
    assert torch.allclose(logits, x @ r.weight.T + r.bias, atol=1e-6)
    top = logits.topk(2, dim=-1)
    assert torch.equal(idx, top.indices)
    assert torch.allclose(w, top.values.softmax(-1), atol=1e-7)
    assert torch.allclose(w.sum(-1), torch.ones(9))  # les poids des k choisis somment à 1
    # = softmax sur TOUS les experts, puis les k plus grands renormalisés
    p = logits.softmax(-1).gather(-1, idx)
    assert torch.allclose(w, p / p.sum(-1, keepdim=True), atol=1e-6)


def test_routeur_egal_a_transformers():
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssTopKRouter

    c = cfg()
    torch.manual_seed(7)
    ref = GptOssTopKRouter(hf_config(c))
    with torch.no_grad():
        ref.weight.normal_()
        ref.bias.normal_()
    r = GO.Router(c)
    r.load_state_dict(ref.state_dict())
    x = torch.randn(11, c.d_model)
    a, b = r(x), ref(x)
    assert torch.equal(a[0], b[0]) and torch.equal(a[2], b[2]) and torch.allclose(a[1], b[1])


def test_biais_du_routeur_change_le_choix():
    c = cfg()
    r = GO.Router(c)
    with torch.no_grad():
        r.weight.zero_()
        r.bias.copy_(torch.tensor([0.0, 1.0, 2.0, 3.0]))
    _, w, idx = r(torch.randn(3, c.d_model))
    assert idx.tolist() == [[3, 2]] * 3
    assert torch.allclose(w[0], torch.tensor([3.0, 2.0]).softmax(-1))


def test_perte_d_equilibrage_egale_transformers():
    from transformers.models.gpt_oss.modeling_gpt_oss import load_balancing_loss_func

    torch.manual_seed(8)
    logits = tuple(torch.randn(20, 4) for _ in range(3))
    ours = GO.load_balancing_loss(list(logits), 4, 2)
    assert torch.allclose(ours, load_balancing_loss_func(logits, 4, 2), atol=1e-6)
    # probabilités uniformes : la perte vaut k quel que soit le routage (Σ f_i = k)
    uniforme = [torch.zeros(8, 4)]
    assert GO.load_balancing_loss(uniforme, 4, 2).item() == pytest.approx(2.0)


def test_perte_auxiliaire_du_modele_egale_transformers():
    m, ref = twins(cfg(), seed=9)
    x = ids(2, 7, seed=9)
    with torch.no_grad():
        _, router_logits = m.trunk(x)
        out = ref(x, output_router_logits=True)
    assert len(router_logits) == 4
    for a, b in zip(router_logits, out.router_logits, strict=True):
        assert torch.allclose(a, b, atol=1e-5)
    assert torch.allclose(GO.load_balancing_loss(router_logits, 4, 2), out.aux_loss, atol=1e-5)


# ------------------------------------------------------------------ 4.5 experts : SwiGLU borné


def test_swiglu_borne_formule_et_entrelacement():
    torch.manual_seed(10)
    gu = torch.randn(5, 12) * 6
    out = GO.clamped_swiglu(gu, alpha=1.702, limit=7.0)
    g, u = gu[:, 0::2], gu[:, 1::2]  # colonnes paires : porte ; impaires : « up »
    g, u = g.clamp(max=7.0), u.clamp(-7.0, 7.0)
    assert torch.allclose(out, (u + 1) * g * torch.sigmoid(1.702 * g), atol=1e-6)


def test_swiglu_borne_egal_a_transformers_et_bornes_actives():
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssExperts

    ref = GptOssExperts(hf_config(cfg(swiglu_limit=0.5)))
    torch.manual_seed(11)
    gu = torch.randn(7, 24) * 3
    assert torch.allclose(GO.clamped_swiglu(gu, 1.702, 0.5), ref._apply_gate(gu), atol=1e-7)
    # porte bornée en haut seulement, up des deux côtés : la sortie reste bornée par (0,5 + 1) × 0,5
    big = GO.clamped_swiglu(torch.full((1, 4), 100.0), 1.702, 0.5)
    assert big.max().item() <= 1.5 * 0.5 + 1e-6
    neg = GO.clamped_swiglu(torch.tensor([[-50.0, 3.0]]), 1.702, 0.5)  # porte très négative : ~0
    assert neg.abs().item() < 1e-10


def test_experts_egaux_a_transformers():
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssExperts

    c = cfg()
    torch.manual_seed(12)
    ref = GptOssExperts(hf_config(c))
    with torch.no_grad():
        for p in ref.parameters():
            p.normal_(0, 0.5)
    e = GO.Experts(c)
    e.load_state_dict(ref.state_dict())
    x = torch.randn(9, c.d_model)
    idx = torch.randint(0, 4, (9, 2))
    idx[:, 1] = (idx[:, 0] + 1 + torch.randint(0, 3, (9,))) % 4  # deux experts distincts
    w = torch.rand(9, 2).softmax(-1)
    assert torch.allclose(e(x, idx, w), ref(x, idx, w), atol=1e-5)


def test_sortie_ne_depend_que_des_experts_choisis():
    c = cfg()
    torch.manual_seed(13)
    moe = GO.MoE(c)
    with torch.no_grad():
        for p in moe.parameters():
            p.normal_(0, 0.5)
        moe.router.bias.copy_(torch.tensor([20.0, 20.0, -20.0, -20.0]))  # 0 et 1 toujours choisis
    x = torch.randn(1, 6, c.d_model)
    with torch.no_grad():
        out, logits = moe(x)
        assert set(logits.topk(2, dim=-1).indices.flatten().tolist()) == {0, 1}
        moe.experts.gate_up_proj[2:].fill_(1e3)  # experts jamais choisis : n'importe quoi
        moe.experts.down_proj_bias[2:].fill_(1e3)
        assert torch.equal(moe(x)[0], out)
        moe.experts.down_proj_bias[1].add_(1.0)  # un expert choisi : la sortie bouge
        assert not torch.equal(moe(x)[0], out)


# ------------------------------------------------------------------ 4.6 MXFP4


def test_valeurs_fp4():
    assert GO.FP4_VALUES == (
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    )  # fmt: skip


def test_mxfp4_quartet_bas_d_abord_et_exposant_commun():
    blocks = torch.zeros(1, 1, 16, dtype=torch.uint8)
    blocks[0, 0, 0] = 0x21  # quartet bas 1 -> 0,5 ; quartet haut 2 -> 1,0
    blocks[0, 0, 1] = 0xF7  # 7 -> 6,0 ; 15 -> -6,0
    scales = torch.tensor([[127 + 3]], dtype=torch.uint8)  # 2^3
    w = GO.mxfp4_decode(blocks, scales)
    assert w.shape == (1, 32) and w.dtype == torch.float32
    assert w[0, :4].tolist() == [4.0, 8.0, 48.0, -48.0]
    assert (w[0, 4:] == 0).all()
    assert GO.mxfp4_decode(blocks, torch.tensor([[127 - 2]], dtype=torch.uint8))[0, 0] == 0.125


def test_mxfp4_decode_egal_a_transformers():
    from transformers.integrations.mxfp4 import convert_moe_packed_tensors

    g = torch.Generator().manual_seed(14)
    blocks = torch.randint(0, 256, (3, 10, 2, 16), dtype=torch.uint8, generator=g)
    scales = torch.randint(118, 135, (3, 10, 2), dtype=torch.uint8, generator=g)
    ref = convert_moe_packed_tensors(blocks, scales, dtype=torch.float32)  # (E, 64, 10) transposé
    ours = GO.mxfp4_decode(blocks, scales)  # (E, 10, 64) : lignes du fichier
    assert ours.shape == (3, 10, 64)
    assert torch.equal(ours.transpose(1, 2), ref)


def test_mxfp4_encode_puis_decode():
    torch.manual_seed(15)
    w = torch.randn(4, 64) * 0.03
    blocks, scales = GO.mxfp4_encode(w)
    assert blocks.shape == (4, 2, 16) and scales.shape == (4, 2) and blocks.dtype == torch.uint8
    q = GO.mxfp4_decode(blocks, scales)
    err = (q - w).view(4, 2, 32).abs()
    big = w.view(4, 2, 32).abs().amax(-1, keepdim=True)
    assert (err <= big / 3 + 1e-12).all()  # demi-pas de la grille ≤ un tiers du plus grand du bloc
    b2, s2 = GO.mxfp4_encode(q)  # des valeurs déjà sur la grille : retrouvées exactement
    assert torch.equal(GO.mxfp4_decode(b2, s2), q)


def _encode_naif(w):
    """Oracle indépendant de mxfp4_encode, nombre par nombre, en Python : pour chaque bloc de 32,
    le plus petit exposant e tel que max|w| / 2^e ≤ 6 (cherché en essayant tous les e), puis le code
    FP4 le plus proche ; signe gardé, même si la magnitude arrondit à 0 (code 8)."""
    mags = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    rows = w.double().reshape(-1, 32).tolist()
    codes, scales = [], []
    for row in rows:
        amax = max(abs(v) for v in row)
        e = next(e for e in range(-127, 129) if amax / 2.0**e <= 6.0)
        scales.append(e + 127)
        for v in row:
            s = v / 2.0**e
            dist = sorted((abs(abs(s) - m), i) for i, m in enumerate(mags))
            assert dist[0][0] != dist[1][0]  # aucune égalité dans les données de ce test
            codes.append(dist[0][1] + (8 if s < 0 or (s == 0 and math.copysign(1, s) < 0) else 0))
    c = torch.tensor(codes, dtype=torch.uint8).view(-1, 32)
    return (c[:, 0::2] | (c[:, 1::2] << 4)), torch.tensor(scales, dtype=torch.uint8)


def test_mxfp4_encode_egal_a_l_oracle_naif():
    torch.manual_seed(17)
    w = torch.randn(6, 32)
    w = w * torch.tensor([1e-3, 0.03, 0.7, 3.0, 50.0, 1e4])[:, None]  # exposants variés
    w[2, 5] = -1e-6  # petit négatif : arrondit à « −0 »
    w[3, 0] = 6.0 * 2.0**-1  # max du bloc pile sur 6 · 2^e
    blocks, scales = GO.mxfp4_encode(w)
    b_ref, s_ref = _encode_naif(w)
    assert torch.equal(scales.view(-1), s_ref)
    assert torch.equal(blocks.view(-1, 16), b_ref)


def test_chargement_decode_les_experts_comme_transformers():
    """load_hf_weights décode le MXFP4 expert par expert (pas par convert_hf) : ses matrices
    doivent être celles de transformers, dans l'orientation (entrées, sorties) du calcul."""
    from transformers.integrations.mxfp4 import convert_moe_packed_tensors

    c = cfg(d_model=64, hidden_dim=32, n_heads=4, n_kv_heads=2, head_dim=16)
    _, ref = twins(c)
    sd = dict(ref.state_dict())
    g = torch.Generator().manual_seed(18)
    E, C, H = c.n_experts, c.d_model, c.hidden_dim
    attendu = {}
    for i in range(c.n_layers):
        p = f"model.layers.{i}.mlp.experts."
        for name, (R, K) in (("gate_up_proj", (2 * H, C)), ("down_proj", (C, H))):
            blocks = torch.randint(0, 256, (E, R, K // 32, 16), dtype=torch.uint8, generator=g)
            scales = torch.randint(120, 130, (E, R, K // 32), dtype=torch.uint8, generator=g)
            del sd[p + name]
            sd[p + name + "_blocks"], sd[p + name + "_scales"] = blocks, scales
            attendu[f"layers.{i}.mlp.experts.{name}"] = convert_moe_packed_tensors(
                blocks, scales, dtype=torch.float32
            )
    m = GO.load_hf_weights(GO.GptOssModel(c), sd)
    params = dict(m.named_parameters())
    for k, v in attendu.items():
        assert torch.equal(params[k], v), k


def test_octets_du_fichier_egaux_a_total_size():
    c = GO.GptOssConfig()
    assert GO.checkpoint_bytes(c) == GPT_OSS_20B_TOTAL_SIZE
    # tout en bfloat16 : 2 octets par paramètre
    assert GO.count_params(c) * 2 == 41_829_514_368


def test_convert_hf_decode_les_experts():
    from transformers.integrations.mxfp4 import convert_moe_packed_tensors

    g = torch.Generator().manual_seed(16)
    E, C, H = 4, 64, 32
    sd = {
        "model.layers.0.mlp.experts.gate_up_proj_blocks": torch.randint(
            0, 256, (E, 2 * H, C // 32, 16), dtype=torch.uint8, generator=g
        ),
        "model.layers.0.mlp.experts.gate_up_proj_scales": torch.randint(
            120, 130, (E, 2 * H, C // 32), dtype=torch.uint8, generator=g
        ),
        "model.layers.0.mlp.experts.down_proj_blocks": torch.randint(
            0, 256, (E, C, H // 32, 16), dtype=torch.uint8, generator=g
        ),
        "model.layers.0.mlp.experts.down_proj_scales": torch.randint(
            120, 130, (E, C, H // 32), dtype=torch.uint8, generator=g
        ),
        "model.layers.0.mlp.experts.down_proj_bias": torch.randn(E, C).bfloat16(),
    }
    out = GO.convert_hf(sd)
    gu = convert_moe_packed_tensors(
        sd["model.layers.0.mlp.experts.gate_up_proj_blocks"],
        sd["model.layers.0.mlp.experts.gate_up_proj_scales"],
        dtype=torch.float32,
    )
    assert out["layers.0.mlp.experts.gate_up_proj"].shape == (E, C, 2 * H)
    assert torch.equal(out["layers.0.mlp.experts.gate_up_proj"], gu)
    assert out["layers.0.mlp.experts.down_proj"].shape == (E, H, C)
    assert out["layers.0.mlp.experts.down_proj_bias"].dtype == torch.float32
    assert not any(k.endswith(("_blocks", "_scales")) for k in out)


# ------------------------------------------------------------------ 4.7 le modèle complet


def test_config_depuis_config_json_reel():
    c = GO.config_from_hf(GPT_OSS_20B)
    assert c == GO.GptOssConfig()  # les valeurs par défaut sont celles de gpt-oss-20b
    assert (c.n_layers, c.n_experts, c.top_k, c.sliding_window) == (24, 32, 4, 128)
    assert c.rope_scaling == YARN_20B and c.rope_theta == 150000
    assert c.aux_loss_coef == 0.9 and c.swiglu_limit == 7.0 and c.swiglu_alpha == 1.702


def test_config_nouveau_format_et_refus():
    import transformers

    c = cfg()
    d = hf_config(c).to_dict()  # le config.json qu'écrirait transformers 5.27 (rope_parameters)
    assert GO.config_from_hf(d) == c
    assert GO.config_from_hf(
        {**d, "rope_parameters": {"rope_type": "default", "rope_theta": 1e4}}
    ) == (cfg(rope_scaling=None))
    for bad in (
        {"rope_parameters": {"rope_type": "linear", "factor": 2.0, "rope_theta": 1e4}},
        {"model_type": "llama"},
    ):
        with pytest.raises(ValueError):
            GO.config_from_hf({**d, **bad})
    assert transformers.GptOssConfig().layer_types[:2] == [S, F]


def test_nombre_de_parametres_20b_et_actifs():
    import transformers

    d = json.loads(json.dumps(GPT_OSS_20B))  # copie profonde : transformers ajoute rope_theta
    for k in ("quantization_config", "architectures", "transformers_version", "model_type"):
        d.pop(k)  # au dict rope_scaling qu'on lui passe, sur place (ERR-0030)
    hc = transformers.GptOssConfig(**d)
    with torch.device("meta"):
        n = sum(p.numel() for p in transformers.GptOssForCausalLM(hc).parameters())
    c = GO.GptOssConfig()
    assert GO.count_params(c) == n == 20_914_757_184
    per_expert = 2880 * 2 * 2880 + 2 * 2880 + 2880 * 2880 + 2880
    assert GO.active_params(c) == n - 24 * (32 - 4) * per_expert
    for m in (cfg(), cfg(top_k=1), cfg(attention_bias=False)):
        assert GO.count_params(m) == sum(p.numel() for p in GO.GptOssModel(m).parameters())


def test_noms_comme_transformers():
    m, ref = twins(cfg())
    attendus = {k.removeprefix("model.") for k in ref.state_dict()}
    assert set(m.state_dict()) == attendus


@pytest.mark.parametrize(
    "kw",
    [
        {},
        {"rope_scaling": None},
        {"n_kv_heads": 4},
        {"n_kv_heads": 1},
        {"sliding_window": 1},
        {"top_k": 1},
        {"top_k": 4},
        {"swiglu_limit": 0.5},
        {"attention_bias": False},
        {"layer_types": (F, F, F, F)},
    ],
    ids=[
        "base",
        "rope_ordinaire",
        "mha",
        "mqa",
        "fenetre_1",
        "top1",
        "tous_experts",
        "bornes_actives",
        "sans_biais",
        "toutes_globales",
    ],
)
def test_mini_logits_egaux_a_transformers(kw):
    m, ref = twins(cfg(**kw), seed=21)
    x = ids(2, 12, seed=21)
    with torch.no_grad():
        assert close(m(x), ref(x).logits)


def test_tenseur_dore():
    g = load_file(str(ROOT / "golden" / "S3-6" / "gptoss_mini.safetensors"))
    V, C, L, h, kv, hd, H, E, k, ctx, W, orig = g["cfg"].tolist()
    theta, factor, alpha, limit, eps = g["hyper"].tolist()
    types = tuple(S if s else F for s in g["sliding"].tolist())
    c = GO.GptOssConfig(
        vocab_size=V,
        d_model=C,
        n_layers=L,
        n_heads=h,
        n_kv_heads=kv,
        head_dim=hd,
        hidden_dim=H,
        n_experts=E,
        top_k=k,
        sliding_window=W,
        rope_theta=theta,
        rope_scaling={**YARN_20B, "factor": factor, "original_max_position_embeddings": orig},
        rms_eps=eps,
        context_length=ctx,
        swiglu_alpha=alpha,
        swiglu_limit=limit,
        layer_types=types,
    )
    m = GO.GptOssModel(c).eval()
    sd = {k_.removeprefix("hf."): v for k_, v in g.items() if k_.startswith("hf.")}
    GO.load_hf_weights(m, sd)
    with torch.no_grad():
        out = m(g["idx"])
    assert torch.allclose(out, g["out"], atol=1e-5, rtol=0)


def test_cle_manquante_ou_forme_fausse_tout_ou_rien():
    _, ref = twins(cfg())
    sd = ref.state_dict()
    manque = {k: v for k, v in sd.items() if not k.endswith("self_attn.sinks")}
    with pytest.raises(KeyError):
        GO.load_hf_weights(GO.GptOssModel(cfg()), manque)
    mauvais = dict(sd)
    mauvais["model.layers.0.mlp.router.bias"] = torch.zeros(5)
    m2 = GO.GptOssModel(cfg())
    ref2 = {k: v.clone() for k, v in m2.state_dict().items()}
    with pytest.raises(ValueError):
        GO.load_hf_weights(m2, mauvais)
    assert all(torch.equal(v, ref2[k]) for k, v in m2.state_dict().items())  # rien n'a bougé


# ------------------------------------------------------------------ vrais poids : gpt-oss-20b


@pytest.fixture(scope="module")
def extraits():
    if not (GPTOSS / "extraits.safetensors").exists():
        pytest.fail("extraits absents : lance d'abord  uv run python scripts/telecharger_gptoss.py")
    return load_file(str(GPTOSS / "extraits.safetensors"))


def _textes():
    import importlib.util

    spec = importlib.util.spec_from_file_location("tg", ROOT / "scripts" / "telecharger_gptoss.py")
    tg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tg)
    return tg


@pytest.mark.poids
def test_extraits_sha256_et_config(extraits):
    tg = _textes()
    assert tg.check()
    assert json.loads((GPTOSS / "config.json").read_text()) == GPT_OSS_20B
    assert extraits["model.layers.0.mlp.experts.gate_up_proj_blocks"].shape == (32, 5760, 90, 16)
    assert extraits["model.layers.0.mlp.experts.down_proj_scales"].shape == (32, 2880, 90)
    assert all(extraits[f"model.layers.{i}.self_attn.sinks"].shape == (64,) for i in range(24))


@pytest.mark.poids
def test_jetons_des_textes_et_lignes_d_embedding(extraits):
    from tokenizers import Tokenizer

    tg = _textes()
    tok = Tokenizer.from_file(str(GPTOSS / "tokenizer.json"))
    textes = tg.token_ids(GPTOSS / "tokenizer.json")
    assert len(textes) == 4 and len(textes[-1]) == tg.LONG_TOKENS > 128  # plus long que la fenêtre
    assert tok.decode(textes[0]) == "The capital of France is"
    have = set(extraits["embed.ids"].tolist())
    assert all(set(t) <= have for t in textes)
    assert extraits["embed.rows"].shape == (len(have), 2880)


def _reduced(extraits):
    """gpt-oss-20b réduit à ses blocs 0 et 1 et aux lignes d'embedding lues : le vocabulaire devient
    la liste de ces lignes (identifiants renumérotés), la tête de sortie est mise à zéro."""
    keep = extraits["embed.ids"].tolist()
    c = GO.GptOssConfig(vocab_size=len(keep), n_layers=2)
    sd = {k: v for k, v in extraits.items() if k.startswith(("model.layers.0.", "model.layers.1."))}
    sd["model.norm.weight"] = extraits["model.norm.weight"]
    sd["model.embed_tokens.weight"] = extraits["embed.rows"]
    sd["lm_head.weight"] = torch.zeros(len(keep), 2880, dtype=torch.bfloat16)
    remap = {t: i for i, t in enumerate(keep)}
    return c, sd, remap


@pytest.mark.poids
def test_vrais_blocs_0_et_1_egaux_a_transformers(extraits):
    """Les vrais poids des deux premiers blocs (glissant puis global), experts décodés depuis
    MXFP4, contre GptOssModel de transformers : même état caché final, texte court et texte de
    200 jetons (plus long que la fenêtre de 128)."""
    import gc

    import transformers

    tg = _textes()
    c, sd, remap = _reduced(extraits)
    ours = GO.GptOssModel(c).eval()
    GO.load_hf_weights(ours, sd)  # experts décodés depuis MXFP4 : 3,2 Gio par bloc en float32
    from transformers.integrations.mxfp4 import convert_moe_packed_tensors

    params = dict(ours.named_parameters())  # le chargement lui-même, sur de vrais experts
    for i, name, e in ((0, "gate_up_proj", 0), (0, "down_proj", 17), (1, "gate_up_proj", 31)):
        p = f"model.layers.{i}.mlp.experts.{name}"
        b, s = sd[p + "_blocks"][e : e + 1], sd[p + "_scales"][e : e + 1]
        attendu = convert_moe_packed_tensors(b, s, dtype=torch.float32)[0]
        assert torch.equal(params[f"layers.{i}.mlp.experts.{name}"][e], attendu), (i, name, e)
    hc = hf_config(c)
    with torch.device("meta"):
        ref = transformers.GptOssModel(hc)
    # transformers PARTAGE nos tenseurs (aucune copie de 6,4 Gio) ; le décodage MXFP4 lui-même est
    # comparé à celui de transformers dans le test suivant, sur un vrai tenseur
    partage = {k: v for k, v in ours.state_dict().items() if k != "lm_head.weight"}
    ref.load_state_dict(partage, assign=True)
    ref.rotary_emb = transformers.models.gpt_oss.modeling_gpt_oss.GptOssRotaryEmbedding(hc)
    ref.eval()
    for t in tg.token_ids(GPTOSS / "tokenizer.json")[::3]:  # un texte court, le texte long
        x = torch.tensor([[remap[i] for i in t]])
        with torch.no_grad():
            h, _ = ours.trunk(x)
            r = ref(x).last_hidden_state
        assert close(h, r), (h - r).abs().max().item()
    del ref, ours
    gc.collect()


@pytest.mark.poids
def test_vrais_experts_decodes_comme_transformers(extraits):
    from transformers.integrations.mxfp4 import convert_moe_packed_tensors

    blocks = extraits["model.layers.1.mlp.experts.down_proj_blocks"]
    scales = extraits["model.layers.1.mlp.experts.down_proj_scales"]
    ours = GO.convert_hf(
        {
            "model.layers.1.mlp.experts.down_proj_blocks": blocks,
            "model.layers.1.mlp.experts.down_proj_scales": scales,
        }
    )["layers.1.mlp.experts.down_proj"]
    ref = convert_moe_packed_tensors(blocks, scales, dtype=torch.float32)
    assert ours.shape == (32, 2880, 2880) and torch.equal(ours, ref)
    assert torch.isfinite(ours).all() and ours.abs().max() > 0
    # le fichier d'OpenAI comme oracle de l'encodeur : ré-encoder un expert rend les mêmes octets
    b2, s2 = GO.mxfp4_encode(ours[5].T)  # lignes du fichier
    assert torch.equal(s2, scales[5]) and torch.equal(b2, blocks[5])


@pytest.mark.gpu
def test_mini_sur_gpu():
    m, _ = twins(cfg(), seed=17)
    x = ids(2, 24, seed=17)
    with torch.no_grad():
        a = m(x)
        b = m.cuda()(x.cuda()).cpu()
    assert torch.allclose(a, b, atol=1e-4, rtol=1e-4)
