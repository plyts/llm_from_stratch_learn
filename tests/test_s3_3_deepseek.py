"""S3-3 MoE type DeepSeek-V3 : attention MLA, routage des experts, expert partagé, équilibrage.

Écrits AVANT le code (tests d'abord). La même suite tourne sur la page blanche :
    uv run python porte.py test S3-3

DeepSeek-V3 garde le squelette de S3-1 (RMSNorm, SwiGLU, RoPE, cache) et change deux pièces :
  - l'attention MLA : k et v sortent d'un petit vecteur latent par jeton (512 nombres pour 128 têtes),
    plus une clé RoPE partagée par toutes les têtes ; le cache ne garde que ces deux vecteurs ;
  - le bloc MoE : un routeur (sigmoïde, biais de correction, groupes) choisit 8 experts sur 256
    pour chaque jeton, un expert partagé voit tous les jetons.

Le modèle complet (671 milliards de paramètres) ne tient pas en mémoire. Comme le prévoit le
cahier des charges : même code, poids aléatoires, comparé à la classe Hugging Face instanciée avec
la même configuration miniature. Oracles indépendants de notre code :
  - des propriétés (absorption = calcul naïf, cache = calcul complet, décalage commun du biais
    sans effet, experts non choisis sans gradient) ;
  - des calculs à la main dans les tests (routage par groupes, perte de séquence) ;
  - le tenseur doré golden/S3-3 (mini-DeepSeek, logits calculés à la main en float64) ;
  - transformers (classes DeepseekV3) ; les noms et la config du vrai fichier DeepSeek-V3 ;
  - le nombre de paramètres annoncé par DeepSeek (671 milliards, 36,6 milliards activés).
Le test marqué « poids » lit les vrais biais de routage de DeepSeek-V3 (59 Ko) :
    uv run python scripts/telecharger_deepseek_biais.py
"""

import hashlib
import math
from pathlib import Path

import pytest
import torch
from portelib.impl import load
from s3 import s3_1_llama as L3  # RoPE « moitiés » de S3-1, pour comparer
from safetensors.torch import load_file

DS = load("s3.s3_3_deepseek")
ROOT = Path(__file__).resolve().parents[1]
BIAIS = ROOT / "data" / "weights" / "deepseek-v3-biais" / "e_score_correction_bias.safetensors"
BIAIS_SHA256 = "36bab59b0a51ffe5b8a0273202a9c39b43a627cabb98f8a912e82eb2412f83ff"

# config.json de deepseek-ai/DeepSeek-V3 (révision e815299), champs utiles, recopiés tels quels
DEEPSEEK_V3 = {
    "vocab_size": 129280,
    "hidden_size": 7168,
    "intermediate_size": 18432,
    "moe_intermediate_size": 2048,
    "num_hidden_layers": 61,
    "num_attention_heads": 128,
    "num_key_value_heads": 128,
    "q_lora_rank": 1536,
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64,
    "v_head_dim": 128,
    "n_routed_experts": 256,
    "n_shared_experts": 1,
    "num_experts_per_tok": 8,
    "n_group": 8,
    "topk_group": 4,
    "first_k_dense_replace": 3,
    "moe_layer_freq": 1,
    "norm_topk_prob": True,
    "routed_scaling_factor": 2.5,
    "scoring_func": "sigmoid",
    "topk_method": "noaux_tc",
    "rms_norm_eps": 1e-06,
    "rope_theta": 10000,
    "max_position_embeddings": 163840,
    "rope_scaling": {
        "beta_fast": 32,
        "beta_slow": 1,
        "factor": 40,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
        "original_max_position_embeddings": 4096,
        "type": "yarn",
    },
    "tie_word_embeddings": False,
    "attention_bias": False,
}

# noms des tenseurs du vrai fichier (model.safetensors.index.json, révision e815299), sans les
# facteurs d'échelle FP8 (*.weight_scale_inv) : une couche dense (0) et une couche MoE (3)
NOMS_COUCHE_DENSE = {
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "self_attn.q_a_proj.weight",
    "self_attn.q_a_layernorm.weight",
    "self_attn.q_b_proj.weight",
    "self_attn.kv_a_proj_with_mqa.weight",
    "self_attn.kv_a_layernorm.weight",
    "self_attn.kv_b_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
}
NOMS_MOE = {
    "mlp.gate.weight",
    "mlp.gate.e_score_correction_bias",
    "mlp.shared_experts.gate_proj.weight",
    "mlp.shared_experts.up_proj.weight",
    "mlp.shared_experts.down_proj.weight",
}  # plus mlp.experts.{0..255}.{gate,up,down}_proj.weight


def mini_cfg(**kw):
    base = dict(
        vocab_size=29,
        d_model=32,
        n_layers=3,
        n_heads=4,
        q_lora_rank=12,
        kv_lora_rank=10,
        qk_nope_head_dim=8,
        qk_rope_head_dim=4,
        v_head_dim=6,
        d_ff=40,
        moe_d_ff=12,
        n_routed_experts=8,
        n_shared_experts=1,
        top_k=2,
        n_group=4,
        topk_group=2,
        first_k_dense=1,
        norm_topk_prob=True,
        routed_scaling_factor=2.5,
        rope_theta=1e4,
        rope_interleave=True,
        rms_eps=1e-6,
        context_length=64,
        tie_embeddings=False,
    )
    base.update(kw)
    return DS.DeepSeekV3Config(**base)


def hf_config(cfg):
    import transformers  # dépendance de dev (uv sync) : absente -> échec, jamais un saut

    return transformers.DeepseekV3Config(
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.d_model,
        intermediate_size=cfg.d_ff,
        moe_intermediate_size=cfg.moe_d_ff,
        num_hidden_layers=cfg.n_layers,
        num_attention_heads=cfg.n_heads,
        num_key_value_heads=cfg.n_heads,
        q_lora_rank=cfg.q_lora_rank,
        kv_lora_rank=cfg.kv_lora_rank,
        qk_nope_head_dim=cfg.qk_nope_head_dim,
        qk_rope_head_dim=cfg.qk_rope_head_dim,
        v_head_dim=cfg.v_head_dim,
        n_routed_experts=cfg.n_routed_experts,
        n_shared_experts=cfg.n_shared_experts,
        num_experts_per_tok=cfg.top_k,
        n_group=cfg.n_group,
        topk_group=cfg.topk_group,
        first_k_dense_replace=cfg.first_k_dense,
        norm_topk_prob=cfg.norm_topk_prob,
        routed_scaling_factor=cfg.routed_scaling_factor,
        rope_theta=cfg.rope_theta,
        rope_interleave=cfg.rope_interleave,
        rms_norm_eps=cfg.rms_eps,
        max_position_embeddings=cfg.context_length,
        tie_word_embeddings=cfg.tie_embeddings,
        bos_token_id=None,
        eos_token_id=None,
        pad_token_id=None,
        attn_implementation="eager",
    )


def hf_twin(cfg, seed=0):
    """DeepseekV3ForCausalLM de transformers, même config, poids aléatoires perturbés et biais de
    routage non nuls (sinon le biais ne serait jamais exercé)."""
    import transformers

    torch.manual_seed(seed)
    ref = transformers.DeepseekV3ForCausalLM(hf_config(cfg)).eval()
    with torch.no_grad():
        for p in ref.parameters():
            p.add_(torch.randn_like(p) * 0.2)
        for name, b in ref.named_buffers():
            if name.endswith("e_score_correction_bias"):
                b.copy_(torch.randn_like(b) * 0.1)
    return ref


def twins(cfg, seed=0):
    ref = hf_twin(cfg, seed)
    ours = DS.DeepSeekV3Model(cfg).eval()
    DS.load_hf_weights(ours, DS.convert_hf(ref.state_dict()))
    return ours, ref


def angles(T, d, theta=1e4, start=0):
    inv = L3.rope_inv_freq(d, theta)
    return DS.rope_angles(torch.arange(start, start + T), inv)


def mini_attn(seed=0, **kw):
    cfg = mini_cfg(**kw)
    torch.manual_seed(seed)
    attn = DS.MLAttention(cfg).eval()
    with torch.no_grad():
        for p in attn.parameters():
            p.add_(torch.randn_like(p) * 0.2)
    return cfg, attn


def logit(p):
    return math.log(p / (1 - p))


# ------------------------------------------------------------------ 4.1 RoPE par paires voisines


def test_rope_par_paires_voisines():
    T, d = 6, 4
    torch.manual_seed(0)
    x = torch.randn(1, 1, T, d, dtype=torch.float64)
    cos, sin = angles(T, d)
    assert cos.shape == sin.shape == (T, d // 2)  # un angle par paire
    out = DS.apply_rope_pairs(x.float(), cos, sin).double()
    inv = [10000 ** (-2 * i / d) for i in range(d // 2)]
    for t in range(T):
        for i in range(d // 2):
            a = t * inv[i]
            x0, x1 = x[0, 0, t, 2 * i].item(), x[0, 0, t, 2 * i + 1].item()
            assert out[0, 0, t, 2 * i].item() == pytest.approx(
                x0 * math.cos(a) - x1 * math.sin(a), abs=1e-6
            )
            assert out[0, 0, t, 2 * i + 1].item() == pytest.approx(
                x1 * math.cos(a) + x0 * math.sin(a), abs=1e-6
            )
    # ce n'est pas la convention « moitiés » de S3-1 (la coordonnée i y tourne avec i + d/2)
    c2, s2 = L3.rope_cos_sin(torch.arange(T), L3.rope_inv_freq(d, 1e4))
    assert not torch.allclose(out.float(), L3.apply_rope(x.float(), c2, s2), atol=1e-3)


def test_rope_paires_comme_transformers():
    from transformers.models.deepseek_v3.modeling_deepseek_v3 import (
        apply_rotary_pos_emb_interleave,
    )

    T, d = 7, 8
    torch.manual_seed(1)
    q, k = torch.randn(2, 3, T, d), torch.randn(2, 1, T, d)
    cos, sin = angles(T, d)
    ours_q, ours_k = DS.apply_rope_pairs(q, cos, sin), DS.apply_rope_pairs(k, cos, sin)
    full = torch.cat([cos, cos], dim=-1), torch.cat([sin, sin], dim=-1)
    hf_q, hf_k = apply_rotary_pos_emb_interleave(q, k, full[0][None], full[1][None])
    # transformers range les coordonnées autrement (paires paires puis impaires)...
    assert torch.allclose(hf_q, torch.cat([ours_q[..., 0::2], ours_q[..., 1::2]], -1), atol=1e-6)
    # ... mais les produits scalaires q·k, seuls utiles, sont les mêmes
    assert torch.allclose(
        ours_q @ ours_k.transpose(-1, -2), hf_q @ hf_k.transpose(-1, -2), atol=1e-5
    )


# ------------------------------------------------------------------ 4.2 attention MLA


@pytest.mark.parametrize("q_lora", [12, None])
def test_mla_parametres_et_formes(q_lora):
    cfg = mini_cfg(q_lora_rank=q_lora)
    attn = DS.MLAttention(cfg)
    shapes = {n: tuple(p.shape) for n, p in attn.named_parameters()}
    h, nope, rope, v, r = 4, 8, 4, 6, 10
    expected = {
        "kv_a_proj_with_mqa.weight": (r + rope, 32),  # latent + clé RoPE partagée
        "kv_a_layernorm.weight": (r,),
        "kv_b_proj.weight": (h * (nope + v), r),  # latent -> k sans RoPE et v, tête par tête
        "o_proj.weight": (32, h * v),
    }
    if q_lora is None:
        expected["q_proj.weight"] = (h * (nope + rope), 32)
    else:
        expected |= {
            "q_a_proj.weight": (12, 32),
            "q_a_layernorm.weight": (12,),
            "q_b_proj.weight": (h * (nope + rope), 12),
        }
    assert shapes == expected
    assert all(m.bias is None for m in attn.modules() if isinstance(m, torch.nn.Linear))


def test_mla_latent_norme_et_cle_rope_partagee():
    cfg, attn = mini_attn(seed=2)
    with torch.no_grad():
        attn.kv_a_layernorm.weight.fill_(1.0)
    x = torch.randn(2, 5, cfg.d_model) * 3
    cos, sin = angles(5, cfg.qk_rope_head_dim)
    with torch.no_grad():
        q_nope, q_rot, c_kv, k_rot = attn.latents(x, cos, sin)
        raw = attn.kv_a_proj_with_mqa(x)
    assert q_nope.shape == (2, 4, 5, 8) and q_rot.shape == (2, 4, 5, 4)
    assert c_kv.shape == (2, 5, 10) and k_rot.shape == (
        2,
        5,
        4,
    )  # une clé RoPE pour toutes les têtes
    assert torch.allclose(c_kv.pow(2).mean(-1).sqrt(), torch.ones(2, 5), atol=1e-4)  # latent normé
    assert torch.allclose(
        k_rot, DS.apply_rope_pairs(raw[..., 10:], cos, sin), atol=1e-6
    )  # pas de norme


@pytest.mark.parametrize("q_lora", [12, None])
def test_mla_absorbee_egale_naive(q_lora):
    cfg, attn = mini_attn(seed=3, q_lora_rank=q_lora)
    x = torch.randn(2, 9, cfg.d_model)
    cos, sin = angles(9, cfg.qk_rope_head_dim)
    calls = []
    hook = attn.kv_b_proj.register_forward_hook(lambda *a: calls.append(1))
    with torch.no_grad():
        naive = attn(x, cos, sin, absorb=False)
        n_naive = len(calls)
        absorbed = attn(x, cos, sin, absorb=True)
    hook.remove()
    assert n_naive >= 1 and len(calls) == n_naive  # absorbée : kv_b_proj n'est jamais appliquée
    assert naive.shape == absorbed.shape == (2, 9, cfg.d_model)
    assert torch.allclose(naive, absorbed, atol=1e-5)


def test_mla_causale():
    cfg, attn = mini_attn(seed=4)
    x = torch.randn(1, 8, cfg.d_model)
    cos, sin = angles(8, cfg.qk_rope_head_dim)
    y = x.clone()
    y[:, 5:] = torch.randn(1, 3, cfg.d_model)  # le futur change
    with torch.no_grad():
        for absorb in (False, True):
            a, b = attn(x, cos, sin, absorb=absorb), attn(y, cos, sin, absorb=absorb)
            assert torch.allclose(a[:, :5], b[:, :5], atol=1e-6)
            assert not torch.allclose(a[:, 5:], b[:, 5:], atol=1e-3)


def test_mla_egale_transformers():
    from transformers.models.deepseek_v3.modeling_deepseek_v3 import (
        DeepseekV3Attention,
        DeepseekV3RotaryEmbedding,
    )

    cfg, attn = mini_attn(seed=5)
    hcfg = hf_config(cfg)
    ref = DeepseekV3Attention(hcfg, layer_idx=0).eval()
    ref.load_state_dict(attn.state_dict())
    T = 7
    x = torch.randn(2, T, cfg.d_model)
    pos = DeepseekV3RotaryEmbedding(hcfg)(x, torch.arange(T)[None])
    mask = torch.full((T, T), float("-inf")).triu(1)[None, None]
    cos, sin = angles(T, cfg.qk_rope_head_dim)
    with torch.no_grad():
        theirs = ref(x, position_embeddings=pos, attention_mask=mask)[0]
        for absorb in (False, True):
            assert torch.allclose(attn(x, cos, sin, absorb=absorb), theirs, atol=1e-5)


@pytest.mark.parametrize("absorb", [False, True])
def test_mla_cache_latent_et_cle_rope_seulement(absorb):
    cfg, attn = mini_attn(seed=6)
    x = torch.randn(2, 10, cfg.d_model)
    cos, sin = angles(10, cfg.qk_rope_head_dim)
    cache = DS.MLACache()
    with torch.no_grad():
        full = attn(x, cos, sin, absorb=absorb)
        parts = [attn(x[:, :6], cos[:6], sin[:6], cache=cache, layer=0, absorb=absorb)]
        for t in range(6, 10):
            parts.append(
                attn(
                    x[:, t : t + 1],
                    cos[t : t + 1],
                    sin[t : t + 1],
                    cache=cache,
                    layer=0,
                    absorb=absorb,
                )
            )
    assert torch.allclose(torch.cat(parts, dim=1), full, atol=1e-5)
    c_kv, k_rot = cache.layers[0]
    assert c_kv.shape == (2, 10, 10) and k_rot.shape == (2, 10, 4)  # ni k ni v par tête
    assert cache.length == 10
    assert cache.nbytes() == 2 * 10 * (10 + 4) * 4  # float32


def test_taille_du_cache_deepseek_v3():
    cfg = DS.DeepSeekV3Config()  # valeurs par défaut = DeepSeek-V3
    assert (cfg.kv_lora_rank, cfg.qk_rope_head_dim, cfg.n_heads, cfg.n_layers) == (512, 64, 128, 61)
    per_tok_mla = DS.mla_cache_bytes(cfg, T=1, bytes_per=2)
    per_tok_mha = DS.mha_cache_bytes(cfg, T=1, bytes_per=2)
    assert per_tok_mla == 61 * (512 + 64) * 2  # 70 272 octets par jeton
    assert per_tok_mha == 61 * 128 * ((128 + 64) + 128) * 2  # k (192) et v (128) de chaque tête
    assert per_tok_mha / per_tok_mla == pytest.approx(71.11, abs=0.01)
    assert DS.mla_cache_bytes(cfg, T=1000, batch=3, bytes_per=2) == 3000 * per_tok_mla


# ------------------------------------------------------------------ 4.3 routage des experts


def test_routage_sigmoide_le_biais_choisit_sans_peser():
    torch.manual_seed(7)
    logits = torch.randn(50, 8)
    s = torch.sigmoid(logits)
    w, idx = DS.route(
        logits, torch.zeros(8), top_k=2, n_group=1, topk_group=1, norm_topk_prob=True, scaling=2.5
    )
    assert w.shape == idx.shape == (50, 2)
    assert torch.equal(idx.sort(-1).values, s.topk(2, -1).indices.sort(-1).values)
    assert torch.allclose(
        w, s.gather(1, idx) / s.gather(1, idx).sum(-1, keepdim=True) * 2.5, atol=1e-6
    )
    bias = torch.zeros(8)
    bias[5] = 10.0  # l'expert 5 gagne toujours la sélection...
    w, idx = DS.route(
        logits, bias, top_k=2, n_group=1, topk_group=1, norm_topk_prob=False, scaling=1.0
    )
    assert (idx == 5).any(-1).all()
    # ... mais son poids reste son score sans biais
    assert torch.allclose(w, s.gather(1, idx), atol=1e-6)


def test_routage_limite_aux_meilleurs_groupes():
    # 8 experts en 4 groupes de 2 ; on garde 2 groupes, puis 2 experts
    p = [0.95, 0.01, 0.60, 0.59, 0.55, 0.54, 0.90, 0.05]
    logits = torch.tensor([[logit(v) for v in p]])
    w, idx = DS.route(
        logits, torch.zeros(8), top_k=2, n_group=4, topk_group=2, norm_topk_prob=True, scaling=1.0
    )
    # sommes des 2 meilleurs par groupe : 0,96 ; 1,19 ; 1,09 ; 0,95 -> groupes 1 et 2
    assert sorted(idx[0].tolist()) == [2, 3]  # sans groupes, ce seraient 0 et 6
    # score de groupe = somme des DEUX meilleurs (ni le maximum, ni la somme de tout le groupe)
    p = [0.90, 0.10, 0.10, 0.10, 0.70, 0.69, 0.05, 0.05, 0.60, 0.60, 0.60, 0.60]
    logits = torch.tensor([[logit(v) for v in p]])
    w, idx = DS.route(
        logits, torch.zeros(12), top_k=2, n_group=3, topk_group=1, norm_topk_prob=True, scaling=1.0
    )
    assert sorted(idx[0].tolist()) == [4, 5]  # max -> groupe 0 ; somme de tout -> groupe 2


def test_routage_groupes_ecartes_masques_par_moins_l_infini():
    torch.manual_seed(8)
    logits = torch.randn(200, 8)
    bias = torch.full((8,), -2.0)  # scores biaisés tous négatifs (entre -2 et -1)
    _, idx = DS.route(
        logits, bias, top_k=2, n_group=4, topk_group=2, norm_topk_prob=True, scaling=1.0
    )
    s = torch.sigmoid(logits) + bias
    gs = s.view(200, 4, 2).topk(2, -1).values.sum(-1)
    kept = gs.topk(2, -1).indices
    for n in range(200):  # un groupe écarté vaut -inf ; avec 0 au lieu de -inf, il gagnerait
        assert set((idx[n] // 2).tolist()) <= set(kept[n].tolist())


def test_routage_decalage_commun_du_biais_sans_effet():
    torch.manual_seed(9)
    logits, bias = torch.randn(64, 8), torch.randn(8) * 0.1
    a = DS.route(logits, bias, top_k=2, n_group=4, topk_group=2, norm_topk_prob=True, scaling=2.5)
    b = DS.route(
        logits, bias + 4.95, top_k=2, n_group=4, topk_group=2, norm_topk_prob=True, scaling=2.5
    )
    assert torch.equal(a[1].sort(-1).values, b[1].sort(-1).values)
    assert torch.allclose(a[0].sort(-1).values, b[0].sort(-1).values, atol=1e-6)


def test_routage_normalisation_et_echelle():
    torch.manual_seed(10)
    logits = torch.randn(30, 8)
    w, idx = DS.route(
        logits, torch.zeros(8), top_k=2, n_group=4, topk_group=2, norm_topk_prob=True, scaling=2.5
    )
    assert torch.allclose(w.sum(-1), torch.full((30,), 2.5), atol=1e-5)
    w2, idx2 = DS.route(
        logits, torch.zeros(8), top_k=2, n_group=4, topk_group=2, norm_topk_prob=False, scaling=2.5
    )
    assert torch.equal(idx, idx2)
    assert torch.allclose(w2, torch.sigmoid(logits).gather(1, idx2) * 2.5, atol=1e-6)


def test_routeur_egal_transformers():
    from transformers.models.deepseek_v3.modeling_deepseek_v3 import DeepseekV3TopkRouter

    cfg = mini_cfg()
    ref = DeepseekV3TopkRouter(hf_config(cfg))
    ours = DS.Router(cfg)
    torch.manual_seed(11)
    with torch.no_grad():
        ref.weight.normal_()
        ref.e_score_correction_bias.normal_(0, 0.3)
    ours.load_state_dict(ref.state_dict())
    x = torch.randn(3, 20, cfg.d_model)
    _, w_ref, i_ref = ref(x)
    scores, w, idx = ours(x)
    assert scores.shape == (60, 8) and torch.allclose(
        scores, torch.sigmoid(x.view(60, -1) @ ref.weight.T), atol=1e-6
    )
    o1, o2 = idx.sort(-1), i_ref.sort(-1)
    assert torch.equal(o1.values, o2.values)
    assert torch.allclose(w.gather(1, o1.indices), w_ref.gather(1, o2.indices), atol=1e-6)


# ------------------------------------------------------------------ 4.4 experts et expert partagé


def mini_moe(seed=12, **kw):
    cfg = mini_cfg(**kw)
    torch.manual_seed(seed)
    moe = DS.MoE(cfg).eval()
    with torch.no_grad():
        for p in moe.parameters():
            p.add_(torch.randn_like(p) * 0.3)
        moe.gate.e_score_correction_bias.normal_(0, 0.1)
    return cfg, moe


def test_moe_somme_ponderee_plus_expert_partage():
    cfg, moe = mini_moe()
    assert len(moe.experts) == 8 and moe.shared_experts.gate_proj.weight.shape == (12, 32)
    x = torch.randn(2, 5, cfg.d_model)
    with torch.no_grad():
        y = moe(x)
        _, w, idx = moe.gate(x)
        flat = x.reshape(10, -1)
        for n in range(10):
            want = moe.shared_experts(flat[n])
            for j in range(cfg.top_k):
                want = want + w[n, j] * moe.experts[int(idx[n, j])](flat[n])
            assert torch.allclose(y.reshape(10, -1)[n], want, atol=1e-5)


def test_moe_deux_experts_partages_elargissent_le_partage():
    cfg, moe = mini_moe(n_shared_experts=2)
    assert moe.shared_experts.up_proj.weight.shape == (24, 32)  # 2 × moe_d_ff


def test_moe_experts_non_choisis_sans_gradient():
    cfg, moe = mini_moe(seed=13)
    x = torch.randn(1, 1, cfg.d_model)  # un seul jeton
    moe(x).sum().backward()
    _, _, idx = moe.gate(x)
    chosen = set(idx[0].tolist())
    for e, expert in enumerate(moe.experts):
        g = expert.up_proj.weight.grad
        if e in chosen:
            assert g is not None and g.abs().sum() > 0
        else:
            assert g is None or g.abs().sum() == 0
    gw = moe.gate.weight.grad  # le routeur n'apprend que par les lignes des experts choisis
    assert set(torch.nonzero(gw.abs().sum(-1)).flatten().tolist()) == chosen
    assert moe.shared_experts.up_proj.weight.grad.abs().sum() > 0  # l'expert partagé voit tout


# ------------------------------------------------------------------ 4.5 équilibrage de la charge


def test_charge_des_experts():
    idx = torch.tensor([[0, 3], [3, 1], [3, 0]])
    assert DS.expert_load(idx, 5).tolist() == [2, 1, 0, 3, 0]


def test_mise_a_jour_du_biais_par_le_signe():
    bias = torch.tensor([0.5, 0.5, 0.5, 0.5])
    new = DS.update_bias(bias, torch.tensor([10, 2, 6, 6]), gamma=0.001)  # moyenne 6
    assert torch.allclose(new, torch.tensor([0.499, 0.501, 0.5, 0.5]), atol=1e-7)
    assert torch.equal(bias, torch.tensor([0.5, 0.5, 0.5, 0.5]))  # pas modifié en place
    new = DS.update_bias(torch.zeros(3), torch.tensor([3, 0, 0]), gamma=0.01)  # moyenne 1
    assert torch.allclose(new, torch.tensor([-0.01, 0.01, 0.01]), atol=1e-8)


def test_le_biais_equilibre_un_routeur_desequilibre():
    torch.manual_seed(14)
    logits = torch.randn(512, 8) + torch.tensor([2.0, 1.5, 1.0, 0.5, 0, 0, 0, 0])
    bias = torch.zeros(8)

    def ratio(b):
        _, idx = DS.route(
            logits, b, top_k=2, n_group=1, topk_group=1, norm_topk_prob=True, scaling=1.0
        )
        load = DS.expert_load(idx, 8).float()
        return (load.max() / load.mean()).item(), load

    start, load = ratio(bias)
    assert start > 2.0
    for _ in range(300):
        _, idx = DS.route(
            logits, bias, top_k=2, n_group=1, topk_group=1, norm_topk_prob=True, scaling=1.0
        )
        bias = DS.update_bias(bias, DS.expert_load(idx, 8), gamma=0.01)
    end, _ = ratio(bias)
    assert end < 1.25
    assert bias[0] < 0 < bias[7]  # l'expert surchargé recule, l'expert délaissé avance


def test_perte_d_equilibrage_par_sequence():
    s = torch.tensor([[[0.9, 0.1, 0.1, 0.1], [0.8, 0.2, 0.1, 0.1]]], requires_grad=True)
    loss = DS.sequence_balance_loss(s, top_k=1, alpha=0.1)
    # à la main : s' = s / somme ; K = 1 -> l'expert 0 deux fois ; f = 4 / (1·2) · [2, 0, 0, 0]
    p0 = (0.9 / 1.2 + 0.8 / 1.2) / 2
    assert loss.item() == pytest.approx(0.1 * 4 * p0, abs=1e-6)
    loss.backward()
    assert s.grad is not None and s.grad.abs().sum() > 0  # le gradient passe par P, pas par f
    # charge parfaitement répartie : f_i = 1 et P_i = 1/E -> la perte vaut alpha
    E = 4
    s = torch.tensor([[[0.9 if e == t else 0.3 for e in range(E)] for t in range(E)]] * 2)
    assert DS.sequence_balance_loss(s, top_k=1, alpha=0.01).item() == pytest.approx(0.01, abs=1e-7)
    # deux séquences : moyenne des pertes de chaque séquence
    a = torch.rand(1, 6, 8)
    b = torch.rand(1, 6, 8)
    both = DS.sequence_balance_loss(torch.cat([a, b]), top_k=2, alpha=0.1)
    one = (
        DS.sequence_balance_loss(a, top_k=2, alpha=0.1)
        + DS.sequence_balance_loss(b, top_k=2, alpha=0.1)
    ) / 2
    assert both.item() == pytest.approx(one.item(), abs=1e-6)


# ------------------------------------------------------------------ 4.6 le modèle


def test_noms_comme_le_fichier_deepseek_v3():
    cfg = mini_cfg()
    names = set(DS.DeepSeekV3Model(cfg).state_dict())
    dense = {n.removeprefix("layers.0.") for n in names if n.startswith("layers.0.")}
    moe = {n.removeprefix("layers.1.") for n in names if n.startswith("layers.1.")}
    assert dense == NOMS_COUCHE_DENSE
    experts = {f"mlp.experts.{e}.{p}_proj.weight" for e in range(8) for p in ("gate", "up", "down")}
    assert (
        moe
        == (NOMS_COUCHE_DENSE - {n for n in NOMS_COUCHE_DENSE if n.startswith("mlp.")})
        | NOMS_MOE
        | experts
    )
    assert {n for n in names if not n.startswith("layers.")} == {
        "embed_tokens.weight",
        "norm.weight",
        "lm_head.weight",
    }


def test_nombre_de_parametres():
    for kw in ({}, {"q_lora_rank": None}, {"n_shared_experts": 2, "first_k_dense": 2}):
        cfg = mini_cfg(**kw)
        model = DS.DeepSeekV3Model(cfg)
        assert DS.count_params(cfg) == sum(p.numel() for p in model.parameters())
        # activés par jeton : tout sauf la table d'embeddings et les experts routés non choisis
        layer = model.layers[cfg.n_layers - 1]
        one_expert = sum(p.numel() for p in layer.mlp.experts[0].parameters())
        unused = (
            (cfg.n_layers - cfg.first_k_dense) * (cfg.n_routed_experts - cfg.top_k) * one_expert
        )
        embed = cfg.vocab_size * cfg.d_model
        assert DS.active_params(cfg) == DS.count_params(cfg) - embed - unused
    v3 = DS.DeepSeekV3Config()
    # DeepSeek : « 671B total parameters » ; README_WEIGHTS : « Activation parameters: 36.6B »
    assert round(DS.count_params(v3) / 1e9) == 671
    assert DS.active_params(v3) / 1e9 == pytest.approx(36.6, abs=0.05)


def test_config_depuis_config_json():
    with pytest.raises(ValueError, match="yarn"):
        DS.config_from_hf(DEEPSEEK_V3)  # mise à l'échelle de RoPE non implémentée : refus
    cfg = DS.config_from_hf(DEEPSEEK_V3, ignore_rope_scaling=True)  # pour compter seulement
    assert cfg == DS.DeepSeekV3Config(context_length=163840)
    for key, bad in (
        ("scoring_func", "softmax"),
        ("topk_method", "greedy"),
        ("moe_layer_freq", 2),
        ("attention_bias", True),
    ):
        with pytest.raises(ValueError):
            DS.config_from_hf({**DEEPSEEK_V3, "rope_scaling": None, key: bad})
    small = DS.config_from_hf({**DEEPSEEK_V3, "rope_scaling": None, "q_lora_rank": None})
    assert small.q_lora_rank is None and small.rope_interleave is True
    # chaque champ différent de DeepSeek-V3 (= valeurs par défaut) : chaque champ est bien lu
    autre = {
        **DEEPSEEK_V3,
        "rope_scaling": None,
        "vocab_size": 29,
        "hidden_size": 32,
        "intermediate_size": 40,
        "moe_intermediate_size": 12,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "q_lora_rank": 12,
        "kv_lora_rank": 10,
        "qk_nope_head_dim": 8,
        "qk_rope_head_dim": 6,
        "v_head_dim": 6,
        "n_routed_experts": 8,
        "n_shared_experts": 2,
        "num_experts_per_tok": 3,
        "n_group": 2,
        "topk_group": 1,
        "first_k_dense_replace": 1,
        "norm_topk_prob": False,
        "routed_scaling_factor": 1.5,
        "rms_norm_eps": 1e-5,
        "rope_theta": 50000,
        "rope_interleave": False,
        "max_position_embeddings": 64,
        "tie_word_embeddings": True,
    }
    want = mini_cfg(
        qk_rope_head_dim=6,
        n_shared_experts=2,
        top_k=3,
        n_group=2,
        topk_group=1,
        norm_topk_prob=False,
        routed_scaling_factor=1.5,
        rms_eps=1e-5,
        rope_theta=5e4,
        rope_interleave=False,
        tie_embeddings=True,
    )
    assert DS.config_from_hf(autre) == want
    assert all(
        getattr(want, f) != getattr(DS.DeepSeekV3Config(), f) for f in want.__dataclass_fields__
    )


def test_conversion_des_experts_fusionnes():
    E, F, C = 3, 2, 4  # F : largeur cachée de chaque expert
    sd = {
        "model.layers.1.mlp.experts.gate_up_proj": torch.arange(E * 2 * F * C)
        .float()
        .view(E, 2 * F, C),
        "model.layers.1.mlp.experts.down_proj": torch.arange(E * C * F).float().view(E, C, F),
        "model.layers.1.mlp.gate.weight": torch.ones(E, C),
        "model.rotary_emb.inv_freq": torch.ones(2),
    }
    out = DS.convert_hf(sd)
    gu = sd["model.layers.1.mlp.experts.gate_up_proj"]
    for e in range(E):
        assert torch.equal(
            out[f"layers.1.mlp.experts.{e}.gate_proj.weight"], gu[e, :F]
        )  # moitié 1 : porte
        assert torch.equal(out[f"layers.1.mlp.experts.{e}.up_proj.weight"], gu[e, F:])
        assert torch.equal(
            out[f"layers.1.mlp.experts.{e}.down_proj.weight"],
            sd["model.layers.1.mlp.experts.down_proj"][e],
        )
    assert "layers.1.mlp.gate.weight" in out and not any("rotary" in k for k in out)


def test_chargement_tout_ou_rien():
    cfg = mini_cfg()
    ref = hf_twin(cfg, seed=15)
    sd = DS.convert_hf(ref.state_dict())
    model = DS.DeepSeekV3Model(cfg)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    missing = {k: v for k, v in sd.items() if k != "layers.1.mlp.gate.e_score_correction_bias"}
    with pytest.raises(KeyError):
        DS.load_hf_weights(model, missing)
    wrong = dict(sd)
    wrong["layers.2.mlp.experts.7.down_proj.weight"] = torch.zeros(32, 11)
    with pytest.raises(ValueError):
        DS.load_hf_weights(model, wrong)
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    DS.load_hf_weights(model, sd)
    assert torch.equal(
        model.layers[1].mlp.gate.e_score_correction_bias,
        sd["layers.1.mlp.gate.e_score_correction_bias"],
    )


CAS = {
    "base": {},
    "q_sans_lora": {"q_lora_rank": None},
    "rope_moities": {"rope_interleave": False},
    "sans_normalisation": {"norm_topk_prob": False},
    "un_groupe": {"n_group": 1, "topk_group": 1},
    "deux_partages": {"n_shared_experts": 2, "first_k_dense": 0},
}


@pytest.mark.parametrize("cas", list(CAS))
def test_logits_egaux_a_transformers(cas):
    cfg = mini_cfg(**CAS[cas])
    ours, ref = twins(cfg, seed=16)
    torch.manual_seed(17)
    idx = torch.randint(0, cfg.vocab_size, (3, 11))
    with torch.no_grad():
        theirs = ref(idx).logits
        for absorb in (False, True):
            mine = ours(idx, absorb=absorb)
            gap = (mine - theirs).abs().max().item()
            assert gap <= 1e-5 * max(1.0, theirs.abs().max().item()), (cas, absorb, gap)


def test_tenseur_dore():
    g = load_file(str(ROOT / "golden" / "S3-3" / "deepseek_mini.safetensors"))
    V, C, L, h, qr, r, nope, rope, v, H, Hm, E, S, K, G, TG, dense, ctx = g["cfg"].tolist()
    theta, eps, scale = g["hyper"].tolist()
    cfg = DS.DeepSeekV3Config(
        vocab_size=V, d_model=C, n_layers=L, n_heads=h, q_lora_rank=qr, kv_lora_rank=r,
        qk_nope_head_dim=nope, qk_rope_head_dim=rope, v_head_dim=v, d_ff=H, moe_d_ff=Hm,
        n_routed_experts=E, n_shared_experts=S, top_k=K, n_group=G, topk_group=TG,
        first_k_dense=dense, norm_topk_prob=True, routed_scaling_factor=scale, rope_theta=theta,
        rope_interleave=True, rms_eps=eps, context_length=ctx, tie_embeddings=False,
    )  # fmt: skip
    model = DS.DeepSeekV3Model(cfg).eval()
    weights = {k.removeprefix("w."): t for k, t in g.items() if k.startswith("w.")}
    DS.load_hf_weights(model, weights)
    with torch.no_grad():
        for absorb in (False, True):
            assert torch.allclose(model(g["idx"], absorb=absorb), g["out"], atol=1e-5)


@pytest.mark.parametrize("absorb", [False, True])
def test_generation_avec_cache_egale_sans_cache(absorb):
    cfg = mini_cfg()
    ours, _ = twins(cfg, seed=18)
    torch.manual_seed(19)
    idx = torch.randint(0, cfg.vocab_size, (2, 5))
    with torch.no_grad():
        a = DS.generate(ours, idx, max_new_tokens=12, use_cache=True, absorb=absorb)
        b = DS.generate(ours, idx, max_new_tokens=12, use_cache=False)
    assert a.shape == (2, 17) and torch.equal(a, b)
    assert len(set(a[:, 5:].flatten().tolist())) > 2  # suite variée : le cache est vraiment exercé


def test_cache_du_modele_taille_formule():
    cfg = mini_cfg()
    ours, _ = twins(cfg, seed=20)
    cache = DS.MLACache()
    with torch.no_grad():
        ours(torch.randint(0, cfg.vocab_size, (2, 9)), cache=cache, absorb=True)
    assert len(cache.layers) == cfg.n_layers and cache.length == 9
    assert cache.nbytes() == DS.mla_cache_bytes(cfg, T=9, batch=2, bytes_per=4)


# ------------------------------------------------------------------ vrais biais de DeepSeek-V3


@pytest.mark.poids
def test_vrais_biais_de_routage_deepseek_v3():
    if not BIAIS.exists():
        pytest.fail(f"{BIAIS} absent : uv run python scripts/telecharger_deepseek_biais.py")
    t = load_file(str(BIAIS))
    b, layers = t["e_score_correction_bias"], t["layer"]
    assert b.shape == (58, 256) and b.dtype == torch.float32
    assert layers.tolist() == list(range(3, 61))  # les 58 couches MoE (0, 1, 2 sont denses)
    assert hashlib.sha256(b.numpy().tobytes()).hexdigest() == BIAIS_SHA256
    torch.manual_seed(21)
    logits = torch.randn(256, 256)
    for row in b:  # le décalage commun (de 2 à 8 selon la couche) ne change aucun choix
        a = DS.route(
            logits, row, top_k=8, n_group=8, topk_group=4, norm_topk_prob=True, scaling=2.5
        )
        c = DS.route(
            logits,
            row - row.mean(),
            top_k=8,
            n_group=8,
            topk_group=4,
            norm_topk_prob=True,
            scaling=2.5,
        )
        assert torch.equal(a[1].sort(-1).values, c[1].sort(-1).values)


@pytest.mark.gpu
def test_deepseek_mini_sur_gpu():
    if not torch.cuda.is_available():
        pytest.fail("pas de GPU CUDA : test réservé à la machine de l'élève")
    cfg = mini_cfg()
    ours, ref = twins(cfg, seed=22)
    idx = torch.randint(0, cfg.vocab_size, (2, 12))
    with torch.no_grad():
        cpu = ours(idx, absorb=True)
        gpu = ours.cuda()(idx.cuda(), absorb=True).cpu()
    assert (gpu - cpu).abs().max().item() <= 1e-4 * max(1.0, cpu.abs().max().item())
