"""S3-8 Qwen3-Next et Qwen3.5 : architectures hybrides (Gated DeltaNet + attention à porte).

Écrits AVANT le code (tests d'abord). La même suite tourne sur la page blanche :
    uv run python porte.py test S3-8

Qwen3-Next (Alibaba, licence Apache-2.0) et Qwen3.5 gardent le squelette de Qwen3 (S3-2 : têtes
groupées, QK-norm par tête, SwiGLU) et changent le mélangeur de jetons :
  - trois blocs sur quatre remplacent l'attention par un « Gated DeltaNet » : une attention linéaire
    dont la mémoire est une matrice S de taille fixe (dk × dv par tête), écrite par la règle delta
    (on corrige ce que S prédit déjà pour la clé k) et oubliée par une porte α = exp(g) ;
  - avant la règle : une convolution causale par canal (noyau 4) puis SiLU, et la L2-norm de q, k ;
    après : une RMSNorm multipliée par une porte silu(z) ;
  - le quatrième bloc garde une attention complète, avec une porte sigmoïde sur sa sortie (q_proj
    produit q ET la porte, tête par tête), RoPE sur 25 % des coordonnées, RMSNorm (1 + w) ;
  - Qwen3-Next : MoE de 512 experts (10 par jeton, softmax puis renormalisation) et un expert
    partagé pondéré par une porte sigmoïde ; dans son fichier, q, k, v, z (et b, a) sont rangés
    par groupe de têtes de clés. Qwen3.5 : les mêmes couches, MLP dense, projections séparées.

Oracles indépendants de notre code :
  - des propriétés (β = 0 : l'état ne fait que décroître ; β = 1 et clé unitaire : Sᵀk redonne v ;
    g → -∞ : tout est oublié ; état de taille fixe ; convolution et règle causales ; porte fermée ;
    traitement par morceaux = traitement d'un coup) ;
  - le tenseur doré golden/S3-8 (règle delta sous forme matricielle, convolution, mini-Qwen3.5 :
    logits calculés à la main en float64) ;
  - la bibliothèque transformers (Qwen3_5ForCausalLM, Qwen3NextForCausalLM, leurs couches, leurs
    noyaux de la règle delta et de la convolution), sur des modèles miniatures à poids aléatoires ;
  - les vrais fichiers : Qwen3.5-0.8B (poids réels, logits et génération contre transformers) et
    la description de Qwen3-Next-80B (config, index, en-têtes : comptes et formes, sans un poids)
    (tests marqués « poids » : uv run python scripts/telecharger_qwen35.py, 1,77 Go).
"""

import json
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from portelib.impl import load
from s3 import s3_1_llama as L3
from safetensors.torch import load_file

H = load("s3.s3_8_hybride")
ROOT = Path(__file__).resolve().parents[1]
W = ROOT / "data" / "weights"
Q35, NEXT = W / "qwen3.5-0.8B", W / "qwen3-next-80b"
GOLD = ROOT / "golden" / "S3-8" / "hybride_mini.safetensors"
TEXTES = ["The capital of France is", "def fibonacci(n):", "Le chat dort sur le"]


def close(a, b, rel=1e-5):
    """Écart maximal rapporté au plus grand coefficient de la référence (float32 : 1e-5)."""
    return (a.double() - b.double()).abs().max().item() <= rel * b.double().abs().max().item()


# ------------------------------------------------------------------ jumeaux transformers


def hcfg(**kw):
    """Mini-Qwen3.5 : 4 blocs (3 DeltaNet puis 1 attention), têtes q de 16 (4 × 16 = 64 > 32),
    RoPE sur 4 coordonnées sur 16, DeltaNet à 2 têtes de clés et 4 de valeurs de 8, MLP dense."""
    base = dict(
        vocab_size=37,
        d_model=32,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        partial_rotary_factor=0.25,
        rope_theta=1e4,
        lin_k_heads=2,
        lin_v_heads=4,
        lin_k_dim=8,
        lin_v_dim=8,
        conv_kernel=4,
        d_ff=48,
        full_attention_interval=4,
        rms_eps=1e-6,
        tie_embeddings=False,
        context_length=128,
    )
    base.update(kw)
    return H.HybridConfig(**base)


def ncfg(**kw):
    """Mini-Qwen3-Next : la même chose avec un MoE dans chaque bloc (8 experts, 2 par jeton)."""
    base = dict(n_experts=8, top_k=2, moe_d_ff=12, shared_d_ff=20, norm_topk_prob=True)
    base.update(kw)
    return hcfg(**base)


def mrope_split(n: int) -> list[int]:
    """Sections de MRoPE (temps, hauteur, largeur) qui couvrent n fréquences : [11, 11, 10] pour 32."""
    a = -(-n // 3)
    return [a, a, n - 2 * a]


def hf_config(c):
    import transformers  # dépendance de dev (uv sync) : absente -> échec, jamais un saut

    common = dict(
        vocab_size=c.vocab_size,
        hidden_size=c.d_model,
        intermediate_size=c.d_ff,
        num_hidden_layers=c.n_layers,
        num_attention_heads=c.n_heads,
        num_key_value_heads=c.n_kv_heads,
        head_dim=c.head_dim,
        linear_num_key_heads=c.lin_k_heads,
        linear_num_value_heads=c.lin_v_heads,
        linear_key_head_dim=c.lin_k_dim,
        linear_value_head_dim=c.lin_v_dim,
        linear_conv_kernel_dim=c.conv_kernel,
        layer_types=list(c.layer_types),
        rms_norm_eps=c.rms_eps,
        tie_word_embeddings=c.tie_embeddings,
        max_position_embeddings=c.context_length,
        pad_token_id=None,
        bos_token_id=None,
        eos_token_id=None,
        attn_implementation="eager",
    )
    rope = {
        "rope_type": "default",
        "rope_theta": c.rope_theta,
        "partial_rotary_factor": c.partial_rotary_factor,
    }
    if c.n_experts:
        return transformers.Qwen3NextConfig(
            **common,
            rope_parameters=rope,
            num_experts=c.n_experts,
            num_experts_per_tok=c.top_k,
            moe_intermediate_size=c.moe_d_ff,
            shared_expert_intermediate_size=c.shared_d_ff,
            norm_topk_prob=c.norm_topk_prob,
            decoder_sparse_step=1,
            mlp_only_layers=[],
            experts_implementation="eager",
        )
    sections = mrope_split(c.rotary_dim // 2)
    return transformers.Qwen3_5TextConfig(
        **common, rope_parameters={**rope, "mrope_section": sections, "mrope_interleaved": True}
    )


@torch.no_grad()
def randomize(module, seed):
    """Poids aléatoires assez grands pour que chaque pièce compte (l'initialisation de transformers
    met les gains des normes à 0 ou 1 et les matrices à 0,02 : presque rien ne passerait)."""
    g = torch.Generator().manual_seed(seed)
    for _name, p in sorted(module.named_parameters()):
        s = 0.2 if p.dim() == 1 else 0.3
        p.copy_(torch.randn(p.shape, generator=g) * s)
    return module


def hf_model(c, seed=0):
    import transformers

    cls = transformers.Qwen3NextForCausalLM if c.n_experts else transformers.Qwen3_5ForCausalLM
    return randomize(cls(hf_config(c)), seed).eval()


def twins(c, seed=0):
    hf = hf_model(c, seed)
    ours = H.HybridModel(c).eval()
    H.load_hf_weights(ours, hf.state_dict())
    return ours, hf


def ids(c, B=2, T=11, seed=1):
    return torch.randint(0, c.vocab_size, (B, T), generator=torch.Generator().manual_seed(seed))


def causal_mask(T, past=0):
    m = torch.full((T, past + T), float("-inf")).triu(past + 1)
    return m[None, None]


# ------------------------------------------------------------------ 4.1 configuration hybride


def test_types_de_couches_un_bloc_sur_quatre():
    t = H.hybrid_layer_types(8, 4)
    assert t == ("linear_attention",) * 3 + ("full_attention",) + ("linear_attention",) * 3 + (
        "full_attention",
    )
    assert H.hybrid_layer_types(3, 4) == ("linear_attention",) * 3
    assert hcfg().layer_types == H.hybrid_layer_types(4, 4)


def test_config_qwen35_08b_par_defaut():
    c = H.HybridConfig()
    assert (c.vocab_size, c.d_model, c.n_layers, c.d_ff) == (248320, 1024, 24, 3584)
    assert (c.n_heads, c.n_kv_heads, c.head_dim, c.rotary_dim) == (8, 2, 256, 64)
    assert (c.lin_k_heads, c.lin_v_heads, c.lin_k_dim, c.lin_v_dim) == (16, 16, 128, 128)
    assert (c.key_dim, c.value_dim, c.conv_dim) == (2048, 2048, 6144)
    assert c.layer_types.count("full_attention") == 6 and c.tie_embeddings and c.n_experts == 0


QWEN35_JSON = {  # config.json de Qwen/Qwen3.5-0.8B, réduit aux clés lues (text_config)
    "architectures": ["Qwen3_5ForConditionalGeneration"],
    "model_type": "qwen3_5",
    "tie_word_embeddings": True,
    "text_config": {
        "attn_output_gate": True,
        "full_attention_interval": 4,
        "head_dim": 256,
        "hidden_act": "silu",
        "hidden_size": 1024,
        "intermediate_size": 3584,
        "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 6,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 16,
        "linear_value_head_dim": 128,
        "max_position_embeddings": 262144,
        "mlp_only_layers": [],
        "num_attention_heads": 8,
        "num_hidden_layers": 24,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-06,
        "tie_word_embeddings": True,
        "vocab_size": 248320,
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
        },
    },
}
NEXT_JSON = {  # config.json de Qwen/Qwen3-Next-80B-A3B-Instruct (clés lues)
    "decoder_sparse_step": 1,
    "full_attention_interval": 4,
    "head_dim": 256,
    "hidden_act": "silu",
    "hidden_size": 2048,
    "intermediate_size": 5120,
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 128,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_value_head_dim": 128,
    "max_position_embeddings": 262144,
    "mlp_only_layers": [],
    "model_type": "qwen3_next",
    "moe_intermediate_size": 512,
    "norm_topk_prob": True,
    "num_attention_heads": 16,
    "num_experts": 512,
    "num_experts_per_tok": 10,
    "num_hidden_layers": 48,
    "num_key_value_heads": 2,
    "partial_rotary_factor": 0.25,
    "rms_norm_eps": 1e-06,
    "rope_scaling": None,
    "rope_theta": 10000000,
    "shared_expert_intermediate_size": 512,
    "tie_word_embeddings": False,
    "vocab_size": 151936,
}


def test_config_depuis_dict_qwen35_et_qwen3_next():
    c = H.config_from_hf(QWEN35_JSON)  # config composite (texte + images) : text_config lu
    assert c == H.HybridConfig()
    n = H.config_from_hf(NEXT_JSON)  # format plat, RoPE au premier niveau
    assert (n.d_model, n.n_layers, n.n_heads, n.n_kv_heads, n.head_dim) == (2048, 48, 16, 2, 256)
    assert (n.lin_k_heads, n.lin_v_heads, n.key_dim, n.value_dim, n.conv_dim) == (
        16,
        32,
        2048,
        4096,
        8192,
    )
    assert (n.n_experts, n.top_k, n.moe_d_ff, n.shared_d_ff) == (512, 10, 512, 512)
    assert n.rotary_dim == 64 and n.rope_theta == 1e7 and not n.tie_embeddings
    assert n.layer_types == H.hybrid_layer_types(48, 4)
    rp = dict(NEXT_JSON, rope_parameters={"rope_type": "default", "rope_theta": 1e7})
    rp["rope_parameters"]["partial_rotary_factor"] = 0.25
    del rp["partial_rotary_factor"], rp["rope_theta"]
    assert H.config_from_hf(rp) == n  # rope_parameters (transformers 5) : même config


@pytest.mark.parametrize(
    "change",
    [
        {"rope_parameters": {"rope_type": "yarn", "factor": 4.0, "rope_theta": 1e7}},
        {"mlp_only_layers": [0]},
        {"decoder_sparse_step": 2},
        {"layer_types": ["linear_attention"] * 47 + ["sliding_attention"]},
        {"attn_output_gate": False},
    ],
)
def test_config_refuse_ce_qui_n_est_pas_construit(change):
    d = dict(NEXT_JSON, **change)
    if "rope_parameters" in change:
        del d["rope_theta"], d["partial_rotary_factor"]
    with pytest.raises(ValueError):
        H.config_from_hf(d)


# Les configurations sont construites DANS le test (pas à la collecte) : sur une page blanche,
# chaque test échoue seul au lieu d'arrêter toute la suite.
@pytest.mark.parametrize(
    "make",
    [hcfg, lambda: hcfg(tie_embeddings=True), ncfg],
    ids=["35", "lie", "next"],
)
def test_comptes_mini_egaux_a_transformers(make):
    c = make()
    hf = hf_model(c)
    assert H.count_params(c) == sum(p.numel() for p in hf.parameters())
    assert H.count_params(c) == sum(p.numel() for p in H.HybridModel(c).parameters())


def test_actifs_par_jeton():
    c = ncfg()
    expert = 3 * c.d_model * c.moe_d_ff
    assert H.active_params(c) == H.count_params(c) - c.n_layers * (c.n_experts - c.top_k) * expert
    assert H.active_params(hcfg()) == H.count_params(hcfg())  # dense : tout sert


def test_octets_du_cache_formule():
    c = H.HybridConfig()  # Qwen3.5-0.8B, bfloat16
    b = H.cache_bytes(c, T=1000)
    assert b["kv"] == 6 * 2 * 2 * 256 * 1000 * 2  # 6 blocs d'attention, k et v, 2 têtes kv
    assert b["conv"] == 18 * 3 * 6144 * 2  # 18 DeltaNet, les 3 dernières entrées de la conv
    assert b["delta"] == 18 * 16 * 128 * 128 * 2  # 18 DeltaNet, une matrice 128 × 128 par tête
    assert b["total"] == b["kv"] + b["conv"] + b["delta"]
    b2 = H.cache_bytes(c, T=2000, batch=3)
    assert b2["kv"] == 6 * b["kv"] and b2["delta"] == 3 * b["delta"]  # T et lot ; état : lot


# ------------------------------------------------------------------ 4.2 normes et attention à porte


def test_rmsnorm_centree_poids_nuls_rms_pure():
    n = H.ZeroCenteredRMSNorm(6, eps=1e-6)
    assert torch.equal(n.weight.detach(), torch.zeros(6))
    x = torch.randn(3, 6)
    ref = x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    assert torch.allclose(n(x), ref, atol=1e-6)


def test_rmsnorm_centree_egale_a_transformers():
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm
    from transformers.models.qwen3_next.modeling_qwen3_next import Qwen3NextRMSNorm

    x = torch.randn(2, 5, 12)
    for cls in (Qwen3NextRMSNorm, Qwen3_5RMSNorm):
        ref = randomize(cls(12, eps=1e-6), 3)
        ours = H.ZeroCenteredRMSNorm(12, eps=1e-6)
        ours.load_state_dict(ref.state_dict())
        assert torch.allclose(ours(x), ref(x), atol=1e-6)


def test_rmsnorm_a_porte_egale_a_transformers():
    from transformers.models.qwen3_next.modeling_qwen3_next import Qwen3NextRMSNormGated

    ref = randomize(Qwen3NextRMSNormGated(8, eps=1e-6), 4)
    ours = H.GatedRMSNorm(8, eps=1e-6)
    assert torch.equal(ours.weight.detach(), torch.ones(8))  # gain direct (pas 1 + w)
    ours.load_state_dict(ref.state_dict())
    x, z = torch.randn(10, 8), torch.randn(10, 8)
    assert torch.allclose(ours(x, z), ref(x, z), atol=1e-6)


def test_rmsnorm_a_porte_z_nul_ferme_tout():
    n = H.GatedRMSNorm(5)
    x = torch.randn(4, 5)
    assert torch.equal(n(x, torch.zeros(4, 5)), torch.zeros(4, 5))  # silu(0) = 0
    big = torch.full((4, 5), 30.0)  # silu(z) ≈ z pour z grand
    ref = x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * 30.0
    assert torch.allclose(n(x, big), ref, rtol=1e-5)


def test_q_et_porte_separees_tete_par_tete():
    nh, hd = 3, 4
    x = torch.arange(nh * 2 * hd, dtype=torch.float32).view(1, 1, -1)
    q, gate = H.split_query_gate(x, nh, hd)
    assert q.shape == gate.shape == (1, 1, nh, hd)
    for h in range(nh):  # [q_h, porte_h] côte à côte pour chaque tête, pas [tous les q | portes]
        assert q[0, 0, h].tolist() == list(range(h * 2 * hd, h * 2 * hd + hd))
        assert gate[0, 0, h].tolist() == list(range(h * 2 * hd + hd, (h + 1) * 2 * hd))


def test_frequences_sur_le_quart_de_la_tete():
    c = H.HybridConfig()
    inv = H.hybrid_inv_freq(c)
    assert inv.shape == (32,)  # 64 coordonnées tournent : 32 paires
    assert torch.allclose(inv, L3.rope_inv_freq(64, 1e7))


def test_mrope_du_texte_egale_rope_1d():
    """Qwen3.5 range ses fréquences en trois sections (temps, hauteur, largeur) pour les images ;
    pour du texte, les trois positions sont égales : c'est le RoPE ordinaire de S3-1."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding

    c = hcfg(head_dim=64, n_heads=2)  # 16 coordonnées tournent : 8 fréquences en [3, 3, 2]
    rot = Qwen3_5TextRotaryEmbedding(hf_config(c))
    pos = torch.arange(13)
    cos, sin = rot(torch.zeros(1, 13, 4), pos.view(1, 1, -1).expand(3, 1, -1))
    oc, os_ = L3.rope_cos_sin(pos, H.hybrid_inv_freq(c))
    assert torch.allclose(cos[0], oc, atol=1e-6) and torch.allclose(sin[0], os_, atol=1e-6)


def test_attention_a_porte_egale_a_transformers():
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention

    c = hcfg()
    ref = randomize(Qwen3_5Attention(hf_config(c), 3), 5).eval()
    ours = H.GatedAttention(c).eval()
    ours.load_state_dict(ref.state_dict())
    B, T = 2, 9
    x = torch.randn(B, T, c.d_model)
    cos, sin = L3.rope_cos_sin(torch.arange(T), H.hybrid_inv_freq(c))  # largeur rotary_dim
    with torch.no_grad():
        want, _ = ref(x, (cos[None], sin[None]), causal_mask(T))
        got = ours(x, cos, sin)
    assert close(got, want)


def test_attention_noms_et_formes():
    c = hcfg()
    sd = H.GatedAttention(c).state_dict()
    assert sd["q_proj.weight"].shape == (2 * c.n_heads * c.head_dim, c.d_model)  # q ET porte
    assert sd["k_proj.weight"].shape == (c.n_kv_heads * c.head_dim, c.d_model)
    assert sd["o_proj.weight"].shape == (c.d_model, c.n_heads * c.head_dim)
    assert sd["q_norm.weight"].shape == sd["k_norm.weight"].shape == (c.head_dim,)
    assert not any(k.endswith("bias") for k in sd)


def test_porte_fermee_sortie_nulle():
    c = hcfg()
    a = H.GatedAttention(c).eval()
    with torch.no_grad():
        a.q_proj.weight.view(c.n_heads, 2 * c.head_dim, c.d_model)[:, c.head_dim :] = 0
        a.q_proj.weight.view(c.n_heads, 2 * c.head_dim, c.d_model)[:, c.head_dim :, 0] = -1e4
    x = torch.randn(1, 6, c.d_model)
    x[..., 0] = 1.0  # porte = sigmoïde(-1e4) = 0 : le bloc peut « ne rien écrire »
    cos, sin = L3.rope_cos_sin(torch.arange(6), H.hybrid_inv_freq(c))
    with torch.no_grad():
        assert a(x, cos, sin).abs().max().item() == 0.0


def test_attention_causale():
    c = hcfg()
    a = H.GatedAttention(c).eval()
    x = torch.randn(1, 8, c.d_model)
    y = x.clone()
    y[:, 5:] += 1.0  # changer le futur
    cos, sin = L3.rope_cos_sin(torch.arange(8), H.hybrid_inv_freq(c))
    with torch.no_grad():
        assert torch.allclose(a(x, cos, sin)[:, :5], a(y, cos, sin)[:, :5], atol=1e-6)


# ------------------------------------------------------------------ 4.3 convolution causale


@pytest.fixture(scope="module")
def gold():
    return load_file(GOLD)


def test_conv_egale_au_tenseur_dore(gold):
    x, w, s = gold["conv.x"], gold["conv.w"], gold["conv.state"]
    y0, st0 = H.causal_conv1d(x, w)
    assert torch.allclose(y0, gold["conv.y0"], atol=1e-12)
    y1, st1 = H.causal_conv1d(x, w, s)
    assert torch.allclose(y1, gold["conv.y1"], atol=1e-12)
    assert torch.equal(st1, gold["conv.new_state"]) and st0.shape == s.shape


def test_conv_ne_regarde_pas_le_futur():
    x, w = torch.randn(2, 9, 5), torch.randn(5, 4)
    y = x.clone()
    y[:, 6:] = 0.0
    assert torch.equal(H.causal_conv1d(x, w)[0][:, :6], H.causal_conv1d(y, w)[0][:, :6])


def test_conv_par_morceaux_egale_conv_entiere():
    x, w = torch.randn(2, 10, 6, dtype=torch.float64), torch.randn(6, 4, dtype=torch.float64)
    whole, st = H.causal_conv1d(x, w)
    parts, state = [], None
    for a, b in ((0, 2), (2, 3), (3, 10)):  # 2 jetons, puis 1, puis 7 : l'état relie les morceaux
        y, state = H.causal_conv1d(x[:, a:b], w, state)
        parts.append(y)
    assert torch.allclose(torch.cat(parts, 1), whole, atol=1e-12) and torch.equal(state, st)


def test_conv_egale_a_transformers():
    from transformers.models.qwen3_next import modeling_qwen3_next as M

    x, w = torch.randn(2, 7, 6), torch.randn(6, 4)
    ref = M.causal_conv1d_fn(x.transpose(1, 2), w, None, activation="silu").transpose(1, 2)
    assert torch.allclose(H.causal_conv1d(x, w)[0], ref, atol=1e-6)


# ------------------------------------------------------------------ 4.4 et 4.5 règle delta à porte, jeton par jeton et par blocs


def test_l2norm_comme_transformers():
    from transformers.models.qwen3_next.modeling_qwen3_next import l2norm

    x = torch.randn(3, 4, 8)
    x[0, 0] = 1e-5  # presque nul : eps évite la division par zéro
    assert torch.allclose(H.l2norm(x), l2norm(x, dim=-1, eps=1e-6), atol=1e-7)


def _delta_inputs(gold):
    return [gold[f"delta.{n}"] for n in ("q", "k", "v", "g", "beta", "s0")]


def test_regle_delta_egale_au_tenseur_dore(gold):
    q, k, v, g, b, s0 = _delta_inputs(gold)
    o, s = H.gated_delta_rule(q, k, v, g, b, s0)
    assert torch.allclose(o, gold["delta.o"], atol=1e-12)
    assert torch.allclose(s, gold["delta.s"], atol=1e-12)


@pytest.mark.parametrize("chunk", [1, 3, 4, 64])
@pytest.mark.parametrize("T", [1, 7, 16])
def test_regle_delta_par_blocs_egale_jeton_par_jeton(chunk, T):
    g_ = torch.Generator().manual_seed(T * 100 + chunk)
    B, Hh, dk, dv = 2, 3, 4, 5
    q = torch.randn(B, T, Hh, dk, generator=g_, dtype=torch.float64)
    k = H.l2norm(torch.randn(B, T, Hh, dk, generator=g_, dtype=torch.float64))
    v = torch.randn(B, T, Hh, dv, generator=g_, dtype=torch.float64)
    g = -torch.rand(B, T, Hh, generator=g_, dtype=torch.float64) * 2
    b = torch.rand(B, T, Hh, generator=g_, dtype=torch.float64)
    s0 = torch.randn(B, Hh, dk, dv, generator=g_, dtype=torch.float64)
    o1, s1 = H.gated_delta_rule(q, k, v, g, b, s0)
    o2, s2 = H.gated_delta_rule_chunked(q, k, v, g, b, s0, chunk_size=chunk)
    assert torch.allclose(o1, o2, atol=1e-10) and torch.allclose(s1, s2, atol=1e-10)


def test_regle_delta_egale_a_transformers(gold):
    from transformers.models.qwen3_next import modeling_qwen3_next as M

    q, k, v, g, b, s0 = (t.float() for t in _delta_inputs(gold))
    dk = q.shape[-1]
    # transformers multiplie q par dk^-1/2 dans ses noyaux : on lui passe q · dk^1/2
    r1 = M.torch_recurrent_gated_delta_rule(q * dk**0.5, k, v, g, b, s0, output_final_state=True)
    r2 = M.torch_chunk_gated_delta_rule(
        q * dk**0.5, k, v, g, b, chunk_size=4, initial_state=s0, output_final_state=True
    )
    for ref_o, ref_s in (r1, r2):
        o, s = H.gated_delta_rule(q, k, v, g, b, s0)
        assert torch.allclose(o, ref_o, atol=1e-5) and torch.allclose(s, ref_s, atol=1e-5)
        o, s = H.gated_delta_rule_chunked(q, k, v, g, b, s0, chunk_size=4)
        assert torch.allclose(o, ref_o, atol=1e-5) and torch.allclose(s, ref_s, atol=1e-5)


def _rand_delta(T=6, seed=7):
    g_ = torch.Generator().manual_seed(seed)
    q = torch.randn(1, T, 2, 4, generator=g_, dtype=torch.float64)
    k = H.l2norm(torch.randn(1, T, 2, 4, generator=g_, dtype=torch.float64))
    v = torch.randn(1, T, 2, 3, generator=g_, dtype=torch.float64)
    s0 = torch.randn(1, 2, 4, 3, generator=g_, dtype=torch.float64)
    return q, k, v, s0


def test_beta_nul_l_etat_ne_fait_que_decroitre():
    q, k, v, s0 = _rand_delta()
    g = torch.full((1, 6, 2), -0.5, dtype=torch.float64)
    o, s = H.gated_delta_rule(q, k, v, g, torch.zeros(1, 6, 2, dtype=torch.float64), s0)
    assert torch.allclose(s, s0 * math.exp(-0.5 * 6), atol=1e-12)
    for t in range(6):  # lecture de l'état initial décru : rien n'a été écrit
        want = torch.einsum("bhkv,bhk->bhv", s0 * math.exp(-0.5 * (t + 1)), q[:, t])
        assert torch.allclose(o[:, t], want, atol=1e-12)


def test_beta_un_et_cle_unitaire_la_memoire_redonne_v():
    """La règle delta corrige ce que S prédit pour k : après l'écriture, Sᵀk vaut exactement v
    (une attention linéaire ordinaire ajouterait v à l'ancienne valeur)."""
    q, k, v, s0 = _rand_delta()
    g = torch.zeros(1, 6, 2, dtype=torch.float64)
    one = torch.ones(1, 6, 2, dtype=torch.float64)
    _, s = H.gated_delta_rule(q[:, :1], k[:, :1], v[:, :1], g[:, :1], one[:, :1], s0)
    read = torch.einsum("bhkv,bhk->bhv", s, k[:, 0])
    assert torch.allclose(read, v[:, 0], atol=1e-12)


def test_g_tres_negatif_tout_est_oublie():
    q, k, v, s0 = _rand_delta()
    g = torch.full((1, 6, 2), -1e4, dtype=torch.float64)  # α = exp(g) = 0
    b = torch.full((1, 6, 2), 0.7, dtype=torch.float64)
    o, s = H.gated_delta_rule(q, k, v, g, b, s0)
    last = 0.7 * torch.einsum("bhk,bhv->bhkv", k[:, -1], v[:, -1])
    assert torch.allclose(s, last, atol=1e-12)  # seul le dernier jeton reste


def test_etat_de_taille_fixe():
    for T in (1, 5, 40):
        q, k, v, s0 = _rand_delta(T=T)
        g = -torch.rand(1, T, 2, dtype=torch.float64)
        b = torch.rand(1, T, 2, dtype=torch.float64)
        _, s = H.gated_delta_rule_chunked(q, k, v, g, b, None, chunk_size=8)
        assert s.shape == (1, 2, 4, 3)  # (lot, têtes, dk, dv) : indépendant de T


def test_regle_delta_par_morceaux_avec_etat():
    q, k, v, s0 = _rand_delta(T=10)
    g = -torch.rand(1, 10, 2, dtype=torch.float64)
    b = torch.rand(1, 10, 2, dtype=torch.float64)
    o, s = H.gated_delta_rule(q, k, v, g, b, None)
    oa, sa = H.gated_delta_rule_chunked(q[:, :4], k[:, :4], v[:, :4], g[:, :4], b[:, :4], None, 3)
    ob, sb = H.gated_delta_rule(q[:, 4:], k[:, 4:], v[:, 4:], g[:, 4:], b[:, 4:], sa)
    assert torch.allclose(torch.cat([oa, ob], 1), o, atol=1e-12) and torch.allclose(sb, s)


# ------------------------------------------------------------------ 4.6 couche Gated DeltaNet


def test_decroissance_et_beta():
    a, b = torch.randn(3, 5) * 4, torch.randn(3, 5) * 4
    A_log, dt_bias = torch.randn(5), torch.randn(5)
    g, beta = H.decay_and_beta(a, b, A_log, dt_bias)
    assert torch.allclose(g, -A_log.exp() * F.softplus(a + dt_bias))
    assert (g <= 0).all() and ((beta > 0) & (beta < 1)).all()
    assert torch.allclose(beta, torch.sigmoid(b))


def test_gated_deltanet_noms_et_formes():
    c = hcfg()
    sd = H.GatedDeltaNet(c).state_dict()
    want = {
        "in_proj_qkv.weight": (2 * c.key_dim + c.value_dim, c.d_model),
        "in_proj_z.weight": (c.value_dim, c.d_model),
        "in_proj_b.weight": (c.lin_v_heads, c.d_model),
        "in_proj_a.weight": (c.lin_v_heads, c.d_model),
        "conv1d.weight": (c.conv_dim, 1, c.conv_kernel),
        "dt_bias": (c.lin_v_heads,),
        "A_log": (c.lin_v_heads,),
        "norm.weight": (c.lin_v_dim,),
        "out_proj.weight": (c.d_model, c.value_dim),
    }
    assert {k: tuple(v.shape) for k, v in sd.items()} == want


@pytest.mark.parametrize("kv", [(2, 4), (2, 2)], ids=["valeurs_groupees", "autant"])
def test_gated_deltanet_egale_a_transformers(kv):
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet

    c = hcfg(lin_k_heads=kv[0], lin_v_heads=kv[1])
    ref = randomize(Qwen3_5GatedDeltaNet(hf_config(c), 0), 6).eval()
    ours = H.GatedDeltaNet(c).eval()
    ours.load_state_dict(ref.state_dict())
    x = torch.randn(2, 13, c.d_model)
    with torch.no_grad():
        assert close(ours(x), ref(x))
        assert close(ours(x, chunk_size=3), ref(x))  # blocs de 3 : même sortie


def test_gated_deltanet_causal():
    c = hcfg()
    m = H.GatedDeltaNet(c).eval()
    x = torch.randn(1, 9, c.d_model)
    y = x.clone()
    y[:, 6:] += 1.0
    with torch.no_grad():
        assert torch.allclose(m(x)[:, :6], m(y)[:, :6], atol=1e-6)


def test_dispositions_groupee_et_separee():
    """Le fichier de Qwen3-Next range q, k, v, z par groupe de têtes de clés : pour chaque tête de
    clés i, [q_i (dk), k_i (dk), v des r têtes de valeurs qu'elle sert (r·dv), z de ces têtes (r·dv)],
    et b, a de même. Qwen3.5 range q | k | v, z, b, a dans des projections séparées."""
    c = hcfg(lin_k_heads=2, lin_v_heads=4, lin_k_dim=3, lin_v_dim=2)
    dk, dv, r, d = c.lin_k_dim, c.lin_v_dim, 2, c.d_model
    group = 2 * dk + 2 * r * dv
    w = torch.arange(c.lin_k_heads * group, dtype=torch.float32)[:, None].expand(-1, d)
    wba = torch.arange(2 * c.lin_v_heads, dtype=torch.float32)[:, None].expand(-1, d)
    out = H.ungroup_qkvz(w, wba, c)
    rows = {k: t[:, 0].long().tolist() for k, t in out.items()}
    q = [i * group + j for i in range(2) for j in range(dk)]
    k = [i * group + dk + j for i in range(2) for j in range(dk)]
    v = [i * group + 2 * dk + j for i in range(2) for j in range(r * dv)]
    z = [i * group + 2 * dk + r * dv + j for i in range(2) for j in range(r * dv)]
    assert rows["in_proj_qkv"] == q + k + v and rows["in_proj_z"] == z
    assert rows["in_proj_b"] == [0, 1, 4, 5] and rows["in_proj_a"] == [2, 3, 6, 7]


def test_gated_deltanet_qwen3_next_egale_a_transformers():
    from transformers.models.qwen3_next.modeling_qwen3_next import Qwen3NextGatedDeltaNet

    c = ncfg()
    ref = randomize(Qwen3NextGatedDeltaNet(hf_config(c), 0), 8).eval()
    ours = H.GatedDeltaNet(c).eval()
    ours.load_state_dict(H.convert_hf(ref.state_dict(), c))  # disposition groupée -> séparée
    x = torch.randn(2, 10, c.d_model)
    with torch.no_grad():
        assert close(ours(x), ref(x))


def test_gated_deltanet_decodage_pas_a_pas():
    c = hcfg()
    m = H.GatedDeltaNet(c).eval()
    x = torch.randn(2, 9, c.d_model)
    cache = H.HybridCache(c)
    with torch.no_grad():
        whole = m(x)
        parts = [m(x[:, :5], cache=cache, layer=0)]
        for t in range(5, 9):  # un jeton à la fois : conv et état repris du cache
            parts.append(m(x[:, t : t + 1], cache=cache, layer=0))
    assert close(torch.cat(parts, 1), whole)


# ------------------------------------------------------------------ 4.7 MoE de Qwen3-Next, modèle, cache, chargement


def test_routeur_softmax_puis_topk_renormalise():
    logits = torch.tensor([[2.0, 1.0, 0.0, -1.0], [0.0, 3.0, 3.0, 1.0]])
    w, idx = H.route_softmax_topk(logits, 2, norm_topk_prob=True)
    p = torch.softmax(logits, -1)
    assert idx[0].tolist() == [0, 1] and sorted(idx[1].tolist()) == [1, 2]
    assert torch.allclose(w[0], p[0, :2] / p[0, :2].sum()) and torch.allclose(
        w.sum(-1), torch.ones(2)
    )
    w2, _ = H.route_softmax_topk(logits, 2, norm_topk_prob=False)
    assert torch.allclose(w2[0], p[0, :2])  # sans renormalisation : les probabilités brutes


def test_routeur_egal_a_transformers():
    from transformers.models.qwen3_next.modeling_qwen3_next import Qwen3NextTopKRouter

    for norm in (True, False):
        c = ncfg(norm_topk_prob=norm)
        ref = randomize(Qwen3NextTopKRouter(hf_config(c)), 9)
        x = torch.randn(17, c.d_model)
        _, rw, ri = ref(x)
        w, idx = H.route_softmax_topk(F.linear(x, ref.weight), c.top_k, norm)
        assert torch.equal(idx, ri) and torch.allclose(w, rw, atol=1e-6)


def test_moe_egal_a_transformers():
    from transformers.models.qwen3_next.modeling_qwen3_next import Qwen3NextSparseMoeBlock

    c = ncfg()
    ref = randomize(Qwen3NextSparseMoeBlock(hf_config(c)), 10).eval()
    ours = H.SparseMoE(c).eval()
    ours.load_state_dict(H.convert_hf(ref.state_dict(), c))  # experts empilés -> un par un
    x = torch.randn(2, 7, c.d_model)
    with torch.no_grad():
        assert close(ours(x), ref(x))


def test_porte_de_l_expert_partage():
    c = ncfg()
    m = randomize(H.SparseMoE(c), 15).eval()
    x = torch.randn(1, 5, c.d_model)
    with torch.no_grad():
        for e in m.experts:  # experts routés muets : il ne reste que l'expert partagé
            e.down_proj.weight.zero_()
        gate = torch.sigmoid(x @ m.shared_expert_gate.weight.T)  # un scalaire par jeton
        assert torch.allclose(m(x), gate * m.shared_expert(x), atol=1e-6)
        m.shared_expert_gate.weight.zero_()  # sigmoïde(0) = 1/2 : l'expert partagé compte à moitié
        assert torch.allclose(m(x), 0.5 * m.shared_expert(x), atol=1e-6)


@pytest.mark.parametrize(
    "make",
    [hcfg, lambda: hcfg(tie_embeddings=True), lambda: hcfg(n_layers=8)],
    ids=["35", "lie", "8blocs"],
)
def test_mini_qwen35_logits_egaux_a_transformers(make):
    c = make()
    ours, hf = twins(c)
    x = ids(c)
    with torch.no_grad():
        assert close(ours(x), hf(x).logits)


def test_mini_qwen3_next_logits_egaux_a_transformers():
    c = ncfg()
    ours, hf = twins(c, seed=3)
    x = ids(c)
    with torch.no_grad():
        assert close(ours(x), hf(x).logits)


def test_noms_comme_le_fichier():
    c = ncfg()
    names = set(H.HybridModel(c).state_dict())
    assert "layers.0.linear_attn.in_proj_qkv.weight" in names
    assert "layers.3.self_attn.q_norm.weight" in names
    assert "layers.0.mlp.experts.7.down_proj.weight" in names
    assert "layers.1.mlp.shared_expert_gate.weight" in names
    assert {"embed_tokens.weight", "norm.weight", "lm_head.weight"} <= names
    assert not any("self_attn" in n for n in names if n.startswith("layers.0."))


def test_tenseur_dore_mini(gold):
    V, C, L, h, kv, hd, F_, Hk, Hv, Dk, Dv, K = gold["mini.cfg"].tolist()
    theta, prf, eps = gold["mini.hyper"].tolist()
    c = H.HybridConfig(
        vocab_size=V,
        d_model=C,
        n_layers=L,
        n_heads=h,
        n_kv_heads=kv,
        head_dim=hd,
        partial_rotary_factor=prf,
        rope_theta=theta,
        lin_k_heads=Hk,
        lin_v_heads=Hv,
        lin_k_dim=Dk,
        lin_v_dim=Dv,
        conv_kernel=K,
        d_ff=F_,
        rms_eps=eps,
        tie_embeddings=False,
        context_length=64,
    )
    m = H.HybridModel(c).eval()
    H.load_hf_weights(m, {k.removeprefix("mini.hf."): v for k, v in gold.items() if "hf." in k})
    with torch.no_grad():
        assert close(m(gold["mini.idx"]), gold["mini.out"])


def test_cache_hybride_par_morceaux():
    c = ncfg()
    m = H.HybridModel(c).eval()
    randomize(m, 11)
    x = ids(c, T=12)
    cache = H.HybridCache(c)
    with torch.no_grad():
        whole = m(x)
        parts = [m(x[:, :5], cache=cache), m(x[:, 5:6], cache=cache), m(x[:, 6:], cache=cache)]
    assert cache.length == 12
    assert close(torch.cat(parts, 1), whole)


def test_generation_avec_cache_egale_sans_cache():
    c = hcfg()
    m = H.HybridModel(c).eval()
    randomize(m, 12)
    x = ids(c, T=5)
    with torch.no_grad():
        a = H.generate(m, x, 8, use_cache=True)
        b = H.generate(m, x, 8, use_cache=False)
    assert a.shape == (2, 13) and torch.equal(a, b)


@pytest.mark.parametrize("make", [hcfg, ncfg], ids=["35", "next"])
def test_generation_egale_a_transformers(make):
    c = make()
    ours, hf = twins(c, seed=13)
    x = ids(c, B=1, T=4)
    with torch.no_grad():
        want = hf.generate(x, max_new_tokens=8, do_sample=False, min_new_tokens=8)
        got = H.generate(ours, x, 8)
    assert torch.equal(got, want)


def test_octets_du_cache_mesures():
    c = hcfg()  # float32 : 4 octets
    m = H.HybridModel(c).eval()
    cache = H.HybridCache(c)
    with torch.no_grad():
        m(ids(c, B=2, T=7), cache=cache)
    n7 = cache.nbytes()
    assert n7 == H.cache_bytes(c, T=7, batch=2, bytes_per=4)
    with torch.no_grad():
        m(ids(c, B=2, T=5, seed=2), cache=cache)
    n12 = cache.nbytes()
    assert n12["delta"] == n7["delta"] and n12["conv"] == n7["conv"]  # état fixe
    assert n12["kv"] * 7 == n7["kv"] * 12  # le cache KV grandit avec T


def test_chargement_tout_ou_rien():
    c = hcfg()
    ours, hf = twins(c)
    before = {k: v.clone() for k, v in ours.state_dict().items()}
    sd = dict(hf.state_dict())
    del sd["model.layers.0.linear_attn.A_log"]
    with pytest.raises(KeyError):
        H.load_hf_weights(ours, sd)
    sd = dict(hf.state_dict())
    sd["model.layers.3.self_attn.q_proj.weight"] = torch.zeros(3, 3)
    with pytest.raises(ValueError):
        H.load_hf_weights(ours, sd)
    assert all(torch.equal(before[k], v) for k, v in ours.state_dict().items())  # rien copié


def test_chargement_du_fichier_composite():
    """Le fichier de Qwen3.5 range le texte sous model.language_model., et contient aussi un
    encodeur d'images et une couche MTP : ignorés. Toute autre clé inconnue est refusée."""
    c = hcfg(tie_embeddings=True)
    ours, hf = twins(c)
    sd = {k.replace("model.", "model.language_model.", 1): v for k, v in hf.state_dict().items()}
    del sd["lm_head.weight"]  # tête liée : absente du fichier
    sd["model.visual.blocks.0.attn.qkv.weight"] = torch.zeros(2, 2)
    sd["mtp.fc.weight"] = torch.zeros(2, 2)
    fresh = H.HybridModel(c).eval()
    H.load_hf_weights(fresh, sd)
    x = ids(c)
    with torch.no_grad():
        assert close(fresh(x), hf(x).logits)
    sd["model.language_model.layers.0.linear_attn.inconnu"] = torch.zeros(1)
    with pytest.raises(KeyError):
        H.load_hf_weights(H.HybridModel(c), sd)


# ------------------------------------------------------------------ vrais fichiers


@pytest.fixture(scope="module")
def deux_qwen35():
    import transformers

    sys.path.insert(0, str(ROOT / "scripts"))
    import telecharger_qwen35 as dl

    assert dl.check(), "lancer : uv run python scripts/telecharger_qwen35.py"
    ours = H.from_pretrained(Q35)
    hf = transformers.Qwen3_5ForCausalLM.from_pretrained(
        str(Q35), dtype=torch.float32, attn_implementation="eager"
    ).eval()
    return ours, hf, H.load_tokenizer(Q35)


@pytest.mark.poids
def test_fichiers_sha256():
    sys.path.insert(0, str(ROOT / "scripts"))
    import telecharger_qwen35 as dl

    assert dl.check()


@pytest.mark.poids
def test_vraie_config_et_compte_qwen35():
    from safetensors import safe_open

    d = json.loads((Q35 / "config.json").read_text())
    c = H.config_from_hf(d)
    assert c == H.HybridConfig()
    counts = {"texte": 0, "images": 0, "mtp": 0}
    with safe_open(str(Q35 / "model.safetensors-00001-of-00001.safetensors"), "pt") as f:
        for k in f.keys():
            n = math.prod(f.get_slice(k).get_shape())
            part = "texte" if k.startswith("model.language_model.") else "images"
            counts["mtp" if k.startswith("mtp.") else part] += n
    assert counts["texte"] == H.count_params(c) == 752_393_024  # tête liée : comptée une fois
    assert counts["images"] == 100_592_896 and counts["mtp"] == 20_452_864


@pytest.mark.poids
def test_qwen35_logits_egaux_a_transformers(deux_qwen35):
    ours, hf, tok = deux_qwen35
    assert next(ours.parameters()).dtype == torch.float32  # bfloat16 du fichier -> float32
    for text in TEXTES:
        x = torch.tensor([tok.encode(text).ids])
        with torch.no_grad():
            a, b = ours(x), hf(x).logits
        assert close(a, b), text


@pytest.mark.poids
def test_qwen35_generation_gloutonne_egale_a_transformers(deux_qwen35):
    ours, hf, tok = deux_qwen35
    x = torch.tensor([tok.encode(TEXTES[0]).ids])
    with torch.no_grad():
        want = hf.generate(x, max_new_tokens=12, do_sample=False, min_new_tokens=12)
        got = H.generate(ours, x, 12)
    assert torch.equal(got, want), tok.decode(got[0].tolist())


@pytest.mark.poids
def test_qwen35_cache_a_etat_fixe(deux_qwen35):
    ours, _, tok = deux_qwen35
    cache = H.HybridCache(ours.cfg)
    x = torch.tensor([tok.encode(TEXTES[1]).ids])
    with torch.no_grad():
        ours(x, cache=cache)
        n1 = cache.nbytes()
        ours(x, cache=cache)
    n2, T = cache.nbytes(), x.shape[1]
    assert n1 == H.cache_bytes(ours.cfg, T=T, bytes_per=4)
    assert n2["delta"] == n1["delta"] == 18 * 16 * 128 * 128 * 4 and n2["kv"] == 2 * n1["kv"]


@pytest.fixture(scope="module")
def next_headers():
    sys.path.insert(0, str(ROOT / "scripts"))
    import telecharger_qwen35 as dl

    assert dl.check(), "lancer : uv run python scripts/telecharger_qwen35.py"
    h = json.loads((NEXT / "entetes.json").read_text())
    flat = {k: v for shard in h.values() for k, v in shard.items()}
    return json.loads((NEXT / "config.json").read_text()), flat


@pytest.mark.poids
def test_vrai_qwen3_next_comptes_contre_le_fichier(next_headers):
    d, flat = next_headers
    c = H.config_from_hf(d)
    index = json.loads((NEXT / "model.safetensors.index.json").read_text())
    size = {"BF16": 2, "F32": 4}
    assert sum(size[t] * math.prod(s) for t, s in flat.values()) == index["metadata"]["total_size"]
    main = sum(math.prod(s) for k, (_, s) in flat.items() if not k.startswith("mtp."))
    assert H.count_params(c) == main == 79_674_391_296  # la couche MTP (1,65 G) à part
    one = sum(
        math.prod(flat[f"model.layers.0.mlp.experts.0.{p}.weight"][1])
        for p in ("gate_proj", "up_proj", "down_proj")
    )
    assert H.active_params(c) == main - c.n_layers * (c.n_experts - c.top_k) * one


@pytest.mark.poids
def test_vrai_qwen3_next_noms_et_formes_sur_meta(next_headers):
    """Le modèle de 80 milliards de paramètres construit sur l'appareil « meta » (formes sans
    mémoire) : chaque tenseur du fichier, converti à nos noms, trouve sa place et sa forme."""
    d, flat = next_headers
    c = H.config_from_hf(d)
    with torch.device("meta"):
        m = H.HybridModel(c)
        sd = {k: torch.empty(s) for k, (_, s) in flat.items() if not k.startswith("mtp.")}
    ours = {k: tuple(v.shape) for k, v in m.state_dict().items()}
    got = {k: tuple(v.shape) for k, v in H.convert_hf(sd, c).items()}
    assert got == ours


@pytest.mark.gpu
def test_mini_sur_gpu():
    c = ncfg()
    cpu = H.HybridModel(c).eval()
    randomize(cpu, 14)
    gpu = H.HybridModel(c).eval().cuda()
    gpu.load_state_dict(cpu.state_dict())
    x = ids(c)
    with torch.no_grad():
        a, b = cpu(x), gpu(x.cuda()).cpu()
    assert (a - b).abs().max() <= 1e-4 * a.abs().max()
