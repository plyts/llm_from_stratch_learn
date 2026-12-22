"""S3-7 GLM-4.5 et Kimi K2 : deux MoE lus comme des diffs de configuration.

Écrits AVANT le code (tests d'abord). La même suite tourne sur la page blanche :
    uv run python porte.py test S3-7

GLM-4.5 (Zhipu, licence MIT) garde le squelette Llama de S3-1 (têtes groupées, RMSNorm, SwiGLU) et le
MoE de DeepSeek-V3 (S3-3 : routeur sigmoïde, biais de correction, expert partagé, blocs denses au
début), et change :
  - RoPE partiel : seules les 64 premières coordonnées de chaque tête de 128 tournent ;
  - l'attention : 96 têtes q de 128 (12 288 > 4 096 de largeur), 8 têtes kv, biais sur q, k, v,
    QK-norm par tête (GLM-4.5 oui, GLM-4.5-Air non) ;
  - le routeur : un seul groupe d'experts (n_group = 1 : le choix par groupes de S3-3 disparaît) ;
  - le fichier : une couche de prédiction multi-jetons (MTP) en plus, que transformers ignore.
Kimi K2 (Moonshot, licence MIT modifiée) EST DeepSeek-V3 (S3-3) avec un autre config.json :
  - 384 experts au lieu de 256, 64 têtes au lieu de 128, 1 bloc dense au lieu de 3, 1 groupe ;
  - YaRN (facteur 32, beta 1/1) : la rampe devient une marche ; MLA multiplie l'échelle du softmax
    par mscale² et laisse cos et sin intacts (facteur 1) ;
  - le fichier : FP8 e4m3, une échelle float32 par bloc de 128 × 128.

Oracles indépendants de notre code :
  - des propriétés (coordonnées sans RoPE intactes, un seul groupe = top-k ordinaire, marche de YaRN,
    256 codes FP8 décodés bit à bit, chaque bloc FP8 atteint ±448) ;
  - le tenseur doré golden/S3-7 (mini-GLM : logits calculés à la main en float64 ; tables YaRN de MLA ;
    un tenseur FP8 décodé bit à bit) ;
  - la bibliothèque transformers (Glm4MoeForCausalLM, DeepseekV3ForCausalLM avec YaRN, leurs routeurs,
    leur RoPE partiel, sa déquantification FP8), sur des modèles miniatures à poids aléatoires ;
  - les vrais fichiers : config.json et index de GLM-4.5-Air, GLM-4.5 et Kimi K2 (comptes contre
    total_size), vrais blocs 0 de GLM-4.5-Air (bfloat16) et de Kimi K2 (FP8) contre transformers,
    vrai routage du bloc 1 sur du vrai texte, ré-encodage FP8 qui redonne les octets du fichier
    (tests marqués « poids » : uv run python scripts/telecharger_glm_kimi.py, environ 1,3 Go).
"""

import json
import math
import sys
from pathlib import Path

import pytest
import torch
from portelib.impl import load
from s3 import s3_1_llama as L3
from s3 import s3_3_deepseek as DS
from safetensors.torch import load_file

GK = load("s3.s3_7_glm_kimi")
ROOT = Path(__file__).resolve().parents[1]
W = ROOT / "data" / "weights"
GLM_AIR, GLM_BIG, KIMI, DSV3 = W / "glm45-air", W / "glm45", W / "kimi-k2", W / "deepseek-v3-biais"
YARN_K2 = {  # rope_scaling du config.json de Kimi K2 (« type » ancien nom de « rope_type »)
    "rope_type": "yarn",
    "factor": 32.0,
    "original_max_position_embeddings": 4096,
    "beta_fast": 1.0,
    "beta_slow": 1.0,
    "mscale": 1.0,
    "mscale_all_dim": 1.0,
}


# ------------------------------------------------------------------ jumeaux transformers


def gcfg(**kw):
    """Mini-GLM : 3 blocs dont 1 dense, têtes de 16 (4 × 16 = 64 > 32 de largeur), RoPE sur la
    moitié de chaque tête, biais q k v, QK-norm, 8 experts dont 2 par jeton, échelle 2,5."""
    base = dict(
        vocab_size=37,
        d_model=32,
        n_layers=3,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ff=48,
        moe_d_ff=12,
        n_routed_experts=8,
        n_shared_experts=1,
        top_k=2,
        n_group=1,
        topk_group=1,
        first_k_dense=1,
        norm_topk_prob=True,
        routed_scaling_factor=2.5,
        partial_rotary_factor=0.5,
        rope_theta=1e4,
        attention_bias=True,
        use_qk_norm=True,
        rms_eps=1e-5,
        context_length=64,
    )
    base.update(kw)
    return GK.GlmConfig(**base)


def kcfg(**kw):
    """Mini-Kimi : MLA de S3-3, 8 experts en un seul groupe, YaRN de facteur 4 au-delà de 16
    positions avec beta 1/1 (la marche de Kimi K2)."""
    base = dict(
        vocab_size=41,
        d_model=32,
        n_layers=2,
        n_heads=4,
        q_lora_rank=16,
        kv_lora_rank=12,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=8,
        d_ff=48,
        moe_d_ff=12,
        n_routed_experts=8,
        n_shared_experts=1,
        top_k=2,
        n_group=1,
        topk_group=1,
        first_k_dense=1,
        norm_topk_prob=True,
        routed_scaling_factor=2.827,
        rope_theta=5e4,
        rope_interleave=True,
        rms_eps=1e-6,
        context_length=128,
        rope_scaling={**YARN_K2, "factor": 4.0, "original_max_position_embeddings": 16},
    )
    base.update(kw)
    return GK.KimiConfig(**base)


def hf_glm_config(c):
    import transformers  # dépendance de dev (uv sync) : absente -> échec, jamais un saut

    return transformers.Glm4MoeConfig(
        vocab_size=c.vocab_size,
        hidden_size=c.d_model,
        intermediate_size=c.d_ff,
        moe_intermediate_size=c.moe_d_ff,
        num_hidden_layers=c.n_layers,
        num_attention_heads=c.n_heads,
        num_key_value_heads=c.n_kv_heads,
        head_dim=c.head_dim,
        n_routed_experts=c.n_routed_experts,
        n_shared_experts=c.n_shared_experts,
        num_experts_per_tok=c.top_k,
        n_group=c.n_group,
        topk_group=c.topk_group,
        first_k_dense_replace=c.first_k_dense,
        norm_topk_prob=c.norm_topk_prob,
        routed_scaling_factor=c.routed_scaling_factor,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": c.rope_theta,
            "partial_rotary_factor": c.partial_rotary_factor,
        },
        attention_bias=c.attention_bias,
        use_qk_norm=c.use_qk_norm,
        rms_norm_eps=c.rms_eps,
        max_position_embeddings=c.context_length,
        tie_word_embeddings=False,
        pad_token_id=None,
        bos_token_id=None,
        eos_token_id=None,
        attn_implementation="eager",
        experts_implementation="eager",
    )


def hf_kimi_config(c):
    import transformers

    return transformers.DeepseekV3Config(
        vocab_size=c.vocab_size,
        hidden_size=c.d_model,
        intermediate_size=c.d_ff,
        moe_intermediate_size=c.moe_d_ff,
        num_hidden_layers=c.n_layers,
        num_attention_heads=c.n_heads,
        num_key_value_heads=c.n_heads,
        q_lora_rank=c.q_lora_rank,
        kv_lora_rank=c.kv_lora_rank,
        qk_nope_head_dim=c.qk_nope_head_dim,
        qk_rope_head_dim=c.qk_rope_head_dim,
        v_head_dim=c.v_head_dim,
        n_routed_experts=c.n_routed_experts,
        n_shared_experts=c.n_shared_experts,
        num_experts_per_tok=c.top_k,
        n_group=c.n_group,
        topk_group=c.topk_group,
        first_k_dense_replace=c.first_k_dense,
        norm_topk_prob=c.norm_topk_prob,
        routed_scaling_factor=c.routed_scaling_factor,
        rope_parameters={"rope_theta": c.rope_theta, **(c.rope_scaling or {})},
        rope_interleave=c.rope_interleave,
        rms_norm_eps=c.rms_eps,
        max_position_embeddings=c.context_length,
        tie_word_embeddings=False,
        bos_token_id=None,
        eos_token_id=None,
        pad_token_id=None,
        attn_implementation="eager",
        experts_implementation="eager",
    )


def _perturb(ref, seed):
    """Poids à une échelle qui compte (l'initialisation de transformers rendrait les experts et le
    routeur presque nuls) et biais de correction non nuls (sinon jamais exercés)."""
    torch.manual_seed(seed)
    with torch.no_grad():
        for name, p in ref.named_parameters():
            if name.endswith("norm.weight"):
                p.copy_(1 + 0.2 * torch.randn_like(p))
            else:
                p.copy_(0.3 * torch.randn_like(p))
        for name, b in ref.named_buffers():
            if name.endswith("e_score_correction_bias"):
                b.copy_(0.1 * torch.randn_like(b))
    return ref.eval()


def glm_twins(c, seed=0):
    import transformers

    ref = _perturb(transformers.Glm4MoeForCausalLM(hf_glm_config(c)), seed)
    m = GK.GlmModel(c).eval()
    GK.glm_load_hf_weights(m, ref.state_dict())
    return m, ref


def kimi_twins(c, seed=0):
    import transformers

    ref = _perturb(transformers.DeepseekV3ForCausalLM(hf_kimi_config(c)), seed)
    m = GK.KimiModel(c).eval()
    DS.load_hf_weights(m, DS.convert_hf(ref.state_dict()))
    return m, ref


def ids(B, T, V, seed=0):
    return torch.randint(0, V, (B, T), generator=torch.Generator().manual_seed(seed))


def close(a, b, tol=1e-5):
    """Écart relatif au plus grand |b| : la tolérance du dépôt en float32."""
    return (a - b).abs().max().item() <= tol * max(1.0, b.abs().max().item())


def rjson(path):
    return json.loads(Path(path).read_text())


# ------------------------------------------------------------------ 4.1 configurations comme des diffs


def test_diff_de_configurations():
    a = {"x": 1, "y": [1, 2], "z": None, "seul_a": 3}
    b = {"x": 1, "y": [1, 3], "seul_b": 4, "z": None}
    d = GK.config_diff(a, b)
    assert d == {"seul_a": (3, None), "seul_b": (None, 4), "y": ([1, 2], [1, 3])}
    assert list(d) == sorted(d)  # ordre stable : alphabétique
    assert GK.config_diff(a, a) == {}


def test_config_glm_air_par_defaut_et_rotary_dim():
    c = GK.GlmConfig()
    assert (c.d_model, c.n_layers, c.n_heads, c.n_kv_heads, c.head_dim) == (4096, 46, 96, 8, 128)
    assert (c.n_routed_experts, c.top_k, c.n_group, c.first_k_dense) == (128, 8, 1, 1)
    assert c.rotary_dim == 64 and c.n_heads * c.head_dim == 12288 > c.d_model
    assert gcfg(partial_rotary_factor=1.0).rotary_dim == 16


def test_config_glm_depuis_dict_et_refus():
    d = {
        "vocab_size": 37,
        "hidden_size": 32,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "intermediate_size": 48,
        "moe_intermediate_size": 12,
        "n_routed_experts": 8,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "n_group": 1,
        "topk_group": 1,
        "first_k_dense_replace": 1,
        "norm_topk_prob": True,
        "routed_scaling_factor": 2.5,
        "partial_rotary_factor": 0.5,
        "rope_theta": 1e4,
        "attention_bias": True,
        "use_qk_norm": True,
        "rms_norm_eps": 1e-5,
        "max_position_embeddings": 64,
        "num_nextn_predict_layers": 1,
        "rope_scaling": None,
    }
    assert GK.glm_config_from_hf(d) == gcfg(n_mtp_layers=1)
    nouveau = {k: v for k, v in d.items() if k not in ("rope_theta", "partial_rotary_factor")}
    nouveau["rope_parameters"] = {
        "rope_type": "default",
        "rope_theta": 1e4,
        "partial_rotary_factor": 0.5,
    }
    assert GK.glm_config_from_hf(nouveau) == gcfg(n_mtp_layers=1)
    with pytest.raises(ValueError):
        GK.glm_config_from_hf({**d, "rope_scaling": {"type": "yarn", "factor": 4.0}})
    with pytest.raises(ValueError):
        GK.glm_config_from_hf({**d, "tie_word_embeddings": True})


def test_config_kimi_depuis_dict():
    d = {
        "vocab_size": 41,
        "hidden_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "q_lora_rank": 16,
        "kv_lora_rank": 12,
        "qk_nope_head_dim": 8,
        "qk_rope_head_dim": 8,
        "v_head_dim": 8,
        "intermediate_size": 48,
        "moe_intermediate_size": 12,
        "n_routed_experts": 8,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "n_group": 1,
        "topk_group": 1,
        "first_k_dense_replace": 1,
        "norm_topk_prob": True,
        "routed_scaling_factor": 2.827,
        "rope_theta": 5e4,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 128,
        "rope_scaling": {
            "type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 16,
            "beta_fast": 1.0,
            "beta_slow": 1.0,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
        },
    }
    c = GK.kimi_config_from_hf(d)
    assert c == kcfg() and isinstance(c, DS.DeepSeekV3Config)  # Kimi K2 EST un DeepSeek-V3
    sans = GK.kimi_config_from_hf({**d, "rope_scaling": None})
    assert sans.rope_scaling is None


def test_comptes_glm_mini_egaux_a_transformers():
    for kw in ({}, {"use_qk_norm": False, "attention_bias": False}, {"first_k_dense": 3}):
        c = gcfg(**kw)
        _, ref = glm_twins(c)
        assert GK.glm_count_params(c) == sum(p.numel() for p in ref.parameters()), kw


def test_elements_du_fichier_glm_mtp_comprise():
    """Le fichier compte aussi les biais de correction (des tampons, pas des paramètres) et la couche
    MTP : attention, MoE, copie de l'embedding, tête, eh_proj (2C -> C) et trois normes."""
    c = gcfg(n_mtp_layers=1)
    C, V = c.d_model, c.vocab_size
    attn = 4 * 16 * C * 2 + 2 * 16 * C * 2 + 4 * 16 + 2 * 2 * 16 + 2 * 16  # q o, k v, biais, normes
    moe = 8 * 3 * C * 12 + 3 * C * 12 + 8 * C  # experts, partagé, routeur
    mtp = attn + moe + 8 + 2 * C + V * C + V * C + 2 * C * C + 3 * C
    n_moe = c.n_layers - c.first_k_dense
    assert GK.glm_checkpoint_numel(c) == GK.glm_count_params(c) + 8 * n_moe + mtp
    assert GK.glm_checkpoint_numel(gcfg(n_mtp_layers=0)) == GK.glm_count_params(c) + 8 * n_moe


def test_actifs_glm():
    c = gcfg()
    n_moe = c.n_layers - c.first_k_dense
    attendu = GK.glm_count_params(c) - c.vocab_size * c.d_model - n_moe * 6 * 3 * c.d_model * 12
    assert GK.glm_active_params(c) == attendu


def test_octets_fp8_par_blocs_de_128():
    """FP8 : un octet par poids de matrice, plus 4 octets par bloc de 128 × 128 entamé ; bfloat16
    pour l'embedding, la tête, les normes et le routeur ; float32 pour les biais de correction."""
    c = kcfg(d_model=300, q_lora_rank=200, kv_lora_rank=130, n_layers=2, vocab_size=50)

    def fp8(r, k):
        return r * k + math.ceil(r / 128) * math.ceil(k / 128) * 4

    h, nope, rp, v = 4, 8, 8, 8
    attn = (
        fp8(200, 300)
        + fp8(h * (nope + rp), 200)
        + fp8(130 + rp, 300)
        + fp8(h * (nope + v), 130)
        + fp8(300, h * v)
        + 2 * (200 + 130)
    )
    dense = 2 * fp8(48, 300) + fp8(300, 48)
    expert = 2 * fp8(12, 300) + fp8(300, 12)
    moe = 9 * expert + 2 * 8 * 300 + 4 * 8
    attendu = 2 * 50 * 300 * 2 + 2 * attn + dense + moe + 2 * 2 * 300 * 2 + 2 * 300
    assert GK.fp8_checkpoint_bytes(c) == attendu


# ------------------------------------------------------------------ 4.2 RoPE partiel


def test_frequences_sur_rotary_dim_pas_head_dim():
    c = gcfg()
    inv = GK.glm_inv_freq(c)
    assert inv.dtype == torch.float32 and inv.shape == (4,)
    assert torch.equal(inv, L3.rope_inv_freq(8, 1e4))  # θ^(-2i/8), pas θ^(-2i/16)
    assert not torch.allclose(inv, L3.rope_inv_freq(16, 1e4)[:4])


def test_rope_partiel_laisse_la_fin_intacte():
    torch.manual_seed(0)
    x = torch.randn(2, 3, 5, 16)
    cos, sin = L3.rope_cos_sin(torch.arange(5), L3.rope_inv_freq(8, 1e4))
    y = GK.apply_partial_rope(x, cos, sin)
    assert torch.equal(y[..., 8:], x[..., 8:])  # 8 dernières coordonnées : aucune position
    assert torch.allclose(y[..., :8], L3.apply_rope(x[..., :8], cos, sin))
    assert torch.allclose(y[..., :8].norm(dim=-1), x[..., :8].norm(dim=-1), atol=1e-5)
    assert torch.equal(y[:, :, 0], x[:, :, 0])  # position 0 : angle nul


def test_rope_partiel_egal_a_transformers():
    from transformers.models.glm4_moe import modeling_glm4_moe as G

    torch.manual_seed(1)
    q, k = torch.randn(2, 4, 7, 16), torch.randn(2, 2, 7, 16)
    c = gcfg()
    _, ref = glm_twins(c)
    pos = torch.arange(7)[None]
    cos, sin = ref.model.rotary_emb(q, pos)
    rq, rk = G.apply_rotary_pos_emb(q, k, cos, sin)
    oc, os_ = L3.rope_cos_sin(torch.arange(7), GK.glm_inv_freq(c))
    assert torch.allclose(GK.apply_partial_rope(q, oc, os_), rq, atol=1e-6)
    assert torch.allclose(GK.apply_partial_rope(k, oc, os_), rk, atol=1e-6)
    assert torch.equal(ref.model.rotary_emb.inv_freq, GK.glm_inv_freq(c))


def test_rope_partiel_score_ne_depend_que_de_l_ecart():
    """Partie tournée : le score q·k ne dépend que de l'écart de positions ; partie fixe : il ne
    dépend pas des positions du tout. La somme garde donc la propriété relative de RoPE."""
    torch.manual_seed(2)
    q, k = torch.randn(16), torch.randn(16)
    inv = L3.rope_inv_freq(8, 1e4)

    def score(m, n):
        cq, sq = L3.rope_cos_sin(torch.tensor([m]), inv)
        ck, sk = L3.rope_cos_sin(torch.tensor([n]), inv)
        a = GK.apply_partial_rope(q.view(1, 1, 1, 16), cq, sq)
        b = GK.apply_partial_rope(k.view(1, 1, 1, 16), ck, sk)
        return (a * b).sum().item()

    assert score(7, 3) == pytest.approx(score(14, 10), abs=1e-4)
    assert score(7, 3) != pytest.approx(score(7, 4), abs=1e-3)


# ------------------------------------------------------------------ 4.3 attention GLM


def _attn_pair(c, seed=0):
    import transformers
    from transformers.models.glm4_moe import modeling_glm4_moe as G

    hc = hf_glm_config(c)
    torch.manual_seed(seed)
    ref = G.Glm4MoeAttention(hc, layer_idx=0).eval()
    with torch.no_grad():
        for name, p in ref.named_parameters():
            p.copy_(
                (1 + 0.3 * torch.randn_like(p)) if "norm" in name else 0.3 * torch.randn_like(p)
            )
    ours = GK.GlmAttention(c).eval()
    ours.load_state_dict(ref.state_dict())
    rot = transformers.models.glm4_moe.modeling_glm4_moe.Glm4MoeRotaryEmbedding(hc)
    return ours, ref, rot


@pytest.mark.parametrize(
    "kw",
    [{}, {"use_qk_norm": False}, {"attention_bias": False}, {"partial_rotary_factor": 1.0}],
    ids=["glm45", "air", "sans-biais", "rope-complet"],
)
def test_attention_glm_egale_a_transformers(kw):
    c = gcfg(**kw)
    ours, ref, rot = _attn_pair(c)
    torch.manual_seed(3)
    x = torch.randn(2, 9, c.d_model)
    pos = torch.arange(9)[None]
    mask = torch.full((9, 9), float("-inf")).triu(1)[None, None]
    with torch.no_grad():
        r, _ = ref(x, rot(x, pos), mask)
        cos, sin = L3.rope_cos_sin(torch.arange(9), GK.glm_inv_freq(c))
        o = ours(x, cos, sin)
    assert close(o, r)


def test_attention_glm_noms_formes_et_biais():
    c = gcfg()
    a = GK.GlmAttention(c)
    shapes = {k: tuple(v.shape) for k, v in a.state_dict().items()}
    assert shapes == {
        "q_proj.weight": (64, 32),
        "q_proj.bias": (64,),
        "k_proj.weight": (32, 32),
        "k_proj.bias": (32,),
        "v_proj.weight": (32, 32),
        "v_proj.bias": (32,),
        "o_proj.weight": (32, 64),  # o sans biais
        "q_norm.weight": (16,),  # une norme par tête, partagée par les têtes
        "k_norm.weight": (16,),
    }
    assert "q_norm.weight" not in GK.GlmAttention(gcfg(use_qk_norm=False)).state_dict()
    assert "q_proj.bias" not in GK.GlmAttention(gcfg(attention_bias=False)).state_dict()


def test_qk_norm_avant_rope_et_tete_par_tete():
    """QK-norm agit sur chaque tête (16 nombres), AVANT la rotation : la norme de la partie tournée
    est alors celle de la tête normalisée, que les positions ne changent pas."""
    c = gcfg()
    ours, _, _ = _attn_pair(c, seed=4)
    torch.manual_seed(4)
    x = torch.randn(1, 5, c.d_model)
    cos, sin = L3.rope_cos_sin(torch.arange(5), GK.glm_inv_freq(c))
    with torch.no_grad():
        q, k, _ = ours.qkv(x, cos, sin)
        q0 = ours.q_norm(ours.q_proj(x).view(1, 5, 4, 16)).transpose(1, 2)
    assert q.shape == (1, 4, 5, 16) and k.shape == (1, 2, 5, 16)
    assert torch.allclose(q.norm(dim=-1), q0.norm(dim=-1), atol=1e-5)
    assert torch.allclose(q[..., 8:], q0[..., 8:])


def test_attention_glm_causale():
    c = gcfg()
    ours, _, _ = _attn_pair(c, seed=5)
    torch.manual_seed(5)
    x = torch.randn(1, 8, c.d_model)
    cos, sin = L3.rope_cos_sin(torch.arange(8), GK.glm_inv_freq(c))
    y2 = x.clone()
    y2[:, 5:] = torch.randn(1, 3, c.d_model)
    with torch.no_grad():
        assert torch.allclose(ours(x, cos, sin)[:, :5], ours(y2, cos, sin)[:, :5], atol=1e-6)


# ------------------------------------------------------------------ 4.4 routeur à un groupe


def test_un_seul_groupe_egal_topk_ordinaire():
    torch.manual_seed(6)
    logits, bias = torch.randn(50, 16), 0.3 * torch.randn(16)
    w, idx = GK.route_ungrouped(logits, bias, top_k=4, norm_topk_prob=True, scaling=2.5)
    s = logits.sigmoid()
    ref_idx = (s + bias).topk(4, dim=-1).indices
    assert torch.equal(idx.sort(-1).values, ref_idx.sort(-1).values)
    g = s.gather(1, idx)
    assert torch.allclose(w, 2.5 * g / g.sum(-1, keepdim=True))
    w2, idx2 = DS.route(logits, bias, 4, 1, 1, True, 2.5)  # S3-3 avec n_group = 1
    assert torch.equal(idx.sort(-1).values, idx2.sort(-1).values)


def test_routeur_sans_normalisation():
    torch.manual_seed(7)
    logits, bias = torch.randn(20, 8), torch.zeros(8)
    w, idx = GK.route_ungrouped(logits, bias, top_k=3, norm_topk_prob=False, scaling=1.0)
    assert torch.allclose(w, logits.sigmoid().gather(1, idx))


def test_biais_choisit_mais_ne_pese_pas():
    logits = torch.tensor([[2.0, 1.0, 0.0, -1.0]])
    bias = torch.tensor([0.0, 0.0, 0.0, 5.0])
    w, idx = GK.route_ungrouped(logits, bias, top_k=1, norm_topk_prob=False, scaling=1.0)
    assert idx.tolist() == [[3]]  # choisi grâce au biais...
    assert w.item() == pytest.approx(torch.tensor(-1.0).sigmoid().item())  # ...pesé sans lui


@pytest.mark.parametrize("n_group,topk_group", [(1, 1), (2, 1)])
def test_routeur_egal_a_transformers(n_group, topk_group):
    from transformers.models.glm4_moe import modeling_glm4_moe as G

    c = gcfg(n_group=n_group, topk_group=topk_group)
    torch.manual_seed(8)
    ref = G.Glm4MoeTopkRouter(hf_glm_config(c)).eval()
    with torch.no_grad():
        ref.weight.copy_(torch.randn_like(ref.weight))
        ref.e_score_correction_bias.copy_(0.2 * torch.randn(8))
    ours = GK.Router(c)
    ours.load_state_dict(ref.state_dict())
    x = torch.randn(30, c.d_model)
    with torch.no_grad():
        _, rw, ri = ref(x)
        _, w, idx = ours(x)
    o1, o2 = idx.sort(-1), ri.sort(-1)
    assert torch.equal(o1.values, o2.values)
    assert torch.allclose(w.gather(1, o1.indices), rw.gather(1, o2.indices), atol=1e-6)


def test_echelle_des_experts_routes_seulement():
    """sortie = partagé(x) + s · Σ poids · expert(x) : l'échelle ne touche pas l'expert partagé."""
    c1, c3 = gcfg(routed_scaling_factor=1.0), gcfg(routed_scaling_factor=3.0)
    torch.manual_seed(9)
    m1 = GK.MoE(c1)
    m3 = GK.MoE(c3)
    m3.load_state_dict(m1.state_dict())
    x = torch.randn(2, 6, c1.d_model)
    with torch.no_grad():
        shared = m1.shared_experts(x)
        assert torch.allclose(m3(x) - shared, 3.0 * (m1(x) - shared), atol=1e-5)


def test_moe_glm_egal_a_transformers():
    from transformers.models.glm4_moe import modeling_glm4_moe as G

    c = gcfg()
    torch.manual_seed(10)
    ref = _perturb(G.Glm4MoeMoE(hf_glm_config(c)), 10)
    ours = GK.MoE(c).eval()
    # convert_hf (S3-3) reconnaît les noms complets « mlp.experts.gate_up_proj » : préfixe ajouté
    sd = DS.convert_hf({f"mlp.{k}": v for k, v in ref.state_dict().items()})
    DS.load_hf_weights(ours, {k.removeprefix("mlp."): v for k, v in sd.items()})
    x = torch.randn(2, 7, c.d_model)
    with torch.no_grad():
        assert close(ours(x), ref(x))


def test_usage_des_experts():
    idx = torch.tensor([[0, 1], [0, 2], [0, 1], [3, 0]])
    u = GK.expert_usage(idx, 6)
    assert u["charge"].tolist() == [4, 2, 1, 1, 0, 0]
    assert u["inutilises"] == 2 and u["max_sur_moyenne"] == pytest.approx(4 / (8 / 6))


# ------------------------------------------------------------------ 4.5 YaRN de MLA


def test_mscale():
    assert GK.yarn_get_mscale(1.0) == 1.0 and GK.yarn_get_mscale(0.5, 3.0) == 1.0
    assert GK.yarn_get_mscale(32.0) == pytest.approx(0.1 * math.log(32) + 1)
    assert GK.yarn_get_mscale(32.0, 0.5) == pytest.approx(0.05 * math.log(32) + 1)


def test_tables_mla_kimi_k2():
    """Kimi K2 : softmax × mscale² sur TOUTE la tête (192 = 128 + 64), cos et sin × 1."""
    c = GK.KimiConfig()
    inv, af, scale = GK.mla_rope_tables(c)
    m = 0.1 * math.log(32) + 1
    assert af == 1.0
    assert scale == pytest.approx(192**-0.5 * m * m, rel=1e-12)
    assert inv.shape == (32,) and inv.dtype == torch.float32


def test_marche_de_kimi_k2():
    """beta_fast = beta_slow = 1 : bornes floor et ceil d'un même nombre (19,2) ; la rampe devient
    une marche. Paires 0 à 19 gardées, 20 à 31 divisées par 32, aucune entre les deux."""
    inv, _, _ = GK.mla_rope_tables(GK.KimiConfig())
    base = L3.rope_inv_freq(64, 50000.0)
    d = 64 * math.log(4096 / (2 * math.pi)) / (2 * math.log(50000.0))
    assert 19 < d < 20
    assert torch.equal(inv[:20], base[:20])
    assert torch.allclose(inv[20:], base[20:] / 32, rtol=1e-6, atol=0)


def test_rampe_de_deepseek_v3():
    c = GK.KimiConfig(
        rope_theta=1e4,
        rope_scaling={
            **YARN_K2,
            "factor": 40.0,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
        },
    )
    inv, af, scale = GK.mla_rope_tables(c)
    base = L3.rope_inv_freq(64, 1e4)
    assert torch.equal(inv[:10], base[:10]) and torch.allclose(inv[23:], base[23:] / 40)
    mid = inv[10:23] / base[10:23]
    assert ((mid < 1) & (mid > 1 / 40)).sum() >= 11  # une vraie rampe, cette fois
    assert af == 1.0 and scale == pytest.approx(192**-0.5 * (0.1 * math.log(40) + 1) ** 2)


def test_mscale_differents_donnent_un_facteur_cos_sin():
    c = kcfg(rope_scaling={**kcfg().rope_scaling, "mscale": 0.707, "mscale_all_dim": 1.0})
    _, af, scale = GK.mla_rope_tables(c)
    f = 4.0
    assert af == pytest.approx((0.0707 * math.log(f) + 1) / (0.1 * math.log(f) + 1))
    assert scale == pytest.approx(16**-0.5 * (0.1 * math.log(f) + 1) ** 2)


def test_sans_yarn_tables_de_s3_3():
    c = kcfg(rope_scaling=None)
    inv, af, scale = GK.mla_rope_tables(c)
    assert torch.equal(inv, L3.rope_inv_freq(8, 5e4)) and af == 1.0 and scale == 16**-0.5


@pytest.mark.parametrize(
    "scaling",
    [
        {**YARN_K2, "factor": 4.0, "original_max_position_embeddings": 16},
        {**YARN_K2, "factor": 8.0, "original_max_position_embeddings": 16, "beta_fast": 32.0},
        {**YARN_K2, "factor": 4.0, "original_max_position_embeddings": 16, "mscale": 0.707},
    ],
    ids=["marche", "rampe", "mscale"],
)
def test_tables_mla_egales_a_transformers(scaling):
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    c = kcfg(rope_scaling=scaling)
    hc = hf_kimi_config(c)
    inv_ref, af_ref = ROPE_INIT_FUNCTIONS["yarn"](hc)
    inv, af, scale = GK.mla_rope_tables(c)
    assert torch.equal(inv, inv_ref.float()) and af == pytest.approx(af_ref, rel=1e-12)
    _, ref = kimi_twins(c)
    assert scale == ref.model.layers[0].self_attn.scaling


def test_modele_kimi_applique_echelle_et_frequences():
    c = kcfg()
    m = GK.KimiModel(c)
    inv, af, scale = GK.mla_rope_tables(c)
    assert torch.equal(m.inv_freq, inv) and m.attention_factor == af
    assert all(b.self_attn.scale == scale for b in m.layers)


# ------------------------------------------------------------------ 4.6 FP8 e4m3 par blocs


def test_256_codes_e4m3_bit_a_bit():
    codes = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    for b in range(256):
        v = GK.e4m3_to_float(b)
        if math.isnan(codes[b].item()):
            assert math.isnan(v), b
        else:
            assert v == codes[b].item(), b


def test_e4m3_valeurs_remarquables():
    assert GK.E4M3_MAX == 448.0 and GK.e4m3_to_float(0x7E) == 448.0
    assert math.isnan(GK.e4m3_to_float(0x7F)) and math.isnan(GK.e4m3_to_float(0xFF))
    assert GK.e4m3_to_float(0x08) == 2.0**-6  # plus petit normal
    assert GK.e4m3_to_float(0x01) == 2.0**-9  # plus petit sous-normal
    assert GK.e4m3_to_float(0x80) == 0.0 and math.copysign(1, GK.e4m3_to_float(0x80)) == -1
    assert GK.e4m3_to_float(0x38) == 1.0 and GK.e4m3_to_float(0xC0) == -2.0


@pytest.mark.parametrize("shape", [(128, 128), (300, 200), (130, 7)])
def test_dequant_egale_a_transformers(shape):
    from transformers.integrations.finegrained_fp8 import _dequantize_fp8_weight

    g = torch.Generator().manual_seed(11)
    w = (torch.randn(*shape, generator=g) * 100).clamp(-448, 448).to(torch.float8_e4m3fn)
    s = torch.rand(math.ceil(shape[0] / 128), math.ceil(shape[1] / 128), generator=g) + 0.01
    ours = GK.fp8_dequant(w, s)
    assert ours.dtype == torch.float32 and ours.shape == shape
    assert torch.equal(ours, _dequantize_fp8_weight(w, s, [128, 128], torch.float32))


def test_dequant_bloc_par_bloc():
    w = torch.ones(130, 260).to(torch.float8_e4m3fn)
    s = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    d = GK.fp8_dequant(w, s)
    assert d[0, 0] == 1 and d[127, 127] == 1 and d[0, 128] == 2 and d[0, 259] == 3
    assert d[128, 0] == 4 and d[129, 259] == 6


def test_quant_echelle_amax_sur_448_et_aller_retour():
    g = torch.Generator().manual_seed(12)
    w = torch.randn(300, 200, generator=g) * torch.logspace(-3, 1, 200)
    q, s = GK.fp8_quant(w)
    assert q.dtype == torch.float8_e4m3fn and s.dtype == torch.float32 and s.shape == (3, 2)
    pad = torch.zeros(384, 256)
    pad[:300, :200] = w.abs()
    assert torch.equal(s, pad.view(3, 128, 2, 128).amax((1, 3)) / 448)
    qa = torch.zeros(384, 256)
    qa[:300, :200] = q.float().abs()
    assert (qa.view(3, 128, 2, 128).amax((1, 3)) == 448).all()  # chaque bloc atteint ±448
    d = GK.fp8_dequant(q, s)
    sc = s.repeat_interleave(128, 0)[:300].repeat_interleave(128, 1)[:, :200]
    # 3 bits de mantisse : erreur ≤ 2^-4 relative (normaux), ≤ 2^-10 · échelle (sous-normaux)
    assert ((d - w).abs() <= torch.maximum(w.abs() / 16, sc * 2.0**-10) * (1 + 1e-6)).all()


def test_quant_bloc_nul():
    w = torch.zeros(128, 256)
    w[:, 128:] = 1.0
    q, s = GK.fp8_quant(w)
    assert s[0, 0] == 0 and torch.equal(GK.fp8_dequant(q, s), w)  # pas de 0/0


def test_conversion_d_un_fichier_fp8():
    """Noms du fichier (weight + weight_scale_inv) -> poids float32 ; inv_freq du fichier écarté."""
    g = torch.Generator().manual_seed(13)
    w = torch.randn(200, 130, generator=g)
    q, s = GK.fp8_quant(w)
    sd = {
        "model.layers.0.self_attn.o_proj.weight": q,
        "model.layers.0.self_attn.o_proj.weight_scale_inv": s,
        "model.layers.0.input_layernorm.weight": torch.ones(130, dtype=torch.bfloat16),
        "model.layers.0.self_attn.rotary_emb.inv_freq": torch.ones(56, dtype=torch.bfloat16),
    }
    out = GK.convert_fp8_checkpoint(sd)
    assert set(out) == {
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.input_layernorm.weight",
    }
    assert torch.equal(out["model.layers.0.self_attn.o_proj.weight"], GK.fp8_dequant(q, s))
    assert out["model.layers.0.input_layernorm.weight"].dtype == torch.float32
    with pytest.raises(KeyError):
        GK.convert_fp8_checkpoint({"a.weight": q})  # échelle manquante : refus


# ------------------------------------------------------------------ 4.7 les modèles


@pytest.mark.parametrize(
    "kw",
    [
        {},
        {"use_qk_norm": False, "routed_scaling_factor": 1.0},
        {"first_k_dense": 2, "partial_rotary_factor": 1.0},
        {"n_group": 2, "topk_group": 1},
    ],
    ids=["glm45", "air", "dense-rope-complet", "groupes"],
)
def test_mini_glm_logits_egaux_a_transformers(kw):
    c = gcfg(**kw)
    m, ref = glm_twins(c, seed=14)
    x = ids(2, 12, c.vocab_size, seed=14)
    with torch.no_grad():
        assert close(m(x), ref(x).logits)


def test_noms_glm_comme_transformers():
    c = gcfg()
    m, ref = glm_twins(c)
    ours = set(m.state_dict())
    theirs = set(DS.convert_hf(ref.state_dict()))
    assert ours == theirs


def test_generation_glm_avec_cache_egale_a_transformers():
    c = gcfg()
    m, ref = glm_twins(c, seed=15)
    x = ids(1, 5, c.vocab_size, seed=15)
    a = GK.generate(m, x, 8, use_cache=True)
    b = GK.generate(m, x, 8, use_cache=False)
    # masque explicite : sans lui, generate masque les jetons égaux à pad_token_id du prompt
    r = ref.generate(
        x, attention_mask=torch.ones_like(x), max_new_tokens=8, do_sample=False, pad_token_id=0
    )
    assert torch.equal(a, b) and torch.equal(a, r)


def test_cache_glm_par_morceaux():
    c = gcfg()
    m, _ = glm_twins(c, seed=16)
    x = ids(2, 10, c.vocab_size, seed=16)
    cache = L3.KVCache()
    with torch.no_grad():
        full = m(x)
        a = m(x[:, :6], cache=cache)
        b = m(x[:, 6:], cache=cache)
    assert close(torch.cat([a, b], 1), full)


@pytest.mark.parametrize(
    "scaling",
    [
        {**YARN_K2, "factor": 4.0, "original_max_position_embeddings": 16},
        {**YARN_K2, "factor": 8.0, "original_max_position_embeddings": 16, "beta_fast": 32.0},
        {**YARN_K2, "factor": 4.0, "original_max_position_embeddings": 16, "mscale": 0.707},
        None,
    ],
    ids=["marche", "rampe", "mscale", "sans-yarn"],
)
def test_mini_kimi_logits_egaux_a_transformers(scaling):
    c = kcfg(rope_scaling=scaling)
    m, ref = kimi_twins(c, seed=17)
    x = ids(2, 40, c.vocab_size, seed=17)  # 40 > 16 positions d'origine
    with torch.no_grad():
        assert close(m(x), ref(x).logits)


def test_generation_kimi_avec_cache_mla_egale_a_transformers():
    c = kcfg()
    m, ref = kimi_twins(c, seed=18)
    x = ids(1, 14, c.vocab_size, seed=18)
    a = DS.generate(m, x, 6, use_cache=True, absorb=True)
    b = DS.generate(m, x, 6, use_cache=False)
    # masque explicite : sans lui, generate masque les jetons égaux à pad_token_id du prompt
    r = ref.generate(
        x, attention_mask=torch.ones_like(x), max_new_tokens=6, do_sample=False, pad_token_id=0
    )
    assert torch.equal(a, b) and torch.equal(a, r)


def test_tenseur_dore():
    g = load_file(str(ROOT / "golden" / "S3-7" / "glm_kimi_mini.safetensors"))
    V, C, L, h, kv, hd, F_, Fm, E, k, kd = g["glm.cfg"].tolist()
    theta, prf, scaling, eps = g["glm.hyper"].tolist()
    c = GK.GlmConfig(
        vocab_size=V,
        d_model=C,
        n_layers=L,
        n_heads=h,
        n_kv_heads=kv,
        head_dim=hd,
        d_ff=F_,
        moe_d_ff=Fm,
        n_routed_experts=E,
        n_shared_experts=1,
        top_k=k,
        n_group=1,
        topk_group=1,
        first_k_dense=kd,
        norm_topk_prob=True,
        routed_scaling_factor=scaling,
        partial_rotary_factor=prf,
        rope_theta=theta,
        attention_bias=True,
        use_qk_norm=True,
        rms_eps=eps,
        context_length=64,
        n_mtp_layers=0,
    )
    m = GK.GlmModel(c).eval()
    sd = {k_.removeprefix("glm.hf."): v for k_, v in g.items() if k_.startswith("glm.hf.")}
    GK.glm_load_hf_weights(m, sd)
    with torch.no_grad():
        out = m(g["glm.idx"])
    assert torch.allclose(out, g["glm.out"], atol=1e-5, rtol=0)
    # tables YaRN de MLA (Kimi K2) et un tenseur FP8 décodé bit à bit, calculés à la main
    inv, af, scale = GK.mla_rope_tables(GK.KimiConfig())
    assert torch.allclose(inv.double(), g["kimi.inv_freq"], rtol=1e-6, atol=0)
    assert af == g["kimi.af"].item() and scale == pytest.approx(g["kimi.scale"].item(), rel=1e-12)
    assert torch.equal(GK.fp8_dequant(g["fp8.q"], g["fp8.s"]).double(), g["fp8.out"])


def test_cle_manquante_ou_forme_fausse_tout_ou_rien():
    c = gcfg()
    _, ref = glm_twins(c)
    sd = ref.state_dict()
    manque = {k: v for k, v in sd.items() if not k.endswith("self_attn.q_norm.weight")}
    with pytest.raises(KeyError):
        GK.glm_load_hf_weights(GK.GlmModel(c), manque)
    mauvais = dict(sd)
    mauvais["model.layers.1.mlp.gate.weight"] = torch.zeros(9, c.d_model)
    m2 = GK.GlmModel(c)
    avant = {k: v.clone() for k, v in m2.state_dict().items()}
    with pytest.raises(ValueError):
        GK.glm_load_hf_weights(m2, mauvais)
    assert all(torch.equal(v, avant[k]) for k, v in m2.state_dict().items())


def test_couche_mtp_du_fichier_ecartee_au_chargement():
    """Le fichier range la couche MTP après la dernière couche (noms du vrai index de GLM-4.5-Air,
    couche 46) : elle est écartée au chargement ; une couche au-delà reste une clé en trop.
    Ajouté après le premier passage des mutants (« couches MTP gardées » survivait)."""
    c = gcfg()
    assert c.n_mtp_layers == 1
    m, ref = glm_twins(c, seed=21)
    sd = dict(ref.state_dict())
    L, C, V = c.n_layers, c.d_model, c.vocab_size
    g = torch.Generator().manual_seed(21)
    shapes = {
        "eh_proj.weight": (C, 2 * C),
        "enorm.weight": (C,),
        "hnorm.weight": (C,),
        "embed_tokens.weight": (V, C),
        "shared_head.head.weight": (V, C),
        "shared_head.norm.weight": (C,),
        "self_attn.q_proj.weight": (c.n_heads * c.head_dim, C),
        "mlp.experts.0.gate_proj.weight": (c.moe_d_ff, C),
        "mlp.gate.e_score_correction_bias": (c.n_routed_experts,),
    }
    mtp = {f"model.layers.{L}.{n}": torch.randn(*s, generator=g) for n, s in shapes.items()}
    m2 = GK.glm_load_hf_weights(GK.GlmModel(c).eval(), {**sd, **mtp})
    x = ids(2, 7, V, seed=21)
    with torch.no_grad():
        assert torch.equal(m2(x), m(x))
    trop = {**sd, f"model.layers.{L + 1}.input_layernorm.weight": torch.ones(C)}
    with pytest.raises(KeyError):
        GK.glm_load_hf_weights(GK.GlmModel(c), trop)


# ------------------------------------------------------------------ vrais fichiers


def _tg():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "tgk", ROOT / "scripts" / "telecharger_glm_kimi.py"
    )
    tg = importlib.util.module_from_spec(spec)
    sys.modules["tgk"] = tg  # ses dataclasses retrouvent leur module
    spec.loader.exec_module(tg)
    return tg


@pytest.fixture(scope="module")
def glm_x():
    if not (GLM_AIR / "extraits.safetensors").exists():
        pytest.fail(
            "extraits absents : lance d'abord  uv run python scripts/telecharger_glm_kimi.py"
        )
    return load_file(str(GLM_AIR / "extraits.safetensors"))


@pytest.fixture(scope="module")
def kimi_x():
    if not (KIMI / "extraits.safetensors").exists():
        pytest.fail(
            "extraits absents : lance d'abord  uv run python scripts/telecharger_glm_kimi.py"
        )
    return load_file(str(KIMI / "extraits.safetensors"))


@pytest.mark.poids
def test_fichiers_sha256(glm_x, kimi_x):
    tg = _tg()
    assert all(tg.check_source(s) for s in tg.SOURCES)


@pytest.mark.poids
def test_diffs_des_vraies_configurations():
    air, big = rjson(GLM_AIR / "config.json"), rjson(GLM_BIG / "config.json")
    assert set(GK.config_diff(air, big)) == {
        "first_k_dense_replace",
        "hidden_size",
        "intermediate_size",
        "moe_intermediate_size",
        "n_routed_experts",
        "num_hidden_layers",
        "routed_scaling_factor",
        "use_qk_norm",
    }
    d = GK.config_diff(rjson(DSV3 / "config.json"), rjson(KIMI / "config.json"))
    for key, (a, b) in {
        "n_routed_experts": (256, 384),
        "num_attention_heads": (128, 64),
        "first_k_dense_replace": (3, 1),
        "n_group": (8, 1),
        "topk_group": (4, 1),
        "routed_scaling_factor": (2.5, 2.827),
        "num_nextn_predict_layers": (1, 0),
    }.items():
        assert d[key] == (a, b), key
    for same in (
        "hidden_size",
        "kv_lora_rank",
        "q_lora_rank",
        "qk_rope_head_dim",
        "moe_intermediate_size",
    ):
        assert same not in d


@pytest.mark.poids
def test_vrais_comptes_contre_transformers_et_total_size():
    import transformers

    for path, mtp in ((GLM_AIR, 1), (GLM_BIG, 1)):
        raw = rjson(path / "config.json")
        c = GK.glm_config_from_hf(raw)
        assert c.n_mtp_layers == mtp
        hc = transformers.Glm4MoeConfig(**{k: v for k, v in raw.items() if k != "model_type"})
        with torch.device("meta"):
            ref = transformers.Glm4MoeForCausalLM(hc)
        assert GK.glm_count_params(c) == sum(p.numel() for p in ref.parameters())
        total = rjson(path / "model.safetensors.index.json")["metadata"]["total_size"]
        assert GK.glm_checkpoint_numel(c) == total  # GLM : total_size compte des NOMBRES
    raw = rjson(KIMI / "config.json")
    c = GK.kimi_config_from_hf(raw)
    hc = transformers.DeepseekV3Config(
        **{k: v for k, v in raw.items() if k not in ("model_type", "auto_map")}
    )
    with torch.device("meta"):
        ref = transformers.DeepseekV3ForCausalLM(hc)
    assert DS.count_params(c) == sum(p.numel() for p in ref.parameters())
    total = rjson(KIMI / "model.safetensors.index.json")["metadata"]["total_size"]
    # Kimi : total_size compte des OCTETS ; le fichier garde aussi un tampon inv_freq de 56 bfloat16
    # par bloc, que personne ne lit (voir test_vrais_tenseurs_kimi)
    assert GK.fp8_checkpoint_bytes(c) + c.n_layers * 56 * 2 == total


@pytest.mark.poids
def test_vrais_tenseurs_glm(glm_x):
    assert glm_x["model.layers.0.self_attn.q_proj.weight"].shape == (12288, 4096)
    assert glm_x["model.layers.0.self_attn.q_proj.bias"].shape == (12288,)
    assert "model.layers.0.self_attn.o_proj.bias" not in glm_x
    assert "model.layers.0.self_attn.q_norm.weight" not in glm_x  # Air : pas de QK-norm
    assert glm_x["model.layers.1.mlp.gate.weight"].dtype == torch.bfloat16
    biais = [glm_x[f"model.layers.{i}.mlp.gate.e_score_correction_bias"] for i in range(1, 47)]
    assert all(b.dtype == torch.float32 and b.shape == (128,) for b in biais)  # 46 : la MTP


@pytest.mark.poids
def test_vrais_tenseurs_kimi(kimi_x):
    w = kimi_x["model.layers.0.self_attn.kv_a_proj_with_mqa.weight"]
    s = kimi_x["model.layers.0.self_attn.kv_a_proj_with_mqa.weight_scale_inv"]
    assert w.dtype == torch.float8_e4m3fn and w.shape == (576, 7168)  # 576 = 4,5 blocs de 128
    assert s.dtype == torch.float32 and s.shape == (5, 56)
    inv = kimi_x["model.layers.0.self_attn.rotary_emb.inv_freq"]
    assert inv.shape == (56,) and inv.dtype == torch.bfloat16  # pas les 32 fréquences de RoPE
    biais = [kimi_x[f"model.layers.{i}.mlp.gate.e_score_correction_bias"] for i in range(1, 61)]
    assert all(b.shape == (384,) for b in biais)


@pytest.mark.poids
def test_vrais_fp8_dequantifies_comme_transformers_et_reencodes(kimi_x):
    """Le fichier de Moonshot sert d'oracle à l'encodeur : ré-encoder rend les mêmes octets et les
    mêmes échelles ; chaque bloc atteint ±448."""
    from transformers.integrations.finegrained_fp8 import _dequantize_fp8_weight

    for name in (
        "model.layers.0.self_attn.kv_a_proj_with_mqa",
        "model.layers.0.self_attn.q_b_proj",
        "model.layers.0.mlp.down_proj",
        "model.layers.1.self_attn.o_proj",
    ):
        w, s = kimi_x[name + ".weight"], kimi_x[name + ".weight_scale_inv"]
        d = GK.fp8_dequant(w, s)
        assert torch.equal(d, _dequantize_fp8_weight(w, s, [128, 128], torch.float32)), name
        q, s2 = GK.fp8_quant(d)
        assert torch.equal(s2, s), name
        assert torch.equal(q.view(torch.uint8), w.view(torch.uint8)), name


@pytest.mark.poids
def test_jetons_des_textes(glm_x, kimi_x):
    from tokenizers import Tokenizer

    tg = _tg()
    tok = Tokenizer.from_file(str(GLM_AIR / "tokenizer.json"))
    enc = tg.kimi_encoding(KIMI)
    for src, x, dec in ((tg.GLM, glm_x, tok.decode), (tg.KIMI, kimi_x, enc.decode)):
        textes = tg.token_ids(src)
        assert len(textes) == 4 and len(textes[-1]) == tg.LONG_TOKENS
        assert dec(textes[0]) == "The capital of France is"
        assert set(t for ts in textes for t in ts) == set(x["embed.ids"].tolist())
    assert enc.n_vocab == 163584  # 163 840 lignes d'embedding : 256 réservées aux jetons spéciaux


def _remap(x):
    keep = x["embed.ids"].tolist()
    return {t: i for i, t in enumerate(keep)}


def _glm_reduit(glm_x):
    raw = rjson(GLM_AIR / "config.json")
    c = GK.glm_config_from_hf(raw)
    keep = glm_x["embed.ids"].numel()
    c1 = GK.GlmConfig(**{**c.__dict__, "n_layers": 1, "vocab_size": keep, "n_mtp_layers": 0})
    sd = {k: v for k, v in glm_x.items() if k.startswith("model.layers.0.")}
    sd["model.norm.weight"] = glm_x["model.norm.weight"]
    sd["model.embed_tokens.weight"] = glm_x["embed.rows"]
    sd["lm_head.weight"] = torch.zeros(keep, c.d_model, dtype=torch.bfloat16)
    return raw, c1, sd


@pytest.mark.poids
def test_vrai_bloc_0_glm_air_egal_a_transformers(glm_x):
    """Le vrai bloc 0 de GLM-4.5-Air (dense, bfloat16 -> float32) et la norme finale, contre
    Glm4MoeModel de transformers construit depuis le vrai config.json (1 bloc)."""
    import transformers

    tg = _tg()
    raw, c1, sd = _glm_reduit(glm_x)
    ours = GK.GlmModel(c1).eval()
    GK.glm_load_hf_weights(ours, sd)
    hc = transformers.Glm4MoeConfig(  # pad_token_id du vrai vocabulaire : hors des lignes gardées
        **{
            **raw,
            "num_hidden_layers": 1,
            "vocab_size": c1.vocab_size,
            "model_type": None,
            "pad_token_id": None,
        }
    )
    hc._attn_implementation = "eager"
    with torch.device("meta"):
        ref = transformers.Glm4MoeModel(hc)
    partage = {k: v for k, v in ours.state_dict().items() if k != "lm_head.weight"}
    ref.load_state_dict(partage, assign=True)
    ref.rotary_emb = transformers.models.glm4_moe.modeling_glm4_moe.Glm4MoeRotaryEmbedding(hc)
    ref.eval()
    remap = _remap(glm_x)
    for t in tg.token_ids(tg.GLM)[::3]:  # un texte court, le texte long
        x = torch.tensor([[remap[i] for i in t]])
        with torch.no_grad():
            h = ours.trunk(x)
            r = ref(x).last_hidden_state
        assert close(h, r), (h - r).abs().max().item()


@pytest.mark.poids
def test_vrai_bloc_0_kimi_k2_egal_a_transformers(kimi_x):
    """Le vrai bloc 0 de Kimi K2 (FP8 déquantifié), MLA avec YaRN, contre DeepseekV3Model de
    transformers construit depuis le vrai config.json (1 bloc)."""
    import transformers

    tg = _tg()
    raw = rjson(KIMI / "config.json")
    c = GK.kimi_config_from_hf(raw)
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
    hc = transformers.DeepseekV3Config(
        **{
            **{k: v for k, v in raw.items() if k not in ("model_type", "auto_map")},
            "num_hidden_layers": 1,
            "vocab_size": keep,
        }
    )
    hc._attn_implementation = "eager"
    with torch.device("meta"):
        ref = transformers.DeepseekV3Model(hc)
    partage = {k.removeprefix("model."): v for k, v in sd.items() if k != "lm_head.weight"}
    ref.load_state_dict(partage, assign=True)
    ref.rotary_emb = transformers.models.deepseek_v3.modeling_deepseek_v3.DeepseekV3RotaryEmbedding(
        hc
    )
    ref.eval()
    remap = _remap(kimi_x)
    for t in tg.token_ids(tg.KIMI)[::3]:
        x = torch.tensor([[remap[i] for i in t]])
        with torch.no_grad():
            h = ours.trunk(x)
            r = ref(x).last_hidden_state
        assert close(h, r), (h - r).abs().max().item()


@pytest.mark.poids
def test_vrai_routage_du_bloc_1_glm_air(glm_x):
    """Le vrai bloc 1 de GLM-4.5-Air jusqu'au routeur (attention, normes, routeur ; aucun expert
    lu) : même entrée du routeur que transformers à 1e-5 près, puis, sur L'entrée de transformers,
    exactement les mêmes 8 experts par jeton et les mêmes poids."""
    import transformers
    from transformers.models.glm4_moe import modeling_glm4_moe as G

    tg = _tg()
    raw, c1, sd = _glm_reduit(glm_x)
    c = GK.glm_config_from_hf(raw)
    ours = GK.GlmModel(c1).eval()
    GK.glm_load_hf_weights(ours, sd)
    p = "model.layers.1."
    hc = transformers.Glm4MoeConfig(**{**raw, "model_type": None})
    hc._attn_implementation = "eager"
    a_ours, a_ref = GK.GlmAttention(c).eval(), G.Glm4MoeAttention(hc, layer_idx=1).eval()
    attn = {
        k.removeprefix(p + "self_attn."): v.float()
        for k, v in glm_x.items()
        if k.startswith(p + "self_attn.")
    }
    a_ours.load_state_dict(attn)
    a_ref.load_state_dict(attn)
    r_ours, r_ref = GK.Router(c), G.Glm4MoeTopkRouter(hc)
    gate = {
        "weight": glm_x[p + "mlp.gate.weight"].float(),
        "e_score_correction_bias": glm_x[p + "mlp.gate.e_score_correction_bias"],
    }
    r_ours.load_state_dict(gate)
    r_ref.load_state_dict(gate)
    n1, n2 = L3.RMSNorm(c.d_model, c.rms_eps), L3.RMSNorm(c.d_model, c.rms_eps)
    n1.weight.data = glm_x[p + "input_layernorm.weight"].float()
    n2.weight.data = glm_x[p + "post_attention_layernorm.weight"].float()
    rot = G.Glm4MoeRotaryEmbedding(hc)
    t = tg.token_ids(tg.GLM)[-1]
    x = torch.tensor([[_remap(glm_x)[i] for i in t]])
    T = x.shape[1]
    with torch.no_grad():
        h0 = ours.trunk(x, final_norm=False)  # sortie du bloc 0
        cos, sin = L3.rope_cos_sin(torch.arange(T), GK.glm_inv_freq(c))
        u = h0 + a_ours(n1(h0), cos, sin)
        mask = torch.full((T, T), float("-inf")).triu(1)[None, None]
        ur = h0 + a_ref(n1(h0), rot(h0, torch.arange(T)[None]), mask)[0]
        assert close(u, ur)
        _, w, idx = r_ours(n2(ur))
        _, rw, ri = r_ref(n2(ur))
    o1, o2 = idx.sort(-1), ri.sort(-1)
    assert torch.equal(o1.values, o2.values)
    assert torch.allclose(w.gather(1, o1.indices), rw.gather(1, o2.indices), atol=1e-6)
    u = GK.expert_usage(idx, c.n_routed_experts)
    assert u["charge"].sum() == 8 * T


@pytest.mark.gpu
def test_mini_sur_gpu():
    m, _ = glm_twins(gcfg(), seed=19)
    x = ids(2, 24, 37, seed=19)
    with torch.no_grad():
        a = m(x)
        b = m.cuda()(x.cuda()).cpu()
    assert torch.allclose(a, b, atol=1e-4, rtol=1e-4)
