"""S3-1 De GPT-2 à Llama 3 : RMSNorm, RoPE, SwiGLU, attention à requêtes groupées (GQA), cache KV.

Écrits AVANT le code (tests d'abord). La même suite tourne sur la page blanche :
    uv run python porte.py test S3-1

Trois oracles indépendants de notre code :
  - des propriétés mathématiques (RoPE ne dépend que de la distance, GQA = MHA aux clés dupliquées,
    cache KV = calcul complet) ;
  - le tenseur doré golden/S3-1 (mini-Llama, logits calculés à la main en float64) ;
  - la bibliothèque transformers (classes Llama de Hugging Face), sur des modèles miniatures à poids
    aléatoires et sur les vrais poids de SmolLM2-135M (architecture Llama, licence Apache-2.0).
Les tests marqués « poids » demandent le vrai fichier (269 Mo) :
    uv run python scripts/telecharger_smollm2.py
"""

import hashlib
import json
import math
from pathlib import Path

import pytest
import torch
from portelib.impl import load
from safetensors.torch import load_file

L3 = load("s3.s3_1_llama")
ROOT = Path(__file__).resolve().parents[1]
SMOL = ROOT / "data" / "weights" / "smollm2-135M"
SHA256 = "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1"
LLAMA3 = {
    "rope_type": "llama3",
    "factor": 8.0,
    "low_freq_factor": 1.0,
    "high_freq_factor": 4.0,
    "original_max_position_embeddings": 64,
}


def mini_cfg(**kw):
    base = dict(
        vocab_size=23,
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        hidden_dim=40,
        rope_theta=10000.0,
        rms_eps=1e-5,
        context_length=64,
        tie_embeddings=False,
        rope_scaling=None,
    )
    base.update(kw)
    return L3.LlamaConfig(**base)


def hf_twin(cfg, seed=0):
    """La classe Hugging Face instanciée avec la même configuration, poids aléatoires perturbés."""
    import transformers  # dépendance de dev (uv sync) : absente -> échec, jamais un saut

    rope = {"rope_type": "default", "rope_theta": cfg.rope_theta}
    if cfg.rope_scaling is not None:
        rope = {**cfg.rope_scaling, "rope_theta": cfg.rope_theta}
    hcfg = transformers.LlamaConfig(
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.d_model,
        intermediate_size=cfg.hidden_dim,
        num_hidden_layers=cfg.n_layers,
        num_attention_heads=cfg.n_heads,
        num_key_value_heads=cfg.n_kv_heads,
        max_position_embeddings=cfg.context_length,
        rms_norm_eps=cfg.rms_eps,
        rope_parameters=rope,
        tie_word_embeddings=cfg.tie_embeddings,
        bos_token_id=None,
        eos_token_id=None,
        pad_token_id=None,
        attn_implementation="eager",
    )
    torch.manual_seed(seed)
    ref = transformers.LlamaForCausalLM(hcfg).eval()
    with torch.no_grad():
        for p in ref.parameters():
            p.add_(torch.randn_like(p) * 0.2)  # normes non triviales (initialisées à 1)
    return ref


# ------------------------------------------------------------------ 4.1 RMSNorm


def test_rmsnorm_formule():
    torch.manual_seed(0)
    x = torch.randn(3, 5, 8)
    n = L3.RMSNorm(8, eps=1e-6)
    with torch.no_grad():
        n.weight.copy_(torch.linspace(0.5, 2.0, 8))
    attendu = x / torch.sqrt((x**2).mean(-1, keepdim=True) + 1e-6) * n.weight
    assert torch.allclose(n(x), attendu, atol=1e-6)
    assert [k for k, _ in n.named_parameters()] == ["weight"]  # pas de biais, pas de moyenne


def test_rmsnorm_ne_centre_pas():
    torch.manual_seed(1)
    x = torch.randn(4, 16)
    n = L3.RMSNorm(16)
    assert torch.allclose(n(3.0 * x), n(x), atol=1e-4)  # invariante à l'échelle, comme LayerNorm
    assert not torch.allclose(n(x + 1.0), n(x), atol=1e-2)  # mais pas au décalage : pas de moyenne


def test_rmsnorm_egale_transformers():
    from transformers.models.llama.modeling_llama import LlamaRMSNorm

    torch.manual_seed(2)
    ref = LlamaRMSNorm(12, eps=1e-5)
    with torch.no_grad():
        ref.weight.add_(torch.randn(12) * 0.3)
    n = L3.RMSNorm(12, eps=1e-5)
    n.load_state_dict(ref.state_dict())
    x = torch.randn(2, 7, 12) * 4
    assert torch.allclose(n(x), ref(x), atol=1e-6)
    xb = x.bfloat16()  # calcul en float32 même pour une entrée bfloat16, comme transformers
    assert n(xb).dtype == ref(xb).dtype
    assert torch.equal(n.bfloat16()(xb), ref.bfloat16()(xb))


# ------------------------------------------------------------------ 4.2 RoPE


def test_rope_frequences():
    inv = L3.rope_inv_freq(8, theta=10000.0)
    assert inv.shape == (4,) and inv.dtype == torch.float32
    attendu = torch.tensor([10000.0 ** (-2 * i / 8) for i in range(4)])
    assert torch.allclose(inv, attendu, rtol=1e-6)
    cos, sin = L3.rope_cos_sin(torch.arange(5), inv)
    assert cos.shape == sin.shape == (5, 8)
    assert torch.allclose(cos[0], torch.ones(8)) and torch.allclose(sin[0], torch.zeros(8))
    assert torch.allclose(cos[3, :4], cos[3, 4:])  # moitiés dupliquées (convention rotate_half)
    assert math.isclose(float(sin[3, 1]), math.sin(3 * float(inv[1])), rel_tol=1e-6)


def test_rope_position_zero_identite_et_norme_conservee():
    torch.manual_seed(3)
    x = torch.randn(2, 3, 6, 8)
    cos, sin = L3.rope_cos_sin(torch.arange(6), L3.rope_inv_freq(8))
    y = L3.apply_rope(x, cos, sin)
    assert torch.allclose(y[:, :, 0], x[:, :, 0])  # angle nul en position 0
    assert torch.allclose(y.norm(dim=-1), x.norm(dim=-1), atol=1e-5)  # une rotation
    assert not torch.allclose(y[:, :, 1:], x[:, :, 1:])
    assert torch.equal(L3.rotate_half(torch.arange(6.0)), torch.tensor([-3.0, -4, -5, 0, 1, 2]))


def test_rope_ne_depend_que_de_la_distance():
    torch.manual_seed(4)
    q, k = torch.randn(16), torch.randn(16)
    inv = L3.rope_inv_freq(16, theta=500.0)

    def rot(v, pos):
        cos, sin = L3.rope_cos_sin(torch.tensor([pos]), inv)
        return L3.apply_rope(v.view(1, 1, 1, 16), cos, sin).flatten()

    base = rot(q, 7) @ rot(k, 3)
    for s in (1, 5, 40):  # même distance 4, positions décalées
        assert math.isclose(float(rot(q, 7 + s) @ rot(k, 3 + s)), float(base), abs_tol=1e-4)
    assert abs(float(rot(q, 9) @ rot(k, 3)) - float(base)) > 1e-3  # autre distance, autre score


def test_rope_egale_transformers():
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

    torch.manual_seed(5)
    q, k = torch.randn(2, 4, 6, 8), torch.randn(2, 2, 6, 8)
    pos = torch.arange(3, 9)
    cos, sin = L3.rope_cos_sin(pos, L3.rope_inv_freq(8, theta=10000.0))
    hq, hk = apply_rotary_pos_emb(q, k, cos[None], sin[None])
    assert torch.allclose(L3.apply_rope(q, cos, sin), hq, atol=1e-6)
    assert torch.allclose(L3.apply_rope(k, cos, sin), hk, atol=1e-6)


def test_rope_llama3_egale_transformers():
    import transformers
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    hcfg = transformers.LlamaConfig(
        hidden_size=64,
        num_attention_heads=2,
        max_position_embeddings=128,
        rope_parameters={**LLAMA3, "rope_theta": 10000.0},
    )
    attendu, _ = ROPE_INIT_FUNCTIONS["llama3"](hcfg)
    got = L3.rope_inv_freq(32, theta=10000.0, scaling=LLAMA3)
    assert torch.allclose(got, attendu, rtol=1e-6, atol=0)


def test_rope_llama3_trois_zones():
    base = L3.rope_inv_freq(32, theta=10000.0)
    got = L3.rope_inv_freq(32, theta=10000.0, scaling=LLAMA3)
    wavelen = 2 * math.pi / base
    haut = wavelen < 64 / 4.0  # longueurs d'onde courtes (hautes fréquences) : inchangées
    bas = wavelen > 64 / 1.0  # longueurs d'onde longues : divisées par factor
    milieu = ~haut & ~bas
    assert haut.any() and bas.any() and milieu.any()
    assert torch.equal(got[haut], base[haut])
    assert torch.allclose(got[bas], base[bas] / 8.0, rtol=1e-6)
    assert ((got[milieu] < base[milieu]) & (got[milieu] > base[milieu] / 8.0)).all()
    with pytest.raises(ValueError, match="yarn"):
        L3.rope_inv_freq(32, scaling={"rope_type": "yarn", "factor": 4.0})


# ------------------------------------------------------------------ 4.3 SwiGLU


def test_swiglu_formule_et_parametres():
    torch.manual_seed(6)
    m = L3.SwiGLU(8, 12)
    assert sorted(k for k, _ in m.named_parameters()) == [
        "down_proj.weight",
        "gate_proj.weight",
        "up_proj.weight",
    ]  # trois matrices, aucun biais
    assert sum(p.numel() for p in m.parameters()) == 3 * 8 * 12
    x = torch.randn(2, 3, 8)
    g, u = x @ m.gate_proj.weight.T, x @ m.up_proj.weight.T
    attendu = (g * torch.sigmoid(g) * u) @ m.down_proj.weight.T
    assert torch.allclose(m(x), attendu, atol=1e-6)


def test_swiglu_egale_transformers():
    import transformers
    from transformers.models.llama.modeling_llama import LlamaMLP

    torch.manual_seed(7)
    ref = LlamaMLP(
        transformers.LlamaConfig(hidden_size=8, intermediate_size=12, num_attention_heads=2)
    )
    m = L3.SwiGLU(8, 12)
    m.load_state_dict(ref.state_dict())
    x = torch.randn(3, 5, 8)
    assert torch.allclose(m(x), ref(x), atol=1e-6)


# ------------------------------------------------------------------ 4.4 attention à requêtes groupées


def test_repeat_kv():
    x = torch.arange(2 * 3 * 4 * 5, dtype=torch.float32).view(2, 3, 4, 5)
    y = L3.repeat_kv(x, 2)
    assert y.shape == (2, 6, 4, 5)
    assert torch.equal(y, x.repeat_interleave(2, dim=1))  # tête q i lit la tête kv i // n_rep
    assert torch.equal(y[:, 4], x[:, 2]) and torch.equal(y[:, 5], x[:, 2])
    assert torch.equal(L3.repeat_kv(x, 1), x)


def test_gqa_formes_et_parametres():
    cfg = mini_cfg()
    a = L3.GQAttention(cfg)
    hd = cfg.d_model // cfg.n_heads
    assert a.q_proj.weight.shape == (cfg.n_heads * hd, cfg.d_model)
    assert a.k_proj.weight.shape == (cfg.n_kv_heads * hd, cfg.d_model)  # moitié moins de têtes kv
    assert a.v_proj.weight.shape == (cfg.n_kv_heads * hd, cfg.d_model)
    assert a.o_proj.weight.shape == (cfg.d_model, cfg.n_heads * hd)
    assert all(b is None for b in (a.q_proj.bias, a.k_proj.bias, a.v_proj.bias, a.o_proj.bias))
    with pytest.raises(ValueError):
        L3.GQAttention(mini_cfg(n_kv_heads=3))  # 4 têtes q ne se répartissent pas en 3 groupes


def test_gqa_egale_mha_aux_cles_dupliquees():
    torch.manual_seed(8)
    gqa = L3.GQAttention(mini_cfg(n_kv_heads=2))
    mha = L3.GQAttention(mini_cfg(n_kv_heads=4))
    hd = 8
    with torch.no_grad():
        mha.q_proj.weight.copy_(gqa.q_proj.weight)
        mha.o_proj.weight.copy_(gqa.o_proj.weight)
        for name in ("k_proj", "v_proj"):
            w = getattr(gqa, name).weight.view(2, hd, 32)
            getattr(mha, name).weight.copy_(w.repeat_interleave(2, dim=0).reshape(4 * hd, 32))
    x = torch.randn(2, 6, 32)
    cos, sin = L3.rope_cos_sin(torch.arange(6), L3.rope_inv_freq(hd))
    assert torch.allclose(gqa(x, cos, sin), mha(x, cos, sin), atol=1e-6)


def test_gqa_causale():
    torch.manual_seed(9)
    a = L3.GQAttention(mini_cfg())
    x = torch.randn(1, 7, 32)
    cos, sin = L3.rope_cos_sin(torch.arange(7), L3.rope_inv_freq(8))
    y = a(x, cos, sin)
    x2 = x.clone()
    x2[:, 5:] += 10.0  # changer le futur
    y2 = a(x2, cos, sin)
    assert torch.allclose(y[:, :5], y2[:, :5], atol=1e-6)
    assert not torch.allclose(y[:, 5:], y2[:, 5:])


# ------------------------------------------------------------------ 4.5 cache KV


def test_cache_kv_prefill_puis_un_jeton_egal_au_calcul_complet():
    torch.manual_seed(10)
    m = L3.LlamaModel(mini_cfg()).eval()
    idx = torch.randint(0, 23, (2, 9))
    with torch.no_grad():
        full = m(idx)
        cache = L3.KVCache()
        parts = [m(idx[:, :5], cache=cache)]
        assert cache.length == 5
        for t in range(5, 9):
            parts.append(m(idx[:, t : t + 1], cache=cache))
        assert cache.length == 9
    assert torch.allclose(torch.cat(parts, dim=1), full, atol=1e-5)


def test_cache_kv_taille():
    cfg = mini_cfg()
    m = L3.LlamaModel(cfg).eval()
    cache = L3.KVCache()
    with torch.no_grad():
        m(torch.zeros(3, 7, dtype=torch.long), cache=cache)
    k, v = cache.layers[1]
    assert k.shape == v.shape == (3, cfg.n_kv_heads, 7, 8)  # têtes kv, pas têtes q : gain de GQA
    assert cache.nbytes() == 2 * cfg.n_layers * 3 * cfg.n_kv_heads * 7 * 8 * 4
    assert L3.kv_cache_bytes(cfg, T=7, batch=3, bytes_per=4) == cache.nbytes()


def test_generation_avec_et_sans_cache_identiques():
    cfg = mini_cfg()
    m = L3.load_hf_weights(L3.LlamaModel(cfg).eval(), hf_twin(cfg, seed=11).state_dict())
    idx = torch.randint(0, 23, (2, 4), generator=torch.Generator().manual_seed(11))
    a = L3.generate(m, idx, max_new_tokens=10, use_cache=True)
    b = L3.generate(m, idx, max_new_tokens=10, use_cache=False)
    assert a.shape == (2, 14) and torch.equal(a[:, :4], idx)
    assert len(set(a[:, 4:].flatten().tolist())) > 2  # suite variée : un mot répété ne prouve rien
    assert torch.equal(a, b)


# ------------------------------------------------------------------ 4.6 le modèle complet


def test_noms_des_parametres_comme_transformers():
    cfg = mini_cfg()
    ours = set(L3.LlamaModel(cfg).state_dict())
    hf = {k.removeprefix("model.") for k in hf_twin(cfg).state_dict()}
    assert ours == hf
    assert "layers.1.self_attn.k_proj.weight" in ours and "lm_head.weight" in ours
    assert not any(k.endswith("bias") for k in ours)  # Llama : aucun biais


def test_nombre_de_parametres():
    for tie in (False, True):
        cfg = mini_cfg(tie_embeddings=tie)
        m = L3.LlamaModel(cfg)
        n = sum(p.numel() for p in m.parameters())
        assert L3.count_params(cfg) == n == sum(p.numel() for p in hf_twin(cfg).parameters())
    m = L3.LlamaModel(mini_cfg(tie_embeddings=True))
    assert m.lm_head.weight is m.embed_tokens.weight


@pytest.mark.parametrize(
    "kw",
    [
        {},
        {"tie_embeddings": True},
        {"n_kv_heads": 1},  # MQA : une seule tête kv
        {"n_kv_heads": 4},  # MHA
        {"rope_scaling": LLAMA3},  # RoPE de Llama 3.1 sur une mini-config
    ],
    ids=["gqa", "liee", "mqa", "mha", "llama3"],
)
def test_logits_egaux_a_transformers(kw):
    cfg = mini_cfg(**kw)
    ref = hf_twin(cfg)
    m = L3.LlamaModel(cfg).eval()
    L3.load_hf_weights(m, ref.state_dict())
    idx = torch.randint(0, 23, (3, 40), generator=torch.Generator().manual_seed(12))
    with torch.no_grad():
        a, b = m(idx), ref(idx).logits
    assert torch.allclose(a, b, atol=1e-5, rtol=0)


def test_tenseur_dore():
    g = load_file(ROOT / "golden" / "S3-1" / "llama_mini.safetensors")
    V, C, L, h, kv, H, ctx = (int(v) for v in g["cfg"])
    theta, eps, factor, low, high, orig = (float(v) for v in g["hyper"])
    cfg = L3.LlamaConfig(
        vocab_size=V,
        d_model=C,
        n_layers=L,
        n_heads=h,
        n_kv_heads=kv,
        hidden_dim=H,
        rope_theta=theta,
        rms_eps=eps,
        context_length=ctx,
        tie_embeddings=True,
        rope_scaling={
            "rope_type": "llama3",
            "factor": factor,
            "low_freq_factor": low,
            "high_freq_factor": high,
            "original_max_position_embeddings": int(orig),
        },
    )
    m = L3.LlamaModel(cfg).eval()
    L3.load_hf_weights(m, {k[len("hf.") :]: v for k, v in g.items() if k.startswith("hf.")})
    with torch.no_grad():
        out = m(g["idx"])
    assert torch.allclose(out, g["out"], atol=1e-5, rtol=0)


# ------------------------------------------------------------------ 4.7 charger des poids Llama


def test_config_depuis_config_json():
    d = {
        "hidden_size": 576,
        "intermediate_size": 1536,
        "num_hidden_layers": 30,
        "num_attention_heads": 9,
        "num_key_value_heads": 3,
        "rms_norm_eps": 1e-5,
        "rope_theta": 100000,
        "rope_scaling": None,
        "max_position_embeddings": 8192,
        "tie_word_embeddings": True,
        "vocab_size": 49152,
    }
    c = L3.config_from_hf(d)
    assert (c.vocab_size, c.d_model, c.n_layers, c.n_heads, c.n_kv_heads, c.hidden_dim) == (
        49152,
        576,
        30,
        9,
        3,
        1536,
    )
    assert (c.rope_theta, c.rms_eps, c.context_length, c.tie_embeddings) == (1e5, 1e-5, 8192, True)
    assert c.rope_scaling is None
    l3 = L3.config_from_hf({**d, "rope_scaling": {**LLAMA3, "rope_type": "llama3"}})
    assert l3.rope_scaling["factor"] == 8.0
    sans_kv = dict(d)
    del sans_kv["num_key_value_heads"]
    assert L3.config_from_hf(sans_kv).n_kv_heads == 9  # absent : autant de têtes kv que de q (MHA)


def test_conversion_tete_liee_absente_du_fichier():
    cfg = mini_cfg(tie_embeddings=True)
    sd = {k: v for k, v in hf_twin(cfg).state_dict().items() if k != "lm_head.weight"}
    m = L3.load_hf_weights(L3.LlamaModel(cfg), sd)  # le fichier publié n'a pas de lm_head
    assert m.lm_head.weight is m.embed_tokens.weight
    assert torch.equal(m.embed_tokens.weight, sd["model.embed_tokens.weight"])


def test_cle_manquante_en_trop_forme_fausse_tout_ou_rien():
    cfg = mini_cfg()
    sd = dict(hf_twin(cfg).state_dict())
    m = L3.LlamaModel(cfg)
    avant = {k: v.clone() for k, v in m.state_dict().items()}
    manque = {k: v for k, v in sd.items() if k != "model.layers.1.mlp.up_proj.weight"}
    with pytest.raises(KeyError, match=r"layers\.1\.mlp\.up_proj\.weight"):
        L3.load_hf_weights(m, manque)
    with pytest.raises(KeyError, match=r"layers\.7\.input_layernorm\.weight"):
        L3.load_hf_weights(m, {**sd, "model.layers.7.input_layernorm.weight": torch.ones(32)})
    faux = {**sd, "model.layers.0.self_attn.k_proj.weight": torch.zeros(32, 32)}
    with pytest.raises(ValueError, match=r"k_proj"):
        L3.load_hf_weights(m, faux)  # 32 lignes : forme MHA, le modèle attend 2 têtes kv (16)
    assert all(torch.equal(avant[k], v) for k, v in m.state_dict().items())


# ------------------------------------------------------------------ vrais poids : SmolLM2-135M


@pytest.fixture(scope="module")
def smol():
    if not (SMOL / "model.safetensors").exists():
        pytest.fail("poids absents : lance d'abord  uv run python scripts/telecharger_smollm2.py")
    return SMOL


@pytest.mark.poids
def test_fichier_smollm2_intact(smol):
    h = hashlib.sha256()
    with (smol / "model.safetensors").open("rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    assert h.hexdigest() == SHA256
    cfg = L3.config_from_hf(json.loads((smol / "config.json").read_text()))
    assert (cfg.n_layers, cfg.n_heads, cfg.n_kv_heads, cfg.tie_embeddings) == (30, 9, 3, True)
    assert L3.count_params(cfg) == 134_515_008


@pytest.fixture(scope="module")
def deux_smol(smol):
    import transformers

    ours = L3.from_pretrained(smol)
    d = json.loads((smol / "config.json").read_text())
    hcfg = transformers.LlamaConfig(**d, attn_implementation="eager")
    ref = transformers.LlamaForCausalLM(hcfg).float().eval()
    res = ref.load_state_dict(load_file(smol / "model.safetensors"), strict=False)
    assert not res.unexpected_keys and set(res.missing_keys) <= {"lm_head.weight"}
    ref.tie_weights()
    import tokenizers

    tok = tokenizers.Tokenizer.from_file(str(smol / "tokenizer.json"))
    return ours, ref, tok


@pytest.mark.poids
def test_smollm2_logits_egaux_a_transformers(deux_smol):
    ours, ref, tok = deux_smol
    assert not ours.training
    assert next(ours.parameters()).dtype == torch.float32  # bfloat16 du fichier -> float32
    ids = torch.tensor([tok.encode("The capital of France is Paris, and the capital of").ids])
    with torch.no_grad():
        a, b = ours(ids), ref(ids).logits
    assert (a - b).abs().max() <= 1e-5 * b.abs().max()  # mesuré : 0 exactement (CAP-S3-003)
    assert torch.equal(a.argmax(-1), b.argmax(-1))


@pytest.mark.poids
def test_smollm2_generation_avec_cache_egale_a_transformers(deux_smol):
    ours, ref, tok = deux_smol
    idx = torch.tensor([tok.encode("The capital of France is").ids])
    a = L3.generate(ours, idx, max_new_tokens=12, use_cache=True)
    b = idx
    with torch.no_grad():
        for _ in range(12):
            b = torch.cat([b, ref(b).logits[:, -1].argmax(-1, keepdim=True)], dim=1)
    assert torch.equal(a, b)


@pytest.mark.gpu
@pytest.mark.poids
def test_smollm2_sur_gpu(smol):
    cpu = L3.from_pretrained(smol)
    gpu = L3.from_pretrained(smol, device="cuda")
    assert next(gpu.parameters()).device.type == "cuda"
    idx = torch.tensor([[504, 3575, 282, 4649, 314]])
    with torch.no_grad():
        a, b = cpu(idx), gpu(idx.cuda()).cpu()
    assert (a - b).abs().max() <= 1e-4 * a.abs().max()
