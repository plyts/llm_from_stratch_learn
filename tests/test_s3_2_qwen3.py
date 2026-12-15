"""S3-2 Qwen3 : QK-norm, head_dim découplé, réglages, gabarit de conversation.

Écrits AVANT le code (tests d'abord). La même suite tourne sur la page blanche :
    uv run python porte.py test S3-2

Qwen3 reprend le Llama de S3-1 (RMSNorm, RoPE, SwiGLU, GQA, cache KV) et change peu de choses :
une RMSNorm sur q et sur k dans chaque tête (QK-norm), une taille de tête fixée par la config et non
plus déduite de d_model, d'autres réglages (theta 1e6, eps 1e-6), un gabarit de conversation.

Oracles indépendants de notre code :
  - des propriétés mathématiques (scores invariants à l'échelle de W_q et W_k, borne des scores,
    cache KV = calcul complet) ;
  - le tenseur doré golden/S3-2 (mini-Qwen3, logits calculés à la main en float64) ;
  - la bibliothèque transformers (classes Qwen3 de Hugging Face), sur des modèles miniatures à poids
    aléatoires et sur les vrais poids de Qwen3-0.6B (licence Apache-2.0), tokeniseur compris.
Les tests marqués « poids » demandent les vrais fichiers (1,5 Go) :
    uv run python scripts/telecharger_qwen3.py
"""

import hashlib
import json
import math
from pathlib import Path

import pytest
import torch
from portelib.impl import load
from s3 import s3_1_llama as L3  # le Llama de référence de S3-1, pour comparer
from safetensors.torch import load_file

Q3 = load("s3.s3_2_qwen3")
ROOT = Path(__file__).resolve().parents[1]
QWEN = ROOT / "data" / "weights" / "qwen3-0.6B"
SHA256 = "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
QWEN3_06B = {  # config.json de Qwen/Qwen3-0.6B (révision c1899de), champs utiles
    "vocab_size": 151936,
    "hidden_size": 1024,
    "num_hidden_layers": 28,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "intermediate_size": 3072,
    "rope_theta": 1000000,
    "rope_scaling": None,
    "rms_norm_eps": 1e-06,
    "max_position_embeddings": 40960,
    "tie_word_embeddings": True,
    "attention_bias": False,
}


def mini_cfg(**kw):
    base = dict(
        vocab_size=23,
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,  # découplé : 32 / 4 = 8, mais la config dit 16
        hidden_dim=40,
        rope_theta=1e6,
        rms_eps=1e-6,
        context_length=64,
        tie_embeddings=False,
    )
    base.update(kw)
    return Q3.Qwen3Config(**base)


def hf_twin(cfg, seed=0):
    """La classe Hugging Face instanciée avec la même configuration, poids aléatoires perturbés."""
    import transformers  # dépendance de dev (uv sync) : absente -> échec, jamais un saut

    hcfg = transformers.Qwen3Config(
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.d_model,
        intermediate_size=cfg.hidden_dim,
        num_hidden_layers=cfg.n_layers,
        num_attention_heads=cfg.n_heads,
        num_key_value_heads=cfg.n_kv_heads,
        head_dim=cfg.head_dim,
        max_position_embeddings=cfg.context_length,
        rms_norm_eps=cfg.rms_eps,
        rope_theta=cfg.rope_theta,
        tie_word_embeddings=cfg.tie_embeddings,
        bos_token_id=None,
        eos_token_id=None,
        pad_token_id=None,
        attn_implementation="eager",
    )
    torch.manual_seed(seed)
    ref = transformers.Qwen3ForCausalLM(hcfg).eval()
    with torch.no_grad():
        for p in ref.parameters():
            p.add_(torch.randn_like(p) * 0.2)  # gains non triviaux (initialisés à 1)
    return ref


def mini_attn(seed=0, **kw):
    """Une attention QK-norm aux gains aléatoires (loin de 1) et ses cos, sin pour T positions."""
    cfg = mini_cfg(**kw)
    torch.manual_seed(seed)
    attn = Q3.QKNormAttention(cfg).eval()
    with torch.no_grad():
        attn.q_norm.weight.uniform_(0.5, 2.0)
        attn.k_norm.weight.uniform_(0.5, 2.0)
    return cfg, attn


def cos_sin(cfg, T, start=0):
    inv = L3.rope_inv_freq(cfg.head_dim, cfg.rope_theta)
    return L3.rope_cos_sin(torch.arange(start, start + T), inv)


# ------------------------------------------------------------------ 4.1 QK-norm


def test_qk_norm_une_rmsnorm_par_tete_gains_partages():
    cfg, attn = mini_attn()
    assert attn.q_norm.weight.shape == attn.k_norm.weight.shape == (cfg.head_dim,)
    with torch.no_grad():
        attn.q_norm.weight.fill_(1.0)
        attn.k_norm.weight.fill_(1.0)
    x = torch.randn(2, 5, cfg.d_model) * 3
    cos, sin = cos_sin(cfg, 5)
    with torch.no_grad():
        q, k, v = attn.qkv(x, cos, sin)
    assert q.shape == (2, cfg.n_heads, 5, cfg.head_dim)
    assert k.shape == v.shape == (2, cfg.n_kv_heads, 5, cfg.head_dim)
    # gains à 1 : chaque tête de q et de k a une racine carrée moyenne de 1 (RoPE garde la norme)
    rms = lambda t: t.pow(2).mean(-1).sqrt()  # noqa: E731
    assert torch.allclose(rms(q), torch.ones_like(rms(q)), atol=1e-4)
    assert torch.allclose(rms(k), torch.ones_like(rms(k)), atol=1e-4)
    assert not torch.allclose(rms(v), torch.ones_like(rms(v)), atol=1e-2)  # v n'est pas normé


def test_qk_norm_eps_de_la_config():
    cfg, attn = mini_attn(seed=5)
    with torch.no_grad():
        attn.q_norm.weight.fill_(1.0)
        attn.k_norm.weight.fill_(1.0)
        attn.q_proj.weight.mul_(1e-3)  # q minuscule : mean(q²) du même ordre que eps = 1e-6
    x = torch.randn(1, 3, cfg.d_model)
    cos, sin = cos_sin(cfg, 3)  # position 0 : cos = 1, sin = 0, q non tourné
    with torch.no_grad():
        q, _, _ = attn.qkv(x, cos, sin)
        raw = attn.q_proj(x).view(1, 3, cfg.n_heads, cfg.head_dim).transpose(1, 2)
    ms = raw.pow(2).mean(-1, keepdim=True)
    assert float(ms.mean()) < 1e-4  # sinon eps ne compterait pas et le test ne prouverait rien
    attendu = raw / torch.sqrt(ms + cfg.rms_eps)
    assert torch.allclose(q[:, :, 0], attendu[:, :, 0], atol=1e-5)
    assert not torch.allclose(q[:, :, 0], (raw / torch.sqrt(ms + 1e-5))[:, :, 0], atol=1e-3)


def test_qk_norm_avant_rope():
    cfg, attn = mini_attn(seed=1)
    B, T = 2, 6
    x = torch.randn(B, T, cfg.d_model)
    cos, sin = cos_sin(cfg, T, start=3)
    with torch.no_grad():
        q, k, _ = attn.qkv(x, cos, sin)
        raw_q = attn.q_proj(x).view(B, T, cfg.n_heads, cfg.head_dim)
        raw_k = attn.k_proj(x).view(B, T, cfg.n_kv_heads, cfg.head_dim)
        avant_q = L3.apply_rope(attn.q_norm(raw_q).transpose(1, 2), cos, sin)
        avant_k = L3.apply_rope(attn.k_norm(raw_k).transpose(1, 2), cos, sin)
        apres_q = attn.q_norm(L3.apply_rope(raw_q.transpose(1, 2), cos, sin))
    assert torch.allclose(q, avant_q, atol=1e-6) and torch.allclose(k, avant_k, atol=1e-6)
    # l'autre ordre donne autre chose dès que les gains diffèrent d'une paire RoPE à l'autre
    assert (q - apres_q).abs().max() > 1e-2


def test_head_dim_decouple_de_d_model():
    cfg, attn = mini_attn()
    assert cfg.head_dim == 16 != cfg.d_model // cfg.n_heads
    assert attn.q_proj.weight.shape == (cfg.n_heads * 16, cfg.d_model)  # 64 x 32 : plus large
    assert attn.k_proj.weight.shape == attn.v_proj.weight.shape == (cfg.n_kv_heads * 16, 32)
    assert attn.o_proj.weight.shape == (cfg.d_model, cfg.n_heads * 16)  # revient à d_model
    assert Q3.Qwen3Config().head_dim == 128 and Q3.Qwen3Config().d_model // 16 == 64


def test_attention_sans_biais_et_causale():
    cfg, attn = mini_attn(seed=2)
    assert all(m.bias is None for m in (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj))
    x = torch.randn(1, 7, cfg.d_model)
    cos, sin = cos_sin(cfg, 7)
    with torch.no_grad():
        a = attn(x, cos, sin)
        x2 = x.clone()
        x2[:, 4:] += torch.randn(1, 3, cfg.d_model)  # changer le futur ne change pas le passé
        b = attn(x2, cos, sin)
    assert a.shape == x.shape
    assert torch.allclose(a[:, :4], b[:, :4], atol=1e-6) and not torch.allclose(a[:, 4:], b[:, 4:])


# ------------------------------------------------------------------ 4.2 des scores bornés


def test_scores_invariants_a_l_echelle_de_wq_et_wk():
    cfg, attn = mini_attn(seed=3)
    x = torch.randn(2, 8, cfg.d_model)
    cos, sin = cos_sin(cfg, 8)
    with torch.no_grad():
        a = attn(x, cos, sin)
        attn.q_proj.weight.mul_(10.0)
        attn.k_proj.weight.mul_(7.0)
        b = attn(x, cos, sin)
    assert torch.allclose(a, b, atol=1e-5, rtol=1e-4)
    # sans QK-norm (le Llama de S3-1, mêmes poids), la même mise à l'échelle change tout
    lcfg = L3.LlamaConfig(
        vocab_size=23, d_model=64, n_layers=1, n_heads=4, n_kv_heads=2, hidden_dim=40
    )
    llama = L3.GQAttention(lcfg).eval()
    y = torch.randn(2, 8, 64)
    cs = L3.rope_cos_sin(torch.arange(8), L3.rope_inv_freq(16, 1e6))
    with torch.no_grad():
        c = llama(y, *cs)
        llama.q_proj.weight.mul_(10.0)
        llama.k_proj.weight.mul_(7.0)
        d = llama(y, *cs)
    assert not torch.allclose(c, d, atol=1e-2)


def test_borne_des_scores():
    cfg, attn = mini_attn(seed=4)
    borne = Q3.qk_score_bound(attn)
    gq, gk = attn.q_norm.weight.detach().abs().max(), attn.k_norm.weight.detach().abs().max()
    assert math.isclose(borne, float(gq * gk) * math.sqrt(cfg.head_dim), rel_tol=1e-6)
    x = torch.randn(3, 10, cfg.d_model) * 1000.0  # entrée énorme : les scores restent bornés
    cos, sin = cos_sin(cfg, 10)
    with torch.no_grad():
        attn.q_proj.weight.mul_(50.0)
        q, k, _ = attn.qkv(x, cos, sin)
    k = L3.repeat_kv(k, cfg.n_heads // cfg.n_kv_heads)
    scores = q @ k.transpose(-2, -1) / math.sqrt(cfg.head_dim)
    assert scores.abs().max() <= borne * (1 + 1e-5)
    assert scores.abs().max() > 0.1 * borne  # la borne n'est pas absurde (même ordre de grandeur)


# ------------------------------------------------------------------ 4.3 nombre de paramètres


def test_nombre_de_parametres():
    for tie in (False, True):
        cfg = mini_cfg(tie_embeddings=tie)
        m = Q3.Qwen3Model(cfg)
        n = sum(p.numel() for p in m.parameters())
        assert Q3.count_params(cfg) == n == sum(p.numel() for p in hf_twin(cfg).parameters())
    m = Q3.Qwen3Model(mini_cfg(tie_embeddings=True))
    assert m.lm_head.weight is m.embed_tokens.weight
    assert Q3.count_params(Q3.Qwen3Config()) == 596_049_920  # Qwen3-0.6B, tête liée


# ------------------------------------------------------------------ 4.4 réglages


def test_config_depuis_config_json():
    c = Q3.config_from_hf(QWEN3_06B)
    assert (c.vocab_size, c.d_model, c.n_layers, c.n_heads, c.n_kv_heads, c.head_dim) == (
        151936,
        1024,
        28,
        16,
        8,
        128,
    )
    assert (c.hidden_dim, c.rope_theta, c.rms_eps, c.context_length) == (3072, 1e6, 1e-6, 40960)
    assert c.tie_embeddings is True
    assert c == Q3.Qwen3Config()  # les valeurs par défaut sont celles de Qwen3-0.6B
    sans_hd = {k: v for k, v in QWEN3_06B.items() if k != "head_dim"}
    assert Q3.config_from_hf(sans_hd).head_dim == 64  # absent : d_model / n_heads
    rp = {k: v for k, v in QWEN3_06B.items() if k != "rope_theta"}
    rp["rope_parameters"] = {"rope_type": "default", "rope_theta": 5e5}
    assert Q3.config_from_hf(rp).rope_theta == 5e5
    with pytest.raises(ValueError, match="biais"):
        Q3.config_from_hf({**QWEN3_06B, "attention_bias": True})  # Qwen2 : biais q, k, v


# ------------------------------------------------------------------ 4.5 cache KV


def test_cache_kv_prefill_puis_un_jeton_egal_au_calcul_complet():
    torch.manual_seed(10)
    m = Q3.Qwen3Model(mini_cfg()).eval()
    idx = torch.randint(0, 23, (2, 9))
    with torch.no_grad():
        full = m(idx)
        cache = Q3.KVCache()
        parts = [m(idx[:, :5], cache=cache)]
        for t in range(5, 9):
            parts.append(m(idx[:, t : t + 1], cache=cache))
    assert cache.length == 9
    assert torch.allclose(torch.cat(parts, dim=1), full, atol=1e-5)


def test_cache_kv_taille_avec_head_dim_decouple():
    cfg = mini_cfg()
    m = Q3.Qwen3Model(cfg).eval()
    cache = Q3.KVCache()
    with torch.no_grad():
        m(torch.zeros(3, 7, dtype=torch.long), cache=cache)
    k, v = cache.layers[1]
    assert k.shape == v.shape == (3, cfg.n_kv_heads, 7, 16)  # head_dim de la config, pas 32 / 4
    assert cache.nbytes() == Q3.kv_cache_bytes(cfg, T=7, batch=3, bytes_per=4)
    assert Q3.kv_cache_bytes(Q3.Qwen3Config(), T=8192) == 2 * 28 * 8 * 8192 * 128 * 2


def test_generation_avec_et_sans_cache_identiques():
    cfg = mini_cfg()
    m = Q3.load_hf_weights(Q3.Qwen3Model(cfg).eval(), hf_twin(cfg, seed=11).state_dict())
    idx = torch.randint(0, 23, (2, 4), generator=torch.Generator().manual_seed(11))
    a = Q3.generate(m, idx, max_new_tokens=10, use_cache=True)
    b = Q3.generate(m, idx, max_new_tokens=10, use_cache=False)
    assert a.shape == (2, 14) and torch.equal(a[:, :4], idx)
    assert len(set(a[:, 4:].flatten().tolist())) > 2  # suite variée : un mot répété ne prouve rien
    assert torch.equal(a, b)


# ------------------------------------------------------------------ 4.6 le modèle complet


def test_noms_des_parametres_comme_transformers():
    cfg = mini_cfg()
    ours = set(Q3.Qwen3Model(cfg).state_dict())
    hf = {k.removeprefix("model.") for k in hf_twin(cfg).state_dict()}
    assert ours == hf
    assert {"layers.0.self_attn.q_norm.weight", "layers.1.self_attn.k_norm.weight"} <= ours
    assert not any(k.endswith("bias") for k in ours)


@pytest.mark.parametrize(
    "kw",
    [
        {},
        {"tie_embeddings": True},
        {"n_kv_heads": 1},  # MQA
        {"n_kv_heads": 4},  # MHA
        {"head_dim": 8},  # taille de tête « naturelle » : 32 / 4
    ],
    ids=["gqa", "liee", "mqa", "mha", "head_dim_8"],
)
def test_logits_egaux_a_transformers(kw):
    cfg = mini_cfg(**kw)
    ref = hf_twin(cfg)
    m = Q3.Qwen3Model(cfg).eval()
    Q3.load_hf_weights(m, ref.state_dict())
    idx = torch.randint(0, 23, (3, 40), generator=torch.Generator().manual_seed(12))
    with torch.no_grad():
        a, b = m(idx), ref(idx).logits
    assert torch.allclose(a, b, atol=1e-5, rtol=0)


def test_tenseur_dore():
    g = load_file(ROOT / "golden" / "S3-2" / "qwen3_mini.safetensors")
    V, C, L, h, kv, hd, H, ctx = (int(v) for v in g["cfg"])
    theta, eps = (float(v) for v in g["hyper"])
    cfg = Q3.Qwen3Config(
        vocab_size=V,
        d_model=C,
        n_layers=L,
        n_heads=h,
        n_kv_heads=kv,
        head_dim=hd,
        hidden_dim=H,
        rope_theta=theta,
        rms_eps=eps,
        context_length=ctx,
        tie_embeddings=True,
    )
    m = Q3.Qwen3Model(cfg).eval()
    Q3.load_hf_weights(m, {k[len("hf.") :]: v for k, v in g.items() if k.startswith("hf.")})
    with torch.no_grad():
        out = m(g["idx"])
    assert torch.allclose(out, g["out"], atol=1e-5, rtol=0)


def test_tete_liee_presente_dans_le_fichier():
    cfg = mini_cfg(tie_embeddings=True)
    sd = dict(hf_twin(cfg).state_dict())  # comme Qwen3-0.6B : lm_head stockée, égale à l'embedding
    assert torch.equal(sd["lm_head.weight"], sd["model.embed_tokens.weight"])
    m = Q3.load_hf_weights(Q3.Qwen3Model(cfg), sd)
    assert m.lm_head.weight is m.embed_tokens.weight
    faux = {**sd, "lm_head.weight": sd["lm_head.weight"] + 1.0}  # liée, mais différente
    with pytest.raises(ValueError, match="lm_head"):
        Q3.load_hf_weights(Q3.Qwen3Model(cfg), faux)


def test_cle_manquante_tout_ou_rien():
    cfg = mini_cfg()
    sd = dict(hf_twin(cfg).state_dict())
    m = Q3.Qwen3Model(cfg)
    avant = {k: v.clone() for k, v in m.state_dict().items()}
    manque = {k: v for k, v in sd.items() if k != "model.layers.1.self_attn.q_norm.weight"}
    with pytest.raises(KeyError, match=r"layers\.1\.self_attn\.q_norm\.weight"):
        Q3.load_hf_weights(m, manque)  # un Llama de S3-1 n'a pas de q_norm : refusé, pas ignoré
    faux = {**sd, "model.layers.0.self_attn.k_norm.weight": torch.ones(8)}
    with pytest.raises(ValueError, match="k_norm"):
        Q3.load_hf_weights(m, faux)  # gain de taille d_model / n_heads au lieu de head_dim
    assert all(torch.equal(avant[k], v) for k, v in m.state_dict().items())


# ------------------------------------------------------------------ 4.7 gabarit de conversation


def test_gabarit_un_message():
    msgs = [{"role": "user", "content": "Bonjour"}]
    debut = "<|im_start|>user\nBonjour<|im_end|>\n<|im_start|>assistant\n"
    assert Q3.chat_prompt(msgs) == debut  # réflexion permise : le modèle ouvre <think> lui-même
    assert Q3.chat_prompt(msgs, enable_thinking=False) == debut + "<think>\n\n</think>\n\n"
    sans_invite = "<|im_start|>user\nBonjour<|im_end|>\n"
    assert Q3.chat_prompt(msgs, add_generation_prompt=False) == sans_invite


def test_gabarit_systeme_et_historique_sans_raisonnement():
    msgs = [
        {"role": "system", "content": "Réponds en français."},
        {"role": "user", "content": "2 + 2 ?"},
        {"role": "assistant", "content": "<think>\nDeux plus deux.\n</think>\n\n4"},
        {"role": "user", "content": "Et 3 + 3 ?"},
    ]
    attendu = (
        "<|im_start|>system\nRéponds en français.<|im_end|>\n"
        "<|im_start|>user\n2 + 2 ?<|im_end|>\n"
        "<|im_start|>assistant\n4<|im_end|>\n"  # le raisonnement des tours passés n'est pas renvoyé
        "<|im_start|>user\nEt 3 + 3 ?<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    assert Q3.chat_prompt(msgs, enable_thinking=False) == attendu


def test_gabarit_hors_perimetre_refuse():
    with pytest.raises(ValueError):
        Q3.chat_prompt([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}])
    with pytest.raises(ValueError):
        Q3.chat_prompt([{"role": "tool", "content": "{}"}])
    with pytest.raises(ValueError):
        Q3.chat_prompt([])


# ------------------------------------------------------------------ vrais poids : Qwen3-0.6B


@pytest.fixture(scope="module")
def qwen():
    if not (QWEN / "model.safetensors").exists():
        pytest.fail("poids absents : lance d'abord  uv run python scripts/telecharger_qwen3.py")
    return QWEN


@pytest.mark.poids
def test_fichier_qwen3_intact(qwen):
    h = hashlib.sha256()
    with (qwen / "model.safetensors").open("rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    assert h.hexdigest() == SHA256
    cfg = Q3.config_from_hf(json.loads((qwen / "config.json").read_text()))
    assert cfg == Q3.Qwen3Config()
    assert Q3.count_params(cfg) == 596_049_920


@pytest.mark.poids
def test_gabarit_egal_a_transformers(qwen):
    import transformers

    tok = transformers.AutoTokenizer.from_pretrained(str(qwen))
    convs = [
        [{"role": "user", "content": "Bonjour"}],
        [
            {"role": "system", "content": "Tu es bref."},
            {"role": "user", "content": "Capitale de la France ?"},
            {"role": "assistant", "content": "<think>\nfacile\n</think>\n\nParis."},
            {"role": "user", "content": "Et de l'Italie ?"},
        ],
        [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b"},
            {"role": "system", "content": "c"},  # système en cours de route : un tour normal
            {"role": "user", "content": "d"},
        ],
    ]
    for msgs in convs:
        for think in (True, False):
            for gen in (True, False):
                ref = tok.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=gen, enable_thinking=think
                )
                assert Q3.chat_prompt(msgs, add_generation_prompt=gen, enable_thinking=think) == ref


@pytest.fixture(scope="module")
def deux_qwen(qwen):
    import transformers

    ours = Q3.from_pretrained(qwen)
    ref = transformers.Qwen3ForCausalLM.from_pretrained(
        str(qwen), dtype=torch.float32, attn_implementation="eager"
    ).eval()
    tok = Q3.load_tokenizer(qwen)
    return ours, ref, tok


@pytest.mark.poids
def test_jetons_speciaux(deux_qwen):
    _, _, tok = deux_qwen
    ids = tok.encode("<|im_start|>user\nBonjour<|im_end|>\n").ids
    assert ids[0] == 151644 and ids[-2] == 151645  # un seul jeton chacun, pas découpés en morceaux
    assert (tok.token_to_id("<think>"), tok.token_to_id("</think>")) == (151667, 151668)


@pytest.mark.poids
def test_qwen3_logits_egaux_a_transformers(deux_qwen):
    ours, ref, tok = deux_qwen
    assert not ours.training
    assert next(ours.parameters()).dtype == torch.float32  # bfloat16 du fichier -> float32
    assert ours.lm_head.weight is ours.embed_tokens.weight  # le doublon du fichier n'est pas gardé
    for text in ["The capital of France is Paris, and the capital of", "Le chat dort sur le"]:
        ids = torch.tensor([tok.encode(text).ids])
        with torch.no_grad():
            a, b = ours(ids), ref(ids).logits
        # mesuré : 1,3e-05 à 4,9e-05 pour |logit| ≈ 20 (CAP-S3-007) ; cause vérifiée : nous divisons
        # par sqrt(128), transformers multiplie par 128 ** -0.5 (pas le même float32) -> 0 sinon
        assert (a - b).abs().max() <= 1e-5 * b.abs().max()
        assert torch.equal(a.argmax(-1), b.argmax(-1))


@pytest.mark.poids
def test_qwen3_conversation_gloutonne_egale_a_transformers(deux_qwen):
    ours, ref, tok = deux_qwen
    msgs = [{"role": "user", "content": "What is the capital of France? Answer in one word."}]
    idx = torch.tensor([tok.encode(Q3.chat_prompt(msgs, enable_thinking=False)).ids])
    a = Q3.generate(ours, idx, max_new_tokens=12, use_cache=True)
    b = idx
    with torch.no_grad():
        for _ in range(a.shape[1] - idx.shape[1]):
            b = torch.cat([b, ref(b).logits[:, -1].argmax(-1, keepdim=True)], dim=1)
    assert torch.equal(a, b)


@pytest.mark.poids
def test_qwen3_chat_s_arrete_a_im_end(deux_qwen):
    ours, ref, tok = deux_qwen
    msgs = [{"role": "user", "content": "Name one primary color. One word."}]
    rep = Q3.chat(ours, tok, msgs, max_new_tokens=16)  # réflexion coupée par défaut
    b = torch.tensor([tok.encode(Q3.chat_prompt(msgs, enable_thinking=False)).ids])
    n0 = b.shape[1]
    with torch.no_grad():
        for _ in range(16):
            b = torch.cat([b, ref(b).logits[:, -1].argmax(-1, keepdim=True)], dim=1)
            if int(b[0, -1]) == tok.token_to_id("<|im_end|>"):
                break
    assert int(b[0, -1]) == 151645  # transformers aussi s'arrête avant 16 jetons
    assert rep == tok.decode(b[0, n0:].tolist(), skip_special_tokens=True)
    assert rep.strip() and "<think>" not in rep and "im_end" not in rep


@pytest.mark.gpu
@pytest.mark.poids
def test_qwen3_sur_gpu(qwen):
    cpu = Q3.from_pretrained(qwen)
    gpu = Q3.from_pretrained(qwen, device="cuda")
    assert next(gpu.parameters()).device.type == "cuda"
    idx = torch.tensor([[785, 6722, 315, 9625, 374]])
    with torch.no_grad():
        a, b = cpu(idx), gpu(idx.cuda()).cpu()
    assert (a - b).abs().max() <= 1e-4 * a.abs().max()
