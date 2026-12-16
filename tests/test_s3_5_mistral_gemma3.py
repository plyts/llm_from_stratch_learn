"""S3-5 Mistral et Gemma 3 : fenêtre partout, cache circulaire, normes sandwich, (1 + w), √d, GeGLU.

Écrits AVANT le code (tests d'abord). La même suite tourne sur la page blanche :
    uv run python porte.py test S3-5

Mistral 7B = le Llama de S3-1 avec une fenêtre glissante sur TOUTES les couches ; son cache est un
tableau circulaire de taille fixe : la position p va dans la case p mod (W - 1).
Gemma 3 garde les têtes groupées et RoPE, et change presque tout le reste : une RMSNorm avant ET après
chaque branche (normes « sandwich »), des gains 1 + w (w initialisé à 0), un embedding multiplié par
√d, un MLP GeGLU (gelu tanh), une QK-norm tête par tête, une échelle query_pre_attn_scalar^(-1/2),
cinq couches locales pour une globale, avec un RoPE par type de couche, et un plafond tanh optionnel
des logits finaux.

Oracles indépendants de notre code :
  - des propriétés (case = position mod capacité, mémoire constante sans réallocation, cache par
    morceaux = calcul complet, branche à entrée normée et sortie de taille fixée) ;
  - le tenseur doré golden/S3-5 (mini-Gemma 3, logits calculés à la main en float64) ;
  - la bibliothèque transformers (MistralForCausalLM, Gemma3ForCausalLM, Gemma3RMSNorm, ses
    configurations), sur des modèles miniatures à poids aléatoires : Mistral 7B (14,5 Go en bfloat16)
    ne tient pas en mémoire, et les poids de Gemma 3 demandent d'accepter une licence ;
  - le Llama de S3-1 : Mistral sans fenêtre doit lui être identique.
"""

import math

import pytest
import torch
from portelib.impl import load
from s3 import s3_1_llama as L3  # le Llama de S3-1, pour comparer
from safetensors.torch import load_file

MG = load("s3.s3_5_mistral_gemma3")
S, F = "sliding_attention", "full_attention"
MISTRAL_7B = {  # config.json de mistralai/Mistral-7B-v0.1, révision 27d67f1 (SHA-256 cf25cdf4…)
    "architectures": ["MistralForCausalLM"],
    "bos_token_id": 1,
    "eos_token_id": 2,
    "hidden_act": "silu",
    "hidden_size": 4096,
    "initializer_range": 0.02,
    "intermediate_size": 14336,
    "max_position_embeddings": 32768,
    "model_type": "mistral",
    "num_attention_heads": 32,
    "num_hidden_layers": 32,
    "num_key_value_heads": 8,
    "rms_norm_eps": 1e-05,
    "rope_theta": 10000.0,
    "sliding_window": 4096,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.34.0.dev0",
    "use_cache": True,
    "vocab_size": 32000,
}
MISTRAL_7B_TOTAL_SIZE = 14_483_464_192  # model.safetensors.index.json, même révision (bfloat16)


# ------------------------------------------------------------------ jumeaux transformers


def mistral_cfg(**kw):
    base = dict(
        vocab_size=29,
        d_model=32,
        n_layers=3,
        n_heads=4,
        n_kv_heads=2,
        hidden_dim=48,
        rope_theta=1e4,
        rms_eps=1e-5,
        context_length=64,
        tie_embeddings=False,
        sliding_window=4,
    )
    base.update(kw)
    return MG.MistralConfig(**base)


def gemma_cfg(**kw):
    """Mini-Gemma 3 : head_dim découplé (8 × 4 têtes = 32, d_model 24), échelle 1/√12 (≠ 1/√8),
    motif local / local / global / local, fenêtre de 4 jetons."""
    base = dict(
        vocab_size=31,
        d_model=24,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        head_dim=8,
        hidden_dim=40,
        rope_theta=1e6,
        rope_theta_local=1e4,
        rms_eps=1e-6,
        context_length=64,
        tie_embeddings=True,
        sliding_window=4,
        layer_types=(S, S, F, S),
        query_pre_attn_scalar=12,
    )
    base.update(kw)
    return MG.Gemma3Config(**base)


def _perturb(ref, seed):
    torch.manual_seed(seed)
    with torch.no_grad():
        for p in ref.parameters():
            p.add_(torch.randn_like(p) * 0.2)  # gains non triviaux (1 + w avec w ≠ 0)
    return ref.eval()


def _common(cfg):
    return dict(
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


def hf_twin(cfg, seed=0):
    """La classe Hugging Face (Mistral ou Gemma 3 texte) instanciée avec la même configuration."""
    import transformers  # dépendance de dev (uv sync) : absente -> échec, jamais un saut

    if isinstance(cfg, MG.MistralConfig):
        hcfg = transformers.MistralConfig(
            rope_theta=cfg.rope_theta, sliding_window=cfg.sliding_window, **_common(cfg)
        )
        cls = transformers.MistralForCausalLM
    else:
        full = {"rope_type": "default", "rope_theta": cfg.rope_theta}
        if cfg.rope_scaling:
            full.update(cfg.rope_scaling)
        hcfg = transformers.Gemma3TextConfig(
            head_dim=cfg.head_dim,
            query_pre_attn_scalar=cfg.query_pre_attn_scalar,
            sliding_window=cfg.sliding_window,
            layer_types=list(cfg.layer_types),
            rope_parameters={
                F: full,
                S: {"rope_type": "default", "rope_theta": cfg.rope_theta_local},
            },
            final_logit_softcapping=cfg.final_softcap,
            hidden_activation="gelu_pytorch_tanh",
            **_common(cfg),
        )
        cls = transformers.Gemma3ForCausalLM
    torch.manual_seed(seed)
    return _perturb(cls(hcfg), seed)


def our_model(cfg):
    return (MG.MistralModel if isinstance(cfg, MG.MistralConfig) else MG.Gemma3Model)(cfg).eval()


def twins(cfg, seed=0):
    ref = hf_twin(cfg, seed)
    m = our_model(cfg)
    MG.load_hf_weights(m, ref.state_dict())
    return m, ref


def ids(B, T, V=29, seed=0):
    return torch.randint(0, V, (B, T), generator=torch.Generator().manual_seed(seed))


def rope_for(hd, theta, T, start=0):
    inv = L3.rope_inv_freq(hd, theta)
    pos = torch.arange(start, start + T)
    return (*L3.rope_cos_sin(pos, inv), pos)


def feed(cache, layer, positions, window, kv=1, hd=2):
    """Pousse des jetons un par un ; k et v portent la valeur de leur position (lisible)."""
    seen = []
    for p in positions:
        k = torch.full((1, kv, 1, hd), float(p))
        seen.append(cache.update(layer, k, k.clone(), torch.tensor([p]), window))
    return seen


# ------------------------------------------------------------------ 4.1 Mistral : la fenêtre partout


def test_config_mistral_7b():
    cfg = MG.config_from_hf(MISTRAL_7B)
    assert isinstance(cfg, MG.MistralConfig)
    assert cfg == MG.MistralConfig()  # les valeurs par défaut sont celles de Mistral 7B v0.1
    assert (cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.n_kv_heads) == (4096, 32, 32, 8)
    assert (cfg.hidden_dim, cfg.vocab_size, cfg.sliding_window, cfg.head_dim) == (
        14336,
        32000,
        4096,
        128,
    )
    assert cfg.rms_eps == 1e-5 and cfg.rope_theta == 1e4 and not cfg.tie_embeddings
    assert cfg.layer_types == (S,) * 32  # toutes les couches glissent


def test_nombre_de_parametres_mistral_7b():
    import transformers

    cfg = MG.MistralConfig()
    n = MG.count_params(cfg)
    assert n == 7_241_732_096 == MISTRAL_7B_TOTAL_SIZE // 2  # bfloat16 : 2 octets par paramètre
    hcfg = transformers.MistralConfig(**{k: v for k, v in MISTRAL_7B.items() if k != "torch_dtype"})
    with torch.device("meta"):
        assert sum(p.numel() for p in transformers.MistralForCausalLM(hcfg).parameters()) == n


def test_champ_receptif_mistral_7b():
    # aucune couche globale : 32 couches qui reculent chacune d'au plus W - 1 = 4 095 positions
    assert MG.receptive_field(MG.MistralConfig()) == 32 * 4095 == 131_040
    assert MG.receptive_field(mistral_cfg(sliding_window=None)) == math.inf


def test_noms_mistral_comme_transformers():
    m, ref = twins(mistral_cfg())
    attendus = {k.removeprefix("model.") for k in ref.state_dict()}
    assert set(m.state_dict()) == attendus


@pytest.mark.parametrize(
    "kw",
    [
        {},
        {"n_kv_heads": 4},
        {"n_kv_heads": 1},
        {"sliding_window": 1},
        {"sliding_window": None},
        {"tie_embeddings": True},
    ],
    ids=["gqa", "mha", "mqa", "fenetre_1", "sans_fenetre", "liee"],
)
def test_mini_mistral_logits_egaux_a_transformers(kw):
    m, ref = twins(mistral_cfg(**kw), seed=3)
    idx = ids(2, 30, seed=3)  # 30 jetons pour une fenêtre de 4 : le masque compte
    with torch.no_grad():
        assert torch.allclose(m(idx), ref(idx).logits, atol=1e-5, rtol=0)


def test_mistral_sans_fenetre_egal_au_llama_de_s3_1():
    cfg = mistral_cfg(sliding_window=None)
    m, ref = twins(cfg, seed=4)
    llama = L3.LlamaModel(
        L3.LlamaConfig(
            vocab_size=cfg.vocab_size,
            d_model=cfg.d_model,
            n_layers=cfg.n_layers,
            n_heads=cfg.n_heads,
            n_kv_heads=cfg.n_kv_heads,
            hidden_dim=cfg.hidden_dim,
            rope_theta=cfg.rope_theta,
            rms_eps=cfg.rms_eps,
            context_length=cfg.context_length,
            tie_embeddings=False,
        )
    ).eval()
    L3.load_hf_weights(llama, ref.state_dict())
    idx = ids(2, 20, seed=4)
    with torch.no_grad():
        # même fonction ; S3-1 divise les scores par √hd, ici on multiplie par hd^(-1/2) comme
        # transformers : les arrondis diffèrent (2,8e-6 mesuré), d'où la tolérance float32
        assert torch.allclose(m(idx), llama(idx), atol=1e-5)
        fen = MG.MistralModel(mistral_cfg(sliding_window=4)).eval()
        MG.load_hf_weights(fen, ref.state_dict())
        assert not torch.allclose(fen(idx)[:, -1], llama(idx)[:, -1], atol=1e-3)  # T > W : coupe


# ------------------------------------------------------------------ 4.2 le cache circulaire


def test_anneau_case_egale_position_modulo_capacite():
    c = MG.RingKVCache()
    feed(c, 0, range(10), window=4)  # capacité W - 1 = 3
    assert c.positions(0).tolist() == [9, 7, 8]  # 9 % 3 = 0, 7 % 3 = 1, 8 % 3 = 2
    k, _, _ = c.layers[0]
    assert k[0, 0, :, 0].tolist() == [9.0, 7.0, 8.0]  # chaque jeton dans la case de sa position
    assert c.length == 10


def test_anneau_rend_ce_que_voit_le_pas():
    c = MG.RingKVCache()
    seen = feed(c, 0, range(10), window=4)
    ks, vs, ps = seen[-1]  # jeton 9 : les 3 cases (6, 7, 8 dans l'ordre des cases) puis lui-même
    assert sorted(ps.tolist()) == [6, 7, 8, 9] and ps[-1] == 9
    assert ks.shape == (1, 1, 4, 2) and torch.equal(ks[0, 0, :, 0], ps.float())
    assert torch.equal(vs, ks)


def test_anneau_cases_vides_jamais_rendues():
    c = MG.RingKVCache()
    seen = feed(c, 0, range(2), window=6)  # capacité 5, deux jetons seulement
    assert seen[1][2].tolist() == [0, 1]  # pas de case vide (position -1) dans ce que voit le pas
    assert c.positions(0).tolist() == [0, 1, -1, -1, -1]


def test_anneau_morceau_plus_long_que_la_capacite():
    c = MG.RingKVCache()
    k = torch.arange(10.0).view(1, 1, 10, 1)
    ks, _, ps = c.update(0, k, k.clone(), torch.arange(10), 4)
    assert ps.tolist() == list(range(10)) and ks.shape[2] == 10  # le morceau voit tout
    assert c.positions(0).tolist() == [9, 7, 8]  # seuls les 3 derniers restent


def test_anneau_memoire_constante_sans_reallocation():
    c = MG.RingKVCache()
    feed(c, 0, range(5), window=4, kv=2, hd=8)
    feed(c, 1, range(5), window=None, kv=2, hd=8)  # une couche globale : elle grandit
    ptr, n0 = c.layers[0][0].data_ptr(), c.nbytes()
    feed(c, 0, range(5, 200), window=4, kv=2, hd=8)
    feed(c, 1, range(5, 200), window=None, kv=2, hd=8)
    assert c.layers[0][0].data_ptr() == ptr  # le même tableau : écrit en place, jamais réalloué
    par_jeton = 2 * 2 * 8 * 4  # k et v, 2 têtes de 8, float32
    assert c.nbytes() - n0 == 195 * par_jeton  # seule la couche globale a grandi


def test_cache_bytes_formule_egale_mesure():
    cfg = gemma_cfg(sliding_window=5)
    m = our_model(cfg)
    cache = MG.RingKVCache()
    with torch.no_grad():
        m(ids(1, 23, V=31), cache=cache)
    assert cache.nbytes() == MG.kv_cache_bytes(cfg, 23, bytes_per=4)
    # 3 couches locales × 4 cases + 1 globale × 23 jetons ; 2 têtes kv de 8, k et v, float32
    assert MG.kv_cache_bytes(cfg, 23, bytes_per=4) == (3 * 4 + 23) * 2 * 2 * 8 * 4
    mis = MG.MistralConfig()
    assert MG.kv_cache_bytes(mis, 32768) == 32 * 4095 * 2 * 8 * 128 * 2  # bfloat16, plafonné
    # texte plus court que la fenêtre : l'anneau est déjà alloué entier (4 cases), pas 2
    court = MG.RingKVCache()
    with torch.no_grad():
        m(ids(1, 2, V=31), cache=court)
    assert court.nbytes() == MG.kv_cache_bytes(cfg, 2, bytes_per=4) == (3 * 4 + 2) * 2 * 2 * 8 * 4


@pytest.mark.parametrize("kind", ["mistral", "gemma3"])
def test_cache_par_morceaux_egal_au_calcul_complet(kind):
    cfg = mistral_cfg() if kind == "mistral" else gemma_cfg()
    m, _ = twins(cfg, seed=5)
    idx = ids(2, 17, V=cfg.vocab_size, seed=5)
    with torch.no_grad():
        full = m(idx)
        cache, parts, t = MG.RingKVCache(), [], 0
        for n in (5, 1, 1, 3, 1, 6):  # des morceaux plus courts et plus longs que la fenêtre
            parts.append(m(idx[:, t : t + n], cache=cache))
            t += n
    assert torch.allclose(torch.cat(parts, dim=1), full, atol=1e-5)


@pytest.mark.parametrize("kind,seed", [("mistral", 6), ("gemma3", 8)])
def test_generation_egale_a_transformers_avec_son_cache(kind, seed):
    # un mini-Gemma à tête liée recopie souvent son dernier jeton (l'embedding × √d domine le flux) :
    # graine choisie pour une suite variée ; l'égalité avec transformers tient sur 20 graines essayées
    cfg = mistral_cfg() if kind == "mistral" else gemma_cfg()
    m, ref = twins(cfg, seed=seed)
    idx = ids(1, 6, V=cfg.vocab_size, seed=seed)
    a = MG.generate(m, idx, max_new_tokens=14, use_cache=True)
    b = ref.generate(idx, max_new_tokens=14, do_sample=False, min_new_tokens=14)
    assert torch.equal(a, b)
    c = MG.generate(m, idx, max_new_tokens=14, use_cache=False)
    assert torch.equal(a, c)
    assert len(set(a[0, 6:].tolist())) > 2  # suite variée : un mot répété ne prouve rien


# ------------------------------------------------------------------ 4.3 RMSNorm (1 + w), sandwich


def test_rmsnorm_gemma_gain_un_plus_w():
    from transformers.models.gemma3.modeling_gemma3 import Gemma3RMSNorm

    n = MG.GemmaRMSNorm(16, eps=1e-6)
    assert torch.equal(n.weight, torch.zeros(16))  # w = 0 au départ : gain 1
    x = torch.randn(3, 5, 16) * 4
    rms = x.pow(2).mean(-1, keepdim=True).add(1e-6).rsqrt()
    assert torch.allclose(n(x), x * rms, atol=1e-6)
    with torch.no_grad():
        n.weight.copy_(torch.randn(16) * 0.3)
        llama = L3.RMSNorm(16, eps=1e-6)
        llama.weight.copy_(1 + n.weight)
        ref = Gemma3RMSNorm(16, eps=1e-6)
        ref.weight.copy_(n.weight)
    assert torch.allclose(n(x), llama(x), atol=1e-6)  # même fonction que Llama avec gain 1 + w
    assert torch.equal(n(x), ref(x))
    xb = x.bfloat16()
    assert torch.equal(n(xb), ref(xb))  # bfloat16 : (1 + w) en float32, un seul arrondi


def test_bloc_gemma_normes_sandwich():
    cfg = gemma_cfg()
    m, _ = twins(cfg, seed=7)
    block = m.layers[0]
    noms = {n for n, _ in block.named_parameters() if n.endswith("norm.weight")}
    assert noms == {
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "pre_feedforward_layernorm.weight",
        "post_feedforward_layernorm.weight",
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
    }
    x = torch.randn(2, 7, cfg.d_model)
    cos, sin, pos = rope_for(cfg.head_dim, cfg.rope_theta_local, 7)
    with torch.no_grad():
        h = x + block.post_attention_layernorm(
            block.self_attn(block.input_layernorm(x), cos, sin, pos)
        )
        attendu = h + block.post_feedforward_layernorm(
            block.mlp(block.pre_feedforward_layernorm(h))
        )
        assert torch.allclose(block(x, cos, sin, pos), attendu, atol=1e-6)


def test_branche_sandwich_entree_normee_et_sortie_de_taille_fixee():
    cfg = gemma_cfg()
    m, _ = twins(cfg, seed=8)
    block = m.layers[0]
    with torch.no_grad():
        block.post_attention_layernorm.weight.zero_()  # gain 1 + 0 = 1
    cos, sin, pos = rope_for(cfg.head_dim, cfg.rope_theta_local, 6)
    x = torch.randn(2, 6, cfg.d_model)
    rms = lambda t: t.pow(2).mean(-1).sqrt()  # noqa: E731
    with torch.no_grad():
        a = block.post_attention_layernorm(block.self_attn(block.input_layernorm(x), cos, sin, pos))
        for c in (1.0, 30.0, 1e3):
            b = block.post_attention_layernorm(
                block.self_attn(block.input_layernorm(c * x), cos, sin, pos)
            )
            assert torch.allclose(a, b, atol=1e-4)  # la branche ne voit pas l'échelle de x
            assert torch.allclose(rms(b), torch.ones(2, 6), atol=1e-3)  # sortie de RMS 1


# ------------------------------------------------------------------ 4.4 √d et GeGLU


def test_embedding_multiplie_par_racine_de_d():
    from transformers.models.gemma3.modeling_gemma3 import Gemma3TextScaledWordEmbedding

    cfg = gemma_cfg(d_model=640, n_heads=4, head_dim=8)
    m = our_model(cfg)
    idx = ids(2, 5, V=31)
    with torch.no_grad():
        assert torch.allclose(m.embed_tokens(idx), m.embed_tokens.weight[idx] * math.sqrt(640))
        ref = Gemma3TextScaledWordEmbedding(31, 640, None, embed_scale=640**0.5)
        ref.weight.copy_(m.embed_tokens.weight)
        e, r = m.embed_tokens.bfloat16(), ref.bfloat16()
        # √640 = 25,298… devient 25,25 en bfloat16 : on multiplie par le facteur ARRONDI, comme
        # transformers ; le facteur exact donnerait d'autres bits
        assert torch.equal(e(idx), r(idx))
        assert torch.tensor(640**0.5, dtype=torch.bfloat16).item() == 25.25


def test_tete_liee_sans_racine_de_d():
    cfg = gemma_cfg()
    m, _ = twins(cfg, seed=9)
    assert m.lm_head.weight is m.embed_tokens.weight
    idx = ids(1, 5, V=31, seed=9)
    with torch.no_grad():
        h = m.embed_tokens(idx)
        cos, sin = {}, {}
        for kind, inv in m.inv_freq.items():
            cos[kind], sin[kind] = L3.rope_cos_sin(torch.arange(5), inv)
        for i, block in enumerate(m.layers):
            t = cfg.layer_types[i]
            h = block(h, cos[t], sin[t], torch.arange(5))
        attendu = m.norm(h) @ m.embed_tokens.weight.T  # la matrice brute, pas × √d
        assert torch.allclose(m(idx), attendu, atol=1e-5)


def test_geglu_gelu_tanh():
    from transformers.models.gemma3.modeling_gemma3 import Gemma3MLP

    cfg = gemma_cfg()
    torch.manual_seed(10)
    mlp = MG.GeGLU(cfg.d_model, cfg.hidden_dim)
    x = torch.randn(3, cfg.d_model) * 2
    with torch.no_grad():
        a, u = mlp.gate_proj(x), mlp.up_proj(x)
        tanh = torch.nn.functional.gelu(a, approximate="tanh")
        assert torch.allclose(mlp(x), mlp.down_proj(tanh * u), atol=1e-6)
        exact = mlp.down_proj(torch.nn.functional.gelu(a) * u)
        assert (mlp(x) - exact).abs().max() > 1e-5  # l'approximation tanh n'est pas gelu exacte
        ref = Gemma3MLP(hf_twin(cfg).config)
        ref.load_state_dict(mlp.state_dict())
        assert torch.allclose(mlp(x), ref(x), atol=1e-6)


# ------------------------------------------------------------------ 4.5 l'attention de Gemma 3


def test_qk_norm_tete_par_tete_avant_rope():
    cfg = gemma_cfg()
    m, _ = twins(cfg, seed=11)
    attn = m.layers[0].self_attn
    assert attn.q_norm.weight.shape == (cfg.head_dim,) == attn.k_norm.weight.shape  # partagés
    assert attn.q_proj.weight.shape == (cfg.n_heads * cfg.head_dim, cfg.d_model)  # 32 ≠ 24
    x = torch.randn(1, 5, cfg.d_model)
    cos, sin, _ = rope_for(cfg.head_dim, cfg.rope_theta_local, 5)
    with torch.no_grad():
        q, k, v = attn.qkv(x, cos, sin)
        tq = attn.q_norm(attn.q_proj(x).view(1, 5, cfg.n_heads, cfg.head_dim)).transpose(1, 2)
        tk = attn.k_norm(attn.k_proj(x).view(1, 5, cfg.n_kv_heads, cfg.head_dim)).transpose(1, 2)
    assert torch.allclose(q, L3.apply_rope(tq, cos, sin), atol=1e-6)
    assert torch.allclose(k, L3.apply_rope(tk, cos, sin), atol=1e-6)
    assert v.shape == (1, cfg.n_kv_heads, 5, cfg.head_dim)


def test_echelle_query_pre_attn_scalar():
    cfg = gemma_cfg()
    m, ref = twins(cfg, seed=12)
    attn = m.layers[2].self_attn  # couche globale : aucune fenêtre
    assert attn.scaling == 12**-0.5 != cfg.head_dim**-0.5
    x = torch.randn(1, 6, cfg.d_model)
    cos, sin, pos = rope_for(cfg.head_dim, cfg.rope_theta, 6)
    with torch.no_grad():
        q, k, v = attn.qkv(x, cos, sin)
        k, v = L3.repeat_kv(k, 2), L3.repeat_kv(v, 2)
        sc = (q @ k.transpose(-2, -1)) / math.sqrt(12)
        sc = sc.masked_fill(~torch.ones(6, 6, dtype=torch.bool).tril(), float("-inf"))
        out = (sc.softmax(-1) @ v).transpose(1, 2).reshape(1, 6, -1)
        assert torch.allclose(attn(x, cos, sin, pos), attn.o_proj(out), atol=1e-6)


def test_softcap_des_logits_finaux():
    assert torch.allclose(
        MG.softcap(torch.tensor([0.0, 1.0, 1e4]), 30.0),
        torch.tensor([0.0, 30 * math.tanh(1 / 30), 30.0]),
    )
    cfg = gemma_cfg(final_softcap=3.0)  # petit plafond : il mord vraiment
    m, ref = twins(cfg, seed=13)
    idx = ids(2, 12, V=31, seed=13)
    with torch.no_grad():
        a = m(idx)
        assert torch.allclose(a, ref(idx).logits, atol=1e-5, rtol=0)
        assert a.abs().max() < 3.0  # logits dans (-3, 3)
        sans = MG.Gemma3Model(gemma_cfg()).eval()
        MG.load_hf_weights(sans, ref.state_dict())
        assert (sans(idx) - a).abs().max() > 1e-2


def test_plafond_des_scores_lu_mais_jamais_applique_par_transformers():
    # pourquoi config_from_hf refuse attn_logit_softcapping : transformers le garde dans la config,
    # mais Gemma3Attention ne le passe pas à la fonction d'attention. Si cela change, ce test le dira.
    import transformers

    ref = hf_twin(gemma_cfg(), seed=13)
    d = ref.config.to_dict()
    d["attn_logit_softcapping"] = 2.0
    hcfg = transformers.Gemma3TextConfig(**d, attn_implementation="eager")  # to_dict l'oublie
    cape = transformers.Gemma3ForCausalLM(hcfg).eval()
    cape.load_state_dict(ref.state_dict())
    idx = ids(2, 12, V=31, seed=13)
    with torch.no_grad():
        assert torch.equal(cape(idx).logits, ref(idx).logits)
    with pytest.raises(ValueError):
        MG.config_from_hf(d)


# ------------------------------------------------------------------ 4.6 local / global 5:1


def test_motif_cinq_locales_une_globale():
    assert MG.gemma3_layer_types(12) == (S, S, S, S, S, F) * 2
    assert MG.gemma3_layer_types(4) == (S,) * 4  # pas encore de globale
    cfg = MG.Gemma3Config(n_layers=8, layer_types=())
    assert cfg.layer_types == MG.gemma3_layer_types(8)
    import transformers

    hcfg = transformers.Gemma3TextConfig(num_hidden_layers=26)
    assert MG.gemma3_layer_types(26) == tuple(hcfg.layer_types)


def test_rope_locale_et_globale():
    cfg = gemma_cfg()
    m, ref = twins(cfg, seed=14)
    rot = ref.model.rotary_emb
    assert torch.allclose(m.inv_freq[S], rot.sliding_attention_inv_freq)  # theta 1e4
    assert torch.allclose(m.inv_freq[F], rot.full_attention_inv_freq)  # theta 1e6
    assert not torch.allclose(m.inv_freq[S], m.inv_freq[F])


def test_rope_lineaire_sur_les_couches_globales():
    cfg = gemma_cfg(rope_scaling={"rope_type": "linear", "factor": 4.0})
    m, ref = twins(cfg, seed=15)
    assert torch.allclose(m.inv_freq[F], L3.rope_inv_freq(cfg.head_dim, 1e6) / 4)
    assert torch.allclose(m.inv_freq[S], L3.rope_inv_freq(cfg.head_dim, 1e4))  # locales intactes
    idx = ids(2, 20, V=31, seed=15)
    with torch.no_grad():
        assert torch.allclose(m(idx), ref(idx).logits, atol=1e-5, rtol=0)


def test_champ_receptif_gemma():
    assert MG.receptive_field(gemma_cfg()) == math.inf  # une couche globale suffit
    assert MG.receptive_field(gemma_cfg(layer_types=(S,) * 4)) == 4 * 3


def test_config_gemma3_depuis_config_json():
    import transformers

    cfg = gemma_cfg(rope_scaling={"rope_type": "linear", "factor": 8.0})
    d = hf_twin(cfg).config.to_dict()  # le config.json qu'écrirait transformers
    assert MG.config_from_hf(d) == cfg
    # ancien format, encore présent sur le Hub : rope_local_base_freq et sliding_window_pattern
    old = {
        "model_type": "gemma3_text",
        "vocab_size": 31,
        "hidden_size": 24,
        "intermediate_size": 40,
        "num_hidden_layers": 7,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "query_pre_attn_scalar": 12,
        "sliding_window": 4,
        "sliding_window_pattern": 6,
        "rope_theta": 1e6,
        "rope_local_base_freq": 1e4,
        "rope_scaling": {"rope_type": "linear", "factor": 8.0},
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 64,
    }
    ours = MG.config_from_hf(old)
    theirs = transformers.Gemma3TextConfig(**{k: v for k, v in old.items() if k != "model_type"})
    assert ours.layer_types == tuple(theirs.layer_types) == (S,) * 5 + (F, S)
    assert ours.rope_theta_local == theirs.rope_parameters[S]["rope_theta"] == 1e4
    assert ours.rope_theta == theirs.rope_parameters[F]["rope_theta"] == 1e6
    assert ours.rope_scaling == {"rope_type": "linear", "factor": 8.0}
    assert ours.tie_embeddings  # Gemma lie la tête par défaut
    # config multimodale : la partie texte est dans text_config
    assert MG.config_from_hf({"model_type": "gemma3", "text_config": old}) == ours
    for bad in (
        {"attention_bias": True},
        {"use_bidirectional_attention": True},
        {"rope_scaling": {"rope_type": "yarn", "factor": 8.0}},
    ):
        with pytest.raises(ValueError):
            MG.config_from_hf({**old, **bad})


# ------------------------------------------------------------------ 4.7 les modèles complets


def test_noms_gemma3_comme_transformers():
    m, ref = twins(gemma_cfg())
    attendus = {k.removeprefix("model.") for k in ref.state_dict()} | {"lm_head.weight"}
    assert set(m.state_dict()) == attendus


def test_nombre_de_parametres_gemma3():
    import transformers

    for cfg in (gemma_cfg(), gemma_cfg(tie_embeddings=False), MG.Gemma3Config()):
        hcfg = hf_twin(cfg).config if cfg.vocab_size < 1000 else transformers.Gemma3TextConfig()
        if cfg.vocab_size >= 1000:
            assert cfg == MG.config_from_hf(hcfg.to_dict())  # défauts = ceux de transformers
        with torch.device("meta"):
            n = sum(p.numel() for p in transformers.Gemma3ForCausalLM(hcfg).parameters())
        assert MG.count_params(cfg) == n


@pytest.mark.parametrize(
    "kw",
    [
        {},
        {"n_kv_heads": 4},
        {"n_kv_heads": 1},
        {"sliding_window": 1},
        {"query_pre_attn_scalar": 8},
        {"tie_embeddings": False},
        {"layer_types": (F,) * 4},
    ],
    ids=["base", "mha", "mqa", "fenetre_1", "echelle_hd", "non_liee", "toutes_globales"],
)
def test_mini_gemma3_logits_egaux_a_transformers(kw):
    m, ref = twins(gemma_cfg(**kw), seed=16)
    idx = ids(2, 24, V=31, seed=16)
    with torch.no_grad():
        assert torch.allclose(m(idx), ref(idx).logits, atol=1e-5, rtol=0)


def test_tenseur_dore():
    g = load_file("golden/S3-5/gemma3_mini.safetensors")
    V, C, L, h, kv, hd, H, ctx, W, qpas = g["cfg"].tolist()
    theta, theta_local, eps = g["hyper"].tolist()
    cfg = MG.Gemma3Config(
        vocab_size=V,
        d_model=C,
        n_layers=L,
        n_heads=h,
        n_kv_heads=kv,
        head_dim=hd,
        hidden_dim=H,
        rope_theta=theta,
        rope_theta_local=theta_local,
        rms_eps=eps,
        context_length=ctx,
        tie_embeddings=True,
        sliding_window=W,
        layer_types=tuple(S if s else F for s in g["sliding"].tolist()),
        query_pre_attn_scalar=qpas,
    )
    m = MG.Gemma3Model(cfg).eval()
    MG.load_hf_weights(m, {k[3:]: v for k, v in g.items() if k.startswith("hf.")})
    with torch.no_grad():
        out = m(g["idx"])
    assert torch.allclose(out, g["out"], atol=1e-5, rtol=0)


def test_cle_manquante_tout_ou_rien():
    cfg = gemma_cfg()
    m, ref = twins(cfg)
    avant = {k: v.clone() for k, v in m.state_dict().items()}
    sd = dict(ref.state_dict())
    with torch.no_grad():
        sd["model.layers.0.self_attn.q_proj.weight"] = (
            sd["model.layers.0.self_attn.q_proj.weight"] + 1
        )
    sd.pop("model.layers.3.pre_feedforward_layernorm.weight")
    with pytest.raises(KeyError):
        MG.load_hf_weights(m, sd)
    assert all(torch.equal(avant[k], v) for k, v in m.state_dict().items())
    sd = dict(ref.state_dict())
    sd["model.norm.weight"] = torch.zeros(cfg.d_model + 1)
    with pytest.raises(ValueError):
        MG.load_hf_weights(m, sd)


def test_tete_liee_differente_dans_le_fichier_refusee():
    cfg = gemma_cfg()
    _, ref = twins(cfg)
    sd = dict(ref.state_dict())
    sd["lm_head.weight"] = sd["model.embed_tokens.weight"] + 1
    with pytest.raises(ValueError):
        MG.load_hf_weights(our_model(cfg), sd)


@pytest.mark.gpu
def test_mini_gemma3_sur_gpu():
    cfg = gemma_cfg()
    m, _ = twins(cfg, seed=17)
    idx = ids(2, 24, V=31, seed=17)
    with torch.no_grad():
        a = m(idx)
        b = m.cuda()(idx.cuda()).cpu()
    assert torch.allclose(a, b, atol=1e-4, rtol=1e-4)
