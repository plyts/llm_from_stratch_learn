"""S3-4 OLMo 2 → OLMo 3 : normes après chaque branche, QK-norm sur toute la largeur, fenêtre glissante.

Écrits AVANT le code (tests d'abord). La même suite tourne sur la page blanche :
    uv run python porte.py test S3-4

OLMo 2 garde le squelette Llama de S3-1 (RoPE, SwiGLU, GQA, cache KV) et déplace les normes :
plus de RMSNorm à l'entrée des branches, une RMSNorm à leur SORTIE, avant l'addition au flux
résiduel. Sa QK-norm porte sur toutes les têtes d'un coup (Qwen3, en S3-2 : tête par tête).
OLMo 3 ajoute la fenêtre glissante : trois couches sur quatre ne regardent que les W derniers jetons,
et leur cache n'en garde que W - 1.

Oracles indépendants de notre code :
  - des propriétés mathématiques (branche invariante à l'échelle de x, champ réceptif, cache = calcul
    complet, masque de transformers évalué case par case) ;
  - le tenseur doré golden/S3-4 (mini-OLMo 3, logits calculés à la main en float64) ;
  - la bibliothèque transformers (classes Olmo2 et Olmo3 de Hugging Face), sur des modèles
    miniatures à poids aléatoires et sur les vrais poids d'OLMo-2-0425-1B (licence Apache-2.0).
Les tests marqués « poids » demandent les vrais fichiers (5,9 Go) :
    uv run python scripts/telecharger_olmo2.py
"""

import hashlib
import json
import math
from pathlib import Path

import pytest
import torch
from portelib.impl import load
from s3 import s3_1_llama as L3  # le Llama de S3-1 et sa RMSNorm, pour comparer
from s3 import s3_2_qwen3 as Q3  # la QK-norm tête par tête de S3-2, pour comparer
from safetensors.torch import load_file

OL = load("s3.s3_4_olmo")
ROOT = Path(__file__).resolve().parents[1]
OLMO = ROOT / "data" / "weights" / "olmo2-1B"
SHARDS = {  # SHA-256 publiés par Hugging Face (LFS), révision a1847df
    "model-00001-of-00002.safetensors": (
        "c52e4ac8bf4867e698d908f9e8c2b84aa891b91dff066d46bf2a7cf453ad77fb"
    ),
    "model-00002-of-00002.safetensors": (
        "5f80762572fe28aca49b01b98895d96ca529b9792fc10925a977a161ad768d30"
    ),
}
OLMO2_1B = {  # config.json d'allenai/OLMo-2-0425-1B (révision a1847df), champs utiles
    "vocab_size": 100352,
    "hidden_size": 2048,
    "intermediate_size": 8192,
    "num_hidden_layers": 16,
    "num_attention_heads": 16,
    "num_key_value_heads": 16,
    "max_position_embeddings": 4096,
    "rms_norm_eps": 1e-06,
    "rope_scaling": None,
    "rope_theta": 500000,
    "tie_word_embeddings": False,
    "attention_bias": False,
}
S, F = "sliding_attention", "full_attention"
OLMO3_7B = {  # config.json d'allenai/Olmo-3-1025-7B (révision a81bae4), champs utiles
    "vocab_size": 100278,
    "hidden_size": 4096,
    "intermediate_size": 11008,
    "num_hidden_layers": 32,
    "num_attention_heads": 32,
    "num_key_value_heads": 32,
    "max_position_embeddings": 65536,
    "rms_norm_eps": 1e-06,
    "rope_scaling": {
        "attention_factor": 1.2079441541679836,
        "beta_fast": 32,
        "beta_slow": 1,
        "factor": 8.0,
        "original_max_position_embeddings": 8192,
        "rope_type": "yarn",
    },
    "rope_theta": 500000,
    "sliding_window": 4096,
    "layer_types": [S, S, S, F] * 8,
    "tie_word_embeddings": False,
    "attention_bias": False,
}


def mini_cfg(**kw):
    base = dict(
        vocab_size=29,
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=4,
        hidden_dim=48,
        rope_theta=5e5,
        rms_eps=1e-6,
        context_length=64,
        tie_embeddings=False,
    )
    base.update(kw)
    return OL.OlmoConfig(**base)


def mini3_cfg(**kw):
    """Mini-OLMo 3 : quatre couches au motif 3 glissantes pour 1 globale, fenêtre de 4 jetons."""
    base = dict(n_layers=4, sliding_window=4, layer_types=(S, S, S, F))
    base.update(kw)
    return mini_cfg(**base)


def _perturb(ref, seed):
    torch.manual_seed(seed)
    with torch.no_grad():
        for p in ref.parameters():
            p.add_(torch.randn_like(p) * 0.2)  # gains non triviaux (initialisés à 1)
    return ref.eval()


def hf_twin(cfg, seed=0):
    """La classe Hugging Face (Olmo2 ou Olmo3) instanciée avec la même configuration."""
    import transformers  # dépendance de dev (uv sync) : absente -> échec, jamais un saut

    common = dict(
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
    if cfg.sliding_window is None:
        hcfg = transformers.Olmo2Config(rope_theta=cfg.rope_theta, **common)
        cls = transformers.Olmo2ForCausalLM
    else:
        local = cfg.rope_theta if cfg.rope_theta_sliding is None else cfg.rope_theta_sliding
        hcfg = transformers.Olmo3Config(
            sliding_window=cfg.sliding_window,
            layer_types=list(cfg.layer_types),
            rope_parameters={
                F: {"rope_type": "default", "rope_theta": cfg.rope_theta},
                S: {"rope_type": "default", "rope_theta": local},
            },
            **common,
        )
        cls = transformers.Olmo3ForCausalLM
    torch.manual_seed(seed)
    return _perturb(cls(hcfg), seed)


def twins(cfg, seed=0):
    ref = hf_twin(cfg, seed)
    m = OL.OlmoModel(cfg).eval()
    OL.load_hf_weights(m, ref.state_dict())
    return m, ref


def ids(B, T, V=29, seed=0):
    return torch.randint(0, V, (B, T), generator=torch.Generator().manual_seed(seed))


def mini_block(seed=0, **kw):
    cfg = mini_cfg(**kw)
    torch.manual_seed(seed)
    block = OL.OlmoBlock(cfg, 0).eval()
    with torch.no_grad():
        for name, p in block.named_parameters():
            if name.endswith("norm.weight"):
                p.uniform_(0.5, 2.0)
    return cfg, block


def rope_for(cfg, T, start=0, theta=None):
    inv = L3.rope_inv_freq(cfg.head_dim, cfg.rope_theta if theta is None else theta)
    pos = torch.arange(start, start + T)
    return (*L3.rope_cos_sin(pos, inv), pos)


# ------------------------------------------------------------------ 4.1 normes après les branches


def test_bloc_norme_a_la_sortie_des_branches():
    cfg, block = mini_block()
    x = torch.randn(2, 7, cfg.d_model)
    cos, sin, pos = rope_for(cfg, 7)
    with torch.no_grad():
        out = block(x, cos, sin, pos)
        h = x + block.post_attention_layernorm(block.self_attn(x, cos, sin, pos))
        attendu = h + block.post_feedforward_layernorm(block.mlp(h))
        # les deux autres placements, mêmes poids : ce ne sont pas les mêmes fonctions
        pre = x + block.self_attn(block.post_attention_layernorm(x), cos, sin, pos)
        post_orig = block.post_attention_layernorm(x + block.self_attn(x, cos, sin, pos))
    assert torch.allclose(out, attendu, atol=1e-6)
    assert (h - pre).abs().max() > 1e-2 and (h - post_orig).abs().max() > 1e-2


def test_pas_de_norme_d_entree_ni_de_biais():
    cfg, block = mini_block()
    noms = {n for n, _ in block.named_parameters()}
    assert {"post_attention_layernorm.weight", "post_feedforward_layernorm.weight"} <= noms
    assert not any("input_layernorm" in n for n in noms)
    assert not any(n.endswith("bias") for n in noms)
    assert len([n for n in noms if n.endswith("norm.weight")]) == 4  # 2 du bloc, q_norm, k_norm


def test_taille_de_chaque_mise_a_jour_fixee_par_le_gain():
    cfg, block = mini_block(seed=1)
    with torch.no_grad():
        block.post_attention_layernorm.weight.fill_(1.0)
        block.post_feedforward_layernorm.weight.fill_(1.0)
    cos, sin, pos = rope_for(cfg, 6)
    rms = lambda t: t.pow(2).mean(-1).sqrt()  # noqa: E731
    for scale in (1.0, 30.0, 1e3):  # flux résiduel ordinaire ou énorme
        x = torch.randn(3, 6, cfg.d_model) * scale
        with torch.no_grad():
            h = x + block.post_attention_layernorm(block.self_attn(x, cos, sin, pos))
            out = block(x, cos, sin, pos)
        # chaque branche ajoute un vecteur de racine carrée moyenne 1 (gain 1), quelle que soit x
        assert torch.allclose(rms(h - x), torch.ones(3, 6), atol=1e-3)
        assert torch.allclose(rms(out - h), torch.ones(3, 6), atol=1e-3)
    # limite : si la sortie de la branche a une moyenne des carrés proche de eps (1e-6), eps compte
    # et la mise à jour rétrécit : sqrt(m / (m + eps)) au lieu de 1
    x = torch.randn(3, 6, cfg.d_model) * 1e-2
    with torch.no_grad():
        a = block.self_attn(x, cos, sin, pos)
        h = x + block.post_attention_layernorm(a)
    m = a.pow(2).mean(-1)
    assert torch.allclose(rms(h - x), (m / (m + cfg.rms_eps)).sqrt(), atol=1e-4)
    assert rms(h - x).min() < 0.99


def test_branche_attention_invariante_a_l_echelle_de_x():
    # q et k normés : les poids d'attention ignorent l'échelle de x ; v est linéaire (sans biais) ;
    # la RMSNorm de sortie efface le facteur. Une branche sans norme d'entrée reste donc stable.
    cfg, block = mini_block(seed=2)
    for norm in (block.post_attention_layernorm, block.self_attn.q_norm, block.self_attn.k_norm):
        norm.eps = 0.0  # la propriété est exacte sans eps ; eps ne compte que près de zéro
    x = torch.randn(2, 8, cfg.d_model)
    cos, sin, pos = rope_for(cfg, 8)
    with torch.no_grad():
        a = block.post_attention_layernorm(block.self_attn(x, cos, sin, pos))
        for c in (0.01, 10.0, 300.0):
            b = block.post_attention_layernorm(block.self_attn(c * x, cos, sin, pos))
            assert torch.allclose(a, b, atol=1e-4)


# ------------------------------------------------------------------ 4.2 QK-norm sur la largeur


def test_qk_norm_sur_toute_la_largeur():
    cfg, block = mini_block(n_kv_heads=2)
    attn = block.self_attn
    assert attn.q_norm.weight.shape == (cfg.n_heads * cfg.head_dim,)  # 32 gains, pas 8
    assert attn.k_norm.weight.shape == (cfg.n_kv_heads * cfg.head_dim,)  # 16 gains
    with torch.no_grad():
        attn.q_norm.weight.fill_(1.0)
        attn.k_norm.weight.fill_(1.0)
    x = torch.randn(2, 5, cfg.d_model) * 3
    cos, sin, pos = rope_for(cfg, 5)
    with torch.no_grad():
        q, k, v = attn.qkv(x, cos, sin)
    assert q.shape == (2, cfg.n_heads, 5, cfg.head_dim)
    assert k.shape == v.shape == (2, cfg.n_kv_heads, 5, cfg.head_dim)
    toutes = lambda t: t.transpose(1, 2).flatten(2).pow(2).mean(-1).sqrt()  # noqa: E731
    assert torch.allclose(toutes(q), torch.ones(2, 5), atol=1e-4)  # RMS 1 sur toutes les têtes
    assert torch.allclose(toutes(k), torch.ones(2, 5), atol=1e-4)
    par_tete = q.pow(2).mean(-1).sqrt()
    assert (par_tete - 1).abs().max() > 0.05  # mais pas tête par tête (ce serait Qwen3)


def test_qk_norm_avant_le_decoupage_en_tetes_et_avant_rope():
    cfg, block = mini_block(seed=3, n_kv_heads=2)
    attn = block.self_attn
    B, T = 2, 6
    x = torch.randn(B, T, cfg.d_model)
    cos, sin, _ = rope_for(cfg, T, start=5)
    with torch.no_grad():
        q, k, v = attn.qkv(x, cos, sin)
        hd = cfg.head_dim
        tq = attn.q_norm(attn.q_proj(x)).view(B, T, cfg.n_heads, hd).transpose(1, 2)
        tk = attn.k_norm(attn.k_proj(x)).view(B, T, cfg.n_kv_heads, hd).transpose(1, 2)
        tv = attn.v_proj(x).view(B, T, cfg.n_kv_heads, hd).transpose(1, 2)
    assert torch.allclose(q, L3.apply_rope(tq, cos, sin), atol=1e-6)
    assert torch.allclose(k, L3.apply_rope(tk, cos, sin), atol=1e-6)
    assert torch.allclose(v, tv, atol=1e-6)


def test_une_tete_change_les_autres_contrairement_a_qwen3():
    cfg, block = mini_block(seed=4)
    attn = block.self_attn
    x = torch.randn(1, 4, cfg.d_model)
    cos, sin, _ = rope_for(cfg, 4)
    hd = cfg.head_dim
    with torch.no_grad():
        q1, _, _ = attn.qkv(x, cos, sin)
        attn.q_proj.weight[:hd].mul_(10.0)  # seule la tête 0 de q grossit
        q2, _, _ = attn.qkv(x, cos, sin)
    assert (q1[:, 1:] - q2[:, 1:]).abs().max() > 1e-2  # OLMo : les têtes 1 à 3 rétrécissent
    qcfg = Q3.Qwen3Config(
        vocab_size=29, d_model=32, n_layers=1, n_heads=4, n_kv_heads=4, head_dim=8, hidden_dim=48
    )
    qa = Q3.QKNormAttention(qcfg).eval()
    with torch.no_grad():
        p1, _, _ = qa.qkv(x, cos, sin)
        qa.q_proj.weight[:hd].mul_(10.0)
        p2, _, _ = qa.qkv(x, cos, sin)
    assert torch.allclose(
        p1[:, 1:], p2[:, 1:], atol=1e-6
    )  # Qwen3 : les autres têtes ne bougent pas


def test_rmsnorm_olmo_gain_avant_l_arrondi():
    from transformers.models.olmo2.modeling_olmo2 import Olmo2RMSNorm

    torch.manual_seed(5)
    ours = OL.OlmoRMSNorm(64, eps=1e-6)
    ref = Olmo2RMSNorm(64, eps=1e-6)
    llama = L3.RMSNorm(64, eps=1e-6)
    w = torch.rand(64) * 1.5 + 0.25
    with torch.no_grad():
        for n in (ours, ref, llama):
            n.weight.copy_(w)
    x = torch.randn(4, 9, 64) * 5
    with torch.no_grad():
        assert torch.allclose(ours(x), ref(x), atol=1e-6)  # float32 : même calcul
        for n in (ours, ref, llama):
            n.to(torch.bfloat16)
        xb = x.to(torch.bfloat16)
        a, b, c = ours(xb), ref(xb), llama(xb)
    assert a.dtype == torch.bfloat16
    assert torch.equal(a, b)  # bfloat16 : un seul arrondi, après le gain, comme transformers
    assert not torch.equal(a, c)  # Llama arrondit avant le gain : deux arrondis, autre résultat


# ------------------------------------------------------------------ 4.3 le modèle OLMo 2


def test_noms_des_parametres_comme_transformers():
    for cfg in (mini_cfg(), mini3_cfg()):
        ours = set(OL.OlmoModel(cfg).state_dict())
        hf = {k.removeprefix("model.") for k in hf_twin(cfg).state_dict()}
        assert ours == hf


def test_nombre_de_parametres():
    for tie in (False, True):
        for kv in (4, 2):
            cfg = mini_cfg(tie_embeddings=tie, n_kv_heads=kv)
            n = sum(p.numel() for p in OL.OlmoModel(cfg).parameters())
            assert OL.count_params(cfg) == n == sum(p.numel() for p in hf_twin(cfg).parameters())
    assert OL.count_params(OL.OlmoConfig()) == 1_484_916_736  # OLMo-2-0425-1B
    assert OL.count_params(OL.OlmoConfig()) * 4 == 5_939_666_944  # total_size de l'index (float32)


def test_nombre_de_parametres_olmo3_7b():
    import transformers

    cfg = OL.config_from_hf(OLMO3_7B)
    hcfg = transformers.Olmo3Config(**{k: v for k, v in OLMO3_7B.items() if k != "rope_scaling"})
    with torch.device("meta"):  # aucune mémoire : seulement les formes
        n = sum(p.numel() for p in transformers.Olmo3ForCausalLM(hcfg).parameters())
    assert OL.count_params(cfg) == n == 7_298_011_136


@pytest.mark.parametrize(
    "kw",
    [{}, {"n_kv_heads": 2}, {"n_kv_heads": 1}, {"tie_embeddings": True}],
    ids=["mha", "gqa", "mqa", "liee"],
)
def test_mini_olmo2_logits_egaux_a_transformers(kw):
    m, ref = twins(mini_cfg(**kw), seed=6)
    idx = ids(3, 40, seed=6)
    with torch.no_grad():
        a, b = m(idx), ref(idx).logits
    assert torch.allclose(a, b, atol=1e-5, rtol=0)


def test_config_depuis_config_json_olmo2():
    c = OL.config_from_hf(OLMO2_1B)
    assert c == OL.OlmoConfig()  # les valeurs par défaut sont celles d'OLMo-2-0425-1B
    assert (c.vocab_size, c.d_model, c.n_layers, c.n_heads, c.n_kv_heads, c.head_dim) == (
        100352,
        2048,
        16,
        16,
        16,
        128,
    )
    assert (c.hidden_dim, c.rope_theta, c.rms_eps, c.context_length) == (8192, 5e5, 1e-6, 4096)
    assert c.tie_embeddings is False and c.sliding_window is None
    assert c.layer_types == (F,) * 16  # OLMo 2 : toutes les couches globales
    with pytest.raises(ValueError, match="biais"):
        OL.config_from_hf({**OLMO2_1B, "attention_bias": True})


def test_config_depuis_config_json_olmo3():
    c = OL.config_from_hf(OLMO3_7B)
    assert c.sliding_window == 4096 and c.context_length == 65536
    assert c.layer_types == (S, S, S, F) * 8
    assert c.layer_types.count(F) == 8
    assert c.rope_theta == 5e5 and c.rope_theta_sliding is None  # même theta pour les deux types
    assert (
        c.rope_scaling["rope_type"] == "yarn"
    )  # lu et gardé : il ne vise que les couches globales
    rp = {k: v for k, v in OLMO3_7B.items() if k not in ("rope_theta", "rope_scaling")}
    rp["rope_parameters"] = {
        F: {"rope_type": "default", "rope_theta": 5e5},
        S: {"rope_type": "default", "rope_theta": 1e4},
    }
    c2 = OL.config_from_hf(rp)  # format récent : un jeu de paramètres RoPE par type de couche
    assert (c2.rope_theta, c2.rope_theta_sliding, c2.rope_scaling) == (5e5, 1e4, None)
    with pytest.raises(ValueError, match="YaRN"):
        OL.OlmoModel(mini3_cfg(rope_scaling=dict(OLMO3_7B["rope_scaling"])))  # vu en S3-6
    with pytest.raises(ValueError):
        mini_cfg(layer_types=(S, F))  # glissante sans largeur de fenêtre
    with pytest.raises(ValueError):
        mini_cfg(sliding_window=4, layer_types=(S, S, F))  # 3 types pour 2 couches


def test_tenseur_dore():
    g = load_file(ROOT / "golden" / "S3-4" / "olmo3_mini.safetensors")
    V, C, L, h, kv, H, ctx, W = (int(v) for v in g["cfg"])
    theta, theta_local, eps = (float(v) for v in g["hyper"])
    cfg = OL.OlmoConfig(
        vocab_size=V,
        d_model=C,
        n_layers=L,
        n_heads=h,
        n_kv_heads=kv,
        hidden_dim=H,
        rope_theta=theta,
        rms_eps=eps,
        context_length=ctx,
        tie_embeddings=False,
        sliding_window=W,
        layer_types=tuple(S if int(t) else F for t in g["sliding"]),
        rope_theta_sliding=theta_local,
    )
    m = OL.OlmoModel(cfg).eval()
    OL.load_hf_weights(m, {k[len("hf.") :]: v for k, v in g.items() if k.startswith("hf.")})
    with torch.no_grad():
        out = m(g["idx"])
    assert torch.allclose(out, g["out"], atol=1e-5, rtol=0)


def test_cle_manquante_tout_ou_rien():
    cfg = mini_cfg()
    sd = dict(hf_twin(cfg).state_dict())
    m = OL.OlmoModel(cfg)
    avant = {k: v.clone() for k, v in m.state_dict().items()}
    manque = {
        k: v for k, v in sd.items() if k != "model.layers.1.post_feedforward_layernorm.weight"
    }
    with pytest.raises(KeyError, match=r"layers\.1\.post_feedforward_layernorm\.weight"):
        OL.load_hf_weights(m, manque)
    faux = {**sd, "model.layers.0.self_attn.q_norm.weight": torch.ones(cfg.head_dim)}
    with pytest.raises(ValueError, match="q_norm"):
        OL.load_hf_weights(m, faux)  # un gain par tête (Qwen3) au lieu d'un par coordonnée
    llama = {**sd, "model.layers.0.input_layernorm.weight": torch.ones(cfg.d_model)}
    with pytest.raises(KeyError, match="input_layernorm"):
        OL.load_hf_weights(m, llama)  # clé en trop : pas un fichier OLMo
    assert all(torch.equal(avant[k], v) for k, v in m.state_dict().items())


def test_charger_un_dossier_en_plusieurs_morceaux(tmp_path):
    cfg = mini3_cfg(rope_theta_sliding=1e4)
    ref = hf_twin(cfg, seed=7)
    ref.save_pretrained(tmp_path, max_shard_size="40KB")  # plusieurs fichiers + un index
    shards = sorted(p.name for p in tmp_path.glob("model-*.safetensors"))
    assert len(shards) >= 2 and (tmp_path / "model.safetensors.index.json").exists()
    m = OL.from_pretrained(tmp_path)
    assert m.cfg == cfg and not m.training
    idx = ids(2, 20, seed=7)
    with torch.no_grad():
        assert torch.allclose(m(idx), ref(idx).logits, atol=1e-5, rtol=0)
    lie = mini_cfg(tie_embeddings=True)  # tête liée : le lien doit survivre au chargement
    hf_twin(lie, seed=7).save_pretrained(tmp_path / "liee")
    m2 = OL.from_pretrained(tmp_path / "liee")
    assert m2.lm_head.weight is m2.embed_tokens.weight
    assert sum(p.numel() for p in m2.parameters()) == OL.count_params(lie)
    (tmp_path / shards[-1]).unlink()
    with pytest.raises(FileNotFoundError):
        OL.from_pretrained(tmp_path)


# ------------------------------------------------------------------ 4.4 fenêtre glissante


def test_masque_fenetre_exemple():
    m = OL.window_mask(torch.arange(6), torch.arange(6), 3)
    attendu = torch.tensor(
        [
            [1, 0, 0, 0, 0, 0],
            [1, 1, 0, 0, 0, 0],
            [1, 1, 1, 0, 0, 0],
            [0, 1, 1, 1, 0, 0],  # 3 clés : la requête et les 2 précédentes
            [0, 0, 1, 1, 1, 0],
            [0, 0, 0, 1, 1, 1],
        ],
        dtype=torch.bool,
    )
    assert m.dtype == torch.bool and torch.equal(m, attendu)
    assert torch.equal(
        OL.window_mask(torch.arange(6), torch.arange(6), None), attendu.new_ones(6, 6).tril()
    )


def test_masque_positions_absolues():
    # 2 requêtes aux positions 10 et 11 ; clés gardées en cache aux positions 8 à 11
    m = OL.window_mask(torch.tensor([10, 11]), torch.arange(8, 12), 3)
    assert m.tolist() == [[True, True, True, False], [False, True, True, True]]


def test_masque_egal_a_transformers():
    from transformers.masking_utils import sliding_window_causal_mask_function

    q_idx, kv_idx, zero = torch.arange(12)[:, None], torch.arange(12)[None, :], torch.tensor(0)
    for W in (1, 2, 5, 9):
        ref = sliding_window_causal_mask_function(W)(zero, zero, q_idx, kv_idx)  # (12, 12)
        assert torch.equal(OL.window_mask(torch.arange(12), torch.arange(12), W), ref)


@pytest.mark.parametrize(
    "kw",
    [{}, {"n_kv_heads": 2}, {"sliding_window": 1}, {"rope_theta_sliding": 1e4}],
    ids=["mha", "gqa", "fenetre_1", "theta_local"],
)
def test_mini_olmo3_logits_egaux_a_transformers(kw):
    m, ref = twins(mini3_cfg(**kw), seed=8)
    idx = ids(2, 30, seed=8)  # 30 jetons pour une fenêtre de 4 : le masque compte
    with torch.no_grad():
        a, b = m(idx), ref(idx).logits
    assert torch.allclose(a, b, atol=1e-5, rtol=0)


def test_fenetre_plus_longue_que_la_sequence_ne_change_rien():
    cfg3 = mini3_cfg(sliding_window=16)
    m3, _ = twins(cfg3, seed=9)
    m2 = OL.OlmoModel(mini_cfg(n_layers=4)).eval()
    m2.load_state_dict(m3.state_dict())
    idx = ids(2, 16, seed=9)
    with torch.no_grad():
        assert torch.allclose(m3(idx), m2(idx), atol=1e-6)  # T <= W : la fenêtre ne coupe rien
        idx = ids(2, 17, seed=9)
        assert not torch.allclose(m3(idx)[:, -1], m2(idx)[:, -1], atol=1e-4)  # T = W + 1 : si


# ------------------------------------------------------------------ 4.5 types de couches


def test_motif_trois_glissantes_pour_une_globale():
    import transformers

    assert OL.olmo3_layer_types(8) == (S, S, S, F, S, S, S, F)
    assert OL.olmo3_layer_types(32) == tuple(OLMO3_7B["layer_types"])
    assert (
        list(OL.olmo3_layer_types(6)) == transformers.Olmo3Config(num_hidden_layers=6).layer_types
    )
    m = OL.OlmoModel(mini3_cfg())
    assert [blk.self_attn.window for blk in m.layers] == [4, 4, 4, None]


def test_champ_receptif_des_couches_glissantes():
    cfg = mini_cfg(n_layers=2, sliding_window=3, layer_types=(S, S))
    assert OL.receptive_field(cfg) == 4  # 2 couches × (3 - 1) positions en arrière
    m, _ = twins(cfg, seed=10)
    idx = ids(1, 12, seed=10)
    t = 11
    with torch.no_grad():
        base = m(idx)[0, t]
        loin = idx.clone()
        loin[0, : t - 4] = (loin[0, : t - 4] + 1) % 29  # tout ce qui est avant t - 4 change
        assert torch.allclose(m(loin)[0, t], base, atol=1e-6)
        bord = idx.clone()
        bord[0, t - 4] = (bord[0, t - 4] + 1) % 29  # le jeton t - 4 seul change
        assert (m(bord)[0, t] - base).abs().max() > 1e-4


def test_champ_receptif_infini_avec_une_couche_globale():
    assert OL.receptive_field(mini3_cfg()) == math.inf
    assert OL.receptive_field(mini3_cfg(layer_types=(S, S, S, S))) == 12
    assert OL.receptive_field(mini_cfg()) == math.inf
    m, _ = twins(mini3_cfg(), seed=11)
    idx = ids(1, 30, seed=11)
    autre = idx.clone()
    autre[0, 0] = (autre[0, 0] + 1) % 29
    with torch.no_grad():
        assert (m(autre)[0, -1] - m(idx)[0, -1]).abs().max() > 1e-4  # le jeton 0 compte encore


def test_rope_par_type_de_couche():
    cfg = mini3_cfg(rope_theta=5e5, rope_theta_sliding=1e4)
    m, ref = twins(cfg, seed=12)
    assert torch.allclose(m.inv_freq[S], L3.rope_inv_freq(cfg.head_dim, 1e4))
    assert torch.allclose(m.inv_freq[F], L3.rope_inv_freq(cfg.head_dim, 5e5))
    idx = ids(2, 24, seed=12)
    with torch.no_grad():
        a = m(idx)
        m.inv_freq = {S: m.inv_freq[F], F: m.inv_freq[S]}  # les deux échangés : autre modèle
        b = m(idx)
    assert torch.allclose(a, ref(idx).logits, atol=1e-5, rtol=0)
    assert (a - b).abs().max() > 1e-3


# ------------------------------------------------------------------ 4.6 cache à fenêtre


def test_cache_garde_w_moins_un_jetons_par_couche_glissante():
    cfg = mini3_cfg()
    m = OL.OlmoModel(cfg).eval()
    cache = OL.WindowKVCache()
    with torch.no_grad():
        m(ids(2, 10), cache=cache)
    assert cache.length == 10
    for i, (k, v, pos) in enumerate(cache.layers):
        n = 3 if cfg.layer_types[i] == S else 10  # W - 1 = 3 suffisent pour le jeton suivant
        assert k.shape == v.shape == (2, cfg.n_kv_heads, n, cfg.head_dim)
        assert pos.tolist() == list(range(10 - n, 10))


def test_cache_par_morceaux_egal_au_calcul_complet():
    for kw in ({}, {"n_kv_heads": 2}, {"sliding_window": 1}):
        m, _ = twins(mini3_cfg(**kw), seed=13)
        idx = ids(2, 23, seed=13)
        with torch.no_grad():
            full = m(idx)
            cache = OL.WindowKVCache()
            parts = [m(idx[:, :7], cache=cache), m(idx[:, 7:10], cache=cache)]  # 7, puis 3
            for t in range(10, 23):  # puis un jeton à la fois, bien au-delà de la fenêtre
                parts.append(m(idx[:, t : t + 1], cache=cache))
        assert cache.length == 23
        assert torch.allclose(torch.cat(parts, dim=1), full, atol=1e-5)


def test_taille_du_cache():
    cfg = mini3_cfg()
    m = OL.OlmoModel(cfg).eval()
    cache = OL.WindowKVCache()
    with torch.no_grad():
        m(ids(3, 9), cache=cache)
    assert cache.nbytes() == OL.kv_cache_bytes(cfg, T=9, batch=3, bytes_per=4)
    assert OL.kv_cache_bytes(cfg, T=9, batch=3, bytes_per=4) == 2 * 3 * 4 * 8 * 4 * (3 * 3 + 9)
    c7 = OL.config_from_hf(OLMO3_7B)
    par_jeton = 2 * 32 * 128 * 2  # k et v, 32 têtes de 128, bfloat16 : 16 384 octets par couche
    attendu = par_jeton * (8 * 65536 + 24 * 4095)  # 8 couches globales, 24 glissantes
    assert OL.kv_cache_bytes(c7, T=65536) == attendu == 10_200_154_112
    tout_global = OL.OlmoConfig(**{**c7.__dict__, "sliding_window": None, "layer_types": ()})
    assert OL.kv_cache_bytes(tout_global, T=65536) == 32 * 65536 * par_jeton == 34_359_738_368
    assert OL.kv_cache_bytes(c7, T=100) == 32 * 100 * par_jeton  # T < W : aucune économie


def test_generation_avec_et_sans_cache_identiques():
    m, _ = twins(mini3_cfg(), seed=14)
    idx = ids(2, 5, seed=14)
    a = OL.generate(m, idx, max_new_tokens=14, use_cache=True)
    b = OL.generate(m, idx, max_new_tokens=14, use_cache=False)
    assert a.shape == (2, 19) and torch.equal(a[:, :5], idx)
    assert len(set(a[:, 5:].flatten().tolist())) > 2  # suite variée : un mot répété ne prouve rien
    assert torch.equal(a, b)


def test_generation_egale_a_transformers_avec_son_cache():
    m, ref = twins(mini3_cfg(n_kv_heads=2), seed=15)
    idx = ids(1, 6, seed=15)
    a = OL.generate(m, idx, max_new_tokens=12, use_cache=True)
    b = ref.generate(idx, max_new_tokens=12, do_sample=False, min_new_tokens=12)
    assert torch.equal(a, b)


# ------------------------------------------------------------------ 4.7 vrais poids : OLMo 2 1B


@pytest.fixture(scope="module")
def olmo():
    if not (OLMO / "model-00001-of-00002.safetensors").exists():
        pytest.fail("poids absents : lance d'abord  uv run python scripts/telecharger_olmo2.py")
    return OLMO


TEXTES = ["The capital of France is Paris, and the capital of", "Le chat dort sur le"]


@pytest.fixture(scope="module")
def reference_hf(olmo):
    """Logits et suite gloutonne de transformers, calculés PUIS libérés (5,9 Go chacun en mémoire)."""
    import gc

    import transformers

    tok = OL.load_tokenizer(olmo)
    ref = transformers.Olmo2ForCausalLM.from_pretrained(
        str(olmo), dtype=torch.float32, attn_implementation="eager"
    ).eval()
    out = {"ids": [torch.tensor([tok.encode(t).ids]) for t in TEXTES]}
    with torch.no_grad():
        out["logits"] = [ref(i).logits for i in out["ids"]]
        b = out["ids"][0]
        for _ in range(10):
            b = torch.cat([b, ref(b).logits[:, -1].argmax(-1, keepdim=True)], dim=1)
    out["glouton"] = b
    del ref
    gc.collect()
    return out


@pytest.fixture(scope="module")
def notre_olmo(olmo, reference_hf):
    return OL.from_pretrained(olmo)


@pytest.mark.poids
def test_fichiers_olmo2_intacts(olmo):
    for name, sha in SHARDS.items():
        h = hashlib.sha256()
        with (olmo / name).open("rb") as f:
            while block := f.read(1 << 20):
                h.update(block)
        assert h.hexdigest() == sha
    cfg = OL.config_from_hf(json.loads((olmo / "config.json").read_text()))
    assert cfg == OL.OlmoConfig()
    index = json.loads((olmo / "model.safetensors.index.json").read_text())
    assert index["metadata"]["total_size"] == 4 * OL.count_params(cfg)


@pytest.mark.poids
def test_tokeniseur_olmo2(olmo):
    tok = OL.load_tokenizer(olmo)
    assert tok.token_to_id("<|endoftext|>") == 100257  # eos_token_id de config.json
    assert tok.token_to_id("<|pad|>") == 100277  # pad_token_id
    assert tok.encode("The capital of France is").ids == [791, 6864, 315, 9822, 374]
    assert tok.get_vocab_size() == 100278 < OL.OlmoConfig().vocab_size  # table arrondie à 100 352


@pytest.mark.poids
def test_olmo2_logits_egaux_a_transformers(notre_olmo, reference_hf):
    m = notre_olmo
    assert not m.training and next(m.parameters()).dtype == torch.float32
    assert m.lm_head.weight is not m.embed_tokens.weight  # tête non liée
    for i, b in zip(reference_hf["ids"], reference_hf["logits"], strict=True):
        with torch.no_grad():
            a = m(i)
        assert (a - b).abs().max() <= 1e-5 * b.abs().max()
        assert torch.equal(a.argmax(-1), b.argmax(-1))


@pytest.mark.poids
def test_olmo2_suite_gloutonne_egale_a_transformers(notre_olmo, reference_hf):
    idx = reference_hf["ids"][0]
    a = OL.generate(notre_olmo, idx, max_new_tokens=10, use_cache=True)
    assert torch.equal(a, reference_hf["glouton"])


@pytest.mark.gpu
@pytest.mark.poids
def test_olmo2_sur_gpu_en_bfloat16(olmo, notre_olmo, reference_hf):
    # 1,48 milliard de paramètres : 5,9 Go en float32, trop pour 6 Go de VRAM ; 3,0 Go en bfloat16.
    idx = reference_hf["ids"][0]
    with torch.no_grad():
        a = notre_olmo(idx)
    gpu = OL.from_pretrained(olmo, device="cuda", dtype=torch.bfloat16)
    assert next(gpu.parameters()).dtype == torch.bfloat16
    with torch.no_grad():
        b = gpu(idx.cuda()).float().cpu()
    accord = (a.argmax(-1) == b.argmax(-1)).float().mean()
    assert accord >= 0.8  # seuil calibré en bfloat16 sur CPU, jamais mesuré sur GPU par nous
    assert int(a[0, -1].argmax()) == int(b[0, -1].argmax())
