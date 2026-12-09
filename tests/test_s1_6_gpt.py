"""S1-6 GPT-2 124M complet : embeddings + 12 blocs + LayerNorm finale + tête liée, génération gloutonne.

Écrits AVANT le code (tests d'abord). La même suite tourne sur la page blanche :
    uv run python porte.py test S1-6
"""

import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from portelib.impl import load
from safetensors.torch import load_file

gpt = load("s1.s1_6_gpt")
ROOT = Path(__file__).resolve().parents[1]


def tiny(**kw):
    base = dict(vocab_size=50, context_length=8, d_model=16, n_heads=2, n_layers=2, dropout=0.0)
    base.update(kw)
    return gpt.GPTConfig(**base)


# ---------------------------------------------------------- configuration


def test_config_par_defaut_gpt2_124m():
    c = gpt.GPTConfig()
    assert (c.vocab_size, c.context_length, c.d_model, c.n_heads, c.n_layers) == (
        50257,
        1024,
        768,
        12,
        12,
    )
    assert c.tie_weights is True


# ------------------------------------------------------------- structure


def test_logits_shapes():
    torch.manual_seed(0)
    m = gpt.GPTModel(tiny()).eval()
    idx = torch.randint(0, 50, (3, 5))
    out = m(idx)
    assert out.shape == (3, 5, 50)  # (B, T, V) : un score par mot du vocabulaire
    assert out.dtype == torch.float32


def test_sous_modules_aux_noms_gpt2():
    m = gpt.GPTModel(tiny())
    names = {n for n, _ in m.named_modules()}
    for n in ("wte", "wpe", "h.0.ln_1", "h.0.attn.c_attn", "h.1.mlp.c_proj", "ln_f", "lm_head"):
        assert n in names, n
    assert len(m.h) == 2
    assert m.lm_head.bias is None


def test_poids_lies():
    m = gpt.GPTModel(tiny())
    assert m.lm_head.weight is m.wte.weight  # un seul tenseur (V, C) pour l'entrée et la sortie
    m2 = gpt.GPTModel(tiny(tie_weights=False))
    assert m2.lm_head.weight is not m2.wte.weight


@pytest.mark.parametrize("tie", [True, False])
def test_compte_formule_egale_module(tie):
    cfg = tiny(tie_weights=tie, vocab_size=37, d_model=24, n_heads=3, n_layers=3)
    m = gpt.GPTModel(cfg)
    assert gpt.count_gpt_params(cfg) == sum(p.numel() for p in m.parameters())


def test_gpt2_124m_compte_124_439_808():
    cfg = gpt.GPTConfig()
    assert gpt.count_gpt_params(cfg) == 124_439_808
    assert gpt.count_gpt_params(gpt.GPTConfig(tie_weights=False)) == 163_037_184
    with torch.device("meta"):  # aucun octet alloué : on ne compte que les shapes
        m = gpt.GPTModel(cfg)
    assert sum(p.numel() for p in m.parameters()) == 124_439_808


# ------------------------------------------------------------- forward


def test_causal():
    torch.manual_seed(1)
    m = gpt.GPTModel(tiny()).eval()
    x = torch.randint(0, 50, (2, 8))
    y = x.clone()
    y[:, 5:] = (y[:, 5:] + 1) % 50
    assert torch.allclose(m(x)[:, :5], m(y)[:, :5], atol=1e-6)  # le passé ignore le futur
    assert not torch.allclose(m(x)[:, 5:], m(y)[:, 5:], atol=1e-6)


def test_trop_long_refuse():
    m = gpt.GPTModel(tiny())
    with pytest.raises(ValueError):
        m(torch.zeros(1, 9, dtype=torch.long))


def test_les_positions_comptent():
    torch.manual_seed(2)
    m = gpt.GPTModel(tiny()).eval()
    out = m(torch.full((1, 4), 7))
    # même token aux positions 0 et 1 : sans wpe, l'attention ne verrait que des copies
    assert not torch.allclose(out[0, 0], out[0, 1], atol=1e-6)


def test_init_gpt2():
    torch.manual_seed(3)
    cfg = tiny(vocab_size=500, d_model=64, n_heads=4, n_layers=4, context_length=64)
    m = gpt.GPTModel(cfg)
    assert abs(float(m.wte.weight.detach().std()) - 0.02) < 0.002
    assert abs(float(m.h[0].mlp.c_fc.weight.detach().std()) - 0.02) < 0.002
    target = 0.02 / math.sqrt(2 * cfg.n_layers)  # projections qui écrivent dans le flux résiduel
    for b in m.h:
        assert abs(float(b.attn.c_proj.weight.detach().std()) - target) < 0.1 * target
        assert abs(float(b.mlp.c_proj.weight.detach().std()) - target) < 0.1 * target
    assert float(m.h[0].attn.c_attn.bias.detach().abs().max()) == 0.0
    assert torch.equal(m.ln_f.weight.detach(), torch.ones(64))


def test_gradient_partout():
    torch.manual_seed(4)
    m = gpt.GPTModel(tiny())
    idx = torch.randint(0, 50, (2, 6))
    loss = F.cross_entropy(m(idx).flatten(0, 1), idx.flatten())
    loss.backward()
    for n, p in m.named_parameters():
        assert p.grad is not None and float(p.grad.abs().sum()) > 0, n


def test_dropout_seulement_en_entrainement():
    torch.manual_seed(5)
    m = gpt.GPTModel(tiny(dropout=0.5))
    idx = torch.randint(0, 50, (2, 6))
    m.train()
    assert not torch.allclose(m(idx), m(idx))
    m.eval()
    assert torch.equal(m(idx), m(idx))


# ------------------------------------------------------------ génération


def test_generation_gloutonne():
    torch.manual_seed(6)
    m = gpt.GPTModel(tiny()).eval()
    idx = torch.randint(0, 50, (2, 3))
    out = gpt.generate_greedy(m, idx, max_new_tokens=4, context_length=8)
    assert out.shape == (2, 7)
    assert torch.equal(out[:, :3], idx)
    for t in range(3, 7):
        assert torch.equal(out[:, t], m(out[:, :t])[:, -1].argmax(-1))


def test_generation_recadre_le_contexte():
    torch.manual_seed(7)
    m = gpt.GPTModel(tiny()).eval()
    idx = torch.randint(0, 50, (1, 6))
    out = gpt.generate_greedy(m, idx, max_new_tokens=5, context_length=8)
    assert out.shape == (1, 11)  # 11 > 8 : il faut garder seulement les 8 derniers tokens
    for t in range(6, 11):
        ctx = out[:, max(0, t - 8) : t]
        assert torch.equal(out[:, t], m(ctx)[:, -1].argmax(-1))


def test_generation_sans_gradient():
    m = gpt.GPTModel(tiny()).eval()
    out = gpt.generate_greedy(m, torch.zeros(1, 1, dtype=torch.long), 2, 8)
    assert not out.requires_grad
    assert out.dtype == torch.long


# ---------------------------------------------------------- tenseur doré


def test_tenseur_dore():
    g = load_file(ROOT / "golden" / "S1-6" / "gpt.safetensors")
    V, ctx, C, h, L = (int(v) for v in g["cfg"])
    cfg = gpt.GPTConfig(
        vocab_size=V, context_length=ctx, d_model=C, n_heads=h, n_layers=L, dropout=0.0
    )
    m = gpt.GPTModel(cfg).eval()
    state = {k[len("p.") :]: v for k, v in g.items() if k.startswith("p.")}
    res = m.load_state_dict(state, strict=False)  # lm_head.weight = wte.weight : un seul tenseur
    assert not res.unexpected_keys
    loaded = {id(m.get_parameter(k)) for k in state}
    assert all(id(p) in loaded for p in m.parameters())  # aucun poids oublié
    out = m(g["idx"])
    assert out.dtype == torch.float32
    assert torch.allclose(out, g["out"], atol=1e-5, rtol=0)


# ------------------------------------------------------------------- GPU


@pytest.mark.gpu
def test_gpu_egale_cpu():
    """Exclu de la CI (pas de GPU) ; à lancer chez l'élève : uv run pytest -m gpu tests/test_s1_6_gpt.py"""
    if not torch.cuda.is_available():
        pytest.skip("pas de GPU CUDA visible")
    torch.manual_seed(8)
    m = gpt.GPTModel(tiny()).eval()
    idx = torch.randint(0, 50, (2, 8))
    cpu = m(idx)
    gpu = m.to("cuda")(idx.to("cuda")).cpu()
    assert torch.allclose(cpu, gpu, atol=1e-4)
