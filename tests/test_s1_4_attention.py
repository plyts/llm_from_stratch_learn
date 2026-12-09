"""S1-4 Attention : produit scalaire mis à l'échelle, masque causal, multi-têtes façon GPT-2.

Écrits AVANT le code (tests d'abord). La même suite tourne sur la page blanche :
    uv run python porte.py test S1-4
"""

import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from portelib.impl import load
from safetensors.torch import load_file

att = load("s1.s1_4_attention")
ROOT = Path(__file__).resolve().parents[1]


def manual_head(q, k, v, causal=True):
    """Une tête, écrite avec des boucles sur les lignes : la référence des tests. q, k, v (T, hd)."""
    T, hd = q.shape
    out = torch.zeros(T, v.shape[1], dtype=q.dtype)
    for i in range(T):
        last = i + 1 if causal else T
        s = torch.stack([q[i] @ k[j] for j in range(last)]) / math.sqrt(hd)
        w = torch.softmax(s, dim=0)
        out[i] = sum(w[j] * v[j] for j in range(last))
    return out


# --------------------------------------------------- briques


def test_scores_shape_et_echelle():
    q = torch.tensor([[1.0, 0.0, 2.0, 0.0]])
    k = torch.tensor([[3.0, 1.0, 1.0, 5.0], [0.0, 0.0, 0.0, 1.0]])
    s = att.attention_scores(q, k)  # (1, 2)
    assert tuple(s.shape) == (1, 2)
    assert torch.allclose(s, torch.tensor([[5.0 / 2.0, 0.0]]))  # / sqrt(4)


def test_masque_causal():
    m = att.causal_mask(4)
    assert m.dtype == torch.bool and tuple(m.shape) == (4, 4)
    # True = interdit : le futur (au-dessus de la diagonale)
    assert m.tolist() == [
        [False, True, True, True],
        [False, False, True, True],
        [False, False, False, True],
        [False, False, False, False],
    ]


@pytest.mark.parametrize("causal", [True, False])
def test_sdpa_egale_pytorch(causal):
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 3, 7, 8) for _ in range(3))  # (B, h, T, hd)
    out, w = att.scaled_dot_product_attention(q, k, v, causal=causal)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    assert tuple(out.shape) == (2, 3, 7, 8) and tuple(w.shape) == (2, 3, 7, 7)
    assert torch.allclose(out, ref, atol=1e-5)
    assert torch.allclose(w.sum(-1), torch.ones(2, 3, 7), atol=1e-6)  # lignes = distributions
    if causal:
        assert torch.equal(w.triu(1), torch.zeros_like(w))  # aucun poids sur le futur


# ------------------------------------------------ module multi-têtes


@pytest.fixture
def module():
    torch.manual_seed(1)
    return att.CausalSelfAttention(d_model=12, n_heads=3, context_length=10).eval()


def test_module_couches_gpt2_et_parametres(module):
    assert isinstance(module.c_attn, torch.nn.Linear)  # q, k, v en une seule matrice
    assert isinstance(module.c_proj, torch.nn.Linear)
    assert tuple(module.c_attn.weight.shape) == (36, 12)
    n = sum(p.numel() for p in module.parameters())
    assert n == att.count_attention_params(12) == 4 * 12 * 12 + 4 * 12
    assert att.count_attention_params(768) == 2_362_368


def test_module_shapes(module):
    x = torch.randn(4, 6, 12)
    assert tuple(module(x).shape) == (4, 6, 12)


def test_d_model_divisible_par_n_heads():
    with pytest.raises(ValueError):
        att.CausalSelfAttention(d_model=10, n_heads=3, context_length=8)


def test_sequence_trop_longue(module):
    with pytest.raises(ValueError):
        module(torch.randn(1, 11, 12))


def test_causalite_le_futur_ne_change_pas_le_passe(module):
    torch.manual_seed(2)
    x = torch.randn(2, 8, 12)
    y = x.clone()
    y[:, 5:] = torch.randn(2, 3, 12)  # on change les tokens 5, 6, 7
    a, b = module(x), module(y)
    assert torch.allclose(a[:, :5], b[:, :5], atol=1e-6)
    assert not torch.allclose(a[:, 5:], b[:, 5:])


def test_multi_tetes_egale_concatenation_de_tetes(module):
    torch.manual_seed(3)
    x = torch.randn(1, 5, 12)
    C, h = 12, 3
    hd = C // h
    W = module.c_attn.weight.detach()  # (3C, C) : lignes q puis k puis v
    bias = module.c_attn.bias.detach()
    qkv = x[0] @ W.T + bias  # (T, 3C)
    heads = []
    for i in range(h):
        sl = slice(i * hd, (i + 1) * hd)
        q = qkv[:, :C][:, sl]
        k = qkv[:, C : 2 * C][:, sl]
        v = qkv[:, 2 * C :][:, sl]
        heads.append(manual_head(q, k, v))
    cat = torch.cat(heads, dim=1)  # (T, C)
    ref = module.c_proj(cat)
    assert torch.allclose(module(x)[0], ref, atol=1e-5)


def test_dropout_seulement_en_entrainement():
    torch.manual_seed(4)
    m = att.CausalSelfAttention(d_model=8, n_heads=2, context_length=6, dropout=0.5)
    x = torch.randn(2, 6, 8)
    m.eval()
    assert torch.equal(m(x), m(x))
    m.train()
    assert not torch.equal(m(x), m(x))


def test_gradient_atteint_tous_les_parametres(module):
    module.train()
    module(torch.randn(2, 4, 12)).pow(2).sum().backward()
    for name, p in module.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name


# ---------------------------------------------------------- tenseur doré


def test_tenseur_dore():
    g = load_file(ROOT / "golden" / "S1-4" / "attention.safetensors")
    C = g["x"].shape[-1]
    h = int(g["n_heads"])
    m = att.CausalSelfAttention(d_model=C, n_heads=h, context_length=int(g["ctx"])).eval()
    with torch.no_grad():
        m.c_attn.weight.copy_(g["c_attn_w"])
        m.c_attn.bias.copy_(g["c_attn_b"])
        m.c_proj.weight.copy_(g["c_proj_w"])
        m.c_proj.bias.copy_(g["c_proj_b"])
    out = m(g["x"])
    assert out.dtype == torch.float32
    assert torch.allclose(out, g["out"], atol=1e-5, rtol=0)
