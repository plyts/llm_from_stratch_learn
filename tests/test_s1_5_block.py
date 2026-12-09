"""S1-5 Bloc Transformer : LayerNorm, GELU, MLP, résidus pré-normalisés, comme dans GPT-2.

Écrits AVANT le code (tests d'abord). La même suite tourne sur la page blanche :
    uv run python porte.py test S1-5
"""

import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from portelib.impl import load
from safetensors.torch import load_file

blk = load("s1.s1_5_block")
ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------ LayerNorm


def test_layernorm_egale_pytorch():
    torch.manual_seed(0)
    ln = blk.LayerNorm(16)
    ref = torch.nn.LayerNorm(16)
    with torch.no_grad():
        ln.weight.copy_(torch.randn(16))
        ln.bias.copy_(torch.randn(16))
        ref.weight.copy_(ln.weight)
        ref.bias.copy_(ln.bias)
    x = torch.randn(3, 5, 16) * 4 + 2
    assert torch.allclose(ln(x), ref(x), atol=1e-5)


def test_layernorm_moyenne_0_variance_1_par_ligne():
    ln = blk.LayerNorm(8)  # gamma = 1, beta = 0 à l'initialisation
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 100.0]])
    y = ln(x)
    assert abs(y.mean().item()) < 1e-6
    assert abs(y.var(unbiased=False).item() - 1) < 1e-3  # variance biaisée (division par n)
    assert sum(p.numel() for p in ln.parameters()) == 16


# ----------------------------------------------------------- GELU et MLP


def test_gelu_tanh_egale_pytorch():
    x = torch.linspace(-6, 6, 101)
    assert torch.allclose(blk.gelu_tanh(x), F.gelu(x, approximate="tanh"), atol=1e-6)
    assert blk.gelu_tanh(torch.tensor(0.0)).item() == 0.0


def test_gelu_valeur_connue():
    # 0.5 * 1 * (1 + tanh(sqrt(2/pi) * (1 + 0.044715))) calculé avec math
    v = 0.5 * (1 + math.tanh(math.sqrt(2 / math.pi) * (1 + 0.044715)))
    assert math.isclose(blk.gelu_tanh(torch.tensor(1.0)).item(), v, abs_tol=1e-6)


def test_mlp_shapes_et_parametres():
    m = blk.MLP(12)
    assert tuple(m.c_fc.weight.shape) == (48, 12)  # couche cachée 4d
    assert tuple(m.c_proj.weight.shape) == (12, 48)
    assert sum(p.numel() for p in m.parameters()) == 8 * 12 * 12 + 5 * 12
    assert tuple(m(torch.randn(2, 3, 12)).shape) == (2, 3, 12)


# --------------------------------------------------------------- le bloc


@pytest.fixture
def block():
    torch.manual_seed(1)
    return blk.TransformerBlock(d_model=12, n_heads=3, context_length=8).eval()


def test_bloc_sous_modules_et_parametres(block):
    for name in ("ln_1", "attn", "ln_2", "mlp"):
        assert hasattr(block, name), name
    n = sum(p.numel() for p in block.parameters())
    assert n == blk.count_block_params(12) == 12 * 12 * 12 + 13 * 12
    assert blk.count_block_params(768) == 7_087_872


def test_bloc_shapes(block):
    assert tuple(block(torch.randn(4, 6, 12)).shape) == (4, 6, 12)


def test_bloc_egale_composition_pre_norm(block):
    x = torch.randn(2, 5, 12)
    h = x + block.attn(block.ln_1(x))
    ref = h + block.mlp(block.ln_2(h))
    assert torch.allclose(block(x), ref, atol=1e-6)


def test_bloc_identite_si_les_sorties_sont_nulles(block):
    with torch.no_grad():
        for lin in (block.attn.c_proj, block.mlp.c_proj):
            lin.weight.zero_()
            lin.bias.zero_()
    x = torch.randn(2, 5, 12)
    assert torch.allclose(block(x), x, atol=0)  # le flux résiduel passe intact


def test_bloc_causal(block):
    torch.manual_seed(2)
    x = torch.randn(1, 8, 12)
    y = x.clone()
    y[:, 6:] = torch.randn(1, 2, 12)
    assert torch.allclose(block(x)[:, :6], block(y)[:, :6], atol=1e-6)


def test_gradient_partout(block):
    block.train()
    x = torch.randn(2, 4, 12, requires_grad=True)
    block(x).pow(2).sum().backward()
    assert x.grad is not None and x.grad.abs().sum() > 0
    for name, p in block.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name


def test_dropout_seulement_en_entrainement():
    torch.manual_seed(3)
    b = blk.TransformerBlock(d_model=8, n_heads=2, context_length=6, dropout=0.3)
    x = torch.randn(2, 6, 8)
    b.eval()
    assert torch.equal(b(x), b(x))
    b.train()
    assert not torch.equal(b(x), b(x))


# ---------------------------------------------------------- tenseur doré


def test_tenseur_dore():
    g = load_file(ROOT / "golden" / "S1-5" / "block.safetensors")
    C = g["x"].shape[-1]
    b = blk.TransformerBlock(
        d_model=C, n_heads=int(g["n_heads"]), context_length=int(g["ctx"])
    ).eval()
    state = {k[len("p.") :]: v for k, v in g.items() if k.startswith("p.")}
    res = b.load_state_dict(state, strict=False)  # un masque en buffer peut manquer, pas un poids
    assert not res.unexpected_keys
    assert not set(res.missing_keys) & {n for n, _ in b.named_parameters()}
    out = b(g["x"])
    assert out.dtype == torch.float32
    assert torch.allclose(out, g["out"], atol=1e-5, rtol=0)
