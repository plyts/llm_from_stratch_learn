"""I-2 Remise à niveau PyTorch — tests écrits AVANT python/install/i2_pytorch.py.

Chaque fonction : au moins un test de shape et un test de valeur (contre PyTorch).
"""

import pytest
import torch
import torch.nn.functional as F
from portelib.impl import load

i2 = load("install.i2_pytorch")

TOL = 1e-5


# ------------------------------------------------------------------ broadcasting
@pytest.mark.parametrize(
    "a,b",
    [((3, 1), (1, 4)), ((2, 3, 4), (4,)), ((5, 1, 7), (6, 1)), ((1,), (8, 1, 1)), ((), (2, 3))],
)
def test_broadcast_shape_matches_torch(a, b):
    assert i2.broadcast_shape(a, b) == tuple(torch.broadcast_shapes(a, b))


@pytest.mark.parametrize("a,b", [((3, 2), (4,)), ((2, 3), (3, 2))])
def test_broadcast_shape_incompatible(a, b):
    with pytest.raises(ValueError):
        i2.broadcast_shape(a, b)


# ------------------------------------------------------------- autograd à la main
def _linear_case(seed=0, B=4, d_in=5, d_out=3):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, d_in, generator=g)
    W = torch.randn(d_out, d_in, generator=g)
    b = torch.randn(d_out, generator=g)
    dy = torch.randn(B, d_out, generator=g)
    return x, W, b, dy


def test_linear_forward_shape_and_value():
    x, W, b, _ = _linear_case()
    y = i2.linear_forward(x, W, b)
    assert y.shape == (4, 3)
    assert torch.allclose(y, F.linear(x, W, b), atol=TOL)


def test_linear_backward_matches_autograd():
    x, W, b, dy = _linear_case(seed=1)
    dx, dW, db = i2.linear_backward(x, W, b, dy)
    assert dx.shape == x.shape and dW.shape == W.shape and db.shape == b.shape
    xr, Wr, br = (t.clone().requires_grad_(True) for t in (x, W, b))
    F.linear(xr, Wr, br).backward(dy)
    for got, ref in ((dx, xr.grad), (dW, Wr.grad), (db, br.grad)):
        assert (got - ref).abs().max().item() <= TOL


def test_linear_backward_3d_input():
    """(B, T, d_in) : les gradients des poids somment sur B ET T."""
    g = torch.Generator().manual_seed(2)
    x, W, b = (
        torch.randn(2, 3, 5, generator=g),
        torch.randn(4, 5, generator=g),
        torch.randn(4, generator=g),
    )
    dy = torch.randn(2, 3, 4, generator=g)
    dx, dW, db = i2.linear_backward(x, W, b, dy)
    xr, Wr, br = (t.clone().requires_grad_(True) for t in (x, W, b))
    F.linear(xr, Wr, br).backward(dy)
    assert dx.shape == (2, 3, 5)
    assert (dW - Wr.grad).abs().max() <= TOL and (db - br.grad).abs().max() <= TOL


def test_linear_backward_does_not_use_autograd():
    x, W, b, dy = _linear_case()
    with torch.no_grad():
        dx, dW, db = i2.linear_backward(x, W, b, dy)
    assert not dx.requires_grad


# ---------------------------------------------------------------- entropie croisée
def test_log_softmax_stable_with_huge_logits():
    z = torch.tensor([[1000.0, 1001.0, 1002.0], [-1000.0, 0.0, 1000.0]])
    out = i2.log_softmax(z)
    assert torch.isfinite(out).all()
    assert torch.allclose(out, F.log_softmax(z, dim=-1), atol=TOL)


def test_cross_entropy_matches_torch():
    g = torch.Generator().manual_seed(3)
    logits = torch.randn(6, 10, generator=g) * 3
    targets = torch.randint(0, 10, (6,), generator=g)
    loss = i2.cross_entropy(logits, targets)
    assert loss.shape == ()
    assert abs(loss.item() - F.cross_entropy(logits, targets).item()) <= TOL


def test_cross_entropy_uniform_is_log_vocab():
    logits = torch.zeros(4, 50257)
    loss = i2.cross_entropy(logits, torch.arange(4))
    assert abs(loss.item() - torch.log(torch.tensor(50257.0)).item()) <= 1e-4


# ----------------------------------------------------------------- nn.Module
def test_mlp_shapes_and_param_count():
    torch.manual_seed(0)
    m = i2.MLP(d_in=2, d_hidden=16, d_out=2)
    assert m(torch.zeros(7, 2)).shape == (7, 2)
    assert i2.count_params(m) == (2 * 16 + 16) + (16 * 2 + 2)
    assert i2.count_params(m) == sum(p.numel() for p in m.parameters())


def test_mlp_param_formula():
    assert i2.mlp_param_formula([768, 3072, 768]) == 768 * 3072 + 3072 + 3072 * 768 + 768


# --------------------------------------------------------- boucle d'entraînement
def test_make_blobs_is_deterministic_and_balanced():
    X1, y1 = i2.make_blobs(n=64, seed=0)
    X2, y2 = i2.make_blobs(n=64, seed=0)
    assert X1.shape == (64, 2) and y1.shape == (64,) and y1.dtype == torch.long
    assert torch.equal(X1, X2) and torch.equal(y1, y2)
    assert int(y1.sum()) == 32


def test_training_reaches_full_accuracy():
    X, y = i2.make_blobs(n=64, seed=0)
    hist = i2.train(X, y, steps=200, lr=0.1, seed=0)
    assert hist["losses"][-1] < hist["losses"][0]
    assert hist["correct"] == 64


def test_count_correct():
    logits = torch.tensor([[2.0, 1.0], [0.0, 3.0], [5.0, -1.0]])
    assert i2.count_correct(logits, torch.tensor([0, 1, 1])) == 2
