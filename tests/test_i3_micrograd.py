"""I-3 micrograd — tests écrits AVANT python/install/i3_micrograd.py.

Référence numérique : PyTorch en float64 (même expression, mêmes valeurs).
"""

import math

import pytest
import torch
from portelib.impl import load

mg = load("install.i3_micrograd")
V = mg.Value
TOL = 1e-9  # float64 des deux côtés


def test_value_holds_data_and_zero_grad():
    a = V(3.0)
    assert a.data == 3.0 and a.grad == 0.0


def test_add_mul_forward_backward():
    a, b = V(2.0), V(-3.0)
    c = a * b + a  # a utilisé deux fois : les gradients s'accumulent
    c.backward()
    assert c.data == -4.0
    assert a.grad == -3.0 + 1.0 and b.grad == 2.0


def test_operators_with_python_numbers():
    a = V(4.0)
    y = 2 * a + 1 - a / 2 + (-a) + a**2 - 3 / a
    y.backward()
    at = torch.tensor(4.0, dtype=torch.float64, requires_grad=True)
    yt = 2 * at + 1 - at / 2 + (-at) + at**2 - 3 / at
    yt.backward()
    assert abs(y.data - yt.item()) < TOL and abs(a.grad - at.grad.item()) < TOL


@pytest.mark.parametrize("op", ["tanh", "relu", "exp", "log", "sigmoid"])
def test_unary_ops_match_torch(op):
    for x in (-1.7, -0.2, 0.3, 2.5):
        if op == "log" and x <= 0:
            continue
        a = V(x)
        y = getattr(a, op)()
        y.backward()
        at = torch.tensor(x, dtype=torch.float64, requires_grad=True)
        yt = getattr(torch, op)(at)
        yt.backward()
        assert abs(y.data - yt.item()) < TOL, op
        assert abs(a.grad - at.grad.item()) < TOL, op


def test_deep_expression_matches_torch():
    """Expression de Karpathy-style avec réutilisation de nœuds, comparée à PyTorch."""

    def f(a, b, lib):
        c = a + b
        d = a * b + b**3
        c = c + c + 1
        c = c + 1 + c + (-a)
        d = d + d * 2 + lib.relu(b + a)
        d = d + 3 * d + lib.relu(b - a)
        e = c - d
        f_ = e**2
        g = f_ / 2.0
        g = g + 10.0 / f_
        return g

    class L:  # adaptateur relu
        relu = staticmethod(lambda v: v.relu())

    a, b = V(-4.0), V(2.0)
    g = f(a, b, L)
    g.backward()
    at = torch.tensor(-4.0, dtype=torch.float64, requires_grad=True)
    bt = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    gt = f(at, bt, torch)
    gt.backward()
    assert abs(g.data - gt.item()) < 1e-6
    assert abs(a.grad - at.grad.item()) < 1e-6 and abs(b.grad - bt.grad.item()) < 1e-6


def test_topological_order_parents_after_children():
    a, b = V(1.0), V(2.0)
    c = a * b
    d = c + a
    order = mg.topo_order(d)
    assert order[-1] is d
    assert order.index(c) > order.index(a) and order.index(c) > order.index(b)
    assert len(order) == 4  # a, b, c, d chacun une fois


def test_backward_twice_accumulates():
    a = V(2.0)
    y = a * 3
    y.backward()
    y.backward()
    assert a.grad == 6.0


def test_neuron_layer_mlp_shapes_and_params():
    mg.seed(0)
    m = mg.MLP(3, [4, 4, 1])
    out = m([1.0, -2.0, 0.5])
    assert isinstance(out, V)
    assert len(m.parameters()) == (3 * 4 + 4) + (4 * 4 + 4) + (4 * 1 + 1)
    layer = mg.Layer(3, 5)
    assert len(layer([0.0, 0.0, 0.0])) == 5


def test_mlp_matches_torch_forward_and_grads():
    mg.seed(1)
    m = mg.MLP(2, [3, 1])
    x = [0.7, -1.3]
    out = m(x)
    out.backward()
    # même réseau en PyTorch float64, avec les mêmes poids
    W1 = torch.tensor(
        [[w.data for w in n.w] for n in m.layers[0].neurons],
        dtype=torch.float64,
        requires_grad=True,
    )
    b1 = torch.tensor(
        [n.b.data for n in m.layers[0].neurons], dtype=torch.float64, requires_grad=True
    )
    W2 = torch.tensor(
        [[w.data for w in n.w] for n in m.layers[1].neurons],
        dtype=torch.float64,
        requires_grad=True,
    )
    b2 = torch.tensor(
        [n.b.data for n in m.layers[1].neurons], dtype=torch.float64, requires_grad=True
    )
    xt = torch.tensor(x, dtype=torch.float64)
    h = torch.tanh(W1 @ xt + b1)  # couches cachées : tanh
    o = W2 @ h + b2  # dernière couche : linéaire
    o.sum().backward()
    assert abs(out.data - o.item()) < TOL
    got = [w.grad for n in m.layers[0].neurons for w in n.w]
    assert max(abs(g - r) for g, r in zip(got, W1.grad.flatten().tolist(), strict=True)) < TOL
    assert (
        max(abs(n.b.grad - r) for n, r in zip(m.layers[1].neurons, b2.grad.tolist(), strict=True))
        < TOL
    )


def test_zero_grad():
    mg.seed(0)
    m = mg.MLP(2, [2, 1])
    m([1.0, 1.0]).backward()
    assert any(p.grad != 0 for p in m.parameters())
    m.zero_grad()
    assert all(p.grad == 0 for p in m.parameters())


def test_training_on_moons_converges():
    X, y = mg.make_moons(n=40, seed=0)
    assert len(X) == 40 and set(y) == {-1, 1}
    hist = mg.train(X, y, steps=60, seed=0)
    assert hist["losses"][-1] < hist["losses"][0] * 0.5
    assert hist["accuracy"] >= 0.9


def test_sigmoid_value():
    assert abs(V(0.0).sigmoid().data - 0.5) < TOL
    assert abs(V(2.0).sigmoid().data - 1 / (1 + math.exp(-2))) < TOL


def test_numerical_grad_centree():
    ng = mg.numerical_grad
    assert abs(ng(lambda x: x**3, 2.0) - 12.0) < 1e-6
    assert abs(ng(math.sin, 0.7) - math.cos(0.7)) < 1e-8
    # La différence centrée bat la différence avant.
    avant = (math.exp(1 + 1e-5) - math.exp(1)) / 1e-5
    assert abs(ng(math.exp, 1.0) - math.e) < abs(avant - math.e)
