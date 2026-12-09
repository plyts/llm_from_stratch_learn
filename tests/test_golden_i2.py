"""La référence I-2 reproduit les tenseurs dorés à 1e-5 près."""

from pathlib import Path

import torch
from portelib.impl import load
from safetensors.torch import load_file

i2 = load("install.i2_pytorch")

G = Path(__file__).resolve().parents[1] / "golden" / "I-2"
TOL = 1e-5


def test_golden_linear():
    t = load_file(G / "linear.safetensors")
    y = i2.linear_forward(t["x"], t["W"], t["b"])
    dx, dW, db = i2.linear_backward(t["x"], t["W"], t["b"], t["dy"])
    for got, key in ((y, "y"), (dx, "dx"), (dW, "dW"), (db, "db")):
        assert got.shape == t[key].shape
        assert (got - t[key]).abs().max().item() <= TOL, key


def test_golden_cross_entropy():
    t = load_file(G / "cross_entropy.safetensors")
    assert (i2.log_softmax(t["logits"]) - t["log_softmax"]).abs().max().item() <= TOL
    assert abs(i2.cross_entropy(t["logits"], t["targets"]).item() - t["loss"].item()) <= TOL
    assert t["targets"].dtype == torch.int64
