"""I-3 micrograd — moteur autograd scalaire écrit de zéro.

Inspiré de l'idée de micrograd d'Andrej Karpathy (https://github.com/karpathy/micrograd, MIT) :
même principe (un nœud scalaire qui connaît ses parents et sa règle locale de dérivation, puis
un parcours topologique inverse), code réécrit pour ce parcours (voir CREDITS.md).

Chaque Value garde : data (float), grad (dL/d data), _prev (parents), _backward (règle locale).
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterable

_rng = random.Random(0)


def seed(s: int) -> None:
    """Fixe la graine des poids initiaux (Neuron)."""
    _rng.seed(s)


class Value:
    __slots__ = ("data", "grad", "_prev", "_backward", "_op")

    def __init__(self, data: float, _prev: tuple[Value, ...] = (), _op: str = ""):
        self.data = float(data)
        self.grad = 0.0
        self._prev = _prev
        self._backward: Callable[[], None] = lambda: None
        self._op = _op

    def __repr__(self) -> str:
        return f"Value(data={self.data:.6g}, grad={self.grad:.6g})"

    # ------------------------------------------------------------ opérations binaires
    def __add__(self, other: Value | float) -> Value:
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            # d(a+b)/da = 1 : le gradient passe tel quel. += car un nœud peut servir plusieurs fois.
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __mul__(self, other: Value | float) -> Value:
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad += other.data * out.grad  # d(ab)/da = b
            other.grad += self.data * out.grad  # d(ab)/db = a

        out._backward = _backward
        return out

    def __pow__(self, k: float) -> Value:
        assert isinstance(k, (int, float)), "exposant constant uniquement"
        out = Value(self.data**k, (self,), f"**{k}")

        def _backward():
            self.grad += k * self.data ** (k - 1) * out.grad

        out._backward = _backward
        return out

    # ------------------------------------------------------------ opérations unaires
    def _unary(self, value: float, local_grad: float, op: str) -> Value:
        out = Value(value, (self,), op)

        def _backward():
            self.grad += local_grad * out.grad

        out._backward = _backward
        return out

    def tanh(self) -> Value:
        t = math.tanh(self.data)
        return self._unary(t, 1.0 - t * t, "tanh")

    def relu(self) -> Value:
        return self._unary(max(0.0, self.data), 1.0 if self.data > 0 else 0.0, "relu")

    def exp(self) -> Value:
        e = math.exp(self.data)
        return self._unary(e, e, "exp")

    def log(self) -> Value:
        return self._unary(math.log(self.data), 1.0 / self.data, "log")

    def sigmoid(self) -> Value:
        s = 1.0 / (1.0 + math.exp(-self.data))
        return self._unary(s, s * (1.0 - s), "sigmoid")

    # ------------------------------------------------- opérations dérivées des autres
    def __neg__(self) -> Value:
        return self * -1

    def __sub__(self, other: Value | float) -> Value:
        return self + (-other)

    def __truediv__(self, other: Value | float) -> Value:
        return self * other**-1

    def __radd__(self, other: float) -> Value:
        return self + other

    def __rmul__(self, other: float) -> Value:
        return self * other

    def __rsub__(self, other: float) -> Value:
        return Value(other) - self

    def __rtruediv__(self, other: float) -> Value:
        return Value(other) * self**-1

    # ----------------------------------------------------------------- rétropropagation
    def backward(self) -> None:
        """dL/dself = 1, puis chaque nœud, des sorties vers les entrées, applique sa règle locale."""
        order = topo_order(self)
        # Comme PyTorch : seuls les gradients des FEUILLES s'accumulent d'un backward à l'autre.
        # Ceux des nœuds intermédiaires sont recalculés de zéro (sinon : 3, puis 9 au lieu de 6).
        for node in order:
            if node._prev:
                node.grad = 0.0
        self.grad = 1.0 if self._prev else self.grad + 1.0
        for node in reversed(order):
            node._backward()


def topo_order(root: Value) -> list[Value]:
    """Ordre topologique : chaque nœud apparaît après tous ses parents (itératif, sans récursion)."""
    order: list[Value] = []
    seen: set[int] = set()
    stack: list[tuple[Value, bool]] = [(root, False)]
    while stack:
        node, expanded = stack.pop()
        if expanded:
            order.append(node)
            continue
        if id(node) in seen:
            continue
        seen.add(id(node))
        stack.append((node, True))
        for p in node._prev:
            if id(p) not in seen:
                stack.append((p, False))
    return order


# --------------------------------------------------------------------- réseau


class Module:
    def parameters(self) -> list[Value]:
        return []

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.grad = 0.0


class Neuron(Module):
    def __init__(self, nin: int, nonlin: bool = True):
        self.w = [Value(_rng.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(0.0)
        self.nonlin = nonlin

    def __call__(self, x: Iterable[Value | float]) -> Value:
        act = sum((wi * xi for wi, xi in zip(self.w, x, strict=True)), self.b)
        return act.tanh() if self.nonlin else act

    def parameters(self) -> list[Value]:
        return [*self.w, self.b]


class Layer(Module):
    def __init__(self, nin: int, nout: int, nonlin: bool = True):
        self.neurons = [Neuron(nin, nonlin) for _ in range(nout)]

    def __call__(self, x):
        out = [n(x) for n in self.neurons]
        return out

    def parameters(self) -> list[Value]:
        return [p for n in self.neurons for p in n.parameters()]


class MLP(Module):
    """Couches cachées tanh, dernière couche linéaire. Sortie : une Value si nouts[-1] == 1."""

    def __init__(self, nin: int, nouts: list[int]):
        sizes = [nin, *nouts]
        self.layers = [
            Layer(sizes[i], sizes[i + 1], nonlin=i < len(nouts) - 1) for i in range(len(nouts))
        ]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x[0] if len(x) == 1 else x

    def parameters(self) -> list[Value]:
        return [p for layer in self.layers for p in layer.parameters()]


def numerical_grad(f, x: float, h: float = 1e-5) -> float:
    """Dérivée de f en x par différence centrée : erreur en h² au lieu de h."""
    return (f(x + h) - f(x - h)) / (2 * h)


# ---------------------------------------------------------------- entraînement


def make_moons(
    n: int = 40, seed: int = 0, noise: float = 0.1
) -> tuple[list[list[float]], list[int]]:
    """Deux demi-lunes entrelacées (implémentation maison). Étiquettes -1 / +1."""
    r = random.Random(seed)
    X, y = [], []
    for i in range(n):
        t = math.pi * r.random()
        if i % 2 == 0:
            p = [math.cos(t), math.sin(t)]
            lab = -1
        else:
            p = [1 - math.cos(t), 0.5 - math.sin(t)]
            lab = 1
        X.append([p[0] + r.gauss(0, noise), p[1] + r.gauss(0, noise)])
        y.append(lab)
    return X, y


def train(X, y, steps: int = 60, seed: int = 0, lr0: float = 0.5) -> dict:
    """Perte charnière (max-margin) + L2, SGD sur tout le lot, pas décroissant."""
    globals()["seed"](seed)
    model = MLP(2, [8, 8, 1])
    losses = []
    acc = 0.0
    for k in range(steps):
        scores = [model(x) for x in X]
        data_loss = sum(
            ((1 + -yi * si).relu() for yi, si in zip(y, scores, strict=True)), Value(0.0)
        ) / len(X)
        reg = 1e-4 * sum((p * p for p in model.parameters()), Value(0.0))
        loss = data_loss + reg
        acc = sum((si.data > 0) == (yi > 0) for yi, si in zip(y, scores, strict=True)) / len(X)
        model.zero_grad()
        loss.backward()
        lr = lr0 * (1.0 - 0.9 * k / steps)
        for p in model.parameters():
            p.data -= lr * p.grad
        losses.append(loss.data)
    final_scores = [model(x).data for x in X]
    acc = sum((s > 0) == (yi > 0) for s, yi in zip(final_scores, y, strict=True)) / len(X)
    return {"losses": losses, "accuracy": acc, "model": model}
