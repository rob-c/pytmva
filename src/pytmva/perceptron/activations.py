"""``TActivation``: what a neuron makes of the sum it is given, and how steeply.

Each function is asked with the neuron's value, and its slope with the value and what the
function made of it, since TMVA's derivatives work the function out again.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from pymaths.contraction import fmuladd
from pyrandom import libm

from .rounding import MultiplyAdd

__all__ = ["ACTIVATIONS", "Linear", "QuickTanh", "Radial", "ReLU", "Sigmoid", "Tanh"]

#: The C library's ``tanh``, which NumPy has a version of its own of, for every element.
_TANH = np.frompyfunc(math.tanh, 1, 1)


class Linear:
    """``TActivationIdentity``: the value itself."""

    name = "linear"

    def value(self, x: Any) -> Any:
        return x

    def slope(self, x: Any, value: Any) -> Any:
        return np.ones_like(x)


class Sigmoid:
    """``TActivationSigmoid``."""

    name = "sigmoid"

    def value(self, x: Any) -> Any:
        with np.errstate(over="ignore"):  # far below zero it is zero, over an infinity as in C++
            return 1.0 / (1.0 + libm.exp(-x))

    def slope(self, x: Any, value: Any) -> Any:
        with np.errstate(over="ignore", invalid="ignore"):
            falling = libm.exp(-x)
            below = 1.0 + falling
            return falling / (below * below)


class Tanh:
    """``TActivationTanh``: the C library's hyperbolic tangent.

    The class has a faster ratio of polynomials too, and a flag to choose it by that nothing
    ever sets: on a Mac, whose memory comes cleared, every network of ROOT's has the function
    itself, as its standalone classes say.
    """

    name = "tanh"

    def value(self, x: Any) -> Any:
        return np.asarray(_TANH(x), dtype=np.float64)

    def slope(self, x: Any, value: Any) -> Any:
        return fmuladd(-value, value, 1.0)


class QuickTanh:
    """:class:`Tanh` of one layer of ``count`` neurons, in memory of its own.

    Back propagation asks it at every event, and what it answers is the same.
    """

    name = "tanh"

    def __init__(self, count: int) -> None:
        self.slopes, self.minus = np.zeros(count), np.zeros(count)
        self.into = MultiplyAdd(count).into

    def value(self, x: Any) -> Any:
        return [*map(math.tanh, x.tolist())]

    def slope(self, x: Any, value: Any) -> Any:
        np.negative(value, self.minus)
        self.into(self.minus, value, 1.0, self.slopes)
        return self.slopes


class ReLU:
    """``TActivationReLU``."""

    name = "relu"

    def value(self, x: Any) -> Any:
        return np.where(x > 0, x, 0.0)

    def slope(self, x: Any, value: Any) -> Any:
        return np.where(x > 0, 1.0, 0.0)


class Radial:
    """``TActivationRadial``."""

    name = "radial"

    def value(self, x: Any) -> Any:
        return libm.exp(-x * x * 0.5)

    def slope(self, x: Any, value: Any) -> Any:
        return -x * value


#: ``TActivationChooser``'s names, in lower case, and the function of each.
ACTIVATIONS: dict[str, Any] = {
    made.name: made for made in (Linear(), Sigmoid(), Tanh(), ReLU(), Radial())
}
