"""The activations a layer of ``DL`` can have, and what its last layer's values are put through.

The perceptron's functions are its own, :mod:`.perceptron.activations`: TMVA has two sets.
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["ACTIVATIONS", "DL_ACTIVATIONS", "activate", "softmax"]

#: TMVA's DL ``EActivationFunction``, by number, as its weight files write them.
DL_ACTIVATIONS = ("linear", "relu", "sigmoid", "tanh", "symmrelu", "softsign", "gauss", "fasttanh")
#: Every activation's name in TMVA's option strings, lower-cased, and what it is here.
ACTIVATIONS = {
    "linear": "linear",
    "identity": "linear",
    "sigmoid": "sigmoid",
    "tanh": "tanh",
    "fasttanh": "tanh",
    "ftanh": "tanh",
    "relu": "relu",
    "symmrelu": "symmrelu",
    "softsign": "softsign",
    "gauss": "gauss",
    "radial": "gauss",
}


def activate(name: str, x: Any) -> Any:
    """``x`` through an activation."""
    if name == "tanh":
        return np.tanh(x)
    if name == "sigmoid":
        with np.errstate(over="ignore"):  # far below zero it is zero, over an infinity as in C++
            return 1.0 / (1.0 + np.exp(-x))
    if name == "relu":
        return np.maximum(x, 0.0)
    if name == "symmrelu":
        return np.abs(x)
    if name == "softsign":
        return x / (1.0 + np.abs(x))
    if name == "gauss":
        return np.exp(-x * x)
    return x


def softmax(x: Any) -> Any:
    shifted = np.exp(x - x.max(axis=1, keepdims=True))
    return shifted / shifted.sum(axis=1, keepdims=True)
