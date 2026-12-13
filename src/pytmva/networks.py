"""The perceptron's layers, their evaluation, and TMVA's XML layout of them.

``MLP`` is a chain of dense layers - a weight matrix, a bias, an
activation - ending in the output's own function: a sigmoid for a
two-class cross entropy, a softmax over several classes, nothing for a
regression. Trained by :mod:`.nettrain` it is a :class:`Network`, evaluated
here in NumPy and written as TMVA's MLP ``<Layout>``, which is read back,
TMVA's own files included. The activations are ``DL``'s too, whose layers
are :mod:`.deepnet`'s.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .xmlfile import Node, children, floats

__all__ = ["ACTIVATIONS", "DL_ACTIVATIONS", "Network", "activate", "mlp_from_xml"]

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


@dataclass
class Network:
    """Dense layers - ``(weights, bias)`` with ``weights`` of shape (out, in) - and activations."""

    layers: list[tuple[Any, Any]] = field(default_factory=list)
    activations: list[str] = field(default_factory=list)
    #: What the last layer's values are put through: ``sigmoid``, ``softmax`` or ``linear``.
    output: str = "linear"

    def raw(self, values: Any) -> Any:
        """The last layer's values, before the output function."""
        x = np.asarray(values, dtype=np.float64)
        for (weights, bias), name in zip(self.layers, self.activations, strict=False):
            x = activate(name, x @ weights.T + bias)
        return x

    def __call__(self, values: Any) -> Any:
        x = self.raw(values)
        if self.output == "sigmoid":
            return activate("sigmoid", x)
        if self.output == "softmax":
            return softmax(x)
        return x

    def mlp_xml(self, parent: Node) -> None:
        """``MethodANNBase::AddWeightsXMLTo``: each layer's neurons and synapses, bias last."""
        weights = parent.add("Weights")
        layout = weights.add("Layout", NLayers=len(self.layers) + 1)
        for index, (matrix, bias) in enumerate(self.layers):
            layer = layout.add("Layer", Index=index, NNeurons=matrix.shape[1] + 1)
            for neuron in np.vstack([matrix.T, bias[None, :]]):
                layer.add("Neuron", NSynapses=len(neuron)).block(neuron, 16)
        last = self.layers[-1][0].shape[0]
        output = layout.add("Layer", Index=len(self.layers), NNeurons=last)
        for _ in range(last):
            output.add("Neuron", NSynapses=0)


def mlp_from_xml(node: Any, hidden: str, output: str) -> Network:
    """A network from ``MethodANNBase``'s ``<Layout>``: each layer's synapses, bias last."""
    layers = children(node.find("Layout"), "Layer")
    made = Network(output=output)
    for layer in layers[:-1]:
        neurons = [floats(item) for item in children(layer, "Neuron")]
        matrix = np.array(neurons[:-1])
        made.layers.append((matrix.T.copy(), np.array(neurons[-1])))
        made.activations.append(hidden)
    made.activations[-1] = "linear"
    return made
