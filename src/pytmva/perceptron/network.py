"""``MethodANNBase``: layers of neurons, each layer but the last with a bias node that is one.

The weights are one array in the order of ``fSynapses`` - layer by layer, neuron by neuron,
the synapses to each neuron of the next layer in turn - which is the order TMVA draws them
in, regulates them in and writes them in.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import pairwise
from typing import Any

import numpy as np
from pymaths.contraction import fmuladd

from ..xmlfile import Node, children, floats
from .activations import ACTIVATIONS

__all__ = ["COMBINED", "Perceptron", "from_xml", "summed_events"]

#: ``TNeuronInputChooser``: what a neuron adds to its sum of each synapse's weighted value.
COMBINED: dict[str, Callable[[Any, Any], Any]] = {
    "sum": lambda total, term: total + term,
    "sqsum": lambda total, term: fmuladd(term, term, total),
    "abssum": lambda total, term: total + np.abs(term),
}
#: How many events' products are held at once while they are summed.
TOGETHER = 4096


def summed_events(left: Any, right: Any) -> Any:
    """``total += left[event][i] * right[event][j]`` over the events in turn, for every i and j."""
    total = np.zeros((1, left.shape[1], right.shape[1]))
    for at in range(0, len(left), TOGETHER):
        products = left[at : at + TOGETHER, :, None] * right[at : at + TOGETHER, None, :]
        # A running sum, since a plain one may be added up in pairs.
        total = np.add.accumulate(np.concatenate([total, products]), axis=0)[-1:]
    return total[0]


class Perceptron:
    """The network: ``sizes`` neurons a layer, the bias nodes not counted."""

    def __init__(
        self, sizes: list[int], activation: Any, output: Any, combined: str = "sum"
    ) -> None:
        self.sizes = sizes
        self.activation, self.last = activation, output
        self.combined = COMBINED[combined]
        self.shapes = [(a + 1, b) for a, b in pairwise(sizes)]
        self.weights = np.zeros(sum(a * b for a, b in self.shapes))
        #: The errors the output neurons were last given, which TMVA's neurons remember.
        self.errors = np.zeros(sizes[-1])

    @property
    def matrices(self) -> list[Any]:
        """The weights of each pair of layers, a row for each neuron they come from."""
        return self.split(self.weights)

    def split(self, flat: Any) -> list[Any]:
        """An array of a number for each synapse as a matrix for each pair of layers."""
        found, at = [], 0
        for before, after in self.shapes:
            found.append(flat[at : at + before * after].reshape(before, after))
            at += before * after
        return found

    def initialise(self, random: Any) -> None:
        """``InitWeights``: each weight drawn evenly between minus two and two."""
        self.weights[:] = fmuladd(4.0, random.random(len(self.weights)), -2.0)

    # -- the passes ----------------------------------------------------------------------------

    def forward(self, inputs: Any) -> tuple[list[Any], list[Any]]:
        """Each layer's activations, the bias' one the last column, and each one's sums."""
        one = np.ones((len(inputs), 1))
        active, sums = [np.hstack([np.asarray(inputs, dtype=np.float64), one])], []
        for index, matrix in enumerate(self.matrices):
            total = np.zeros((len(inputs), matrix.shape[1]))
            for neuron, row in enumerate(matrix):
                total = self.combined(total, row * active[-1][:, neuron, None])
            sums.append(total)
            last = index + 1 == len(self.shapes)
            value = (self.last if last else self.activation).value(total)
            active.append(value if last else np.hstack([value, one]))
        return active, sums

    def backward(self, active: list[Any], sums: list[Any], errors: Any) -> list[Any]:
        """``CalculateNeuronDeltas``: each layer's deltas, from the errors of the last."""
        deltas = [errors * self.last.slope(sums[-1], active[-1])]
        matrices = self.matrices
        for index in range(len(sums) - 2, -1, -1):
            total = np.zeros_like(sums[index])
            for neuron, column in enumerate(matrices[index + 1][:-1].T):
                total = total + column * deltas[0][:, neuron, None]
            slopes = self.activation.slope(sums[index], active[index + 1][:, :-1])
            deltas.insert(0, total * slopes)
        return deltas

    def outputs(self, inputs: Any) -> Any:
        return self.forward(inputs)[0][-1]

    # -- the weight file -----------------------------------------------------------------------

    def write(self, parent: Node, inverse: Any = None) -> None:
        """``AddWeightsXMLTo``: the neurons with their synapses, and the inverse Hessian."""
        weights = parent.add("Weights")
        layout = weights.add("Layout", NLayers=len(self.sizes))
        for index, matrix in enumerate(self.matrices):
            layer = layout.add("Layer", Index=index, NNeurons=len(matrix))
            for neuron in matrix:
                layer.add("Neuron", NSynapses=len(neuron)).block(neuron, 16)
        output = layout.add("Layer", Index=len(self.shapes), NNeurons=self.sizes[-1])
        for _ in range(self.sizes[-1]):
            output.add("Neuron", NSynapses=0)
        if inverse is not None:
            rows, columns = inverse.shape
            block = weights.add("InverseHessian", NElements=inverse.size, NRows=rows, NCols=columns)
            for index, row in enumerate(inverse):
                block.add("Row", Index=index).block(row, 16)


def _as_read(numbers: Any) -> Any:
    """A neuron's weights as a C++ stream reads them: as floats, up to one that is no number,
    which ends the reading and leaves nothing for itself and the rest."""
    single = np.asarray(numbers, dtype=np.float64).astype(np.float32)
    return np.where(np.logical_and.accumulate(np.isfinite(single)), single, 0.0)


def _layers(node: Any) -> list[Any]:
    """The layers a weight file lists, within its ``Layout`` or beside the options."""
    layout = node.find("Layout")
    return children(node if layout is None else layout, "Layer")


def _inverse_hessian(node: Any) -> Any:
    """The inverse Hessian a weight file keeps for a network's uncertainties, if it does."""
    inverse = node.find("InverseHessian")
    return None if inverse is None else np.array([floats(r) for r in children(inverse, "Row")])


def from_xml(
    node: Any, activation: str | Any, output: str, combined: str = "sum"
) -> tuple[Perceptron, Any]:
    """``ReadWeightsFromXML``: the network, its weights read as floats, and the inverse Hessian."""
    layers = _layers(node)
    counts = [int(layer.get("NNeurons") or 0) for layer in layers]
    sizes = [count - 1 for count in counts[:-1]] + counts[-1:]
    function = ACTIVATIONS[activation] if isinstance(activation, str) else activation
    made = Perceptron(sizes, function, ACTIVATIONS[output], combined)
    neurons = [floats(item) for layer in layers[:-1] for item in children(layer, "Neuron")]
    made.weights[:] = np.concatenate([_as_read(neuron) for neuron in neurons])
    return made, _inverse_hessian(node)
