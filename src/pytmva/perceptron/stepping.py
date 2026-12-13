"""Back propagation: the weights changed after each event, or after each batch of them.

``TrainOneEpoch`` goes through the events in an order drawn for the epoch, each seen by the
network the one before it left. A training is millions of such steps over a few dozen weights,
so everything here works in memory set aside once, with as few calls as the sums allow.
"""

from __future__ import annotations

import math
from functools import reduce
from typing import Any

import numpy as np
from pymaths.contraction import fmuladd

from .activations import QuickTanh
from .network import COMBINED, Perceptron
from .rounding import MultiplyAdd
from .samples import Sample

__all__ = ["BackPropagation", "entropy_errors", "regression_errors", "softmax_errors"]


def softmax_errors(answers: list[float], desired: list[float], weight: float) -> Any:
    """``UpdateNetwork`` for several outputs: their shares of the exponentials, less what they
    should be."""
    try:
        powers = [*map(math.exp, answers)]
        total = 0.0
        for power in powers:
            total += power
        return [
            (power / total - target) * weight for power, target in zip(powers, desired, strict=True)
        ]
    except (OverflowError, ZeroDivisionError):
        # In C an exponential too large is an infinity, and one over another is no number.
        with np.errstate(over="ignore", invalid="ignore"):
            large = np.exp(answers)
            return (large / np.add.accumulate(large)[-1] - np.array(desired)) * weight


def entropy_errors(answers: list[float], desired: list[float], weight: float) -> Any:
    """``UpdateNetwork`` for a classifier: the slope of the cross entropy at its one output."""
    below = answers[0] - 1.0 + desired[0]
    return [(-1.0 / below if below else -math.inf) * weight]


def regression_errors(answers: list[float], weight: float, errors: Any) -> Any:
    """The second ``UpdateNetwork`` TMVA gives a regression's event, as the classifier's it is
    not: the first output is told to be one, and the others keep the errors they had."""
    return [(answers[0] - 1.0) * weight, *errors[1:]]


class _Layer:
    """The weights between two layers, and the numbers one event leaves there."""

    def __init__(self, weights: Any, deltas: Any, function: Any, combined: Any) -> None:
        before, after = weights.shape
        self.weights, self.changes, self.function = weights, deltas, function
        self.columns = weights.T[:, :-1] if before > 1 else weights.T
        self.terms, self.sums = np.zeros((before, after)), np.zeros((before, after))
        self.inputs = self.sums[-1]
        #: The neurons' activations, with the bias node of the next layer after them.
        self.active = np.ones((after + 1, 1))
        self.values = self.active[:-1, 0]
        self.deltas = np.zeros(after)
        self.delta_column = self.deltas[:, None]
        self.back, self.errors = np.zeros((after, before - 1)), np.zeros((after, before - 1))
        self.error = self.errors[-1]
        self.linear = function.name == "linear"
        #: How a neuron adds up its synapses, if not as their plain sum.
        self.combined = None if combined is COMBINED["sum"] else combined

    def forward(self, active: Any) -> None:
        """Each neuron's sum, one synapse after another, and what its function makes of it."""
        np.multiply(self.weights, active, self.terms)
        if self.combined is None:
            np.add.accumulate(self.terms, 0, None, self.sums)
        else:
            self.inputs[:] = reduce(self.combined, self.terms, np.zeros_like(self.inputs))
        self.values[:] = self.function.value(self.inputs)

    def learn(self, error: Any) -> None:
        """The neurons' deltas, from their errors."""
        if self.linear:
            self.deltas[:] = error
        else:
            np.multiply(error, self.function.slope(self.inputs, self.values), self.deltas)

    def backward(self) -> Any:
        """The errors of the neurons before, from these ones' deltas."""
        np.multiply(self.columns, self.delta_column, self.back)
        np.add.accumulate(self.back, 0, None, self.errors)
        return self.error


class BackPropagation:
    """The steps, and the learning rate that decays epoch by epoch."""

    def __init__(
        self, network: Perceptron, kind: str, rate: float, decay: float, batch: int = 0
    ) -> None:
        self.network, self.kind = network, kind
        self.rate, self.decay, self.batch = rate, decay, batch
        count = len(network.weights)
        self.changes = np.zeros(count)
        self.seen = 0
        self.layers = []
        pairs = list(zip(network.matrices, network.split(self.changes), strict=True))
        for index, (weights, changes) in enumerate(pairs):
            last = index + 1 == len(pairs)
            function = network.last if last else _quick(network.activation, weights.shape[1])
            self.layers.append(_Layer(weights, changes, function, network.combined))
        #: The layers whose errors those before them learn from, the last one first.
        self.backwards = self.layers[:0:-1]
        self.add = MultiplyAdd(count).into

    def epoch(self, sample: Sample, order: Any) -> None:
        """``TrainOneEpoch``: a step for each event, in the order given."""
        columns = list(np.hstack([sample.inputs, np.ones((sample.count, 1))])[:, :, None])
        weights, desired = sample.weights.tolist(), sample.desired.tolist()
        used = set(sample.used.tolist())
        for position, event in enumerate(order, start=1):
            if event in used:
                self.step(columns[event], weights[event], desired[event])
                if self.batch and position % self.batch == 0:
                    self.adjust()

    def step(self, column: Any, weight: float, desired: list[float]) -> None:
        """``TrainOneEvent``: the event through the network, and its errors back again."""
        active = column
        for layer in self.layers:
            layer.forward(active)
            active = layer.active
        answers = self.layers[-1].values.tolist()
        if self.kind == "entropy":
            errors = entropy_errors(answers, desired, weight)
        else:
            errors = softmax_errors(answers, desired, weight)
        self.update(column, errors)
        if self.kind == "regression":
            self.update(column, regression_errors(answers, weight, errors))

    def update(self, column: Any, errors: Any) -> None:
        """``CalculateNeuronDeltas`` and ``UpdateSynapses``."""
        error = self.network.errors
        error[:] = errors
        for layer in self.backwards:
            layer.learn(error)
            error = layer.backward()
        self.layers[0].learn(error)
        if self.batch:
            self.collect(column)
            return
        active = column
        for layer in self.layers:
            np.multiply(active, layer.deltas, layer.changes)
            active = layer.active
        weights = self.network.weights
        self.add(-self.rate, self.changes, weights, weights)

    def collect(self, column: Any) -> None:
        """``UpdateSynapsesBatch``: the event's changes added to those of the batch."""
        active = column
        for layer in self.layers:
            deltas, before = np.broadcast_arrays(layer.deltas, active)
            layer.changes[:] = fmuladd(deltas, before, layer.changes)
            active = layer.active
        self.seen += 1

    def adjust(self) -> None:
        """``AdjustSynapseWeights``: the batch's mean change made."""
        weights = self.network.weights
        self.add(-self.rate, self.changes / self.seen, weights, weights)
        self.changes[:], self.seen = 0.0, 0

    def slow_down(self, late: bool) -> None:
        """``DecaySynapseWeights``: less is learned in each epoch, and in the last ones the rate
        falls faster, by the root of the decay, which is larger than the decay itself."""
        self.rate *= 1.0 - (math.sqrt(self.decay) if late else self.decay)


def _quick(function: Any, count: int) -> Any:
    return QuickTanh(count) if function.name == "tanh" else function
