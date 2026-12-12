"""The training of a deep network, as ``MethodDL::TrainDeepNet`` goes about it.

An epoch is the training events shuffled and taken a whole batch at a time, what is left
over of them being left out; a batch's loss is the mean over it of each event's, times the
event's weight. After an epoch the validation events, batch by batch, say whether the network
is the best so far, and the best is what is kept.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..shuffle import RandomGenerator, shuffle
from .layers import Dense, f32
from .network import DeepNetwork

__all__ = ["Phase", "Training", "describe_phase", "loss", "loss_gradient"]

#: The optimisers' parameters and their defaults, as ``MethodDL`` has them.
PARAMETERS: dict[str, dict[str, float]] = {
    "ADAM": {"beta1": 0.9, "beta2": 0.999, "eps": 1e-7},
    "ADAGRAD": {"eps": 1e-8},
    "RMSPROP": {"eps": 1e-7, "rho": 0.9},
    "ADADELTA": {"eps": 1e-8, "rho": 0.95},
    "SGD": {},
}


@dataclass
class Phase:
    """One phase of ``TrainingStrategy``."""

    learning_rate: float = 1e-5
    momentum: float = 0.3
    batch_size: int = 30
    convergence_steps: int = 100
    max_epochs: int = 2000
    interval: int = 7
    decay: float = 0.0
    regularization: str = "0"
    dropout: tuple[float, ...] = ()
    optimizer: str = "ADAM"
    parameters: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.optimizer not in PARAMETERS:
            self.optimizer = "ADAM"
        self.parameters = {**PARAMETERS[self.optimizer], **self.parameters}


#: The number a setting starts with, as ``Atof`` and ``Atoi`` read it.
LEADING = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
#: The settings that are numbers: their names, and what is made of them.
NUMBERS: dict[str, tuple[str, Callable[[float], Any]]] = {
    "LEARNINGRATE": ("learning_rate", float),
    "MOMENTUM": ("momentum", float),
    "BATCHSIZE": ("batch_size", int),
    "CONVERGENCESTEPS": ("convergence_steps", int),
    "MAXEPOCHS": ("max_epochs", int),
    "TESTREPETITIONS": ("interval", int),
    "WEIGHTDECAY": ("decay", float),
}


def _leading(text: str) -> float:
    found = LEADING.match(text)
    return float(found.group()) if found else 0.0


def read_phases(text: str) -> list[Phase]:
    """``TrainingStrategy``: the phases between its bars, TMVA's defaults for what is not said."""
    return [_phase(block) for block in text.replace(" ", "").split("|") if block]


def _phase(block: str) -> Phase:
    """One phase of a strategy, from its ``name=value`` s."""
    pairs = (item.split("=", 1) for item in block.split(",") if item.find("=") > 0)
    given = {name.upper(): value for name, value in pairs}
    found: dict[str, Any] = {
        field: make(_leading(given[name]))
        for name, (field, make) in NUMBERS.items()
        if name in given
    }
    optimizer = given.get("OPTIMIZER", "ADAM").upper()
    return Phase(
        **found,
        optimizer=optimizer,
        parameters=_parameters(optimizer, given),
        dropout=tuple(_leading(p) for p in given.get("DROPCONFIG", "").split("+") if p),
        regularization={"L1": "1", "L2": "2"}.get(given.get("REGULARIZATION", ""), "0"),
    )


def _parameters(optimizer: str, given: dict[str, str]) -> dict[str, float]:
    """The optimiser's own numbers, those that are said."""
    names = {name: f"{optimizer}_{name}".upper() for name in PARAMETERS.get(optimizer, {})}
    return {name: _leading(given[word]) for name, word in names.items() if word in given}


def describe_phase(phase: Phase) -> str:
    """The optimiser and its parameters, as the header of a phase gives them."""
    listed = ",".join(f"{name}={value:g}" for name, value in phase.parameters.items())
    return phase.optimizer + (f" ({listed})" if listed else "")


def loss(kind: str, raw: Any, target: Any, weights: Any) -> float:
    """A batch's loss: ``CrossEntropy``, ``SoftmaxCrossEntropy`` or ``MeanSquaredError``."""
    if kind == "ce":
        tail = np.logaddexp(0.0, -raw)
        each = target * tail + (1.0 - target) * (raw + tail)
    elif kind == "softmax":
        peak = raw.max(axis=1, keepdims=True)
        spread = peak + np.log(np.exp(raw - peak).sum(axis=1, keepdims=True))
        return float(np.mean((target * (spread - raw)).sum(axis=1) * weights))
    else:
        each = (target - raw) ** 2
    return float(np.mean(each * weights[:, None]))


def loss_gradient(kind: str, raw: Any, target: Any, weights: Any) -> Any:
    """The gradient of :func:`loss` along the output."""
    events, width = raw.shape
    if kind == "softmax":
        shifted = np.exp(raw - raw.max(axis=1, keepdims=True))
        apart, norm = shifted / shifted.sum(axis=1, keepdims=True) - target, 1.0 / events
    elif kind == "ce":
        apart, norm = 1.0 / (1.0 + np.exp(-raw)) - target, 1.0 / (events * width)
    else:
        apart, norm = raw - target, 2.0 / (events * width)
    return (norm * apart * weights[:, None]).astype(f32)


class Stepper:
    """An optimiser: what it keeps of the gradients so far, and the step it takes by them."""

    def __init__(self, phase: Phase) -> None:
        self.phase, self.step = phase, 0
        self.kept: dict[int, list[Any]] = {}

    def update(self, index: int, value: Any, gradient: Any) -> Any:
        """``value`` after one step, its own memory being kept under ``index``."""
        kept = self.kept.setdefault(index, [np.zeros_like(value), np.zeros_like(value)])
        made = getattr(self, f"_{self.phase.optimizer.lower()}")(kept, gradient)
        return (value - made).astype(f32)

    def _sgd(self, kept: list[Any], gradient: Any) -> Any:
        kept[0] = f32(self.phase.momentum) * kept[0] + gradient
        return f32(self.phase.learning_rate) * kept[0]

    def _adam(self, kept: list[Any], gradient: Any) -> Any:
        beta1, beta2, eps = (self.phase.parameters[name] for name in ("beta1", "beta2", "eps"))
        kept[0] = (beta1 * kept[0] + (1 - beta1) * gradient).astype(f32)
        kept[1] = (beta2 * kept[1] + (1 - beta2) * gradient * gradient).astype(f32)
        rate = self.phase.learning_rate * np.sqrt(1 - beta2**self.step) / (1 - beta1**self.step)
        return f32(rate) * kept[0] / (np.sqrt(kept[1]) + f32(eps))

    def _adagrad(self, kept: list[Any], gradient: Any) -> Any:
        kept[0] = kept[0] + gradient**2
        eps = f32(self.phase.parameters["eps"])
        return f32(self.phase.learning_rate) * gradient / np.sqrt(kept[0] + eps)

    def _rmsprop(self, kept: list[Any], gradient: Any) -> Any:
        rho, eps = f32(self.phase.parameters["rho"]), f32(self.phase.parameters["eps"])
        kept[0] = rho * kept[0] + (1 - rho) * gradient**2
        now = gradient / np.sqrt(kept[0] + eps)
        kept[1] = f32(self.phase.momentum) * kept[1] + f32(self.phase.learning_rate) * now
        return kept[1]

    def _adadelta(self, kept: list[Any], gradient: Any) -> Any:
        rho, eps = f32(self.phase.parameters["rho"]), f32(self.phase.parameters["eps"])
        kept[0] = rho * kept[0] + (1 - rho) * gradient**2
        now = np.sqrt(kept[1] + eps) / np.sqrt(kept[0] + eps) * gradient
        kept[1] = rho * kept[1] + (1 - rho) * now**2
        return f32(self.phase.learning_rate) * now


class Training:
    """A phase of the training over its samples, each ``(values, target, weights)``."""

    def __init__(self, net: DeepNetwork, train: Any, valid: Any, kind: str, phase: Phase) -> None:
        self.net, self.kind, self.phase = net, kind, phase
        self.train = [np.asarray(part, dtype=f32) for part in train]
        self.valid = [np.asarray(part, dtype=f32) for part in valid]
        self.order = list(range(len(self.train[0])))
        self.stepper = Stepper(phase)
        for index, layer in enumerate(net.layers):
            given = index < len(phase.dropout) and isinstance(layer, Dense)
            layer.keep = 1.0 - phase.dropout[index] if given else 1.0

    def validate(self) -> float:
        """The validation events' loss, batch by batch, and what the weights cost."""
        size, total = self.phase.batch_size, 0.0
        batches = len(self.valid[0]) // size
        for at in range(0, batches * size, size):
            values, target, weights = (part[at : at + size] for part in self.valid)
            total += loss(self.kind, self.net.forward(values), target, weights)
        return total / batches + self._penalty()

    def _penalty(self) -> float:
        return self.net.penalty(self.phase.regularization, self.phase.decay)

    def epoch(self, generator: RandomGenerator) -> float:
        """One epoch; the mean of its batches' losses, each as it was before its step."""
        shuffle(self.order, generator)
        size, total = self.phase.batch_size, 0.0
        batches = len(self.order) // size
        for at in range(0, batches * size, size):
            picked = np.array(self.order[at : at + size])
            values, target, weights = (part[picked] for part in self.train)
            raw = self.net.forward(values, True)
            total += loss(self.kind, raw, target, weights)
            self._descend(loss_gradient(self.kind, raw, target, weights))
        return total / batches

    def _descend(self, gradient: Any) -> None:
        self.net.backward(gradient, self.phase.regularization, self.phase.decay)
        self.stepper.step += 1
        index = 0
        for layer in self.net.layers:
            made = []
            for value, along in zip(layer.learnt, layer.grads, strict=True):
                made.append(self.stepper.update(index, value, along))
                index += 1
            count = len(layer.weights)
            layer.weights, layer.biases = made[:count], made[count:]

    def _over(self, epoch: int, since: int) -> bool:
        """Is the phase over: too long without getting better, or at its last epoch?"""
        return since > self.phase.convergence_steps or epoch >= self.phase.max_epochs

    def run(self, seed: int, lowest: float, report: Any) -> None:
        """Epochs until it no longer improves, the network left as the best of them.

        Every ``TestRepetitions`` epochs it is tried on the validation events, and ``report``
        told the epoch, both losses, whether it is the best, how long since one was, and when
        the trying began.
        """
        generator, since, epoch, done = RandomGenerator(seed), 0, 0, False
        best, interval = [layer.copied() for layer in self.net.layers], self.phase.interval
        while not done:
            epoch += 1
            error = self.epoch(generator)
            if epoch % interval:
                continue
            tried = time.perf_counter()
            valid = self.validate()
            improved = valid < lowest
            since = 0 if improved else since + interval
            if improved:
                best = [layer.copied() for layer in self.net.layers]
            lowest = min(lowest, valid) if lowest > 0 else valid
            report(epoch, (error + self._penalty(), valid), improved, since, tried)
            done = self._over(epoch, since)
        for layer, values in zip(self.net.layers, best, strict=True):
            layer.put(values)
