"""A deep network: its layers one after another, its loss, and its weight file's element."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..hooks import TRandom3
from ..networks import activate, softmax
from ..xmlfile import Node, number
from .layers import Active, Layer, Shape, f32
from .layout import rebuilt

__all__ = ["INITIALISATIONS", "DeepNetwork", "from_xml"]

#: ``WeightInitialization``, and the letter a weight file has for each.
INITIALISATIONS = {
    "XAVIER": "X", "XAVIERUNIFORM": "F", "GAUSS": "G", "UNIFORM": "U", "ZERO": "Z",
    "IDENTITY": "I",
}  # fmt: skip
#: How many events are answered at once when no event's answer depends on the others'.
CHUNK = 1000


class DeepNetwork:
    """``TDeepNet``: the layers, and the function its last layer's values are put through."""

    def __init__(self, layers: list[Layer], shape: Shape, output: str) -> None:
        self.layers, self.shape, self.output = layers, shape, output
        #: How many events TMVA answers at once, what is left over being answered one by one.
        self.batch = 1

    def initialise(self, how: str, random: TRandom3) -> None:
        """Every layer's weights drawn from ``random`` as ``WeightInitialization`` says."""
        letter = INITIALISATIONS.get(how.upper(), "F")
        for layer in self.layers:
            layer.random = random
            layer.initialise(lambda rows, columns: _drawn(letter, random, rows, columns))

    def forward(self, x: Any, training: bool = False) -> Any:
        for layer in self.layers:
            x = layer.forward(x, training)
        return x

    def backward(self, gradient: Any, kind: str, decay: float) -> None:
        """Every layer's gradients, from the loss' along the output."""
        for layer in reversed(self.layers):
            gradient = layer.backward(gradient)
            if isinstance(layer, Active):  # the only layers whose weights TMVA holds back
                layer.regularise(kind, decay)

    def raw(self, values: Any) -> Any:
        """The last layer's values, for as many events at a time as change nothing of them."""
        x = np.asarray(values, dtype=f32)
        found = [self.forward(x[start:end]) for start, end in self._spans(len(x))]
        return np.concatenate(found).astype(np.float64) if found else np.zeros((0, 1))

    def _spans(self, events: int) -> list[tuple[int, int]]:
        """Where each lot of events starts and ends: TMVA's own where one sways another."""
        if not any(layer.mixes for layer in self.layers):
            return [(at, at + CHUNK) for at in range(0, events, CHUNK)]
        batch = min(self.batch, events)
        whole = events // max(batch, 1) * batch
        spans = [(at, at + batch) for at in range(0, whole, max(batch, 1))]
        return spans + [(at, at + 1) for at in range(whole, events)]

    def __call__(self, values: Any) -> Any:
        x = self.raw(values)
        if self.output == "softmax":
            return softmax(x)
        return activate(self.output, x)

    def penalty(self, kind: str, decay: float) -> float:
        """``RegularizationTerm``: what every layer's weights cost."""
        matrices = [weight for layer in self.layers for weight in layer.weights]
        if kind == "1":
            return decay * sum(float(np.sum(np.abs(matrix))) for matrix in matrices)
        return decay * sum(float(np.sum(matrix**2)) for matrix in matrices) if kind == "2" else 0.0

    def dl_xml(self, parent: Node, loss: str, output: str, **settings: Any) -> None:
        """``MethodDL::AddWeightsXMLTo``; ``settings`` are the batch, the method and the decay."""
        depth, height, width = self.shape
        batch, flat = settings.get("batch", 1), depth == height == 1
        weights = parent.add(
            "Weights",
            NetDepth=len(self.layers),
            InputDepth=depth,
            InputHeight=height,
            InputWidth=width,
            BatchSize=1,
            BatchDepth=1 if flat else batch,
            BatchHeight=batch if flat else depth,
            BatchWidth=height * width,
            LossFunction=loss,
            Initialization=settings.get("initialisation", "F"),
            Regularization=settings.get("regularisation", "0"),
            OutputFunction=output,
            WeightDecay=number(f32(settings.get("decay", 0.0))),
        )
        for layer in self.layers:
            layer.write(weights)


def _drawn(letter: str, random: TRandom3, rows: int, columns: int) -> Any:
    """A matrix drawn column after column, as TMVA's are laid out in memory."""
    if letter in "ZI":
        return np.eye(rows, columns, dtype=f32) * f32(letter == "I")
    size = rows * columns
    fans = columns + rows if letter in "XF" else columns
    spread = float(f32(np.sqrt((6.0 if letter in "XF" else 2.0) / fans)))
    if letter in "FU":
        drawn = np.asarray(random.uniform(-spread, spread, size))
    elif letter == "G":
        drawn = np.array([random.gaus(0.0, spread) for _ in range(size)])
    else:
        drawn = np.array([_near(random, spread) for _ in range(size)])
    return drawn.astype(f32).reshape(columns, rows).T


def _near(random: TRandom3, spread: float) -> float:
    """A Gaussian draw, drawn again while it is more than two spreads from nought."""
    while True:
        value = float(random.gaus(0.0, spread))
        if abs(f32(value)) <= 2 * spread:
            return value


def from_xml(node: Any) -> DeepNetwork:
    """``ReadWeightsFromXML``: the network a ``<Weights>`` element holds."""
    shape = tuple(int(node.get(f"Input{side}")) for side in ("Depth", "Height", "Width"))
    functions = {"S": "sigmoid", "M": "softmax", "T": "softmax"}
    made = DeepNetwork([], shape, functions.get(str(node.get("OutputFunction")), "linear"))  # type: ignore[arg-type]
    for element in node:
        last = made.layers[-1] if made.layers else None
        layer = rebuilt(element, last.shape if last else made.shape, last)
        layer.read(element)
        made.layers.append(layer)
    return made
