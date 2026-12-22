"""The layers of a deep network that only look along an event: dense, reshaping, normalising.

Everything is in single precision, as TMVA's CPU architecture has it. A layer's shape is
``(depth, height, width)``, and the values between two layers are one row an event whatever
the shape, laid out depth first.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, ClassVar

import numpy as np
from pyrandom import Random

from ..hooks import TRandom3
from ..log import CONFIG
from ..networks import DL_ACTIVATIONS, activate
from ..xmlfile import Node, floats, number

__all__ = ["ACTIVATION_NAMES", "BatchNorm", "Dense", "Layer", "Reshape", "read_matrix", "slope"]

f32 = np.float32
#: The fewest values TMVA starts another thread for.
THREAD_LEAST = 1000
#: What the seed of the generators of dropping is drawn below.
LARGEST_SEED = 4294967295
Shape = tuple[int, int, int]
#: TMVA's names of the activation functions.
ACTIVATION_NAMES = {
    "linear": "Identity",
    "relu": "Relu",
    "sigmoid": "Sigmoid",
    "tanh": "Tanh",
    "symmrelu": "SymmRelu",
    "softsign": "SoftSign",
    "gauss": "Gauss",
    "fasttanh": "FastTanh",
}


def slope(name: str, x: Any, y: Any) -> Any:
    """An activation's derivative where it took ``x`` to ``y``."""
    found: dict[str, Callable[[], Any]] = {
        "relu": lambda: (x > 0).astype(f32),
        "sigmoid": lambda: y * (1 - y),
        "tanh": lambda: 1 - y * y,
        "symmrelu": lambda: np.where(x < 0, f32(-1), f32(1)),
        "softsign": lambda: (1 - np.abs(y)) ** 2,
        "gauss": lambda: -2 * x * y,
    }
    return found.get(name, lambda: np.ones_like(y))()


def add_matrix(node: Node, name: str, matrix: Any) -> None:
    """``WriteMatrixToXML``: a matrix row after row, in nine figures after the point."""
    rows, columns = matrix.shape
    inner = node.add(name, Rows=rows, Columns=columns)
    inner.line("".join(f"{value:.9e}  " for value in np.ravel(matrix).tolist()))


def read_matrix(node: Any, name: str) -> Any:
    """``ReadMatrixXML``: the matrix a layer wrote under ``name``."""
    found = node.find(name)
    shape = int(found.get("Rows")), int(found.get("Columns"))
    return np.array(floats(found), dtype=f32).reshape(shape)


def _threads_share(size: int) -> int:
    """``TCpuMatrix::GetNWorkItems``: how many of ``size`` values each thread is given."""
    threads = CONFIG.GetNCpu()
    if size < threads * THREAD_LEAST:
        threads = max(size // THREAD_LEAST, 1)
    return size // threads


def dropped(x: Any, keep: float, random: TRandom3) -> Any:
    """``DropoutForward``: inputs made nothing at random, and the rest more to make up for it.

    The values are taken an input after another, all the events of each, in as many pieces as
    there are threads for. Every piece has a generator of its own, whose seed is one number
    drawn for them all and the place the piece starts at.
    """
    seed, share = random.integer(LARGEST_SEED), _threads_share(x.size)
    drawn = [
        Random((seed + at) % 2**32).random(min(share, x.size - at))
        for at in range(0, x.size, share)
    ]
    kept = np.concatenate(drawn).astype(f32) <= f32(keep)
    return np.where(kept.reshape(x.shape, order="F"), x / f32(keep), f32(0))


class Layer(ABC):
    """A layer: its shapes, what it learns, and how values and gradients pass through it."""

    #: The element a weight file has for one, and what each of its weights is called there.
    element: ClassVar[str] = ""
    names: ClassVar[tuple[str, ...]] = ()

    def __init__(self, given: Shape, shape: Shape) -> None:
        self.given, self.shape = given, shape
        #: What is learnt, and after a backward pass the loss' gradient along each.
        self.weights: list[Any] = []
        self.biases: list[Any] = []
        self.grads: list[Any] = []
        #: The share of its inputs kept in training, as ``DropConfig`` has it for a dense layer.
        self.keep = 1.0
        #: What draws the inputs to drop, which is what drew the first weights if anything did.
        self.random = TRandom3(4357)
        #: Whether an event's answer depends on the events answered along with it.
        self.mixes = False

    @property
    def learnt(self) -> list[Any]:
        return [*self.weights, *self.biases]

    def initialise(self, draw: Callable[[int, int], Any]) -> None:
        """Weights drawn by the method's initialisation, in the order TMVA holds them."""
        self.weights = [draw(*weight.shape) for weight in self.weights]
        self.biases = [np.zeros_like(bias) for bias in self.biases]

    @abstractmethod
    def forward(self, x: Any, training: bool = False) -> Any:
        """What the layer makes of a batch's events, a row each."""

    @abstractmethod
    def backward(self, gradient: Any) -> Any:
        """The loss' gradient along the inputs, :attr:`grads` left along what is learnt."""

    def tensor(self, batch: int) -> Shape:
        """The shape of the output tensor TMVA keeps, which ``Print`` shows."""
        depth, height, width = self.shape
        return batch, depth, height * width

    @abstractmethod
    def describe(self, batch: int) -> str:
        """What ``Print`` says of the layer."""

    @abstractmethod
    def attributes(self) -> dict[str, Any]:
        """The attributes of its element."""

    def write(self, parent: Node) -> None:
        """``AddWeightsXMLTo``."""
        node = parent.add(self.element, **self.attributes())
        for name, matrix in zip(self.names, self._stored(), strict=True):
            add_matrix(node, name, matrix)

    def _stored(self) -> list[Any]:
        return self.learnt

    def read(self, node: Any) -> None:
        """``ReadWeightsFromXML``."""
        found = [read_matrix(node, name) for name in self.names]
        self.weights, self.biases = found[: len(self.weights)], found[len(self.weights) :]

    def copied(self) -> list[Any]:
        """What ``CopyParameters`` copies: what is learnt, and whatever else is kept."""
        return [value.copy() for value in self.learnt]

    def put(self, values: list[Any]) -> None:
        """What :meth:`copied` gave, put back."""
        count = len(self.weights)
        self.weights = values[:count]
        self.biases = values[count : count + len(self.biases)]


class Active(Layer):
    """A layer whose output is put through an activation, and whose weights are kept small."""

    function: str

    def _activate(self, z: Any) -> Any:
        self.before, self.after = z, activate(self.function, z).astype(f32)
        return self.after

    def _through(self, gradient: Any) -> Any:
        """The gradient along what the activation was given."""
        return (gradient * slope(self.function, self.before, self.after)).astype(f32)

    def regularise(self, kind: str, decay: float) -> None:
        matrix = self.weights[0]
        if kind == "1":
            self.grads[0] = self.grads[0] + f32(decay) * np.where(matrix < 0, f32(-1), f32(1))
        elif kind == "2":
            self.grads[0] = self.grads[0] + f32(2 * decay) * matrix

    def _function(self) -> str:
        return f"\t Activation Function = {ACTIVATION_NAMES[self.function]}"


class Dense(Active):
    """``TDenseLayer``: every output of every input, the inputs dropped at random in training."""

    element = "DenseLayer"
    names = ("Weights", "Biases")

    def __init__(self, given: Shape, width: int, function: str) -> None:
        super().__init__(given, (1, 1, width))
        self.function = function
        self.weights = [np.zeros((width, given[2]), f32)]
        self.biases = [np.zeros((width, 1), f32)]

    def forward(self, x: Any, training: bool = False) -> Any:
        self.x = x = dropped(x, self.keep, self.random) if training and self.keep != 1.0 else x
        return self._activate(x @ self.weights[0].T + self.biases[0][:, 0])

    def backward(self, gradient: Any) -> Any:
        passed = self._through(gradient)
        self.grads = [passed.T @ self.x, passed.sum(axis=0)[:, None]]
        # TMVA drops no gradient: its ``DropoutBackward`` has nothing in it on a CPU.
        return passed @ self.weights[0]

    def tensor(self, batch: int) -> Shape:
        return 1, batch, self.shape[2]

    def describe(self, batch: int) -> str:
        width = self.shape[2]
        text = (
            f" DENSE Layer: \t ( Input ={self.given[2]:6d} , Width ={width:6d} ) "
            f"\tOutput = ( {1:2d} ,{batch:6d} ,{width:6d} ) {self._function()}"
        )
        return text if self.keep == 1.0 else f"{text}\t Dropout prob. = {self.keep:g}"

    def attributes(self) -> dict[str, Any]:
        return {"Width": self.shape[2], "ActivationFunction": DL_ACTIVATIONS.index(self.function)}


class Reshape(Layer):
    """``TReshapeLayer``: the same values under another shape."""

    element = "ReshapeLayer"

    def __init__(self, given: Shape, shape: Shape, flat: bool) -> None:
        size = given[0] * given[1] * given[2]
        super().__init__(given, (1, 1, size) if flat else shape)
        self.flat = flat
        if size != self.shape[0] * self.shape[1] * self.shape[2]:
            sides = [" x ".join(map(str, side)) for side in (given, shape)]
            raise ValueError(f"Reshape Dimensions not compatible: {sides[0]} --> {sides[1]}")

    def forward(self, x: Any, training: bool = False) -> Any:
        return x

    def backward(self, gradient: Any) -> Any:
        return gradient

    def tensor(self, batch: int) -> Shape:
        return (1, batch, self.shape[2]) if self.flat else super().tensor(batch)

    def describe(self, batch: int) -> str:
        sides = [" , ".join(map(str, side)) for side in (self.given, self.tensor(batch))]
        return f" RESHAPE Layer \t Input = ( {sides[0]} ) \tOutput = ( {sides[1]} ) "

    def attributes(self) -> dict[str, Any]:
        depth, height, width = self.shape
        return {"Depth": depth, "Height": height, "Width": width, "Flattening": int(self.flat)}


class BatchNorm(Layer):
    """``TBatchNormLayer``: each feature brought to a mean and a spread that are learnt.

    In training the batch's own mean and variance are taken off; afterwards the running ones
    are, which without a momentum are the mean over the batches since the last evaluation.
    """

    element = "BatchNormLayer"
    names = ("Training-mu", "Training-variance", "Gamma", "Beta")

    def __init__(
        self,
        given: Shape,
        momentum: float = -1.0,
        epsilon: float = 0.0001,
        last: Layer | None = None,
        channels: bool = False,
    ) -> None:
        super().__init__(given, given)
        self.momentum, self.epsilon, self.last = f32(momentum), f32(epsilon), last
        #: Whether a feature is a whole channel of an image, or one value of an event.
        self.channels = self.mixes = channels
        size = given[0] if channels else given[0] * given[1] * given[2]
        self.weights = [np.ones((1, size), f32), np.zeros((1, size), f32)]
        self.running = [np.zeros((1, size), f32), np.ones((1, size), f32)]
        self.batches = 0

    def initialise(self, draw: Callable[[int, int], Any]) -> None:
        """Nothing is drawn: it starts as what changes nothing."""

    def _columns(self, x: Any) -> Any:
        """The values with a column for each thing normalised.

        For an image that ought to be a channel. TMVA's processor code takes an equal share of
        the batch as it lies in memory instead, an event after another and the channels side by
        side within it: the first of two "channels" is both channels of the first half of the
        events. Networks are trained, and answer, by that, so it is done here too.
        """
        if not self.channels:
            return x
        depth = self.given[0]
        return np.moveaxis(x.reshape(len(x), depth, -1), 1, 2).reshape(depth, -1).T

    def _restored(self, columns: Any, events: int) -> Any:
        if not self.channels:
            return columns
        depth = self.given[0]
        return np.moveaxis(columns.T.reshape(events, -1, depth), 2, 1).reshape(events, -1)

    def forward(self, x: Any, training: bool = False) -> Any:
        columns, (gamma, beta) = self._columns(x), self.weights
        if training:
            mean = columns.mean(axis=0, dtype=np.float64)
            self.centred = (columns - mean).astype(f32)
            variance = np.mean((columns - mean) ** 2, axis=0, dtype=np.float64).astype(f32)
            self.scale = (1.0 / np.sqrt(variance + self.epsilon)).astype(f32)
            self._run(mean.astype(f32), variance, len(columns))
            made = gamma[0] * self.scale * self.centred + beta[0]
        else:
            self.batches = 0
            mean, variance = self.running[0][0], self.running[1][0]
            made = gamma[0] * (columns - mean) / np.sqrt(variance + self.epsilon) + beta[0]
        return self._restored(made.astype(f32), len(x))

    def _run(self, mean: Any, variance: Any, count: int) -> None:
        """The running mean and variance, with one batch more in them."""
        unbiased = variance * count / (f32(count - 1) + self.epsilon)
        decay = float(self.momentum)
        if self.batches == 0:
            decay = 0.0
        elif self.momentum < 0:
            decay = self.batches / (self.batches + 1)
        old, spread = self.running
        self.running = [
            (decay * old + (1.0 - decay) * mean).astype(f32),
            (decay * spread + (1.0 - decay) * unbiased).astype(f32),
        ]
        self.batches += 1

    def backward(self, gradient: Any) -> Any:
        passed = self._columns(gradient)
        count, gamma = len(passed), self.weights[0][0]
        scaled = self.centred * self.scale
        self.grads = [(passed * scaled).sum(axis=0)[None], passed.sum(axis=0)[None]]
        back = count * passed - passed.sum(axis=0) - scaled * (passed * scaled).sum(axis=0)
        return self._restored((gamma * self.scale / count * back).astype(f32), len(gradient))

    def tensor(self, batch: int) -> Shape:
        """The tensor of the layer before with its first side put last."""
        before = (batch, self.given[2], 1) if self.last is None else self.last.tensor(batch)
        return before[1], before[2], before[0]

    def describe(self, batch: int) -> str:
        made = " , ".join(map(str, self.tensor(batch)))
        return (
            f" BATCH NORM Layer: \t Input/Output = ( {made} ) "
            f"\t Norm dim ={self.weights[0].shape[1]:6d}\t axis = {1 if self.channels else -1}\n"
        )

    def attributes(self) -> dict[str, Any]:
        return {"Momentum": number(self.momentum), "Epsilon": number(self.epsilon)}

    def _stored(self) -> list[Any]:
        return [*self.running, *self.weights]

    def read(self, node: Any) -> None:
        self.momentum, self.epsilon = f32(node.get("Momentum")), f32(node.get("Epsilon"))
        found = [read_matrix(node, name) for name in self.names]
        self.running, self.weights = found[:2], found[2:]

    def copied(self) -> list[Any]:
        return [*super().copied(), *(value.copy() for value in self.running)]

    def put(self, values: list[Any]) -> None:
        self.weights, self.running = values[:2], values[2:]
