"""A network's layers from TMVA's option strings: ``InputLayout`` and ``Layout``."""

from __future__ import annotations

import ast
import operator
import re
from collections.abc import Callable
from typing import Any

from ..networks import ACTIVATIONS
from .images import Conv, MaxPool, Window
from .layers import BatchNorm, Dense, Layer, Reshape, Shape
from .recurrent import Gru, Lstm, Recurrent, Rnn

__all__ = ["build", "input_shape", "width_of"]

#: The arithmetic a layer width may be written in.
OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.floordiv,
    ast.FloorDiv: operator.floordiv,
}


def width_of(text: str, nvar: int) -> int:
    """A width as written - ``128``, ``N+10``, ``(N+100)*2`` - worked out."""

    def value(node: ast.AST) -> int:
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return node.value
        if isinstance(node, ast.Name) and node.id in ("N", "n"):
            return nvar
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            return int(OPERATORS[type(node.op)](value(node.left), value(node.right)))
        raise ValueError(f"the layer width {text!r} is not arithmetic in N")

    return value(ast.parse(text.strip(), mode="eval").body)


def _whole(text: str) -> int:
    """``TString::Atoi``: the whole number a text starts with, or 0."""
    found = re.match(r"\s*([+-]?\d+)", text)
    return int(found.group(1)) if found else 0


def input_shape(layout: str, nvar: int) -> Shape:
    """``ParseInputLayout``: depth, height and width, the missing ones being 1.

    Two numbers are a recurrent network's, its steps and its inputs; none, or noughts, are
    the variables in a row.
    """
    sides = [abs(_whole(side)) for side in layout.split("|") if side]
    if not any(sides):
        return 1, 1, nvar
    if len(sides) == 1:
        return 1, 1, sides[0]
    if len(sides) == 2:
        return sides[0], 1, sides[1]
    return sides[0], sides[1], sides[2]


class _Builder:
    """The layers so far, and what each kind of layer's text adds to them."""

    def __init__(self, shape: Shape, nvar: int, outputs: int) -> None:
        self.shape, self.nvar, self.outputs = shape, nvar, outputs
        self.layers: list[Layer] = []

    def dense(self, parts: list[str]) -> Layer:
        function, width = "tanh", 0
        for part in (part for part in parts if part != "DENSE"):
            if part.lower() in ACTIVATIONS:
                function = ACTIVATIONS[part.lower()]
            elif width == 0:
                width = width_of(part, self.nvar)
        return Dense(self.shape, width or self.outputs, function)

    def conv(self, parts: list[str]) -> Layer:
        numbers = _numbers(parts, 7)
        window = Window(*zip(numbers[1:6:2], numbers[2:7:2], strict=True))
        function = ACTIVATIONS.get(parts[8].lower(), "tanh") if len(parts) > 8 else "tanh"
        return Conv(self.shape, numbers[0], window, function)

    def pool(self, parts: list[str]) -> Layer:
        height, width, down, across = _numbers(parts, 4)
        return MaxPool(self.shape, Window((height, width), (down, across), (0, 0)))

    def reshape(self, parts: list[str]) -> Layer:
        depth, height, width = _numbers([part for part in parts if part != "FLAT"], 3)
        return Reshape(self.shape, (depth, height, width), "FLAT" in parts)

    def norm(self, parts: list[str]) -> Layer:
        settings = [float(part) for part in parts[1:3]]
        last = self.layers[-1] if self.layers else None
        made = BatchNorm(self.shape, *settings, last=last, channels=_imaged(last))
        return made

    def recurrent(self, kind: type[Recurrent], parts: list[str]) -> Layer:
        state, size, steps, remember, every, after = _numbers(parts, 6)
        depth, height, width = self.shape
        if size != width:
            raise ValueError(
                f"Inconsistent input size with input layout  - it should be {size} instead of "
                f"{width}"
            )
        if steps not in (depth, height):
            raise ValueError(
                f"Inconsistent time steps with input layout - it should be {steps} instead of "
                f"{height}"
            )
        options = {"after": bool(after)} if kind is Gru else {}
        return kind(self.shape, state, steps, bool(remember), bool(every), **options)

    def add(self, text: str) -> None:
        parts = [part.strip() for part in text.split("|") if part.strip()]
        kinds: dict[str, Callable[[list[str]], Layer]] = {
            "CONV": self.conv,
            "MAXPOOL": self.pool,
            "RESHAPE": self.reshape,
            "BNORM": self.norm,
            "RNN": lambda parts: self.recurrent(Rnn, parts),
            "LSTM": lambda parts: self.recurrent(Lstm, parts),
            "GRU": lambda parts: self.recurrent(Gru, parts),
        }
        layer = kinds.get(parts[0], self.dense)(parts)
        self.layers.append(layer)
        self.shape = layer.shape


def _numbers(parts: list[str], count: int) -> list[int]:
    """The whole numbers after a layer's kind, and noughts for those not given."""
    found = [_whole(part) for part in parts[1 : count + 1]]
    return found + [0] * (count - len(found))


def _imaged(last: Layer | None) -> bool:
    """Whether a layer's output is an image, whose channels are normalised whole."""
    return isinstance(last, (Conv, MaxPool))


def build(layout: str, shape: Shape, nvar: int, outputs: int) -> list[Layer]:
    """``CreateDeepNet``: the layers a ``Layout`` names; a kind it has not is a dense layer."""
    made = _Builder(shape, nvar, outputs)
    for text in (piece for piece in layout.split(",") if piece.strip(" |")):
        made.add(text)
    return made.layers


def rebuilt(node: Any, shape: Shape, last: Layer | None) -> Layer:
    """The layer a weight file's element describes, before its weights are read."""

    def number(name: str) -> int:
        return int(node.get(name, 0))

    kind = node.tag
    if kind in ("RNNLayer", "LSTMLayer", "GRULayer"):
        made = {"RNNLayer": Rnn, "LSTMLayer": Lstm, "GRULayer": Gru}[kind]
        options = {"after": bool(number("ResetGateAfter"))} if made is Gru else {}
        flags = bool(number("RememberState")), bool(number("ReturnSequence"))
        return made(shape, number("StateSize"), number("TimeSteps"), *flags, **options)
    if kind == "BatchNormLayer":
        return BatchNorm(shape, last=last, channels=_imaged(last))
    if kind == "ReshapeLayer":
        sides = number("Depth"), number("Height"), number("Width")
        return Reshape(shape, sides, bool(number("Flattening")))
    return _windowed(node, shape, number)


def _windowed(node: Any, shape: Shape, number: Callable[[str], int]) -> Layer:
    """A dense layer, or one with a filter."""
    from ..networks import DL_ACTIVATIONS

    function = DL_ACTIVATIONS[number("ActivationFunction")]
    if node.tag == "DenseLayer":
        return Dense(shape, number("Width"), function)
    window = Window(
        (number("FilterHeight"), number("FilterWidth")),
        (number("StrideRows"), number("StrideCols")),
        (number("PaddingHeight"), number("PaddingWidth")),
    )
    if node.tag == "MaxPoolLayer":
        return MaxPool(shape, window)
    return Conv(shape, number("Depth"), window, function)
