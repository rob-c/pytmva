"""``SOFIE::PyKeras``: a network read from a file that Keras saved.

Keras opens the file and answers what its layers are; a dense layer and its activation become
two operators, named as ROOT names them, since the generated code has those names. Keras itself
is only imported when a file is read.
"""

from __future__ import annotations

import importlib
import os
import re
from collections.abc import Callable
from typing import Any

import numpy as np

from pytmva.hooks import unsupported
from pytmva.sofie.gemm import Gemm
from pytmva.sofie.model import Model
from pytmva.sofie.onnx import parsed_at
from pytmva.sofie.operators import Operator, Relu, Sigmoid, Softmax, Tanh, check_float
from pytmva.sofie.shapes import type_of_name

__all__ = ["parse"]

#: The activations there are operators for, by Keras's name of the function.
_ACTIVATIONS: dict[str, Callable[[str, str], Operator]] = {
    "relu": Relu,
    "sigmoid": Sigmoid,
    "softmax": lambda read, made: Softmax(-1, read, made),
    "tanh": Tanh,
}
#: The layers that are an activation and nothing else, by the name of their class.
_LAYERS = {"ReLU": "relu", "Softmax": "softmax"}


def _numbered(version: str) -> tuple[int, ...]:
    return tuple(int(one) for one in re.findall(r"\d+", version)[:2])


class _Names:
    """What a model's tensors are called, which changed with Keras 3.

    A ``Sequential`` model of Keras 3 does not call a layer's input what it calls the output of
    the layer before it, so there the tensors are named after the layers, as ROOT names them.
    """

    def __init__(self, keras: Any, model: Any) -> None:
        self.model = model
        self.old = _numbered(keras.__version__) < (2, 16)
        self.named = self.old or type(model).__name__ == "Functional"

    def read(self, at: int, layer: Any) -> str:
        """The tensor a layer reads."""
        if self.named or "input_layer" in layer.input.name:
            return str(layer.input.name)
        if at == 0:
            return f"tensor_input_{layer.name}"
        return f"tensor_output_{self.model.layers[at - 1].name}"

    def made(self, layer: Any) -> str:
        """The tensor a layer makes."""
        return str(layer.output.name) if self.named else f"tensor_output_{layer.name}"

    def weight(self, weight: Any) -> str:
        return str(weight.name if self.old else weight.path)

    def inputs(self) -> list[str]:
        if self.old:
            return [str(name) for name in self.model.input_names]
        return [str(one.name) for one in self.model.inputs]

    def outputs(self) -> list[str]:
        """The tensors the model answers with."""
        if not self.named:
            return [self.made(self.model.layers[-1])]
        return [str(self.model.get_layer(name).output.name) for name in self.model.output_names]


def _activation(name: str, read: str, made: str) -> Operator:
    if name not in _ACTIVATIONS:
        raise unsupported(
            f"TMVA.SOFIE - parsing keras activation function {name} is not yet supported: use "
            f"one of {', '.join(sorted(_ACTIVATIONS))}"
        )
    return _ACTIVATIONS[name](read, made)


def _dense(model: Model, layer: Any, read: str, made: str, weights: list[str]) -> None:
    """A dense layer: the matrix product, and its activation on what that makes."""
    name = layer.activation.__name__
    straight = name == "linear"
    inner = made if straight else f"{layer.name}Dense"
    operator = None if straight else _activation(name, inner, made)
    model.add_operator(Gemm((read, *weights), inner, beta=1.0 if len(weights) > 1 else 0.0))
    if operator is not None:
        model.add_operator(operator)


def _layer(model: Model, names: _Names, at: int, layer: Any) -> None:
    """One layer's operators."""
    kind = type(layer).__name__
    if kind == "InputLayer":
        return
    known = _LAYERS.get(kind)
    if kind not in ("Dense", "Activation") and known is None:
        raise unsupported(
            f"TMVA.SOFIE - parsing keras layer {kind} is not yet supported: the layers that are "
            f"read are Dense, Activation, {', '.join(sorted(_LAYERS))} and an input"
        )
    check_float(type_of_name(str(layer.dtype)), "Gemm" if kind == "Dense" else "activation")
    read, made = names.read(at, layer), names.made(layer)
    if kind == "Dense":
        _dense(model, layer, read, made, [names.weight(one) for one in layer.weights])
        return
    model.add_operator(_activation(known or layer.activation.__name__, read, made))


def _kind(tensor: Any) -> int:
    """An input's type: ``float32``, or ``<dtype: 'float32'>`` as TensorFlow writes it."""
    return type_of_name(re.sub(r"<dtype: '(.*)'>", r"\1", str(tensor.dtype)))


def _inputs(model: Model, names: _Names, batch_size: int) -> None:
    """The inputs, with the batch size where the network leaves it open."""
    given = names.model.input_shape
    shapes = given if isinstance(given, list) else [given]
    for name, tensor, shape in zip(names.inputs(), names.model.inputs, shapes, strict=True):
        first = shape[0] if shape[0] is not None and shape[0] > 0 else batch_size
        model.add_input(name, _kind(tensor), [first, *shape[1:]])
        model.add_input_name(name)


def parse(path: str, batch_size: int = 1) -> Model:
    """``PyKeras.Parse``: the model a Keras file has; a batch size it leaves open is one."""
    keras = importlib.import_module("keras")
    if not os.path.exists(path):
        raise RuntimeError(f"Model file {path} not found!")
    network = keras.models.load_model(path)
    # ROOT leaves out the line's end, so that the header, which drops a letter, loses a digit.
    model = Model(path.rpartition("/")[2], parsed_at().rstrip("\n"))
    print("PyKeras: parsing model ", path)
    names = _Names(keras, network)
    for at, layer in enumerate(network.layers):
        _layer(model, names, at, layer)
    for weight, values in zip(network.weights, network.get_weights(), strict=True):
        kind = type_of_name(values.dtype.name)
        check_float(kind, "weight")
        model.add_initialized(names.weight(weight), kind, values.shape, np.ravel(values))
    _inputs(model, names, batch_size)
    model.set_outputs(names.outputs())
    return model
