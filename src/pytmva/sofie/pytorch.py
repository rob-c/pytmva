"""``SOFIE::PyTorch::Parse``: a network read from a file that TorchScript saved.

PyTorch turns the scripted model into the graph it would export as ONNX, given inputs of the
shapes that are named, and the graph's nodes become operators. PyTorch itself is only imported
when a file is read.
"""

from __future__ import annotations

import importlib
import os
from collections.abc import Callable, Sequence
from typing import Any

from pytmva.hooks import unsupported
from pytmva.sofie.gemm import Gemm
from pytmva.sofie.model import Model
from pytmva.sofie.onnx import parsed_at
from pytmva.sofie.operators import Operator, Relu, Sigmoid, check_float
from pytmva.sofie.shapes import TensorType, type_of_name

__all__ = ["parse"]


def _attribute(node: Any, name: str) -> Any:
    """A node's attribute, read by the method that its kind is called."""
    return getattr(node, node.kindOf(name))(name)


def _gemm(node: Any, read: list[str], made: str) -> Operator:
    """A linear layer. ROOT takes A to be turned exactly where B is not, and B's word first."""
    named = list(node.attributeNames())
    second = bool(_attribute(node, "transB")) if "transB" in named else None
    first = not second if second is not None else bool(_attribute(node, "transA"))
    return Gemm(
        tuple(read[:3]),
        made,
        alpha=_attribute(node, "alpha"),
        beta=_attribute(node, "beta"),
        turned=(first, not first),
    )


#: The nodes there are operators for.
_MADE: dict[str, Callable[[Any, list[str], str], Operator]] = {
    "onnx::Gemm": _gemm,
    "onnx::Relu": lambda _, read, made: Relu(read[0], made),
    "onnx::Sigmoid": lambda _, read, made: Sigmoid(read[0], made),
}


def _operator(node: Any) -> Operator:
    kind = node.kind()
    if kind not in _MADE:
        raise unsupported(
            f"TMVA::SOFIE - Parsing PyTorch node {kind} is not yet supported: the nodes that are "
            f"read are {', '.join(sorted(_MADE))}, so export the model as ONNX or leave it out"
        )
    outputs = list(node.outputs())
    made = type_of_name(outputs[0].type().scalarType())
    check_float(made, kind.rpartition("::")[2])
    return _MADE[kind](node, [one.debugName() for one in node.inputs()], outputs[0].debugName())


def parse(path: str, shapes: Sequence[Sequence[int]], kinds: Sequence[int] | None = None) -> Model:
    """The model a TorchScript file has, for inputs of the shapes - and types - that are given."""
    name = path.rpartition("/")[2]
    if not os.path.exists(path):
        raise RuntimeError(f"Model file {name} not found!")
    model = Model(name, parsed_at())
    sizes = [[int(one) for one in shape] for shape in shapes]
    network, graph, weights = _exported(path, sizes)
    for node in graph.nodes():
        model.add_operator(_operator(node))
    _weights(model, weights)
    _inputs(model, network, sizes, kinds or [TensorType.FLOAT] * len(sizes))
    model.set_outputs([one.debugName() for one in graph.outputs()])
    return model


def _weights(model: Model, weights: dict[str, Any]) -> None:
    for name, values in weights.items():
        array = values.numpy()
        check_float(type_of_name(array.dtype.name), "weight")
        model.add_initialized(name, TensorType.FLOAT, array.shape, array)


def _inputs(model: Model, network: Any, sizes: list[list[int]], kinds: Sequence[int]) -> None:
    """The inputs by the network's own names: the first of its graph's is the network."""
    given = [one.debugName() for one in network.graph.inputs()][1:]
    for name, size, kind in zip(given, sizes, kinds, strict=True):
        check_float(kind, "input")
        model.add_input(name, kind, size)
        model.add_input_name(name)


def _exported(path: str, sizes: list[list[int]]) -> tuple[Any, Any, dict[str, Any]]:
    """The network, the graph PyTorch would export of it, and its weights by their names."""
    torch = importlib.import_module("torch")
    print(f"Torch Version: {torch.__version__}")
    exporter = importlib.import_module("torch.onnx.utils")
    network = torch.jit.load(path)
    network.cpu()
    network.eval()
    graph, weights, *_ = exporter._model_to_graph(network, [torch.rand(*one) for one in sizes])
    return network, graph, weights
