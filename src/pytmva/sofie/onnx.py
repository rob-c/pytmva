"""``SOFIE::RModelParser_ONNX``: a network read from an ONNX file.

The file has the weights, the inputs, the outputs and the operators, which are put into an order
in which each finds what it reads. A matrix product and the sum after it become one operator,
and so do a product and the ReLU after it, as ROOT fuses them: the names of the tensors in the
generated code depend on it.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from pytmva.sofie.gemm import Gemm
from pytmva.sofie.model import Model
from pytmva.sofie.operators import (
    Operator,
    Relu,
    Sigmoid,
    Softmax,
    Tanh,
    check_float,
)
from pytmva.sofie.protobuf import Message, WireError
from pytmva.sofie.shapes import (
    Dim,
    TensorType,
    clean_name,
    described,
    length,
    type_name,
    type_size,
)
from pytmva.sofie.tensors import kind_of

__all__ = ["Node", "Parser", "parsed_at"]


@dataclass
class Node:
    """``NodeProto``: an operator of the file, its attributes by name."""

    kind: str
    name: str
    inputs: list[str]
    outputs: list[str]
    attributes: dict[str, Message] = field(default_factory=dict)

    @classmethod
    def read(cls, found: Message) -> Node:
        """A node of a graph."""
        attributes = {one.text(1): one for one in found.messages(5)}
        return cls(found.text(4), found.text(3), found.texts(1), found.texts(2), attributes)


def parsed_at() -> str:
    """The time a model is read, as ``asctime`` writes it: the generated code says when."""
    return time.asctime(time.gmtime()) + "\n"


def _single(node: Node, name: str, missing: float) -> float:
    return node.attributes[name].single(2) if name in node.attributes else missing


def _turned(node: Node, name: str) -> bool:
    value = node.attributes[name].integer(3) if name in node.attributes else 0
    if value not in (0, 1):
        raise RuntimeError(
            f"TMVA::SOFIE Error - Model Loading - attribute {name} in Operator Gemm not 0/1"
        )
    return bool(value)


def _gemm(node: Node, made: str, relu: bool = False) -> Operator:
    """A matrix product with its attributes, those it does not know being said so."""
    for name in node.attributes:
        if name not in ("alpha", "beta", "transA", "transB"):
            print(
                f"TMVA::SOFIE Warning - Model Loading - Attribute {name} in OperatorNode "
                f"{node.name} is not defined in ONNX IR and not applied!"
            )
    return Gemm(
        tuple(node.inputs[:3]),
        made,
        alpha=_single(node, "alpha", 1.0),
        beta=_single(node, "beta", 1.0),
        turned=(_turned(node, "transA"), _turned(node, "transB")),
        relu=relu,
    )


def _softmax(node: Node) -> Operator:
    axis = node.attributes["axis"].integer(3) if list(node.attributes) == ["axis"] else -1
    return Softmax(axis, node.inputs[0], node.outputs[0], node.kind == "LogSoftmax")


#: The operators a file may have, each made from its node.
_MADE: dict[str, Callable[[Node], Operator]] = {
    "Gemm": lambda node: _gemm(node, node.outputs[0]),
    "LogSoftmax": _softmax,
    "MatMul": lambda node: Gemm(tuple(node.inputs[:2]), node.outputs[0], beta=0.0),
    "Relu": lambda node: Relu(node.inputs[0], node.outputs[0]),
    "Sigmoid": lambda node: Sigmoid(node.inputs[0], node.outputs[0]),
    "Softmax": _softmax,
    "Tanh": lambda node: Tanh(node.inputs[0], node.outputs[0]),
}
#: What is done in one step with what comes after it, if nothing else reads it.
_FUSED = {"MatMul": "Add", "Gemm": "Relu"}
_LINE = "\n***********************\nRe-Order graph operator list\n*************************\n"


class Parser:
    """Reads ONNX files into models."""

    def __init__(self) -> None:
        self.verbose = False
        #: Where weights that are in no model file are read from.
        self.data_file = ""
        self.kinds: dict[str, int] = {}

    def _say(self, text: str, end: str = "\n") -> None:
        if self.verbose:
            print(text, end=end)

    @staticmethod
    def registered() -> list[str]:
        """``GetRegisteredOperators``: the operators a file may have, by the alphabet."""
        return sorted(_MADE)

    def _load(self, path: str) -> Message | None:
        try:
            data = Path(path).read_bytes()
        except OSError:
            sys.stderr.write(f"TMVA::SOFIE - Failed to open onnx file {path}\n")
            return None
        try:
            found = Message(data)
        except WireError:
            sys.stderr.write("TMVA::SOFIE - Failed to parse ONNX model from input stream\n")
            return None
        self._say(f"ONNX Version {found.integer(1)}")
        return found

    def check(self, path: str, verbose: bool = False) -> bool:
        """``CheckModel``: whether every operator of a file is one SOFIE has."""
        self.verbose = verbose
        found = self._load(path)
        if found is None:
            return False
        self._say(f"\nModel operator list {found.text(2)}")
        nodes = [Node.read(one) for one in found.message(7).messages(1)]
        self._say(f"\n{found.message(7).text(2)} Graph operator list")
        for at, node in enumerate(nodes):
            self._say(
                f"\tOperator {at} : {node.kind} ({node.name}), {len(node.inputs)} inputs : "
                f"{{{', '.join(node.inputs)} }}"
            )
        missing = sorted({node.kind for node in nodes} - set(_MADE) - {"Add"})
        if missing:
            print(f"List of missing operators for model loaded from file {path}")
            print("\n".join(f"{one}  1" for one in missing))
            return False
        print("All operators in the loaded model are supported!")
        return True

    def parse(self, path: str, verbose: bool = False) -> Model:
        """``Parse``: the model a file has."""
        self.verbose = verbose
        self.kinds = {}
        found = self._load(path)
        if found is None:
            raise RuntimeError(f"TMVA::SOFIE - Failed to load onnx file {path}")
        self.data_file = self.data_file or f"{path}.data"
        name = path.rpartition("/")[2]
        model = Model(name, parsed_at())
        self._graph(model, found.message(7), name)
        return model

    def _graph(self, model: Model, graph: Message, name: str) -> None:
        self._say(f"\nParsing Graph - {name}\nParsing model inputs....")
        given = {one.text(8) for one in graph.messages(5)}
        read = [one.text(1) for one in graph.messages(11)]
        for at, one in enumerate(graph.messages(11)):
            self._input(model, at, one, given)
        self._say("\nParsing graph initializer list and fill model initialized tensors")
        for at, one in enumerate(graph.messages(5)):
            self._weights(model, at, one)
        nodes = [Node.read(one) for one in graph.messages(1)]
        self._listed(nodes)
        order = self._ordered(nodes, {*read, *given})
        self._fill(model, nodes, order)
        self._outputs(model, [one.text(1) for one in graph.messages(12)])

    def _outputs(self, model: Model, outputs: list[str]) -> None:
        self._say("\nParsing Graph output list")
        for at, output in enumerate(outputs):
            self._say(f"\toutput {at} name {output}")
        model.set_outputs(outputs)

    # inputs and weights

    def _input(self, model: Model, at: int, found: Message, given: set[str]) -> None:
        """One input, unless it is a weight that is listed among them."""
        name, tensor = found.text(1), found.message(2).message(1)
        kind = tensor.integer(1)
        self.kinds[clean_name(name)] = kind
        self._say(f"\tgraph input {at} name {name} type {kind}")
        if name in given:
            return
        if not tensor.has(2):
            raise RuntimeError(
                "TMVA::SOFIE data node with no shape restrictions is not supported yet"
            )
        shape = [self._dim(name, one) for one in tensor.message(2).messages(1)]
        model.add_input(name, kind, shape or [1])
        model.add_input_name(name)

    @staticmethod
    def _dim(name: str, found: Message) -> Dim:
        """One dimension of an input: a size, or a name for one that is told at run time."""
        if found.has(2):
            return Dim(0, found.text(2))
        if not found.has(1):
            raise RuntimeError(
                f"TMVA::SOFIE ONNX file error: Valueinfoproto {name} has neither dim_value nor "
                "dim_param! \n"
            )
        size = found.integer(1)
        return Dim(size, f"{clean_name(name)}_size" if size < 0 else "")

    def _weights(self, model: Model, at: int, found: Message) -> None:
        name, kind, shape = found.text(8), found.integer(2), found.integers(1)
        size = length(shape)
        self._say(f"\t initializer {at} name {name} type {kind} and length {size}")
        self.kinds[clean_name(name)] = kind
        values = self._values(found, kind, size)
        model.add_initialized(name, kind, shape, values)
        words = {1: "float", 7: "int64", 2: "uint8", 9: "Boolean"}
        shown = "".join(f"{float(one):g}  " for one in values[:3])
        data = f" {words[kind]} data: {shown}" if kind in words else ""
        self._say(f"add initialized tensor {name}with shape {described(shape)}and  {data}")

    def _values(self, found: Message, kind: int, size: int) -> np.ndarray[Any, Any]:
        """A tensor's numbers: as bytes, or as a list of their type, or in a file beside it."""
        wanted = size * type_size(kind)
        if found.integer(14) == 1:
            raw = self._outside(found, wanted)
        elif raw := found.blob(9):
            if len(raw) != wanted:
                raise RuntimeError(
                    "TMVA::SOFIE - Failed to read raw data of initialized tensor - actual raw "
                    f"size is {len(raw)}"
                )
        else:
            return self._listed_values(found, kind, size)
        return np.frombuffer(raw, dtype=np.dtype(kind_of(kind)).newbyteorder("<"))

    @staticmethod
    def _listed_values(found: Message, kind: int, size: int) -> np.ndarray[Any, Any]:
        lists: dict[int, Callable[[], Any]] = {
            TensorType.FLOAT: lambda: found.numbers(4, "<f4"),
            TensorType.DOUBLE: lambda: found.numbers(10, "<f8"),
            TensorType.INT32: lambda: found.integers(5),
            TensorType.INT64: lambda: found.integers(7),
        }
        if kind not in lists:
            raise RuntimeError(f"Data type {type_name(kind)} in weight tensor is not supported!\n")
        values = np.asarray(lists[kind](), dtype=kind_of(kind))
        if len(values) != size:
            raise RuntimeError(
                f"TMVA::SOFIE - Failed to read {type_name(kind)} initialized tensor - actual "
                f"size is {len(values)}"
            )
        return values

    def _outside(self, found: Message, wanted: int) -> bytes:
        """The bytes of a tensor that is kept in a file of its own."""
        where = {one.text(1): one.text(2) for one in found.messages(13)}
        offset, size = int(where.get("offset", "0")), int(where.get("length", "0"))
        self._say(
            f"Initialized data are stored externally in file {self.data_file} at location "
            f"{where.get('location', '')} offset {offset} and with length {size}"
        )
        if size != wanted:
            raise RuntimeError("TMVA::SOFIE ONNX : invalid stored data size vs tensor size")
        try:
            with Path(self.data_file).open("rb") as file:
                file.seek(offset)
                return file.read(size)
        except OSError as error:
            raise RuntimeError(
                f"TMVA::SOFIE ONNX:  error reading external weight ONNX data file {self.data_file}"
            ) from error

    # operators

    def _listed(self, nodes: list[Node]) -> None:
        self._say("\nGraph operator list (ONNX order)")
        for at, node in enumerate(nodes):
            self._say(
                f"\tOperator {at} : {node.kind} , {len(node.inputs)} inputs : "
                f"{{{', '.join(node.inputs)} }}"
            )

    def _ordered(self, nodes: list[Node], weights: set[str]) -> list[int]:
        """The operators in an order in which each finds what it reads already made."""
        self._say(_LINE, "")
        known = weights
        order: list[int] = []
        while len(order) < len(nodes):
            before = len(order)
            for at, node in enumerate(nodes):
                if at not in order and self._found(at, node, known, weights):
                    order.append(at)
                    known = known | self._taken(at, node)
            if len(order) == before:
                last = f"{nodes[order[-1]].kind} {nodes[order[-1]].name}" if order else ""
                print(f"cannot find a new node after {last}")
                raise RuntimeError("TMVA::SOFIE - cannot find a new node ")
        return order

    def _found(self, at: int, node: Node, known: set[str], weights: set[str]) -> bool:
        self._say(f"Checking input of  Node {at} : {node.name}")
        found = True
        for name in filter(None, node.inputs):
            found = found and name in known
            made = name in known and name not in weights
            self._say(f"\t\t input {name} {made:d}  {name in weights:d}  {found:d}")
        if not found:
            names = "".join(f"{name} " for name in node.inputs)
            self._say(f"skip node {node.kind}  {node.name} inputs are not existing {names}")
        return found

    def _taken(self, at: int, node: Node) -> set[str]:
        """Say that a node is next, and what it makes."""
        self._say(f"===> New node {node.kind}  {node.name} order {at}")
        for output in node.outputs:
            self._say(f"\toutput : {output}")
        return set(node.outputs)

    @staticmethod
    def _readers(nodes: list[Node], order: list[int]) -> dict[int, list[int]]:
        """Who reads what each operator makes, among those that come after it."""
        return {
            at: [
                later
                for output in nodes[at].outputs
                for later in order[place:]
                for name in nodes[later].inputs
                if name == output
            ]
            for place, at in enumerate(order)
        }

    def _fill(self, model: Model, nodes: list[Node], order: list[int]) -> None:
        """Make the operators, two of them in one where they can be."""
        readers = self._readers(nodes, order)
        self._reordered(nodes, order, readers)
        self._say("Fill RModel with operators...")
        fused: dict[int, int] = {}
        done = 0
        for place, at in enumerate(order):
            node = nodes[at]
            self._say(f"\t{place}  {at} parsing operator {node.kind}")
            self._say(f"Parsing operator {node.kind}")
            after = [nodes[one].kind for one in readers[at]]
            if at not in fused and node.kind in _FUSED and after == [_FUSED[node.kind]]:
                fused[readers[at][0]] = at
                self._say("\t\tskipping operator since it is fused with previous one")
                continue
            model.add_operator(
                self._one_or_two(nodes[fused[at]], node) if at in fused else self._make(node), done
            )
            done += 1

    def _one_or_two(self, first: Node, node: Node) -> Operator:
        self._say(f"\tFusing operators {first.name} with  {first.name}")
        return self._fuse(first, node)

    def _reordered(
        self, nodes: list[Node], order: list[int], readers: dict[int, list[int]]
    ) -> None:
        self._say("\nGraph operator list (re-ordered)")
        for at in order:
            node = nodes[at]
            names = "".join(
                f" [ {one} {nodes[one].kind} , {nodes[one].name}]" for one in readers[at]
            )
            self._say(
                f"\tOperator {at} : {node.kind} , {node.name} input tensors : "
                f"{{{', '.join(node.inputs)} }}  children : {{{names}}}"
            )

    def _kind(self, node: Node) -> int:
        """The type of what an operator reads, which is the type of what it makes."""
        name = clean_name(node.inputs[0])
        if name not in self.kinds:
            raise RuntimeError(
                f"TMVA::SOFIE ONNX Parser {node.kind} op has input tensor {node.inputs[0]} but "
                "its type is not yet registered"
            )
        check_float(self.kinds[name], node.kind)
        return self.kinds[name]

    def _make(self, node: Node) -> Operator:
        if node.kind not in _MADE:
            print(f"operator {node.kind} is not supported")
            raise RuntimeError(
                f"TMVA::SOFIE Operator type {node.kind} is not yet supported: a model may have "
                f"{', '.join(_MADE)}, and Add after MatMul"
            )
        self._say(f"\tCreating operator {node.kind}")
        self.kinds.setdefault(clean_name(node.outputs[0]), self._kind(node))
        return _MADE[node.kind](node)

    def _fuse(self, first: Node, second: Node) -> Operator:
        """A product and what is done with it next."""
        made = second.outputs[0]
        self.kinds.setdefault(clean_name(made), self._kind(first))
        if first.kind == "Gemm":
            return _gemm(first, made, relu=True)
        bias = next((name for name in second.inputs if name != first.outputs[0]), "")
        return Gemm((*first.inputs[:2], bias), made)
