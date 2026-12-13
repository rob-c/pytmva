"""Graph networks: ``SOFIE::RModel_GNN`` and ``SOFIE::RModel_GraphIndependent``.

A graph has numbers for every edge, every node and for the whole of it, and a network of the
``graph_nets`` package makes new ones of each with a small network of its own, its *part* of the
edges, the nodes or the graph. Either each part sees only its own numbers, or - a graph network
proper - they pass along the edges: an edge sees the two nodes it joins, a node the sum of the
edges that end in it. A part is a :class:`~pytmva.sofie.model.Model` with a session in a namespace
of its own, and all of them keep their weights in one file, each reading on from its place.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pytmva.hooks import unsupported
from pytmva.sofie import graphcode
from pytmva.sofie.gemm import Gemm
from pytmva.sofie.generating import component, heading
from pytmva.sofie.model import Header, Model
from pytmva.sofie.onnx import parsed_at
from pytmva.sofie.operators import Relu
from pytmva.sofie.rows import Concat, LayerNorm
from pytmva.sofie.shapes import Dim, TensorType
from pytmva.sofie.weights import weights_text

__all__ = ["GraphModel", "Part", "parse_independent", "parse_network"]

#: What each part reads in a graph network, and what it is called in C++.
_READS = {
    "edge": ("edge", "receiver", "sender", "global"),
    "node": ("edge", "node", "global"),
    "global": ("edge", "node", "global"),
}
_SPACES = {"edge": "Edge_Update", "node": "Node_Update", "global": "Global_Update"}


@dataclass
class Layers:
    """What a part of the network is made of, as its own package keeps it."""

    kernels: list[str]
    biases: list[str]
    activated: bool = False
    final: bool = False
    #: The names of a normalisation's scale and offset, and what it adds to a variance.
    norm: tuple[str, str, float] | None = None
    variables: list[Any] = field(default_factory=list)


class Part:
    """``RFunction_MLP``: dense layers for the edges, the nodes or the graph, as a model."""

    def __init__(self, target: str, layers: Layers, passing: bool) -> None:
        self.target, self.layers = target, layers
        self.reads = _READS[target] if passing else (target,)
        self.model = Model(f"{target}_update")
        for one in layers.variables:
            shape = [int(size) for size in one.shape]
            self.model.add_initialized(one.name, TensorType.FLOAT, shape, one.numpy())

    def _operators(self) -> None:
        """The layers, named by their number - but the last by how many there are of them."""
        name, read, layers = f"{self.target}_update", self.reads[0], self.layers
        if len(self.reads) > 1:
            self.model.add_operator(Concat(self.reads, (f"{name}InputConcat",)))
            read = f"{name}InputConcat"
        count = len(layers.kernels)
        for at, (kernel, bias) in enumerate(zip(layers.kernels, layers.biases, strict=True)):
            number, last = (count, True) if at == count - 1 else (at, False)
            given = (read, kernel, bias) if bias else (read, kernel)
            read = f"{name}Gemm{number}"
            self.model.add_operator(Gemm(given, read, beta=1.0 if bias else 0.0))
            if layers.activated and (layers.final or not last):
                self.model.add_operator(Relu(read, f"{name}Relu{number}"))
                read = f"{name}Relu{number}"
        if layers.norm is not None:
            scale, offset, epsilon = layers.norm
            self.model.add_operator(LayerNorm((read, scale, offset), f"{read}output", epsilon))
            read = f"{read}output"
        self.model.set_outputs([read])

    def written(self, name: str, shapes: list[list[Any]], place: int) -> str:
        """The part's session in its namespace, its weights beginning at a place of the file.

        The inputs are told to the model after the operators, as ROOT does, so that how long a
        tensor is needed is worked out without them.
        """
        self._operators()
        for read, shape in zip(self.reads, shapes, strict=True):
            self.model.add_input(read, TensorType.FLOAT, shape)
            self.model.add_input_name(read)
        self.model.name, self.model.place = name, place
        self.model.generate(write=component)
        return (
            f"\n\nnamespace {_SPACES[self.target]}{{\nstruct Session {{\n"
            f"\n//--------- GNN_Update_Function---{self.target}_update\n{self.model.code}}};\n}}\n"
        )

    @property
    def width(self) -> int:
        """How many numbers the part answers with."""
        return self.model.dims(self.model.output_names[0])[1].dim


class GraphModel(Header, ABC):
    """A graph network, and the header and the file of weights it is written as."""

    def __init__(
        self, file_name: str, parsed: str, parts: dict[str, Part], counts: dict[str, int]
    ) -> None:
        super().__init__(file_name, parsed)
        self.name = file_name.rpartition(".")[0] or file_name
        self.parts = parts
        #: The most edges and nodes there may be, and how many numbers each has at first.
        self.counts = counts
        self.sizes = {"edge": counts["e_in"], "node": counts["n_in"], "global": counts["g_in"]}

    def _rows(self, target: str) -> Any:
        """How many rows a part works on: a size the session is told, or the one row of all."""
        if target == "global":
            return 1
        return Dim.named(f"num_{target}s", self.counts[f"{target}s"])

    def _shapes(self, part: Part) -> list[list[Any]]:
        """What a part reads. An edge's two nodes have a node's numbers."""
        rows = self._rows(part.target)
        return [[rows, self.sizes.get(read, self.sizes["node"])] for read in part.reads]

    def generate(self) -> None:
        """``Generate``: the code, and the file of weights, which is written here already."""
        texts, stored = [], ""
        for target, part in self.parts.items():
            texts.append(part.written(self.name, self._shapes(part), len(stored)))
            stored += weights_text(part.model)
            self.sizes[target] = part.width
        Path(f"{self.name}.dat").write_text(stored)
        guard = f"ROOT_TMVA_SOFIE_{self.name.upper()}"
        ending = f"}} //TMVA_SOFIE_{self.name}\n\n#endif  // TMVA_SOFIE_{guard}\n"
        self.code = "".join([heading(self), *texts, self._session(), ending])

    def output(self, name: str = "", append: bool = False) -> None:
        """``OutputGenerated``: write the header."""
        with Path(name or f"{self.name}.hxx").open("a" if append and name else "w") as file:
            file.write(self.code)

    @abstractmethod
    def _session(self) -> str:
        """The session of the whole network, which has one of each part."""

    def _words(self, space: str) -> dict[str, Any]:
        """What the code's templates have names for."""
        words: dict[str, Any] = {**self.counts, "blank": " "}
        for letter, target, rows in (("e", "edge", "n_edges"), ("n", "node", "n_nodes")):
            words[letter] = self.sizes[target]
            words[f"{letter}_resize"] = self._resized(target, f"{space}{rows}, ")
        return {**words, "g": self.sizes["global"], "g_resize": self._resized("global", "")}

    def _resized(self, target: str, rows: str) -> str:
        """The lines that give a tensor of the graph the width the part has made it."""
        if self.sizes[target] == self.counts[f"{target[0]}_in"]:
            return ""
        data = f"input_graph.{target}_data"
        return (
            f"\n//  resize {target} graph data since output feature size is not equal to input "
            f"size\n{data} = {data}.Resize({{{rows}{self.sizes[target]}}});\n"
        )


class Network(GraphModel):
    """``RModel_GNN``: every part, and sums passed along the edges."""

    def _session(self) -> str:
        return f"{graphcode.SUM}\n\n{graphcode.NETWORK.substitute(self._words(''))}"


class Independent(GraphModel):
    """``RModel_GraphIndependent``: any of the parts, each on its own numbers."""

    def _session(self) -> str:
        words = self._words(" ")
        held = {
            "edge": "std::vector<float> fEdgeInputs = std::vector<float>({edges}*{e_in});\n",
            "node": "std::vector<float> fNodeInputs = std::vector<float>({nodes}*{n_in});\n",
            "global": "\n",
        }
        made = "".join(
            f"{_SPACES[one]}::Session {one}_update;\n{held[one].format(**self.counts)}"
            for one in self.parts
        )
        done = {"edge": graphcode.EDGES, "node": graphcode.NODES, "global": graphcode.GLOBALS}
        return (
            "struct Session {\n\n// Instantiating session objects for graph components\n"
            f"{made}\nvoid infer(TMVA::Experimental::SOFIE::GNN_Data& input_graph){{\n"
            f"{''.join(done[one].substitute(words) for one in self.parts)}}}\n}};\n"
        )


# reading them


def _dense(model: Any) -> Layers:
    """A perceptron's layers, whose weights it keeps as a bias and a matrix in turn."""
    names = [one.name for one in model.variables]
    function = model._activation.__name__
    if model._activate_final and function != "relu":
        raise RuntimeError(
            "TMVA SOFIE GNN doesn't currently supports the provided activation function for "
            f"update: {function}"
        )
    return Layers(names[1::2], names[::2], function == "relu", bool(model._activate_final))


def _linear(model: Any) -> Layers:
    """One layer, with a bias or without."""
    *bias, kernel = (one.name for one in model.variables)
    return Layers([kernel], bias or [""])


def _normalised(layers: Layers, norm: Any) -> None:
    if tuple(norm._axis) not in ((-1,), (1,)):
        raise unsupported(
            "SOFIE's graph networks are normalised along a row here, and this one's LayerNorm is "
            f"of the axes {norm._axis}: make it with axis=-1"
        )
    layers.norm = (norm.scale.name, norm.offset.name, norm._eps)


def _layers(model: Any) -> Layers:
    """What a part is made of: a perceptron, with a normalisation or without, or one layer."""
    kind = type(model).__name__
    if kind not in ("MLP", "Linear", "Sequential"):
        raise RuntimeError(f"Invalid Model {kind} for update function")
    if kind != "Sequential":
        found = _dense(model) if kind == "MLP" else _linear(model)
    else:
        first, *rest = model._layers
        kinds = [type(one).__name__ for one in model._layers]
        if kinds not in (["MLP"], ["MLP", "LayerNorm"]):
            raise RuntimeError(f"Invalid Model {', '.join(kinds)} for layer update")
        found = _dense(first)
        for norm in rest:
            _normalised(found, norm)
    found.variables = list(model.variables)
    return found


def _counts(data: Any) -> dict[str, int]:
    """How large the graph given as an example is, which is the largest there may be."""
    return {
        "nodes": len(data["nodes"]),
        "edges": min(len(data["senders"]), len(data["receivers"])),
        "n_in": len(data["nodes"][0]),
        "e_in": len(data["edges"][0]),
        "g_in": len(data["globals"]),
    }


def _summed(block: Any) -> None:
    """Refuse a part that is passed anything but sums."""
    name = block._reducer.__qualname__
    if name == "unsorted_segment_mean":
        raise unsupported(
            "SOFIE's code for the mean of a graph's edges does not compile in ROOT 6.40, and so "
            "there is nothing to write it after: make the network with the sum, "
            "tf.math.unsorted_segment_sum"
        )
    if name != "unsorted_segment_sum":
        raise RuntimeError("Invalid aggregate function for reduction")


def parse_network(module: Any, data: Any, name: str) -> GraphModel:
    """The model of a ``graph_nets.modules.GraphNetwork``, for graphs up to ``data``'s size."""
    blocks = {"edge": module._edge_block, "node": module._node_block}
    made = {one: _layers(getattr(block, f"_{one}_model")) for one, block in blocks.items()}
    made["global"] = _layers(module._global_block._global_model)
    _summed(module._node_block._received_edges_aggregator)
    _summed(module._global_block._nodes_aggregator)
    _summed(module._global_block._edges_aggregator)
    parts = {one: Part(one, layers, True) for one, layers in made.items()}
    model = Network(name, parsed_at(), parts, _counts(data))
    model.need_routines(["Gemm", "Axpy", "Gemv"])
    return _needing(model)


def parse_independent(module: Any, data: Any, name: str) -> GraphModel:
    """The model of a ``graph_nets.modules.GraphIndependent``.

    A part the network leaves as it is has no model, only a function that answers what it is given.
    """
    models = {one: getattr(module, f"_{one}_model") for one in _SPACES}
    parts = {
        one: Part(one, _layers(model._model), False)
        for one, model in models.items()
        if hasattr(model, "_model")
    }
    model = Independent(name, parsed_at(), parts, _counts(data))
    model.need_routines(["Gemm"])
    return _needing(model)


def _needing(model: GraphModel) -> GraphModel:
    for header in ("algorithm", "cmath"):
        model.need_header(header)
    return model
