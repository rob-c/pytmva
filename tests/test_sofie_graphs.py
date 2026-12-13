"""SOFIE's graph networks: the code of ROOT 6.40.04 letter for letter, and the graphs it is run on.

``tests/data/sofie/graphs`` has the headers and the files of weights ROOT wrote for the networks
built here, which have what ROOT looks at in a module of ``graph_nets`` and weights of a formula.
"""

from __future__ import annotations

from collections.abc import Iterator
from itertools import pairwise
from math import prod
from pathlib import Path
from types import SimpleNamespace as Having

import numpy as np
import pytest

from pytmva.log import TMVAError
from pytmva.sofie import graphs
from pytmva.sofie.graphdata import GraphData, concatenated, copied, joined
from pytmva.sofie.model import Model
from pytmva.sofie.rows import Concat, LayerNorm
from pytmva.sofie.running import TensorLife, organize_memory
from pytmva.sofie.shapes import Dim, TensorType
from pytmva.tensor import AsRTensor, MemoryLayout, RTensor

GOLDEN = Path(__file__).parent / "data" / "sofie" / "graphs"
#: How many numbers an edge, a node and the whole graph have at first.
E, N, G = 3, 4, 2


class Shape(tuple):
    """A shape as TensorFlow has it."""

    def as_list(self) -> list[int]:
        return list(self)


class Variable:
    """A weight, whose numbers are a formula's, divided by nine so that every digit counts."""

    def __init__(self, name: str, shape: list[int], start: float) -> None:
        self.name, self.shape = name, Shape(shape)
        steps = np.float32(np.arange(prod(shape)) * 7 % 11) - np.float32(5)
        self.data = ((steps + np.float32(start)) / np.float32(9)).reshape(shape)

    def numpy(self) -> np.ndarray:
        return self.data


def named(name: str):
    def function(*given):
        """Nothing but its name is looked at."""

    function.__name__ = function.__qualname__ = name
    return function


class MLP:
    def __init__(self, name, widths, activation="relu", final=True, start=0) -> None:
        self._activation, self._activate_final = named(activation), final
        self.variables = []
        for at, (read, made) in enumerate(pairwise(widths)):
            layer = f"{name}/mlp/linear_{at}"
            self.variables += [
                Variable(f"{layer}/b:0", [made], start + at + 0.5),
                Variable(f"{layer}/w:0", [read, made], start + at),
            ]


class Linear:
    def __init__(self, name, read, made, bias=True, start=0) -> None:
        bias = [Variable(f"{name}/linear/b:0", [made], start + 0.25)] if bias else []
        self.variables = [*bias, Variable(f"{name}/linear/w:0", [read, made], start)]


class LayerNorm1D:
    def __init__(self, name, size, start=0, axis=(-1,)) -> None:
        self._axis, self._eps = axis, 1e-5
        self.offset = Variable(f"{name}/layer_norm/offset:0", [size], start)
        self.scale = Variable(f"{name}/layer_norm/scale:0", [size], start + 1)
        self.variables = (self.offset, self.scale)


LayerNorm1D.__name__ = "LayerNorm"  # what the reader knows it by


class Sequential:
    def __init__(self, *layers) -> None:
        self._layers = list(layers)
        self.variables = tuple(one for layer in layers for one in layer.variables)


SUM = "unsorted_segment_sum"


def network(edge, node, whole, reducers=(SUM, SUM, SUM)):
    """A ``GraphNetwork``: three models, and how what the one answers is passed to the next."""
    edges, nodes, rest = (Having(_reducer=named(one)) for one in reducers)
    return Having(
        _edge_block=Having(_edge_model=edge),
        _node_block=Having(_node_model=node, _received_edges_aggregator=edges),
        _global_block=Having(
            _global_model=whole, _nodes_aggregator=nodes, _edges_aggregator=rest
        ),
    )


def independent(edge, node, whole):
    """A ``GraphIndependent``, where a part with no model is a plain function."""
    edge, node, whole = (
        named("identity") if one is None else Having(_model=one) for one in (edge, node, whole)
    )
    return Having(_edge_model=edge, _node_model=node, _global_model=whole)


def normed(name, widths, start=0):
    return Sequential(MLP(name, widths, start=start), LayerNorm1D(name, widths[-1], start))


def example(nodes=5, edges=7) -> dict:
    return {
        "nodes": np.ones((nodes, N), np.float32),
        "edges": np.ones((edges, E), np.float32),
        "globals": np.ones(G, np.float32),
        "senders": [at % nodes for at in range(edges)],
        "receivers": [(3 * at + 1) % nodes for at in range(edges)],
    }


EDGE, NODE, WHOLE = E + 2 * N + G, E + N + G, E + N + G


def networks() -> Iterator[tuple]:
    """The name, the module and the example of each network there is."""
    yield "same", network(
        normed("edge_block", [EDGE, 6, E]), normed("node_block", [NODE, 6, 6, N], 1),
        normed("global_block", [WHOLE, 5, G], 2),
    ), example()  # fmt: skip
    yield "wider", network(
        Linear("edge_block", EDGE, 4), MLP("node_block", [4 + N + G, 6], start=1),
        MLP("global_block", [4 + 6 + G, 5, 3], final=False, start=2),
    ), example()  # fmt: skip
    yield "bare", network(
        Linear("edge_block", EDGE, E, False), Linear("node_block", NODE, N, False, 1),
        Linear("global_block", WHOLE, G, start=2),
    ), example(3, 2)  # fmt: skip


def independents() -> Iterator[tuple]:
    yield "encoder", independent(
        MLP("edge", [E, 6, 5]), MLP("node", [N, 6, 5], start=1), MLP("whole", [G, 6, 5], start=2)
    )
    yield "keeper", independent(
        MLP("edge", [E, 6, E]), normed("node", [N, N], 1), Linear("whole", G, G)
    )
    yield "edges", independent(MLP("edge", [E, 2]), None, None)
    yield "whole.net", independent(None, None, MLP("whole", [G, 4]))


def untimed(text: str) -> str:
    """A header without the time of its making, which its first line ends with."""
    first, rest = text.split("\n", 1)
    return f"{first.split(' at [')[0]}\n{rest}"


def same_as_roots(name: str) -> None:
    for suffix in ("hxx", "dat"):
        made, golden = Path(f"{name}.{suffix}"), GOLDEN / f"{name}.{suffix}"
        assert untimed(made.read_text()) == untimed(golden.read_text())


def test_a_graph_network_is_written_letter_for_letter_as_root_writes_it(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name, module, data in networks():
        model = graphs.parse_network(module, data, name)
        model.generate()
        model.output()
        same_as_roots(name)


def test_independent_parts_are_written_letter_for_letter_as_root_writes_them(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    for name, module in independents():
        model = graphs.parse_independent(module, example(), name)
        model.generate()
        model.output()
        same_as_roots(name.partition(".")[0])


def test_a_header_can_be_added_to_a_file_there_is(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = graphs.parse_independent(independent(None, None, Linear("whole", G, G)), example(), "a")
    model.generate()
    model.output("b.hxx")
    model.output("b.hxx", append=True)
    assert Path("b.hxx").read_text() == model.code * 2


@pytest.mark.parametrize(
    ("edge", "refused", "why"),
    [
        (Having(variables=[]), RuntimeError, "Invalid Model SimpleNamespace for update function"),
        (Sequential(Linear("edge", E, E)), RuntimeError, "Invalid Model Linear for layer update"),
        (MLP("edge", [E, E], "tanh"), RuntimeError, "activation function for update: tanh"),
        (
            Sequential(MLP("edge", [E, E]), LayerNorm1D("edge", E, axis=(0,))),
            TMVAError, "normalised along a row",
        ),
    ],
)  # fmt: skip
def test_a_part_sofie_has_no_code_for_is_refused_by_what_it_is(edge, refused, why):
    with pytest.raises(refused, match=why):
        graphs.parse_independent(independent(edge, None, None), example(), "refused")


def test_a_last_layer_that_is_not_activated_may_have_any_activation_before_it():
    model = graphs.parse_independent(
        independent(MLP("edge", [E, E], "tanh", final=False), None, None), example(), "plain"
    )
    assert "edge" in model.parts


def test_anything_but_a_sum_passed_along_the_edges_is_refused():
    parts = (Linear("e", EDGE, E), Linear("n", NODE, N), Linear("g", WHOLE, G))
    with pytest.raises(TMVAError, match="does not compile in ROOT"):
        graphs.parse_network(network(*parts, ("unsorted_segment_mean", SUM, SUM)), example(), "a")
    with pytest.raises(RuntimeError, match="Invalid aggregate function"):
        graphs.parse_network(network(*parts, (SUM, "unsorted_segment_max", SUM)), example(), "a")


# the two operators on their own


def tables(**shapes: list) -> Model:
    model = Model("tables", "now\n")
    for name, shape in shapes.items():
        model.add_input(name, TensorType.FLOAT, shape)
        model.add_input_name(name)
    return model


def test_tables_of_different_rows_are_not_put_side_by_side():
    model = tables(a=[2, 3], b=[4, 3])
    with pytest.raises(RuntimeError, match="input tensors have wrong shapes"):
        Concat(("a", "b"), ("c",)).initialize(model)


def test_what_is_no_table_of_rows_is_refused_by_its_shape():
    model = tables(a=[2, 3, 4])
    with pytest.raises(TMVAError, match="reshape it to one"):
        Concat(("a", "a"), ("c",)).initialize(model)
    with pytest.raises(RuntimeError, match="Op Input Tensor b is not found in model"):
        Concat(("b",), ("c",)).initialize(model)


def test_rows_there_is_one_of_are_copied_whole_even_if_the_model_does_not_know_it():
    concat = Concat(("a", "b"), ("c",))
    concat.initialize(tables(a=[Dim.named("rows", 1), 3], b=[Dim.named("rows", 1), 2]))
    code = concat.code("0")
    assert "Copy(tensor_c, tensor_a, rows * 3);" in code
    assert "Copy(tensor_c + rows * 3, tensor_b, rows * 2);" in code


def test_one_scale_may_do_for_a_whole_row_and_two_for_three_numbers_may_not():
    model = tables(a=[2, 3])
    for name, size in (("one", 1), ("two", 2), ("three", 3)):
        model.add_initialized(name, TensorType.FLOAT, [size], np.ones(size, np.float32))
    norm = LayerNorm(("a", "one", "three"), "b", 1e-5)
    norm.initialize(model)
    assert "tensor_one[0]" in norm.code("0") and "tensor_three[axis_1]" in norm.code("0")
    with pytest.raises(RuntimeError, match="Scale Tensor has invalid shape"):
        LayerNorm(("a", "two", "one"), "c", 1e-5).initialize(model)


# the graphs, and the memory


def graph() -> GraphData:
    made = GraphData()
    made.node_data = AsRTensor(np.arange(6, dtype=np.float32).reshape(3, 2))
    made.edge_data = AsRTensor(np.arange(4, dtype=np.float32).reshape(2, 2))
    made.global_data = AsRTensor(np.array([7, 8], dtype=np.float32))
    made.edge_index = AsRTensor(np.array([[0, 1], [1, 2]], dtype=np.int32))
    return made


def test_a_graphs_copy_has_numbers_of_its_own():
    first = graph()
    second = copied(first)
    second.node_data.GetData()[0] = 9
    assert first.node_data(0, 0) == 0 and second.node_data(0, 0) == 9
    assert second.edge_index.array.tolist() == [[0, 1], [1, 2]]
    assert GraphData().edge_index.GetSize() == 0


def test_two_graphs_with_the_same_edges_are_put_side_by_side():
    both = concatenated(graph(), graph(), 1)
    assert both.node_data.array.tolist() == [[0, 1, 0, 1], [2, 3, 2, 3], [4, 5, 4, 5]]
    assert both.global_data.array.tolist() == [7, 8, 7, 8]
    assert both.edge_index.array.tolist() == [[0, 1], [1, 2]]
    assert concatenated(graph().node_data, graph().edge_data).GetShape() == [5, 2]


def test_tensors_that_do_not_fit_are_not_joined():
    wide, tall = AsRTensor(np.ones((2, 3))), AsRTensor(np.ones((3, 2)))
    fortran = AsRTensor(np.asfortranarray(np.ones((2, 3))))
    with pytest.raises(RuntimeError, match="incompatible shapes"):
        joined(wide, tall)
    with pytest.raises(RuntimeError, match="has no axis -1"):
        joined(wide, wide, -1)
    with pytest.raises(RuntimeError, match="different memory layout"):
        joined(wide, fortran)
    with pytest.raises(RuntimeError, match="not yet supported for column major"):
        joined(fortran, fortran)


def test_a_tensor_is_resized_by_its_memory_and_not_by_its_rows():
    made = RTensor([2, 2])
    made.GetData()[:] = [1, 2, 3, 4]
    assert made.Resize([2, 3]).array.tolist() == [[1, 2, 3], [4, 0, 0]]
    assert made.Resize([3]).array.tolist() == [1, 2, 3]


def test_a_tensor_in_fortrans_order_is_read_as_its_memory_is():
    made = AsRTensor(np.asfortranarray([[1.0, 2.0], [3.0, 4.0]]))
    assert made.GetData().tolist() == [1, 3, 2, 4]
    at, end = made.begin(), made.end()
    values = []
    while at.position != end.position:
        values.append(float(at))
        at += 1
    assert values == [1, 3, 2, 4]
    assert made.Copy().GetData().tolist() == [1, 2, 3, 4]
    assert made.Copy(MemoryLayout.ColumnMajor).GetData().tolist() == [1, 3, 2, 4]


#: What ROOT's ``OrganizeMemory`` answered for these lives: the bytes in all, and each place.
PLANS = [
    (
        [(5, 10, 20), (1, 4, 32), (3, 7, 40), (1, 3, 16), (1, 4, 12), (0, 2, 28), (8, 13, 20),
         (0, 5, 16)],
        144, [0, 44, 104, 76, 92, 0, 20, 28],
    ),
    (
        [(6, 7, 8), (8, 11, 44), (2, 4, 36), (8, 9, 48), (0, 1, 12), (6, 8, 8), (8, 11, 36),
         (5, 8, 12), (1, 6, 44)],
        128, [12, 0, 56, 44, 0, 20, 92, 0, 12],
    ),
]  # fmt: skip


@pytest.mark.parametrize(("lives", "total", "places"), PLANS)
def test_tensors_that_do_not_live_at_once_share_memory_where_root_has_them(lives, total, places):
    plan = organize_memory([TensorLife(*one) for one in lives])
    assert (plan.total_bytes, plan.offsets) == (total, places)


def test_a_tensor_has_to_live_for_a_while():
    with pytest.raises(RuntimeError, match="end > begin"):
        organize_memory([TensorLife(1, 1, 8)])
