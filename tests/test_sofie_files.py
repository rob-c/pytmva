"""Networks read from the files ONNX, Keras and PyTorch write, without any of the three."""

from __future__ import annotations

import re
import struct
import sys
import types

import numpy as np
import pytest

from pytmva import TMVAError
from pytmva.sofie import keras, pytorch
from pytmva.sofie.onnx import Parser
from pytmva.sofie.protobuf import Message, WireError
from pytmva.sofie.shapes import described

# protocol buffers, written by hand


def varint(value: int) -> bytes:
    value &= (1 << 64) - 1
    out = b""
    while value > 127:
        out, value = out + bytes([value & 127 | 128]), value >> 7
    return out + bytes([value])


def field(number: int, value) -> bytes:
    """One field: a whole number, a float, a string, or bytes that may be another message."""
    if isinstance(value, float):
        return varint(number << 3 | 5) + struct.pack("<f", value)
    if isinstance(value, int):
        return varint(number << 3) + varint(value)
    data = value.encode() if isinstance(value, str) else value
    return varint(number << 3 | 2) + varint(len(data)) + data


def message(*fields) -> bytes:
    return b"".join(field(number, value) for number, value in fields)


def node(kind: str, inputs: str, outputs: str, **attributes) -> bytes:
    """A ``NodeProto``: its name is its kind in small letters."""
    held = []
    for name, value in attributes.items():
        held.append((5, message((1, name), (2 if isinstance(value, float) else 3, value))))
    read, made = (
        [(at, name) for name in names.split()] for at, names in ((1, inputs), (2, outputs))
    )
    return message(*read, *made, (3, kind.lower()), (4, kind), *held)


def tensor(name: str, shape, values=None, kind: int = 1, **more) -> bytes:
    """A ``TensorProto`` of floats as bytes, or with the fields that are given."""
    raw = [] if values is None else [(9, np.asarray(values, dtype="<f4").tobytes())]
    fields = [(int(number[1:]), value) for number, value in more.items()]
    return message(*((1, size) for size in shape), (2, kind), *raw, *fields, (8, name))


def given(name: str, *shape, kind: int = 1) -> bytes:
    """A ``ValueInfoProto``: a size is a number, or a name for one that is told later."""
    dims = [(1, message() if one is None else field(1 if isinstance(one, int) else 2, one))
            for one in shape]  # fmt: skip
    told = [] if shape == ("nothing",) else [(2, message(*dims))]
    return message((1, name), (2, message((1, message((1, kind), *told)))))


def file_of(path, nodes, inputs, outputs, weights=()) -> str:
    graph = message(
        *((1, one) for one in nodes), (2, "graph"), *((5, one) for one in weights),
        *((11, one) for one in inputs), *((12, message((1, name))) for name in outputs),
    )  # fmt: skip
    path.write_bytes(message((1, 8), (2, "by hand"), (7, graph)))
    return str(path)


# reading them


def test_a_message_gives_its_fields_by_number_and_type():
    data = message((1, -3), (1, 300), (2, 0.5), (3, "ab"), (3, "cd"), (4, message((1, 7))))
    found = Message(data + field(5, varint(-1) + varint(5)) + field(5, 6))
    assert (found.integer(1), found.integer(9, 4)) == (300, 4)
    assert (found.single(2), found.single(9)) == (0.5, 0.0)
    assert (found.text(3), found.texts(3), found.blob(9)) == ("cd", ["ab", "cd"], b"")
    assert found.message(4).integer(1) == found.messages(4)[0].integer(1) == 7
    assert found.integers(5) == [-1, 5, 6]
    assert Message(b"\x09" + struct.pack("<d", 2.5)).numbers(1, "<f8").tolist() == [2.5]
    assert found.has(4) and not found.has(9)


@pytest.mark.parametrize(
    ("data", "why"),
    [
        (b"\x80", "ends inside a number"), (b"\x80" * 11, "ends inside a number"),
        (b"\x0b", "no field of kind 3"), (b"\x0a\x05ab", "ends inside a field"),
    ],
)  # fmt: skip
def test_bytes_that_are_no_message_are_refused(data, why):
    with pytest.raises(WireError, match=why):
        Message(data)


# ONNX


@pytest.fixture
def net(tmp_path) -> str:
    """A network whose nodes are in another order than the one they have to run in."""
    return file_of(
        tmp_path / "Net.onnx",
        [
            node("Relu", "sum", "r"),
            node("Add", "bias product", "sum"),
            node("MatMul", "x w", "product"),
            node("Gemm", "r v c", "g", alpha=0.5, beta=1.0, transB=1, transA=0, odd=1),
            node("Relu", "g", "h"),
            node("Tanh", "h", "t"),
            node("Sigmoid", "t", "s"),
            node("Softmax", "s", "soft", axis=1),
            node("LogSoftmax", "soft", "y"),
        ],
        [given("x", 2, 3), given("w", 3, 4)],
        ["y"],
        [
            tensor("w", [3, 4], range(12)), tensor("bias", [4], range(4)),
            tensor("v", [5, 4], kind=1, f4=struct.pack("<20f", *range(20))),
            tensor("c", [5], range(5)),
            tensor("sizes", [2], kind=7, f7=varint(4) + varint(-1)),
            tensor("half", [1], kind=11, f10=struct.pack("<d", 0.5)),
            tensor("few", [1], kind=6, f5=3),
        ],
    )  # fmt: skip


def test_a_network_is_read_in_the_order_its_operators_need(net):
    model = Parser().parse(net)
    summary = model.describe_summary().splitlines()
    assert summary[0] == "Summary of model Net"
    assert [line.split("IfEE")[0].split("  ")[1] for line in summary[1:]] == [
        "Gemm", "Relu", "Gemm", "Tanh", "Sigmoid", "SoftmaxE", "SoftmaxE",
    ]  # fmt: skip
    assert "x  w  bias   ----> sum" in summary[1]
    assert "r  v  c   ----> h" in summary[3]
    model.generate()
    assert described(model.dims("y")) == "{ 2 , 5 }"


def test_weights_are_read_from_whichever_field_has_them(net):
    model = Parser().parse(net)
    assert model.initialized["v"].data.tolist() == list(range(20))
    assert model.initialized["sizes"].data.tolist() == [4, -1]
    assert model.initialized["half"].data.tolist() == [0.5]
    assert model.initialized["few"].data.tolist() == [3]


def test_a_verbose_parser_tells_what_it_fuses_and_what_it_puts_off(net, capsys):
    Parser().parse(net, True)
    said = capsys.readouterr().out
    assert "Attribute odd in OperatorNode gemm is not defined in ONNX IR" in said
    assert "skip node Relu  relu inputs are not existing sum " in said
    assert "Fusing operators matmul with  matmul" in said
    assert "skipping operator since it is fused with previous one" in said


def test_an_inputs_size_may_be_open_or_have_a_name(tmp_path):
    nodes = [node("MatMul", "x w", "y")]
    path = file_of(tmp_path / "a.onnx", nodes, [given("x", "N", -1, 3), given("lone")], ["y"],
                   [tensor("w", [3, 2], range(6))])  # fmt: skip
    model = Parser().parse(path)
    assert described(model.dims("x")) == "{ N , x_size , 3 }"
    assert described(model.dims("lone")) == "{ 1 }"


def test_weights_may_be_in_a_file_beside_the_model(tmp_path, capsys):
    def stored(size: str) -> bytes:
        where = [message((1, key), (2, value)) for key, value in
                 (("location", "w"), ("offset", "4"), ("length", size))]  # fmt: skip
        fields = [(1, 2), (2, 1), (8, "w"), (14, 1), *((13, one) for one in where)]
        return message(*fields)

    path = file_of(tmp_path / "b.onnx", [], [], [], [stored("8")])
    (tmp_path / "b.onnx.data").write_bytes(struct.pack("<3f", 9, 1, 2))
    assert Parser().parse(path, True).initialized["w"].data.tolist() == [1, 2]
    assert "stored externally" in capsys.readouterr().out
    elsewhere = Parser()
    elsewhere.data_file = str(tmp_path / "nowhere")
    with pytest.raises(RuntimeError, match="error reading external weight"):
        elsewhere.parse(path)
    with pytest.raises(RuntimeError, match="invalid stored data size"):
        Parser().parse(file_of(tmp_path / "c.onnx", [], [], [], [stored("4")]))


@pytest.mark.parametrize(
    ("nodes", "inputs", "weights", "why"),
    [
        ([], [given("x", "nothing")], [], "no shape restrictions"),
        ([], [given("x", None)], [], "neither dim_value nor dim_param"),
        ([], [], [tensor("w", [3], [1, 2])], "actual raw size is 8"),
        ([], [], [tensor("w", [3], f4=struct.pack("<f", 1))], "float initialized tensor - actual"),
        ([], [], [tensor("w", [1], kind=3, f5=1)], "Data type int8_t in weight tensor"),
        ([node("Relu", "nobody", "y")], [], [], "cannot find a new node"),
        ([node("Relu", "x", "a"), node("Relu", "z", "y")], [given("x", 1)], [], "a new node"),
        ([node("Conv", "x", "y")], [given("x", 1)], [], "Conv is not yet supported"),
        ([node("Relu", "x", "y")], [given("x", 1, kind=11)], [], "Relu does not yet support"),
        ([node("Gemm", "x x", "y", transA=2)], [given("x", 1)], [], "transA in Operator Gemm"),
        ([node("Twin", "x", "a"), node("Relu", "a", "y")], [given("x", 1)], [], "Twin is not"),
    ],
)  # fmt: skip
def test_what_cannot_be_read_is_refused_by_its_name(tmp_path, nodes, inputs, weights, why):
    with pytest.raises(RuntimeError, match=why):
        Parser().parse(file_of(tmp_path / "bad.onnx", nodes, inputs, ["y"], weights))


def test_an_operator_that_reads_what_has_no_type_is_refused():
    with pytest.raises(RuntimeError, match="has input tensor a but its type is not yet"):
        Parser()._kind(types.SimpleNamespace(kind="Relu", inputs=["a"]))


def test_a_file_is_checked_for_operators_without_being_read(tmp_path, capsys):
    good = file_of(tmp_path / "good.onnx", [node("Relu", "x", "y")], [], [])
    bad = file_of(tmp_path / "bad.onnx", [node("Loop", "x", "y"), node("Add", "x", "z")], [], [])
    assert Parser().check(good, True)
    assert "Operator 0 : Relu (relu), 1 inputs : {x }" in capsys.readouterr().out
    assert not Parser().check(bad)
    assert capsys.readouterr().out.splitlines()[-1] == "Loop  1"
    assert not Parser().check(str(tmp_path / "none.onnx"))
    (tmp_path / "junk.onnx").write_bytes(b"\x80")
    with pytest.raises(RuntimeError, match="Failed to load onnx file"):
        Parser().parse(str(tmp_path / "junk.onnx"))
    assert "Failed to parse ONNX model" in capsys.readouterr().err
    assert Parser.registered()[0] == "Gemm"


# Keras, by what its models answer


def named(name: str, shape=(), **more):
    return types.SimpleNamespace(
        name=name, dtype="<dtype: 'float32'>", shape=shape, path=f"path/{name}",
        numpy=lambda: np.ones(shape, dtype=np.float32), **more,
    )  # fmt: skip


def layer(kind: str, name: str, read: str, made: str, weights=(), activation="linear", **more):
    """A layer of a class of that name, as Keras's is."""
    held = {
        "name": name, "input": named(read), "output": named(made), "weights": list(weights),
        "dtype": "float32", "activation": types.SimpleNamespace(__name__=activation), **more,
    }  # fmt: skip
    return type(kind, (), held)()


def network(kind: str, layers, shape=(None, 3)):
    """A Keras model of layers, of a class of that name."""
    inputs = [named("input_1")]
    held = {
        "layers": layers, "inputs": inputs, "input_names": ["input_1"], "input_shape": shape,
        "output_names": [layers[-1].name], "weights": [w for one in layers for w in one.weights],
        "get_weights": lambda self: [one.numpy() for one in self.weights],
        "get_layer": lambda self, name: next(one for one in layers if one.name == name),
    }  # fmt: skip
    return type(kind, (), held)()


@pytest.fixture
def saved(tmp_path, monkeypatch):
    """A file "saved" by a Keras of some version, and the model that Keras reads from it."""
    path = tmp_path / "Net.keras"
    path.write_text("")

    def keep(model, version="2.15.0"):
        loaded = types.SimpleNamespace(load_model=lambda _: model)
        fake = types.SimpleNamespace(__version__=version, models=loaded)
        monkeypatch.setitem(sys.modules, "keras", fake)
        return str(path)

    return keep


def layers_of():
    return [
        layer("InputLayer", "input_1", "input_1", "input_1"),
        layer("Dense", "a", "input_1", "a/Relu:0", [named("a/k:0", (3, 4)), named("a/b:0", (4,))],
              "relu"),
        layer("Dense", "b", "a/Relu:0", "b/MatMul:0", [named("b/k:0", (4, 2))]),
        layer("ReLU", "c", "b/MatMul:0", "c/Relu:0"),
        layer("Activation", "d", "c/Relu:0", "d/Tanh:0", activation="tanh"),
        layer("Softmax", "e", "d/Tanh:0", "e/Softmax:0"),
    ]  # fmt: skip


def operators(model) -> list[str]:
    return re.findall(
        r"^\d+  (\w+?)(?:I?f?E+)  :  (.*?) *----> (\w+)", model.describe_summary(), re.M
    )


def test_a_keras_2_model_has_the_names_of_its_tensors(saved, capsys):
    model = keras.parse(saved(network("Functional", layers_of())))
    assert operators(model) == [
        ("Gemm", "input_1  ak0  ab0", "aDense"), ("Relu", "aDense", "aRelu0"),
        ("Gemm", "aRelu0  bk0", "bMatMul0"), ("Relu", "bMatMul0", "cRelu0"),
        ("Tanh", "cRelu0", "dTanh0"), ("Softmax", "dTanh0", "eSoftmax0"),
    ]  # fmt: skip
    assert "PyKeras: parsing model" in capsys.readouterr().out
    model.generate()
    assert model.shape("eSoftmax0") == [1, 2]


def test_a_keras_3_sequential_model_has_the_names_of_its_layers(saved):
    layers = layers_of()[1:]
    for one in layers:
        one.input.name = "keras_tensor"
    model = keras.parse(saved(network("Sequential", layers), "3.5.0"), 8)
    assert operators(model)[:3] == [
        ("Gemm", "tensor_input_a  pathak0  pathab0", "aDense"),
        ("Relu", "aDense", "tensor_output_a"),
        ("Gemm", "tensor_output_a  pathbk0", "tensor_output_b"),
    ]
    assert model.output_names == ["tensor_output_e"]
    assert model.shape("input_1") == [8, 3]
    layers[0].input.name = "input_layer"
    assert operators(keras.parse(saved(network("Sequential", layers), "3.5.0")))[0][1][:11] == (
        "input_layer"
    )


def test_keras_models_of_other_layers_and_functions_are_refused(saved, tmp_path):
    for bad, why in (
        (layer("Conv2D", "a", "input_1", "y"), "keras layer Conv2D is not yet supported"),
        (layer("Activation", "a", "input_1", "y", activation="selu"), "function selu is not yet"),
        (layer("Dense", "a", "input_1", "y", activation="elu"), "function elu is not yet"),
    ):
        with pytest.raises(TMVAError, match=why):
            keras.parse(saved(network("Functional", [bad])))
    double = layer("Dense", "a", "input_1", "y", dtype="float64")
    with pytest.raises(RuntimeError, match="Gemm does not yet support input type 11"):
        keras.parse(saved(network("Functional", [double], [(2, 3)])))
    saved(None)
    with pytest.raises(RuntimeError, match="not found"):
        keras.parse(str(tmp_path / "none.h5"))


# PyTorch, by the graph it would export


class TracedTensor:
    """A tensor of the graph, all of them of floats."""

    def __init__(self, name: str) -> None:
        self.name = name

    def debugName(self) -> str:
        return self.name

    def type(self):
        return types.SimpleNamespace(scalarType=lambda: "Float")


class Traced:
    """A node of a TorchScript graph: its kind, its tensors by their names, its numbers."""

    def __init__(self, kind: str, read: str, made: str, **numbers) -> None:
        self.read, self.made, self.numbers, self._kind = read.split(), made.split(), numbers, kind

    def kind(self) -> str:
        return self._kind

    def inputs(self):
        return [TracedTensor(name) for name in self.read]

    def outputs(self):
        return [TracedTensor(name) for name in self.made]

    def kindOf(self, name: str) -> str:
        return "f" if isinstance(self.numbers[name], float) else "i"

    def attributeNames(self):
        return list(self.numbers)

    def f(self, name: str) -> float:
        return self.numbers[name]

    def i(self, name: str) -> int:
        return self.numbers[name]


@pytest.fixture
def torch(tmp_path, monkeypatch):
    """A PyTorch that answers one graph and its weights whatever it is given."""

    def keep(nodes, weights, inputs="self x", outputs="y"):
        graph = Traced("", inputs, outputs)
        graph.nodes = lambda: nodes
        module = types.SimpleNamespace(graph=graph, cpu=lambda: None, eval=lambda: None)
        held = {name: types.SimpleNamespace(numpy=lambda v=v: v) for name, v in weights.items()}
        fake = types.SimpleNamespace(
            __version__="2.0", rand=lambda *shape: shape,
            jit=types.SimpleNamespace(load=lambda path: module),
        )  # fmt: skip
        exporter = types.SimpleNamespace(_model_to_graph=lambda *_: (graph, held, None))
        monkeypatch.setitem(sys.modules, "torch", fake)
        monkeypatch.setitem(sys.modules, "torch.onnx.utils", exporter)
        (tmp_path / "Net.pt").write_text("")
        return str(tmp_path / "Net.pt")

    return keep


def test_a_torchscript_model_is_read_from_the_graph_pytorch_would_export(torch, capsys):
    weights = {"0.weight": np.ones((4, 3), np.float32), "0.bias": np.ones(4, np.float32)}
    nodes = [
        Traced("onnx::Gemm", "x 0.weight 0.bias", "a", alpha=1.0, beta=1.0, transB=1),
        Traced("onnx::Relu", "a", "b"),
        Traced("onnx::Sigmoid", "b", "y"),
    ]
    path = torch(nodes, weights)
    model = pytorch.parse(path, [[2, 3]])
    assert operators(model) == [
        ("Gemm", "x  0weight  0bias", "a"), ("Relu", "a", "b"), ("Sigmoid", "b", "y"),
    ]  # fmt: skip
    model.generate()
    assert model.shape("y") == [2, 4]
    assert "Torch Version: 2.0" in capsys.readouterr().out
    with pytest.raises(RuntimeError, match="input does not yet support input type 7"):
        pytorch.parse(path, [[2, 3]], [7])


def test_a_torchscript_model_of_another_operator_is_refused(torch):
    path = torch([Traced("onnx::Conv", "x", "y")], {})
    with pytest.raises(TMVAError, match="Conv"):
        pytorch.parse(path, [[2, 3]])
    with pytest.raises(RuntimeError, match="gone"):
        pytorch.parse("gone.pt", [[2, 3]])


def test_where_only_the_first_matrix_says_whether_it_is_turned_the_second_is_not(torch):
    path = torch([Traced("onnx::Gemm", "x w", "y", alpha=1.0, beta=0.0, transA=1)], {})
    assert pytorch.parse(path, [[2, 3]]).operators[0].turned == (True, False)
