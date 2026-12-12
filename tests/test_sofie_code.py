"""SOFIE's generated code, letter for letter the code ROOT 6.40.04 generates of the same model.

``tests/data/sofie`` has what ROOT wrote: headers, weight files and what its model prints, for six
models built by their operators with the same calls as here. The weights are small numbers made of
a formula, divided by three so that every digit of them counts.
"""

from __future__ import annotations

import hashlib
from math import prod
from pathlib import Path

import numpy as np
import pytest

from pytmva.sofie.gemm import Gemm
from pytmva.sofie.model import Model, Options
from pytmva.sofie.operators import Relu, Sigmoid, Softmax
from pytmva.sofie.shapes import Dim, TensorType
from pytmva.sofie.unordered import UnorderedMap
from pytmva.sofie.weights import output

GOLDEN = Path(__file__).parent / "data" / "sofie"
FLOAT = TensorType.FLOAT
#: When ROOT made the files, which each header says.
TIME = "Sat Dec 12 22:17:16 2026\n"


def weight(model: Model, name: str, shape: list[int], start: float) -> None:
    steps = np.float32(np.arange(prod(shape)) * 7 % 11) - np.float32(5)
    model.add_initialized(name, FLOAT, shape, (steps + np.float32(start)) / np.float32(3))


def taking(model: Model, **shapes: list) -> Model:
    for name, shape in shapes.items():
        model.add_input(name, FLOAT, shape)
        model.add_input_name(name)
    return model


def described(model: Model) -> str:
    return "".join(
        (
            model.describe_inputs(), model.describe_initialized(), model.describe_intermediate(),
            model.describe_dynamic(), model.describe_outputs(), model.describe_summary(),
        )
    )  # fmt: skip


def linear() -> Model:
    """``Linear_16``: five layers of fifty and the like, each with a ReLU, and a last one."""
    model = taking(Model("Linear_16.onnx", TIME), **{"input.1": [4, 10]})
    layers, widths = ["0", "2", "4", "6", "8", "10"], [10, 50, 50, 50, 50, 7, 3]
    for at, layer in enumerate(layers):
        weight(model, f"{layer}.weight", [widths[at + 1], widths[at]], at)
        weight(model, f"{layer}.bias", [widths[at + 1]], at + 0.5)
    read = "input.1"
    for at, layer in enumerate(layers):
        made = "39" if layer == "10" else str(21 + 2 * at)
        names = (read, f"{layer}.weight", f"{layer}.bias")
        model.add_operator(Gemm(names, made, turned=(False, True)))
        read = str(22 + 2 * at)
        if made != "39":
            model.add_operator(Relu(made, read))
    model.set_outputs(["39"])
    return model


def keras() -> Model:
    """A network of Keras's names, without the line's end ROOT leaves out of their time."""
    model = taking(Model("KerasModel.keras", TIME[:-1]), input_1=[2, 4])
    model.need_routines(["Gemm", "Gemv"])
    widths, layers = [4, 32, 16, 8, 2], ["dense", "dense_1", "dense_2", "dense_3"]
    read = "input_1"
    for at, layer in enumerate(layers):
        made = f"{layer}/BiasAdd:0" if at in (0, 3) else f"{layer}Dense"
        model.add_operator(Gemm((read, f"{layer}/kernel:0", f"{layer}/bias:0"), made))
        read = f"{layer}/Relu:0" if at else "activation/Relu:0"
        if at < 3:
            model.add_operator(Relu(made, read))
    model.add_operator(Softmax(-1, made, "softmax/Softmax:0"))
    for at, layer in enumerate(layers):
        weight(model, f"{layer}/kernel:0", [widths[at], widths[at + 1]], at)
        weight(model, f"{layer}/bias:0", [widths[at + 1]], at + 0.5)
    model.set_outputs(["softmax/Softmax:0"])
    return model


def dynamic() -> Model:
    """A batch size that is told when the model runs, and so tensors made then."""
    model = taking(Model("Dyn-Model.onnx", TIME), x=[Dim.named("bs", 16), 5])
    for name, shape, at in (("w1", [5, 6], 0), ("b1", [6], 1), ("w2", [6, 5], 2), ("b2", [1], 3)):
        weight(model, name, shape, at)
    model.add_operator(Gemm(("x", "w1", "b1"), "h1"))
    model.add_operator(Relu("h1", "h2"))
    model.add_operator(Gemm(("h2", "w2", "b2"), "h3", alpha=0.1))
    model.add_operator(Sigmoid("h3", "h4"))
    model.add_operator(Softmax(1, "h4", "y", True))
    model.set_outputs(["y", "h2"])
    return model


def stack() -> Model:
    """Products of stacks of matrices, with no weights at all."""
    model = taking(Model("Stack.onnx", TIME), a=[3, 2, 4], b=[1, 4, 5], c=[3, 2, 5])
    model.add_operator(Gemm(("a", "b"), "p", beta=0))
    model.add_operator(Gemm(("a", "b", "c"), "q", alpha=1.5, beta=0.25, relu=True))
    model.set_outputs(["p", "q"])
    return model


def small() -> Model:
    """Weights written into the code, one of them a number repeated, and constants."""
    model = taking(Model("Small.onnx", TIME), x=[1, 3])
    weight(model, "w", [3, 50], 0)
    model.add_initialized("b", FLOAT, [1, 1], [2.5])
    model.add_initialized("shape", TensorType.INT64, [3], [4, -1, 7])
    model.add_initialized("k", TensorType.INT64, [3], [4, -1, 7], constant=True)
    model.add_initialized("same", FLOAT, [200], [1.1] * 200)
    model.add_operator(Gemm(("x", "w", "b"), "y"))
    model.set_outputs(["y"])
    return model


def binary() -> Model:
    """Weights to be kept in a ROOT file."""
    model = taking(Model("Bin.onnx", TIME), x=[1, 3])
    weight(model, "w", [3, 5], 0)
    weight(model, "b", [5], 1)
    model.add_operator(Gemm(("x", "w", "b"), "y"))
    model.set_outputs(["y"])
    return model


def told(model: Model, name: str = "", options: int = Options.DEFAULT) -> str:
    """Write a model's files; what it prints of itself before it does so, and after."""
    before = described(model) if options == Options.DEFAULT and model.name != "Stack" else ""
    model.generate(options)
    output(model, name)
    return before + described(model)


def test_what_the_models_print_of_themselves_is_roots(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = linear()
    said = [told(model), model.head("0weight", 5), model.head("0weight", 5000), model.head("no")]
    said += [told(keras()), told(dynamic(), "dyn.hxx"), told(stack())]
    said.append(told(small(), "small.hxx", Options.NO_WEIGHT_FILE))
    assert "".join(said) == (GOLDEN / "printed.txt").read_text()


@pytest.mark.parametrize("name", ["Linear_16", "KerasModel", "dyn", "Stack", "small"])
def test_the_headers_and_the_weights_are_roots(tmp_path, monkeypatch, name):
    monkeypatch.chdir(tmp_path)
    make = {"Linear_16": linear, "KerasModel": keras, "dyn": dynamic, "Stack": stack}
    options = Options.NO_WEIGHT_FILE if name == "small" else Options.DEFAULT
    told(make.get(name, small)(), f"{name}.hxx" if name in ("dyn", "small") else "", options)
    assert Path(f"{name}.hxx").read_text() == (GOLDEN / f"{name}.hxx").read_text()
    assert Path(f"{name}.dat").exists() == (name not in ("Stack", "small"))
    if (GOLDEN / f"{name}.dat").exists():
        assert Path(f"{name}.dat").read_text() == (GOLDEN / f"{name}.dat").read_text()


def test_a_large_file_of_weights_is_roots_by_its_sum(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = linear()
    model.generate()
    assert output(model) == ["Linear_16.hxx", "Linear_16.dat"]
    assert hashlib.sha256(Path("Linear_16.dat").read_bytes()).hexdigest() == (
        "1b8b22ad08d2fee5bac5c69afd8e30bd7fdc78bc9c4619fec4b74cb3d396d662"
    )


def test_weights_for_a_root_file_are_handed_to_whoever_writes_one(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model, kept = binary(), []
    model.generate(Options.ROOT_BINARY_WEIGHT_FILE)
    with pytest.raises(RuntimeError, match="ROOT file support"):
        output(model, "Bin_x.hxx")
    files = output(model, "Bin_x.hxx", False, lambda *given: kept.append(given))
    assert files == ["Bin_x.hxx", "Bin_x.root"]
    assert Path("Bin_x.hxx").read_text() == (GOLDEN / "Bin_x.hxx").read_text()
    path, folder, tensors = kept[0]
    assert (path, folder) == ("Bin_x.root", "Bin_weights")
    sizes = {name: len(values) for name, values in tensors.items()}
    assert sizes == {"tensor_w": 15, "tensor_b": 5}


def test_a_second_model_is_added_to_a_header_that_has_one(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for append in (False, True):
        model = stack()
        model.generate()
        output(model, "both.hxx", append)
    assert Path("both.hxx").read_text() == (GOLDEN / "Stack.hxx").read_text() * 2


def test_a_map_is_walked_in_the_order_the_c_library_keeps_it_in():
    """``K`` lines are the keys ROOT was given, ``O`` lines the order it walked them in, by the
    number each was given last; every ninth key takes an earlier one out again."""
    lines = (GOLDEN / "unordered.txt").read_text().splitlines()
    for given, walked in zip(lines[::2], lines[1::2], strict=True):
        keys, held = [word[1:] for word in given.split(" ")[1:]], UnorderedMap()
        for at, key in enumerate(keys):
            held[key] = at
            if at % 9 == 5:
                held.pop(keys[at // 2], None)
        assert [held[key] for key in held] == [int(word) for word in walked.split()[1:]]
