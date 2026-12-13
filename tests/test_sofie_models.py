"""What a SOFIE model knows and refuses, and the shapes its operators work out."""

from __future__ import annotations

import numpy as np
import pytest

from pytmva import TMVAError
from pytmva.sofie import running
from pytmva.sofie.gemm import Gemm
from pytmva.sofie.memory import MemoryPool
from pytmva.sofie.model import Model, Options
from pytmva.sofie.operators import Relu, Sigmoid, Softmax, Tanh
from pytmva.sofie.shapes import (
    Dim,
    TensorType,
    as_dims,
    broadcast,
    described,
    length_text,
    type_name,
    type_of_name,
    type_size,
)
from pytmva.sofie.tensors import TensorInfo
from pytmva.sofie.weights import weights_text

FLOAT, INT64, BOOL = TensorType.FLOAT, TensorType.INT64, TensorType.BOOL


def model_of(*operators, outputs=("y",), weights=None, **inputs) -> Model:
    model = Model("M.onnx", "now\n")
    for name, shape in inputs.items():
        model.add_input(name, FLOAT, shape)
        model.add_input_name(name)
    for name, shape in (weights or {}).items():
        model.add_initialized(name, FLOAT, shape, np.ones(shape))
    for operator in operators:
        model.add_operator(operator)
    model.set_outputs(outputs)
    return model


def shape_of(*operators, **given) -> str:
    """The shape a model of these operators answers in."""
    model = model_of(*operators, **given)
    model.initialize()
    return described(model.dims("y"))


# shapes and names


def test_types_are_known_by_the_names_python_and_c_have_for_them():
    assert type_of_name("float32") == type_of_name("float") == FLOAT
    assert type_of_name("float128") == TensorType.UNDEFINED
    assert (type_name(INT64), type_name(TensorType.STRING)) == ("int64_t", "other_8")
    assert (type_size(INT64), type_size(TensorType.STRING)) == (8, 0)


def test_a_dimension_is_a_number_or_a_name_with_a_default():
    assert Dim.named("12") == Dim(12)
    assert Dim.named("n", 3) == Dim(3) != Dim(4)
    assert Dim.named("n", 3) != Dim.named("m", 3)
    assert Dim(1) != "1"
    assert length_text(as_dims(["n", 2, 3])) == "n * 6"
    assert length_text(as_dims(["n", 1])) == "n"
    assert length_text(as_dims([2, 3])) == "6"


# the product


def test_a_product_of_rows_and_of_stacks_has_the_shape_onnx_gives_it():
    assert shape_of(Gemm(("x", "w"), "y", beta=0), x=[4], weights={"w": [4, 3]}) == "{ 3 }"
    assert shape_of(Gemm(("x", "w"), "y", beta=0), x=[2, 4], weights={"w": [4]}) == "{ 2 }"
    assert shape_of(Gemm(("x", "w"), "y", beta=0), x=[4], weights={"w": [4]}) == "{  }"
    assert shape_of(Gemm(("x", "w"), "y", beta=0), x=[1, 2, 4], w=[5, 4, 3]) == "{ 5 , 2 , 3 }"
    assert shape_of(Gemm(("x", "w"), "y", beta=0), x=["n", 2, 4], w=[5, 4, 3]) == "{ 5 , 2 , 3 }"
    assert shape_of(Gemm(("x", "w"), "y", beta=0), x=[5, 2, 4], w=["n", 4, 3]) == "{ 5 , 2 , 3 }"


def test_of_two_named_stacks_the_one_the_model_knew_first_is_taken():
    given = {"x": ["n", 2, 4], "w": ["m", 4, 3]}
    assert shape_of(Gemm(("x", "w"), "y", beta=0), **given) == "{ n , 2 , 3 }"


def test_products_of_what_does_not_fit_are_refused():
    gemm = Gemm(("x", "w"), "y", beta=0)
    with pytest.raises(RuntimeError, match="invalid input shapes 2 and 3"):
        shape_of(gemm, x=[2, 5, 4], w=[3, 4, 3])
    with pytest.raises(RuntimeError, match="Tensor w is not found"):
        shape_of(gemm, x=[2, 4])
    with pytest.raises(RuntimeError, match=r"bias tensor of shape \{ 2 , 2 , 3 \} cannot"):
        shape_of(Gemm(("x", "w", "b"), "y"), x=[2, 4], weights={"w": [4, 3], "b": [2, 2, 3]})


def test_code_is_refused_of_a_product_that_is_not_ready_or_has_no_bias_for_its_beta():
    with pytest.raises(RuntimeError, match="without being initialized"):
        Gemm(("x", "w"), "y").code("0")
    with pytest.raises(RuntimeError, match="Bias tensor is not present"):
        model_of(Gemm(("x", "w"), "y"), x=[2, 4], weights={"w": [4, 3]}).generate()
    rows = Gemm(("x", "w"), "y", beta=0)
    with pytest.raises(RuntimeError, match="invalid shape for inputs or output"):
        model_of(rows, x=["n", 4], weights={"w": [4]}).generate()


def biased(shape) -> str:
    """How a bias of a shape is put under a product of two rows of three."""
    model = model_of(Gemm(("x", "w", "b"), "y"), x=[2, 4], weights={"w": [4, 3], "b": shape})
    model.generate()
    return next(line for line in model.code.splitlines() if "y_index, tensor_b" in line)


def test_a_bias_is_spread_over_the_rows_over_the_columns_or_over_all():
    assert biased([1, 3]).endswith("Copy(tensor_y + y_index, tensor_b, 3);")
    assert biased([2, 1]).endswith("Fill(tensor_y + y_index, tensor_b[j], 3);")
    assert biased([1, 1]).endswith("Fill(tensor_y + y_index, tensor_b[0], 3);")
    model = model_of(Gemm(("x", "w", "b"), "y"), x=[2, 4], weights={"w": [4, 3], "b": [2, 3]})
    model.generate()
    model.operators[0].c, model.operators[0].spread = as_dims([2, 2]), True
    with pytest.raises(RuntimeError, match=r"invalid shape for bias tensor \{ 2 , 2 \}"):
        model.operators[0].code("0")


def test_shapes_are_stretched_to_one_another_by_names_and_by_numbers():
    assert broadcast(as_dims([2, 3]), as_dims([3])) == (1, [Dim(2), Dim(3)])
    flag, shape = broadcast(as_dims(["n", 1]), as_dims(["m", 4]))
    assert (flag, described(shape)) == (6, "{ std::max(n,m) , 4 }")
    assert [broadcast(as_dims([a]), as_dims([b]))[0] for a, b in (("n", 4), (4, "n"))] == [6, 5]
    with pytest.raises(RuntimeError, match=r"\{ 2 \} and \{ 3 \} to a common shape"):
        broadcast(as_dims([2]), as_dims([3]))


# the other operators


def test_an_operator_is_refused_without_its_input_or_before_it_is_ready():
    with pytest.raises(RuntimeError, match="Relu Op Input Tensor x is not found"):
        Relu("x", "y").initialize(Model())
    with pytest.raises(RuntimeError, match="Sigmoid called to Generate"):
        Sigmoid("x", "y").code("0")


def test_a_softmax_is_written_along_the_last_axis_alone():
    model = model_of(Softmax(1, "x", "y"), x=["n", 2, 3])
    with pytest.raises(TMVAError, match="last axis only"):
        model.generate()
    model = model_of(Softmax(2, "x", "y"), x=["n", 2, 3])
    model.generate()
    assert "for (int i = 0; i < (n * 6) / (3); ++i) {" in model.code


def test_a_tanh_is_a_loop():
    model = model_of(Tanh("x", "y"), x=[2])
    model.generate()
    assert "tensor_y[id] = std::tanh(tensor_x[id]);" in model.code


# the model


def test_no_two_tensors_have_one_name():
    model = model_of(x=[2])
    with pytest.raises(RuntimeError, match="input tensor with name x already exists"):
        model.add_input("x", FLOAT, [3])
    with pytest.raises(RuntimeError, match=r"\[z\] for which the type is requested is not found"):
        model.kind("z")


def test_only_the_shape_of_a_tensor_whose_sizes_are_known_is_given_in_numbers():
    model = model_of(Relu("x", "y"), x=["n", 2])
    with pytest.raises(RuntimeError, match="input tensor with unspecified dimension"):
        model.shape("x")
    model.initialize()
    with pytest.raises(RuntimeError, match="is a dynamic tensor"):
        model.shape("y")


def test_a_batch_size_is_put_where_an_input_leaves_it_open(capsys):
    model = model_of(Relu("x", "y"), x=[Dim(-1, "x_size"), 2])
    assert "with shape not yet defined" in model.describe_outputs()
    model.initialize(7, True)
    model.initialize(8, True)
    assert model.shape("y") == [7, 2]
    assert "Model is already initialized" in capsys.readouterr().out


def test_a_shape_with_another_name_in_it_keeps_the_batch_sizes_as_root_does():
    model = model_of(Relu("x", "y"), x=["bs", "n"])
    model.initialize(7)
    assert described(model.dims("y")) == "{ bs , n }"


class Positive(Relu):
    """An operator that only finds out how many numbers it makes when it runs."""

    def initialize(self, model: Model) -> None:
        self.shape, self.kind = [Dim(0, "found")], FLOAT
        model.add_intermediate(self.outputs[0], FLOAT, self.shape)


def test_a_size_the_operators_find_out_is_told_to_whoever_asked_for_the_answer():
    model = model_of(Positive("x", "y"), x=[3])
    model.generate()
    assert "size_t found = 0;" in model.code
    assert "found_output = found;" in model.code

def test_a_header_that_is_no_standard_one_is_left_out():
    model = Model()
    model.need_header("cmath")
    model.need_header("boost/any.hpp")
    assert "cmath" in model.headers and "boost/any.hpp" not in model.headers


def test_options_that_cannot_be_had_together_are_refused():
    with pytest.raises(TMVAError, match="graph networks"):
        model_of(Relu("x", "y"), x=[2]).generate(Options.GNN)
    with pytest.raises(RuntimeError, match="without generating a Session class"):
        model_of(Relu("x", "y"), x=[2]).generate(Options.NO_SESSION)
    with pytest.raises(RuntimeError, match="output size=0"):
        model_of(Relu("x", "y"), x=[2], outputs=()).generate()


def test_a_model_without_a_session_is_a_namespace_of_functions():
    model = model_of(Relu("x", "y"), x=[2])
    model.generate(Options.NO_SESSION | Options.NO_WEIGHT_FILE)
    assert "struct Session" not in model.code
    assert "session." not in model.code


def test_a_tensor_of_booleans_has_memory_of_its_own_and_a_constant_is_copied_out():
    model = model_of(Relu("x", "y"), x=[2], outputs=("y", "k"))
    model.add_initialized("k", FLOAT, [3], [1, 2, 3], constant=True)
    model.add_initialized("gone", FLOAT, [1], [1])
    assert model.use_up("gone").tolist() == [1]
    model.intermediate["flag"] = TensorInfo(BOOL, (Dim(4),))
    model.generate()
    assert "std::vector<std::uint8_t> fTensor_flag = std::vector<std::uint8_t>(4);" in model.code
    assert "std::copy(session.tensor_k, session.tensor_k + 3, tensor_k);" in model.code
    assert "tensor_gone" not in model.code
    assert "(Constant)" in model.describe_initialized()
    assert "(Not Writable)" in model.describe_initialized()


def test_weights_too_small_to_be_normal_numbers_are_written_as_zero():
    model = model_of(x=[2])
    model.add_initialized("w", FLOAT, [3], np.array([1e-40, 0.0, 0.1], dtype=np.float32))
    assert weights_text(model) == "tensor_w 3\n0 0 0.100000001\n"


def test_values_of_a_type_that_has_none_are_refused():
    with pytest.raises(RuntimeError, match="type STRING cannot be initialised"):
        Model().add_initialized("w", TensorType.STRING, [1], [0])


def test_memory_that_is_free_is_used_again_and_grown_at_the_end():
    pool = MemoryPool()
    assert pool.size == 0
    assert [pool.place(name, size) for name, size in (("a", 8), ("b", 8), ("c", 8))] == [0, 8, 16]
    pool.release("nobody")
    pool.release("a")
    pool.release("b")
    assert pool.free == {0: 16}
    assert pool.place("d", 4) == 12
    assert pool.place("e", 12) == 0
    pool.release("c")
    assert pool.place("f", 32) == 16
    assert pool.size == 48
    pool.release("e")
    assert pool.place("g", 16) == 48


# what the code calls


class Words:
    """A stream of words, which fails when there are no more."""

    def __init__(self, text: str) -> None:
        self.words, self.failed = text.split(), False

    def extract(self, ctype: str) -> str:
        self.failed = self.failed or not self.words
        return self.words.pop(0) if self.words else "0"

    def fail(self) -> bool:
        return self.failed


def test_a_tensor_is_read_by_its_name_and_its_size():
    held = np.zeros(2, dtype=np.float32)
    running.read_tensor(Words("w 2 0.1 2"), held, "w", 2)
    assert held.tolist() == [np.float32(0.1), 2]
    for text, why in (("v 2 1 2", "name is w , read v"), ("w 3 1 2 3", "size is 2 , read 3"),
                      ("w 2 1", "read the values for tensor w")):  # fmt: skip
        with pytest.raises(RuntimeError, match=why):
            running.read_tensor(Words(text), held, "w", 2)


def test_the_product_is_that_of_the_turned_matrices():
    rows = np.arange(6, dtype=np.float32)  # two rows of three
    weights = np.arange(12, dtype=np.float32)  # three rows of four
    wanted = rows.reshape(2, 3) @ weights.reshape(3, 4)
    answer = np.zeros(8, dtype=np.float32)
    running.gemm_call(answer, False, False, 4, 2, 3, 1.0, weights, rows, 0.0)
    assert answer.tolist() == wanted.ravel().tolist()
    turned = weights.reshape(3, 4).T.ravel(), rows.reshape(2, 3).T.ravel()
    bias = np.ones(8, dtype=np.float32)
    running.gemm_call(answer, True, True, 4, 2, 3, 2.0, *turned, 0.5, bias)
    assert answer.tolist() == (2 * wanted + 0.5).ravel().tolist()


def test_numbers_are_filled_copied_and_rectified_in_place():
    held = np.zeros(3, dtype=np.float32)
    running.fill(held, 2, 2)
    running.copy(held[2:], np.array([-5.0], dtype=np.float32), 1)
    assert held.tolist() == [2, 2, -5]
    running.relu(held, held, 3)
    assert held.tolist() == [2, 2, 0]
    shape = running.make_dims([running.SingleDim(3), running.SingleDim("n"), running.SingleDim(2)])
    assert (shape.total_size(), shape.data[1].name) == (0, "n")


def test_a_functor_has_a_session_a_slot_and_answers_a_number_or_a_column():
    class Session:
        def __init__(self, *files: str) -> None:
            self.files = files

        def infer(self, values):
            return [values.sum(), 7]

    plain = running.Functor(2, Session)
    assert plain(0, 1.5, 2) == 3.5
    several = running.Functor(2, Session, 3, "w.dat")
    assert [session.files for session in several.sessions] == [("w.dat",)] * 3
    assert several.batched(1, np.array([1.0, 2.0]), np.array([3, 4])).tolist() == [4, 6]
    with pytest.raises(TypeError, match="of 2 inputs was called with 1"):
        plain(0, 1.0)
