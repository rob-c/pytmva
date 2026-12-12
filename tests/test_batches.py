"""A frame's entries in batches, as ROOT 6.40.04's ``RDataLoader`` gives them.

How many entries each side of a split has, and what is said of a wrong request, was printed by
ROOT for a file of as many entries. PyTorch and TensorFlow are stood in for: what matters here
is what they are handed.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from pytmva import torchscript
from pytmva.batches import RDataLoader
from pytmva.log import TMVAError
from pytmva.methods.pymva import MethodPyTorch


class Frame:
    """What the loader asks of a frame: its columns' names, and their values."""

    def __init__(self, **columns: Any) -> None:
        self.columns = columns

    def GetColumnNames(self) -> list[str]:
        return list(self.columns)

    def AsNumpy(self, names: list[str]) -> dict[str, Any]:
        return {name: self.columns[name] for name in names}


def numbers(count: int, **options: Any) -> RDataLoader:
    frame = Frame(x=np.arange(float(count)))
    return RDataLoader(frame, 3, shuffle=False, drop_remainder=False, **options)


@pytest.mark.parametrize(
    ("count", "size", "expected"),
    [
        (4, 0.4, (3, 1, 1, 1, 0)),
        (10, 0.2, (8, 2, 3, 1, 2)),
        (10, 0.4, (6, 4, 2, 2, 0)),
        (7, 0.3, (5, 2, 2, 1, 2)),
        (11, 0.3, (8, 3, 3, 1, 2)),
        (23, 0.4, (14, 9, 5, 3, 2)),
    ],
)
def test_a_split_holds_back_as_many_entries_as_root_does(
    count: int, size: float, expected: tuple[int, ...]
) -> None:
    training, testing = numbers(count).train_test_split(size)
    read = [sum(len(batch) for batch in side.as_numpy()) for side in (training, testing)]
    batches = (training.num_batches, testing.num_batches, training.last_batch_no_of_rows)
    assert (*read, *batches) == expected


def test_a_fifth_is_held_back_where_nothing_is_said() -> None:
    training, _ = numbers(23).train_test_split()
    assert len(training.rows) == 19


@pytest.mark.parametrize("size", [0.0, 1.0])
def test_a_split_leaves_something_on_both_sides(size: float) -> None:
    with pytest.raises(ValueError, match=rf"^test_size must be in \(0.0, 1.0\), got {size}$"):
        numbers(4).train_test_split(size)


def test_a_loader_is_split_once() -> None:
    loader = numbers(10)
    first, _ = loader.train_test_split(0.4)
    again, _ = loader.train_test_split(0.4)
    assert len(first.rows) == len(again.rows)
    message = r"already initialised with test_size=0.4. Create a new RDataLoader"
    with pytest.raises(RuntimeError, match=message):
        loader.train_test_split(0.3)
    with pytest.raises(RuntimeError, match=message):
        loader.as_numpy()


def test_batches_are_counted_once_the_loader_knows_how_it_is_read() -> None:
    loader = numbers(7)
    with pytest.raises(RuntimeError, match=r"^num_batches is available after the first call to "):
        loader.num_batches  # noqa: B018
    with pytest.raises(RuntimeError, match=r"^last_batch_no_of_rows is available after"):
        loader.last_batch_no_of_rows  # noqa: B018
    loader.as_numpy()
    assert (loader.num_batches, loader.last_batch_no_of_rows) == (3, 1)


def test_each_column_is_known_for_what_it_is_for() -> None:
    frame = Frame(v=[[1.0], [2.0, 3.0]], t=np.ones(2), w=np.ones(2), x=np.zeros(2), y=np.ones(2))
    wanted = ["v", "t", "w", "x"]
    loader = RDataLoader(
        frame, 2, 10, wanted, {"v": 2}, -1.0, target="t", weights="w", shuffle=False
    )
    training, _ = loader.train_test_split(0.4)
    for side in (loader, training):
        assert side.columns == ["v_0", "v_1", "t", "w", "x"]
        assert side.train_columns == ["v_0", "v_1", "x"]
        assert (side.target_columns, side.weights_column) == (["t"], "w")
    assert loader.inputs.tolist() == [[1.0, -1.0, 0.0], [2.0, 3.0, 0.0]]
    assert numbers(2).weights_column == ""


def test_what_is_not_among_the_columns_is_named_as_root_names_it() -> None:
    gap = " " * 28
    for what, given in (("target", {"target": "z"}), ("weights", {"target": "x", "weights": "z"})):
        with pytest.raises(ValueError, match="not in given columns") as raised:
            numbers(3, **given)
        assert str(raised.value) == (
            f"Provided {what} not in given columns: \n{what} => {gap}z\ncolumns => ['x']"
        )
    with pytest.raises(ValueError, match=r"^Weights can only be used when a target is provided$"):
        numbers(3, weights="x")
    with pytest.raises(ValueError, match=r"\['y', 'z'\]"):
        numbers(3, target=["y", "z"])


def test_a_batch_is_taken_one_at_a_time_or_all_of_them_each_epoch() -> None:
    batches = numbers(7).as_numpy()
    assert next(batches).ravel().tolist() == [0.0, 1.0, 2.0]
    assert next(batches).ravel().tolist() == [3.0, 4.0, 5.0]
    assert [len(batch) for batch in batches] == [3, 3, 1]
    assert [len(batch) for batch in batches] == [3, 3, 1]


def test_pytorch_gets_its_tensors_on_the_device_that_is_named(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = SimpleNamespace(as_tensor=lambda part, device: (device, part.tolist()))
    monkeypatch.setitem(sys.modules, "torch", torch)
    loader = numbers(4)
    assert list(loader.as_torch("mps")) == [
        ("mps", [[0.0], [1.0], [2.0]]),
        ("mps", [[3.0]]),
    ]
    assert next(loader.as_torch())[0] is None


class _Dataset:
    @staticmethod
    def from_generator(generator: Any, output_signature: Any) -> Any:
        return list(generator()), output_signature


def test_tensorflow_gets_every_batch_of_one_size(monkeypatch: pytest.MonkeyPatch) -> None:
    tensorflow = SimpleNamespace(
        constant=lambda part: part.tolist(),
        float32="float32",
        TensorSpec=lambda shape, dtype: (shape, dtype),
        data=SimpleNamespace(Dataset=_Dataset),
    )
    monkeypatch.setitem(sys.modules, "tensorflow", tensorflow)
    batches, signature = numbers(4).as_tensorflow()
    assert batches == [[[0.0], [1.0], [2.0]], [[3.0], [0.0], [0.0]]]
    assert signature == ((3, 1), "float32")
    frame = Frame(x=np.arange(2.0), t=np.ones(2))
    batches, signature = RDataLoader(frame, 2, target="t", shuffle=False).as_tensorflow()
    assert batches == [([[0.0], [1.0]], [[1.0], [1.0]])]
    assert signature == (((2, 1), "float32"), ((2, 1), "float32"))


def test_the_running_script_trains_its_own_model_where_no_file_is_named(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refused = SimpleNamespace(refuse=lambda text: TMVAError(text))
    method: Any = SimpleNamespace(opt=lambda name: "", log=refused)
    script = SimpleNamespace(load_model_custom_objects={"criterion": 1})
    monkeypatch.setitem(sys.modules, "__main__", script)
    found = MethodPyTorch._user_code(method)
    assert found["load_model_custom_objects"] == {"criterion": 1}
    assert torchscript.running_script() == vars(script)
    monkeypatch.setitem(sys.modules, "__main__", SimpleNamespace())
    with pytest.raises(TMVAError, match="set load_model_custom_objects in the script"):
        MethodPyTorch._user_code(method)
