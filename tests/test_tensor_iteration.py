"""``RTensor``'s memory layout, unchecked indexes, iteration and empty shape."""

from __future__ import annotations

import numpy as np

from pytmva.tensor import MemoryLayout, RTensor


def test_a_tensor_indexes_logical_order_without_bounds_checks():
    memory = np.arange(6, dtype=np.float32)
    tensor = RTensor("float")(memory, [2, 3], MemoryLayout.ColumnMajor)
    assert tensor(0, 0) == 0.0 and tensor(1, 0) == 1.0
    assert tensor(2, 0) == 2.0 and tensor([0, 2]) == 4.0
    tensor.__setcall__([0, 2], 9.0)
    assert memory.tolist() == [0.0, 1.0, 2.0, 3.0, 9.0, 5.0]


def test_a_tensor_iterates_and_indexes_in_its_physical_memory_order():
    memory = np.arange(6, dtype=np.float32)
    tensor = RTensor("float")(memory, [2, 3], MemoryLayout.ColumnMajor)
    assert len(tensor) == 6 and list(tensor) == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    at, end = tensor.begin(), tensor.end()
    assert at != end and at == tensor.begin()
    assert at <= end and at < end and end > at and end >= at
    at += 2
    at -= 1
    assert int(at) == 1 and float(at + 2) == 3.0
    assert (at + 2) - at == 2 and end - tensor.begin() == 6
    assert at.position == 1 and at.owner is tensor


def test_a_slice_iterates_by_its_view_strides_and_writes_through():
    memory = np.arange(4, dtype=np.float32)
    tensor = RTensor("float")(memory, [2, 2])
    sliced = tensor.Slice([[0, 2], [0, 1]])
    assert list(sliced) == [0.0, 2.0]
    for i in range(len(sliced)):
        sliced[i] += 1
    assert memory.tolist() == [1.0, 1.0, 3.0, 3.0]


def test_an_empty_shape_squeezes_to_an_empty_shape():
    empty = RTensor("int")([])
    assert empty.GetSize() == 0 and list(empty.GetShape()) == []
    assert empty.Squeeze().GetSize() == 0 and list(empty.Squeeze().GetShape()) == []
