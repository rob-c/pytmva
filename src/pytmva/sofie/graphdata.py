"""A graph as SOFIE's code is handed it: three tables of numbers, and who is joined to whom."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..tensor import MemoryLayout, RTensor, tensor_type

__all__ = ["GraphData", "concatenated", "copied", "joined"]


class GraphData:
    """``GNN_Data``: a row of numbers for each node and each edge, and one for the whole graph.

    ``edge_index`` has two rows, the node each edge goes to and then the node it comes from.
    """

    def __init__(self) -> None:
        self.node_data: RTensor = tensor_type("float")([0])
        self.edge_data: RTensor = tensor_type("float")([0])
        self.global_data: RTensor = tensor_type("float")([0])
        self.edge_index: RTensor = tensor_type("int")([0])


def copied(data: GraphData) -> GraphData:
    """``Copy``: a graph with numbers of its own."""
    made = GraphData()
    for name, held in vars(data).items():
        setattr(made, name, held.Copy())
    return made


def joined(first: RTensor, second: RTensor, axis: int = 0) -> RTensor:
    """``Concatenate`` of two tensors: one after the other along ``axis``."""
    if first.layout != second.layout:
        raise RuntimeError("TMVA RTensor Concatenate - tensors have different memory layout")
    shapes = [list(one.array.shape) for one in (first, second)]
    for shape in shapes:
        if not 0 <= axis < len(shape):
            raise RuntimeError(f"TMVA RTensor Concatenate - a tensor of {shape} has no axis {axis}")
        del shape[axis]
    if shapes[0] != shapes[1]:
        raise RuntimeError("TMVA RTensor Concatenate - tensors have incompatible shapes")
    if first.layout == MemoryLayout.ColumnMajor:
        raise RuntimeError(
            "TMVA RTensor Concatenate is not yet supported for column major tensors"
        )
    return first.wrap(np.concatenate((first.array, second.array), axis=axis), first.layout)


def concatenated(data1: Any, data2: Any, axis: int = 0) -> Any:
    """``Concatenate``: of two graphs with the same edges, each table with the other's beside it.

    The numbers of the whole graph are one row, or a list, whose axis is the one before.
    """
    if not isinstance(data1, GraphData):
        return joined(data1, data2, int(axis))
    made = GraphData()
    made.node_data = joined(data1.node_data, data2.node_data, int(axis))
    made.edge_data = joined(data1.edge_data, data2.edge_data, int(axis))
    made.global_data = joined(data1.global_data, data2.global_data, int(axis) - 1)
    made.edge_index = data1.edge_index.Copy()
    return made
