"""Two operators on tables of rows, which is what the parts of a graph network work on.

A row is an edge's numbers, or a node's, and there are as many as the running model is told. ROOT
writes the two for tensors of any shape; here they are written for such tables alone, to the same
text.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from pytmva.hooks import unsupported
from pytmva.sofie.operators import SP, Operator
from pytmva.sofie.shapes import Dim, described

if TYPE_CHECKING:
    from pytmva.sofie.model import Model

__all__ = ["Concat", "LayerNorm"]


def _table(model: Model, name: str, what: str) -> tuple[Dim, int]:
    """How many rows a table has, and how many numbers are in one."""
    if not model.has(name):
        raise RuntimeError(f"TMVA SOFIE {what} Op Input Tensor {name} is not found in model")
    shape = model.dims(name)
    if len(shape) != 2 or shape[1].param:
        raise unsupported(
            f"SOFIE's {what} is written for tables of rows, all of one known length, and {name} "
            f"has the shape {described(shape)}: reshape it to one before the operator"
        )
    return shape[0], shape[1].dim


class Concat(Operator):
    """``ROperator_Concat`` along the rows: what the tables have in a row, put in one row."""

    mangled = "N4TMVA12Experimental5SOFIE16ROperator_ConcatE"

    def initialize(self, model: Model) -> None:
        tables = [_table(model, name, "Concat") for name in self.inputs]
        self.rows, self.widths = tables[0][0], [width for _, width in tables]
        if any(rows != self.rows for rows, _ in tables):
            shapes = " and ".join(described(model.dims(name)) for name in self.inputs)
            raise RuntimeError(
                f"TMVA SOFIE Concat Op - input tensors have wrong shapes {shapes}"
            )
        self.width = sum(self.widths)
        shape = [self.rows, Dim(self.width)]
        model.add_intermediate(self.outputs[0], model.kind(self.inputs[0]), shape)
        model.say(f"Output of concat operator has shape {described(shape)}")
        model.say(f"Concat ---> {self.outputs[0]} {described(shape)}")

    def code(self, name: str) -> str:
        shape = described([self.rows, Dim(self.width)])
        title = f"\n//--------- Concat op_{name} --> {self.outputs[0]}  {shape}\n"
        return title + (self._at_once() if self.rows.dim == 1 else self._row_by_row())

    def _at_once(self) -> str:
        """One row: each table is copied behind the one before it."""
        lines, offset = [], ""
        for read, width in zip(self.inputs, self.widths, strict=True):
            size = width if not self.rows.param else f"{self.rows.text} * {width}"
            lines.append(
                f"{SP}TMVA::Experimental::SOFIE::Copy(tensor_{self.outputs[0]}{offset}, "
                f"tensor_{read}, {size});\n"
            )
            offset += f" + {size}"
        return "".join(lines)

    def _row_by_row(self) -> str:
        deep = SP * 3
        lines = [f"{SP}for (size_t i0 = 0; i0 < {self.rows.text}; ++i0) {{\n"]
        lines.append(f"{deep}int idxOut = {self.width}*i0;\n")
        for at, (read, width) in enumerate(zip(self.inputs, self.widths, strict=True)):
            if at:
                lines.append(f"{deep}idxOut += {self.widths[at - 1]};\n")
            lines += [
                f"{deep}int idxIn{at} = {width}*i0;\n",
                f"{deep}for (size_t iC = 0; iC < {width}; ++iC) {{\n",
                f"{deep}{SP}tensor_{self.outputs[0]}[idxOut+iC] = tensor_{read}[idxIn{at}+iC];\n",
                f"{deep}}}\n",
            ]
        return "".join([*lines, f"{SP}}}\n"])


class LayerNorm(Operator):
    """``ROperator_LayerNormalization``: each row less its mean, over its standard deviation.

    The scale and what is added are a number for each of a row, or one for all of them.
    """

    mangled = "N4TMVA12Experimental5SOFIE28ROperator_LayerNormalizationIfEE"
    routines = ("Axpy",)
    headers = ("cmath",)

    def __init__(self, inputs: tuple[str, str, str], made: str, epsilon: float) -> None:
        super().__init__(inputs, (made,))
        self.epsilon = np.float32(epsilon)

    def initialize(self, model: Model) -> None:
        read, scale, bias = self.inputs
        self.rows, self.width = _table(model, read, "LayerNormalization")
        self.scale = self._index(model, scale, "Scale")
        self.bias = self._index(model, bias, "Bias")
        shape = [self.rows, Dim(self.width)]
        model.add_intermediate(self.outputs[0], model.kind(read), shape)
        model.say(f"LayerNormalization : {read} -> {self.outputs[0]} shape {described(shape)}")

    def _index(self, model: Model, name: str, what: str) -> str:
        """Which number of a weight belongs to the one at ``axis_1`` of a row."""
        shape = model.dims(name)
        size = shape[-1].dim
        if len(shape) != 1 or size not in (1, self.width):
            raise RuntimeError(
                f"TMVA::SOFIE - LayerNormalization - {what} Tensor has invalid shape "
                f"{described(shape)}"
            )
        return "axis_1" if size > 1 else "0"

    def code(self, name: str) -> str:
        (read, scale, bias), made = self.inputs, self.outputs[0]
        here, deep = f"axis_0 * {self.width} + axis_1", SP * 2
        along = f"{deep}for (size_t axis_1 = 0; axis_1 < {self.width}; axis_1++)"
        return "".join(
            [
                f"//---- Layer Normalization  operator op_{name}\n",
                f"{SP}// Compute the mean\n",
                f"{SP}for (size_t axis_0 = 0; axis_0 < {self.rows.text}; axis_0++) {{\n",
                f"{deep}float mean = 0.;\n",
                f"{along} {{\n{deep}{SP}mean += tensor_{read}[{here}];\n{deep}}}\n",
                f"{deep}mean  /= float({self.width});\n",
                f"{SP}// Compute the inverse Standard Deviation\n",
                f"{deep}float sum = 0.;\n",
                f"{along}{{\n{deep}{SP}float tmp = tensor_{read}[{here}] - mean;\n",
                f"{deep}{SP}sum += tmp*tmp;\n{deep}}}\n",
                f"{deep}float invStdDev = 1 / std::sqrt(sum / float({self.width}) + "
                f"{self.epsilon:g});\n",
                f"{SP}// Y = Scale o InvStdDev (X - Mean)\n",
                f"{along}{{\n{deep}{SP}tensor_{made}[{here}] = tensor_{scale}[{self.scale}] * "
                f"invStdDev * (tensor_{read}[{here}] - mean) + tensor_{bias}[{self.bias}];\n",
                f"{deep}}}\n{SP}}}\n",
            ]
        )
