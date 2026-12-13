"""``ROperator_Gemm``: the matrix product a dense layer is, with what it adds to it.

It is ``alpha * A * B + beta * C``, left to BLAS's ``sgemm``. BLAS keeps its matrices by columns
where a network keeps them by rows, so the two are handed over in the other order. A bias that is
one row is copied into each row of the answer first and added to there; matrices of more than two
dimensions are stacks, multiplied one pair at a time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from pytmva.sofie.operators import SP, Operator
from pytmva.sofie.shapes import (
    Dim,
    as_integers,
    broadcast,
    described,
    float_text,
    length_text,
)

if TYPE_CHECKING:
    from pytmva.sofie.model import Model

__all__ = ["Gemm"]

_HERE = "TMVA::Experimental::SOFIE::"


@dataclass
class _Stack:
    """How a stack of products is stepped through: what each tensor moves on by."""

    steps: dict[str, str] = field(default_factory=dict)

    def offset(self, op: str, letter: str) -> str:
        """`` + op_0_A_offset`` where a tensor is a stack, and nothing where it is one matrix."""
        return f" + {op}_{letter}_offset" if letter in self.steps else ""


class Gemm(Operator):
    """A dense layer, or a product of matrices."""

    mangled = "N4TMVA12Experimental5SOFIE14ROperator_GemmIfEE"
    routines = ("Gemm", "Gemv")

    def __init__(
        self,
        names: tuple[str, ...],
        made: str,
        *,
        alpha: float = 1.0,
        beta: float = 1.0,
        turned: tuple[bool, bool] = (False, False),
        relu: bool = False,
    ) -> None:
        super().__init__(tuple(name for name in names if name), (made,))
        self.alpha, self.beta = alpha, beta
        self.turned = (bool(turned[0]), bool(turned[1]))
        self.relu = relu
        self.a: list[Dim] = []
        self.b: list[Dim] = []
        self.c: list[Dim] = []
        self.y: list[Dim] = []
        self.spread = False

    # shapes

    def _matrix(self, name: str, at_front: bool, size: int) -> tuple[list[Dim], bool]:
        """A tensor's shape with at least ``size`` dimensions, and whether it was one row."""
        shape = self.model.dims(name)
        single = len(shape) == 1
        if single:
            shape.insert(0 if at_front else 1, Dim(1))
        return [Dim(1)] * (size - len(shape)) + shape, single

    def _stacked(self, a: Dim, b: Dim) -> Dim:
        """How many matrices a stack of products has, from the two that are multiplied."""
        if "1" in (a.text, b.text) or a.text == b.text:
            return b if a.text == "1" else a
        order = list(self.model.parameters)
        named = [one for one in (a, b) if one.param]
        if not named:
            raise RuntimeError(f"TMVA SOFIE Gemm Op - invalid input shapes {a.text} and {b.text}")
        if len(named) == 2:
            return min(named, key=lambda one: order.index(one.param))
        return a if b.param else b

    def _product(self) -> list[Dim]:
        rows = self.a[-1] if self.turned[0] else self.a[-2]
        columns = self.b[-2] if self.turned[1] else self.b[-1]
        stack = [self._stacked(a, b) for a, b in zip(self.a[:-2], self.b[:-2], strict=True)]
        return [*stack, rows, columns]

    def initialize(self, model: Model) -> None:
        self.model = model
        for name in self.inputs:
            if not model.has(name):
                raise RuntimeError(f"TMVA SOFIE Gemm Op Input Tensor {name} is not found in model")
        size = max(2, *(len(model.dims(name)) for name in self.inputs[:2]))
        self.a, one_row = self._matrix(self.inputs[0], True, size)
        self.b, one_column = self._matrix(self.inputs[1], False, size)
        self.y = self._product()
        self._add_bias()
        made = list(self.y)
        if one_column:
            del made[-1]
        if one_row:
            del made[-1 if one_column else -2]
        if any(model.is_dynamic(name) for name in self.inputs[:2]):
            self.y = made
        model.add_intermediate(self.outputs[0], model.kind(self.inputs[0]), made)
        model.say(f"Gemm (or MatMul)  ---> {self.outputs[0]} shape {described(made)}")
        model.need_header("algorithm")

    def _add_bias(self) -> None:
        """Whether the bias has the shape of the product, or has to be spread out to it."""
        if len(self.inputs) < 3:
            return
        self.c = self.model.dims(self.inputs[2])
        if as_integers(self.c) == as_integers(self.y) is not None:
            return
        self.spread = True
        flag, _ = broadcast(self.y, self.c)
        if flag > 1:
            raise RuntimeError(
                f"TMVA SOFIE Gemm Op - bias tensor of shape {described(self.c)} cannot be "
                f"uni-directional broadcasted to {described(self.y)}"
            )
        self.c = [Dim(1)] * (len(self.y) - len(self.c)) + self.c

    # code

    def code(self, name: str) -> str:
        if not self.y:
            raise RuntimeError(
                "TMVA SOFIE Gemm Op called to Generate without being initialized first"
            )
        self._check()
        op = f"op_{name}"
        shapes = f"{described(self.a)} * {described(self.b)} -> {described(self.y)}"
        stack = self._stack()
        deep = SP * 2 if stack.steps else SP
        lines = [f"\n//--------- Gemm {op} {shapes}\n", self._open(op, stack)]
        if self.spread:
            lines.append(self._spread_bias(op, stack, deep))
        lines += [self._call(op, stack, deep), self._close(op, stack), self._activation()]
        return "".join(lines)

    def _check(self) -> None:
        sizes = {len(self.a), len(self.b), len(self.y), *([len(self.c)] if self.spread else [])}
        if len(sizes) > 1:
            raise RuntimeError("TMVA SOFIE Gemm(MatMul) has invalid shape for inputs or output")
        if len(self.inputs) < 3 and self.beta:
            raise RuntimeError(
                f"TMVA SOFIE Gemm Op {self.outputs[0]} Bias tensor is not present but beta value "
                "in Gemm is not zero"
            )

    def _stack(self) -> _Stack:
        """What to step by where there is more than one product, by the letter of the tensor."""
        many = length_text(self.y[:-2])
        running = any(self.model.is_dynamic(name) for name in self.inputs[:2])
        if len(self.y) < 3 or (not running and many == "1"):
            return _Stack()
        steps = {"y": length_text(self.y[-2:])}
        for letter, shape in (("A", self.a), ("B", self.b)):
            if length_text(shape[:-2]) != "1":
                steps[letter] = length_text(shape[-2:])
        if not self.spread and length_text(self.c[:-2]) != "1":
            steps["C"] = steps["y"]
        return _Stack(steps)

    def _open(self, op: str, stack: _Stack) -> str:
        if not stack.steps:
            return ""
        offsets = "".join(f"{SP}size_t {op}_{letter}_offset = 0;\n" for letter in stack.steps)
        return f"{offsets}{SP}for (size_t i = 0; i < {length_text(self.y[:-2])}; i++){{\n"

    def _close(self, op: str, stack: _Stack) -> str:
        if not stack.steps:
            return ""
        moved = "".join(
            f"{SP}{SP}{op}_{letter}_offset += {step};\n" for letter, step in stack.steps.items()
        )
        return f"{moved}{SP}}}\n"

    def _spread_bias(self, op: str, stack: _Stack, deep: str) -> str:
        """Fill the answer with the bias, so that the product is added to it."""
        self.beta = 1.0
        rows, columns = self.y[-2:]
        start = f"{op}_y_offset + " if stack.steps else ""
        step = "j" if columns.text == "1" else f"{columns.text} * j"
        return (
            f"{deep}for (size_t j = 0; j < {rows.text}; j++) {{ \n"
            f"{deep}{SP}size_t y_index = {start}{step};\n"
            f"{deep}{SP}{_HERE}{self._filled(rows, columns)}\n"
            f"{deep}}}\n"
        )

    def _filled(self, rows: Dim, columns: Dim) -> str:
        to, bias = f"tensor_{self.outputs[0]} + y_index", f"tensor_{self.inputs[2]}"
        down, across = self.c[-2].text, self.c[-1].text
        if down == "1" and across == columns.text:
            return f"Copy({to}, {bias}, {columns.text});"
        if across == "1" and down in (rows.text, "1"):
            return f"Fill({to}, {bias}[{'j' if down == rows.text else '0'}], {columns.text});"
        raise RuntimeError(
            f"TMVA SOFIE Gemm Op - invalid shape for bias tensor {described(self.c)}"
        )

    def _call(self, op: str, stack: _Stack, deep: str) -> str:
        """The call itself, B before A since BLAS reads them by columns."""
        inner, rows = (self.a[-2], self.a[-1]) if self.turned[0] else (self.a[-1], self.a[-2])
        columns = self.b[-2] if self.turned[1] else self.b[-1]
        bias = "nullptr"
        if len(self.inputs) > 2 and not self.spread:
            bias = f"tensor_{self.inputs[2]}{stack.offset(op, 'C')}"
        words = [
            f"tensor_{self.outputs[0]}{stack.offset(op, 'y')}",
            *("true" if turned else "false" for turned in reversed(self.turned)),
            *(one.text for one in (columns, rows, inner)),
            float_text(self.alpha),
            f"tensor_{self.inputs[1]}{stack.offset(op, 'B')}",
            f"tensor_{self.inputs[0]}{stack.offset(op, 'A')}",
            f"{float_text(self.beta)},{bias}",
        ]
        return f"{deep}{_HERE}Gemm_Call({', '.join(words)});\n"

    def _activation(self) -> str:
        if not self.relu:
            return ""
        made = f"tensor_{self.outputs[0]}"
        size = length_text(self.y)
        return f"{SP}//--- applying RELU to output\n{SP}{_HERE}Relu({made}, {made}, {size});\n"
