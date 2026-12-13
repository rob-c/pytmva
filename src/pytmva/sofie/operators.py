"""What a network does between its inputs and its outputs, each thing writing its own C++.

An operator is made with the names of the tensors it reads and makes; ``initialize`` works out
the shape of what it makes once the model knows what it reads, and ``code`` writes the loop or
the BLAS call that does it. The text is ROOT's to the blank, since a tutorial prints it and
another program may be compiled from it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from pytmva.hooks import unsupported
from pytmva.sofie.shapes import (
    TensorType,
    clean_name,
    described,
    length_text,
    type_name,
)

if TYPE_CHECKING:
    from pytmva.sofie.model import Model
    from pytmva.sofie.shapes import Dim

__all__ = ["SP", "ElementWise", "Operator", "Relu", "Sigmoid", "Softmax", "Tanh"]

#: How far SOFIE indents.
SP = "   "


class Operator(ABC):
    """``SOFIE::ROperator``: one step of a network."""

    #: The C++ class, as ``typeid`` names it.
    mangled = "N4TMVA12Experimental5SOFIE9ROperatorE"
    #: The BLAS functions and the standard headers its code needs.
    routines: tuple[str, ...] = ()
    headers: tuple[str, ...] = ()

    def __init__(self, inputs: tuple[str, ...], outputs: tuple[str, ...]) -> None:
        self.inputs = tuple(clean_name(name) for name in inputs)
        self.outputs = tuple(clean_name(name) for name in outputs)
        #: Whether what it makes is known already, so that there is nothing to do at run time.
        self.constant = False

    @abstractmethod
    def initialize(self, model: Model) -> None:
        """Work out what the operator makes, and tell the model."""

    @abstractmethod
    def code(self, name: str) -> str:
        """The C++ that does it, named by its place among the operators."""

    def _named(self) -> str:
        """The operator's name in what it refuses."""
        return self.mangled.partition("ROperator_")[2].rstrip("IfE")


class ElementWise(Operator):
    """An operator that makes a tensor of the shape of the one it reads."""

    def __init__(self, read: str, made: str) -> None:
        super().__init__((read,), (made,))
        self.shape: list[Dim] = []

    def initialize(self, model: Model) -> None:
        (read,), (made,) = self.inputs, self.outputs
        if not model.has(read):
            raise RuntimeError(
                f"TMVA SOFIE {self._named()} Op Input Tensor {read} is not found in model"
            )
        self.shape = model.dims(read)
        self.kind = model.kind(read)
        model.add_intermediate(made, self.kind, self.shape)

    def code(self, name: str) -> str:
        if not self.shape:
            raise RuntimeError(
                f"TMVA SOFIE Operator {self._named()} called to Generate without being "
                "initialized first"
            )
        return self._body(name, f"tensor_{self.inputs[0]}", f"tensor_{self.outputs[0]}")

    def _loop(self, done: str) -> str:
        """One line of C++ for every number of the tensor."""
        return (
            f"{SP}for (int id = 0; id < {length_text(self.shape)} ; id++){{\n"
            f"{SP}{SP}{done};\n{SP}}}\n"
        )

    @abstractmethod
    def _body(self, name: str, read: str, made: str) -> str:
        """The loop over the numbers of the tensor."""


class Relu(ElementWise):
    """``ROperator_Relu``: what is positive, and zero for the rest."""

    mangled = "N4TMVA12Experimental5SOFIE14ROperator_ReluIfEE"

    def initialize(self, model: Model) -> None:
        super().initialize(model)
        model.say(f"Relu : {self.inputs[0]} -> {self.outputs[0]} {described(self.shape)}")

    def _body(self, name: str, read: str, made: str) -> str:
        return "\n//------ RELU\n" + self._loop(f"{made}[id] = (({read}[id] > 0 )? {read}[id] : 0)")


class Sigmoid(ElementWise):
    """``ROperator_Sigmoid``: the logistic function."""

    mangled = "N4TMVA12Experimental5SOFIE17ROperator_SigmoidIfEE"
    headers = ("cmath",)

    def _body(self, name: str, read: str, made: str) -> str:
        return f"\n//------ Sigmoid -- {name}\n" + self._loop(
            f"{made}[id] = 1 / (1 + std::exp( - {read}[id]))"
        )


class Tanh(ElementWise):
    """``ROperator_Tanh``: the hyperbolic tangent."""

    mangled = "N4TMVA12Experimental5SOFIE14ROperator_TanhIfEE"
    headers = ("cmath",)

    def _body(self, name: str, read: str, made: str) -> str:
        return "\n//------ TANH\n" + self._loop(f"{made}[id] = std::tanh({read}[id])")


class Softmax(ElementWise):
    """``ROperator_Softmax``: exponentials along an axis, shared out so that they add up to one.

    The largest is subtracted first, so that no exponential is larger than one.
    """

    mangled = "N4TMVA12Experimental5SOFIE17ROperator_SoftmaxE"
    headers = ("cmath",)

    def __init__(self, axis: int, read: str, made: str, logarithm: bool = False) -> None:
        super().__init__(read, made)
        self.axis = axis
        self.logarithm = logarithm

    def initialize(self, model: Model) -> None:
        super().initialize(model)
        model.say(f"Softmax -> {self.outputs[0]} {described(self.shape)}")

    def _body(self, name: str, read: str, made: str) -> str:
        axis = self.axis + len(self.shape) if self.axis < 0 else self.axis
        if axis != len(self.shape) - 1:
            raise unsupported(
                "SOFIE's Softmax is written along a tensor's last axis only: move the axis "
                f"{axis} of {described(self.shape)} there with a Transpose first"
            )
        size, whole = self.shape[axis].text, length_text(self.shape)
        if whole.isdigit() and size.isdigit():
            rows = str(int(whole) // int(size))
        else:
            rows = f"({whole}) / ({size})"
        title = f"\n{SP}//------ SOFTMAX - {len(self.shape)}  {whole}  {axis}\n"
        return title + self._rows(rows, size, read, made)

    def _rows(self, rows: str, size: str, read: str, made: str) -> str:
        kind = type_name(self.kind)
        along = f"for (int j = 0; j < {size}; ++j) {{"
        shared = [f"{SP}y_ptr[j] *= inv_sum;"]
        if self.logarithm:
            shared.append(f"{SP}y_ptr[j] = std::log(y_ptr[j]);")
        inside = [
            f"size_t offset = i * {size};",
            f"{kind} const * x_ptr = &{read}[offset];",
            f"{kind} * y_ptr = &{made}[offset];",
            f"{kind} vmax = x_ptr[0];",
            f"for (int j = 1; j < {size}; ++j) {{",
            f"{SP}if (x_ptr[j] > vmax) vmax = x_ptr[j];",
            "}",
            f"{kind} sum = 0.0;",
            along,
            f"{SP}y_ptr[j] = std::exp(x_ptr[j] - vmax);",
            f"{SP}sum += y_ptr[j];",
            "}",
            f"{kind} inv_sum = 1.0f / sum;",
            along,
            *shared,
            "}",
        ]
        lines = "".join(f"{SP}{SP}{line}\n" for line in inside)
        return f"{SP}for (int i = 0; i < {rows}; ++i) {{\n{lines}{SP}}}\n"


def check_float(kind: int, what: str) -> None:
    """Refuse an operator on anything but single-precision numbers, as ROOT's parsers do."""
    if kind != TensorType.FLOAT:
        raise RuntimeError(
            f"TMVA::SOFIE - Unsupported - Operator {what} does not yet support input type "
            f"{int(kind)}"
        )
