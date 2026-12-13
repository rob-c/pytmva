"""Tensor types and shapes as SOFIE writes them: in C++ names, and in strings that may hold a
name where a dimension is only known when the model runs."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import IntEnum
from math import prod
from typing import Any

import numpy as np

__all__ = [
    "UNKNOWN", "Dim", "TensorType", "as_dims", "as_integers", "broadcast", "clean_name",
    "described", "float_text", "length", "length_text", "type_of_name", "type_name", "type_size",
    "values_text",
]  # fmt: skip

#: The number an expression has for a dimension: ROOT's ``size_t(-1)``, which it prints as -1.
UNKNOWN = -1


class TensorType(IntEnum):
    """``SOFIE::ETensorType``, numbered as ONNX numbers its element types."""

    UNDEFINED = 0
    FLOAT = 1
    UINT8 = 2
    INT8 = 3
    UINT16 = 4
    INT16 = 5
    INT32 = 6
    INT64 = 7
    STRING = 8
    BOOL = 9
    FLOAT16 = 10
    DOUBLE = 11
    UINT32 = 12
    UINT64 = 13
    COMPLEX64 = 14
    COMPLEX28 = 15
    BFLOAT16 = 16


#: Each type's C++ name and size in bytes. A Boolean is kept as a byte, so it is named as one.
_TYPES = {
    TensorType.FLOAT: ("float", 4), TensorType.DOUBLE: ("double", 8),
    TensorType.INT8: ("int8_t", 1), TensorType.INT16: ("int16_t", 2),
    TensorType.INT32: ("int32_t", 4), TensorType.INT64: ("int64_t", 8),
    TensorType.UINT8: ("uint8_t", 1), TensorType.UINT16: ("uint16_t", 2),
    TensorType.UINT32: ("uint32_t", 4), TensorType.UINT64: ("uint64_t", 8),
    TensorType.BOOL: ("uint8_t", 1),
}  # fmt: skip

#: ``ConvertStringToType``: the names a Python package has for a type, and C++'s.
_NAMED = {
    "float32": TensorType.FLOAT, "float": TensorType.FLOAT, "Float": TensorType.FLOAT,
    "int64": TensorType.INT64, "int64_t": TensorType.INT64,
    "int32": TensorType.INT32, "int32_t": TensorType.INT32,
    "double": TensorType.DOUBLE, "float64": TensorType.DOUBLE,
    "bool": TensorType.BOOL, "uint8_t": TensorType.BOOL,
}  # fmt: skip


def type_name(kind: int) -> str:
    """``ConvertTypeToString``: the type in C++."""
    found = _TYPES.get(TensorType(kind))
    return found[0] if found else f"other_{int(kind)}"


def type_of_name(name: str) -> TensorType:
    """``ConvertStringToType``: the type a name stands for, undefined where it stands for none."""
    return _NAMED.get(name, TensorType.UNDEFINED)


def type_size(kind: int) -> int:
    """How many bytes one number of a type takes."""
    return _TYPES[TensorType(kind)][1] if kind in _TYPES else 0


@dataclass(frozen=True, eq=False)
class Dim:
    """One dimension: a number, or the name or formula it has until the model is run."""

    dim: int = 0
    param: str = ""

    def __eq__(self, other: object) -> bool:
        """Two names are compared as names; a number and a name by the name's default."""
        if not isinstance(other, Dim):
            return NotImplemented
        if self.param and other.param:
            return self.param == other.param
        return self.dim == other.dim

    @classmethod
    def named(cls, name: str, default: int = 0) -> Dim:
        """The dimension a name stands for, a name that is a number being that number."""
        return cls(int(name)) if re.fullmatch(r"-?\d+", name) else cls(default, name)

    @property
    def text(self) -> str:
        """``GetVal``: how the generated code writes it."""
        return self.param or str(self.dim)


def as_dims(shape: Iterable[Any]) -> list[Dim]:
    """A shape of numbers, of names or of :class:`Dim` as one of :class:`Dim`."""
    return [
        one if isinstance(one, Dim) else Dim.named(one) if isinstance(one, str) else Dim(int(one))
        for one in shape
    ]


def as_integers(shape: Sequence[Dim]) -> list[int] | None:
    """A shape's numbers, or None where a dimension is not known yet."""
    return None if any(one.param for one in shape) else [one.dim for one in shape]


def length(shape: Iterable[int]) -> int:
    """How many numbers a tensor of a shape holds; one of no dimensions is a single number."""
    return prod(shape)


def length_text(shape: Sequence[Dim]) -> str:
    """``ConvertDimShapeToLength``: that count in C++, the names first and then the numbers."""
    names = [one.param for one in shape if one.param]
    numbers = [one.dim for one in shape if not one.param]
    whole = prod(numbers)
    if not names:
        return str(whole)
    return " * ".join([*names, *([str(whole)] if numbers and whole > 1 else [])])


def described(shape: Iterable[Dim | int]) -> str:
    """``ConvertShapeToString``: a shape in braces."""
    return f"{{ {' , '.join(one.text for one in as_dims(shape))} }}"


def _stretched(a: Dim, b: Dim) -> tuple[int, Dim]:
    """One dimension two tensors share, and which of them is stretched to it: B, A, or unknown.

    The flag has a bit for each, and a third where only the running model can tell.
    """
    if a == b:
        return 0, a
    if b.text == "1":
        return 1, a
    if a.text == "1":
        return 2, b
    if a.param and b.param:
        return 4, Dim(UNKNOWN, f"std::max({a.text},{b.text})")
    if a.param or b.param:
        return (6, b) if a.param else (5, a)
    raise ValueError


def broadcast(one: Sequence[Dim], other: Sequence[Dim]) -> tuple[int, list[Dim]]:
    """``MultidirectionalBroadcastShape``: the shape two tensors are stretched to, and which is."""
    size = max(len(one), len(other))
    a, b = ([Dim(1)] * (size - len(shape)) + list(shape) for shape in (one, other))
    try:
        found = [_stretched(left, right) for left, right in zip(a, b, strict=True)]
    except ValueError:
        raise RuntimeError(
            "TMVA::SOFIE - Error multidirectional broadcasting tensors of shape "
            f"{described(a)} and {described(b)} to a common shape."
        ) from None
    flag = 0
    for which, _ in found:
        flag |= which
    return flag, [dim for _, dim in found]


def clean_name(name: str) -> str:
    """``UTILITY::Clean_name``: a tensor's name made one C++ can have."""
    return re.sub(r"[^A-Za-z0-9_]", "", name.replace("-", "_"))


def float_text(value: Any) -> str:
    """A single-precision number in the nine digits that give it back."""
    return f"{float(np.float32(value)):.9g}"


def values_text(values: np.ndarray[Any, Any]) -> str:
    """``ConvertValuesToString``: every number in braces."""
    show = float_text if values.dtype.kind == "f" else lambda one: str(int(one))
    return f"{{ {', '.join(show(one) for one in values.ravel())}}}"
