"""What a model knows of its tensors: those it is given, those it was trained to, and the rest."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pytmva.sofie.shapes import Dim, TensorType

__all__ = ["Initialized", "TensorInfo", "kind_of", "numbers_of"]

#: The NumPy type that holds each type of tensor a model can be given.
_KINDS = {
    TensorType.FLOAT: np.float32,
    TensorType.DOUBLE: np.float64,
    TensorType.INT64: np.int64,
    TensorType.INT32: np.int32,
    TensorType.BOOL: np.uint8,
    TensorType.UINT8: np.uint8,
}


def kind_of(kind: int) -> Any:
    """The NumPy type of a tensor type, where a model can be given one of it."""
    if kind not in _KINDS:
        raise RuntimeError(
            f"TMVA::SOFIE - a tensor of type {TensorType(kind).name} cannot be initialised: the "
            "types with values are float, double, int64_t, int32_t, uint8_t and bool"
        )
    return _KINDS[TensorType(kind)]


def numbers_of(kind: int, values: Any) -> np.ndarray[Any, Any]:
    """A tensor's values in a row, in its type, and the model's own."""
    return np.array(values, dtype=kind_of(kind)).ravel()


@dataclass(frozen=True)
class TensorInfo:
    """A tensor's type and shape, known or still to be named by the running model."""

    kind: TensorType
    shape: tuple[Dim, ...]


@dataclass
class Initialized:
    """A tensor whose values the model has: a weight, or a constant written into the code."""

    kind: TensorType
    shape: tuple[int, ...]
    data: np.ndarray[Any, Any] = field(repr=False)
    constant: bool = False
    #: Whether its values are used up while the model is made, so that nothing has to keep them.
    used_up: bool = False

    @property
    def weight(self) -> bool:
        """``IsWeightTensor``: whether it goes into the file of weights."""
        return not self.constant and not self.used_up
