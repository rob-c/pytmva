"""What the generated code calls while it runs: BLAS and the loops, on arrays in place.

SOFIE's header ``SOFIE_common.hxx`` has these for the compiled code. A pointer to numbers is a
view of them here, so each function writes into the array it is given.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from math import prod
from typing import Any, Protocol

import numpy as np

__all__ = [
    "Functor", "MemoryPlan", "SingleDim", "TensorDims", "TensorLife", "copy", "fill",
    "gemm_call", "make_dims", "organize_memory", "read_tensor", "relu",
]  # fmt: skip


class _Reading(Protocol):
    """A stream that ``>>`` reads from."""

    def extract(self, ctype: str) -> Any: ...

    def fail(self) -> bool: ...


def gemm_call(
    output: Any, trans_a: bool, trans_b: bool, m: int, n: int, k: int, alpha: float,
    a: Any, b: Any, beta: float, c: Any = None,
) -> None:  # fmt: skip
    """``Gemm_Call``: ``alpha * A * B + beta * C``, the matrices kept by columns as BLAS does.

    An array of rows is the turned matrix, so the answer's rows are those of ``B' * A'``.
    """
    size = int(m) * int(n)
    if c is not None:
        output[:size] = c[:size]
    count = int(m) * int(k)
    left = a[:count].reshape(m, k).T if trans_a else a[:count].reshape(k, m)
    count = int(n) * int(k)
    right = b[:count].reshape(k, n).T if trans_b else b[:count].reshape(n, k)
    made = np.float32(alpha) * (right @ left)
    target = output[:size].reshape(n, m)
    target[:] = made + np.float32(beta) * target if beta else made


def fill(output: Any, value: float, size: int) -> None:
    """``Fill``: one value everywhere."""
    output[:size] = value


def copy(output: Any, given: Any, size: int) -> None:
    """``Copy``: ``size`` numbers from one place to another."""
    output[:size] = given[:size]


def relu(output: Any, given: Any, size: int) -> None:
    """``Relu``: what is not above zero, or is no number, is zero."""
    values = given[:size]
    output[:size] = np.where(values > 0, values, np.float32(0))


def read_tensor(stream: _Reading, target: Any, name: str, size: int) -> None:
    """``ReadTensorFromStream``: a tensor's name, its size and its numbers, into its place."""
    found, count = stream.extract("std::string"), int(stream.extract("size_t"))
    if found != name:
        raise RuntimeError(
            "TMVA-SOFIE failed to read the correct tensor name; expected name is "
            f"{name} , read {found}"
        )
    if count != size:
        raise RuntimeError(
            "TMVA-SOFIE failed to read the correct tensor size; expected size is "
            f"{size} , read {count}"
        )
    words = [stream.extract("std::string") for _ in range(count)]
    if stream.fail():
        raise RuntimeError(f"TMVA-SOFIE failed to read the values for tensor {name}")
    target[:count] = np.array([float(one) for one in words], dtype=np.float32)


@dataclass
class TensorLife:
    """``TensorLifeInfo``: the operators a tensor lives from and to, and its size in bytes."""

    begin: int = 0
    end: int = 0
    size: int = 0


@dataclass
class MemoryPlan:
    """``MemoryResult``: how many bytes tensors share, and where in them each begins."""

    total_bytes: int = 0
    offsets: list[int] = field(default_factory=list)


def organize_memory(lives: Iterable[TensorLife]) -> MemoryPlan:
    """``OrganizeMemory``: a place for each tensor that no other has while it lives.

    A tensor goes to the smallest free run that can hold it, the first of them if several are as
    small, and to the end of the block if none can.
    """
    lives = list(lives)
    if any(one.end <= one.begin for one in lives):
        raise RuntimeError("Each tensor must have end > begin.")
    plan = MemoryPlan(0, [0] * len(lives))
    free: dict[int, int] = {}
    ends = [(one.end, 0, at) for at, one in enumerate(lives)]
    for _, starting, at in sorted(ends + [(one.begin, 1, at) for at, one in enumerate(lives)]):
        if starting:
            plan.offsets[at] = _taken(plan, free, int(lives[at].size))
        else:
            free[plan.offsets[at]] = int(lives[at].size)
            _join(free)
    return plan


def _taken(plan: MemoryPlan, free: dict[int, int], need: int) -> int:
    fitting = [(size, at) for at, size in free.items() if size >= need]
    if not fitting:
        plan.total_bytes += need
        return plan.total_bytes - need
    size, at = min(fitting)
    del free[at]
    if size > need:
        free[at + need] = size - need
    return at


def _join(free: dict[int, int]) -> None:
    """Make one of the free runs that touch."""
    last = None
    for at in sorted(free):
        if last is not None and last + free[last] == at:
            free[last] += free.pop(at)
        else:
            last = at


class SingleDim:
    """``SingleDim``: one dimension of an input, a size or the name of one."""

    def __init__(self, given: int | str) -> None:
        self.name = given if isinstance(given, str) else ""
        self.dim = 0 if isinstance(given, str) else int(given)


@dataclass
class TensorDims:
    """``TensorDims``: an input's shape."""

    data: Sequence[SingleDim] = field(default_factory=list)
    size: int = 0

    def total_size(self) -> int:
        """How many numbers the input has."""
        return prod(one.dim for one in self.data[: self.size])


def make_dims(given: Sequence[SingleDim]) -> TensorDims:
    """``makeDims``: a shape of its dimensions."""
    return TensorDims(list(given), len(given))


class Functor:
    """``SofieFunctor``: a session a slot, called with the numbers of one entry.

    It is what a data frame can call: the slot, then one argument an input, and the model's
    first answer comes back.
    """

    def __init__(self, count: int, session: Any, slots: int = 0, weights: str = "") -> None:
        self.count = int(count)
        given = (str(weights),) if weights else ()
        self.sessions = [session(*given) for _ in range(max(int(slots), 1))]
        self.held = [np.zeros(self.count, dtype=np.float32) for _ in self.sessions]

    def batched(self, slot: int, *columns: Any) -> Any:
        """A frame's batch of entries: the answer of each, in a column."""
        rows = zip(*(np.asarray(one).tolist() for one in columns), strict=True)
        return np.array([self(slot, *row) for row in rows], dtype=np.float64)

    def __call__(self, slot: int, *values: float) -> float:
        if len(values) != self.count:
            raise TypeError(
                f"a SofieFunctor of {self.count} inputs was called with {len(values)} of them"
            )
        held = self.held[slot]
        held[:] = values
        return float(self.sessions[slot].infer(held)[0])
