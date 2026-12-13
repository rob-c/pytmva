"""``Float_t`` arithmetic, rounded where the compiled library rounds it."""

from __future__ import annotations

import ctypes
import ctypes.util
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
from pymaths import contraction

__all__ = ["class_shares", "dot", "expf", "fused"]


def _c_expf() -> Callable[[float], float]:
    """The C library's ``exp`` of a ``float``, which C++ takes when it is given one, or the
    ``double``'s rounded, where no C library is found."""
    try:
        found = ctypes.CDLL(ctypes.util.find_library("m") or None).expf
    except (OSError, AttributeError):
        return lambda x: float(np.float32(np.exp(np.float64(x))))
    found.restype, found.argtypes = ctypes.c_float, [ctypes.c_float]
    return found


_EXPF = np.frompyfunc(_c_expf(), 1, 1)


def expf(x: Any) -> Any:
    """``std::exp`` of each ``float``, in doubles."""
    return np.asarray(_EXPF(np.asarray(x, dtype=np.float32)), dtype=np.float64)


def class_shares(outputs: Any, single: bool = False) -> Any:
    """``GetMulticlassValues`` of a method whose outputs are floats: a row of them for each event
    made into chances, each the share its exponential has, from the differences of the outputs.

    The exponentials are summed in a ``Double_t`` or, for a foam, in a ``Float_t``: ``single``.
    """
    kind = np.float32 if single else np.float64
    rows = np.asarray(outputs, dtype=np.float32)
    found = []
    for index, mine in enumerate(rows.T):
        total = np.zeros(len(rows), dtype=kind)
        for other, theirs in enumerate(rows.T):
            if other != index:
                total = (total + expf(theirs - mine)).astype(kind)
        found.append(1.0 / (1.0 + total.astype(np.float64)))
    return np.stack(found, axis=1)


def fused(a: Any, b: Any, c: Any) -> Any:
    """``a * b + c`` of floats as the compiler has it: rounded once where it fuses the two."""
    if not contraction.CONTRACTS:
        return a * b + c
    if np.ndim(a) or np.ndim(b) or np.ndim(c):
        return contraction.fmaf(a, b, c).astype(np.float32)
    return np.float32(contraction.fmaf(float(a), float(b), float(c)))


def dot(start: Any, pairs: Iterable[tuple[Any, Any]]) -> Any:
    """``for (i) start += a[i] * b[i];`` of floats, as clang compiles a loop it can vectorise.

    Whole fours of the products are worked out together, each rounded, and then added one after
    another; only what is left over is multiplied and added in one fused step.
    """
    terms = list(pairs)
    whole = len(terms) // 4 * 4
    for at, (a, b) in enumerate(terms):
        start = start + a * b if at < whole else fused(a, b, start)
    return start
