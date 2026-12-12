"""``Float_t`` arithmetic, rounded where the compiled library rounds it."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
from pymaths import contraction

__all__ = ["dot", "fused"]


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
