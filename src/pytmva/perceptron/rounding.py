"""``a * b + c`` of a few numbers at a time, rounded as the compiled library rounds it, quickly.

Back propagation updates every weight at every event, millions of times over, so the handful
of numbers of one layer have to be multiplied and added in a microsecond or two.
"""

from __future__ import annotations

from functools import cache
from typing import Any

import numpy as np
from pymaths import contraction

__all__ = ["MultiplyAdd"]

#: The numbers left free between the two factors, which NumPy's vector loop has to find apart.
APART = 8


class MultiplyAdd:
    """``out = a * b + c`` over ``count`` numbers, in memory of its own.

    Where the compiler fuses the two, the answer is the real part of ``(a - ci)(b + i)``:
    NumPy's loop for complex numbers is written with the processor's fused instructions. That
    is how NumPy is built and nothing it promises, so it is tried on sums that tell the
    difference before it is used, and otherwise :mod:`pymaths.contraction` works them out.
    """

    def __init__(self, count: int, trial: bool = False) -> None:
        # A loop over a single number is not the vector loop, so there are always two.
        held = max(count, 2)
        room = np.zeros(2 * held + APART, dtype=np.complex128)
        self.left, self.right = room[:held], room[held + APART :]
        self.right.imag[:] = 1.0
        self.a, self.minus_c = self.left.real[:count], self.left.imag[:count]
        self.b = self.right.real[:count]
        self.product = np.zeros(count)
        #: The way it is done on this machine: ``into(a, b, c, out)``.
        self.into = self.paired
        if not trial and not contraction.CONTRACTS:
            self.into = self.plain
        elif not trial and not _pairs_fuse(count):
            self.into = self.worked

    def plain(self, a: Any, b: Any, c: Any, out: Any) -> None:
        """The product rounded, and then the sum, as a processor without the instruction does."""
        np.multiply(a, b, self.product)
        np.add(self.product, c, out)

    def paired(self, a: Any, b: Any, c: Any, out: Any) -> None:
        self.a[:] = a
        self.b[:] = b
        np.negative(c, self.minus_c)
        np.multiply(self.left, self.right, self.left)
        out[:] = self.a

    def worked(self, a: Any, b: Any, c: Any, out: Any) -> None:
        out[:] = contraction.fma(*np.broadcast_arrays(a, b, c))


@cache
def _pairs_fuse(count: int) -> bool:
    """Whether the complex product of ``count`` numbers rounds once here: asked of products
    all but cancelled by what is added to them, where a second rounding would leave nothing."""
    steps = np.arange(1.0, count + 1.0)
    small = float(np.sqrt(np.finfo(np.float64).eps)) / count
    a, b = 1.0 + steps * small, 1.0 - 2.0 * steps * small
    found = np.zeros(count)
    MultiplyAdd(count, trial=True).into(a, b, -(a * b), found)
    return np.array_equal(found, contraction.fma(a, b, -(a * b)))
