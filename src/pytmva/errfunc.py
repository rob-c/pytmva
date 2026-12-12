"""``TMath::ErfInverse`` of whole arrays, by the steps ROOT takes to it.

ROOT inverts the error function by a secant search that stops once the function is within
``1e-14`` of what is asked. Far out in the tails the function is so flat that such an answer is
only good to seven digits, and a Gaussian transformation puts its outermost events just there:
where the search stops is then part of the number. So the search is made here as ROOT makes it,
on the rational functions of Cephes that ROOT has for ``erf`` and ``erfc``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pymaths.contraction import fmuladd

__all__ = ["erf", "erfc", "erf_inverse"]

#: ``erf``'s rational function inside one width, in the square of the argument.
T = (
    9.60497373987051638749e0,
    9.00260197203842689217e1,
    2.23200534594684319226e3,
    7.00332514112805075473e3,
    5.55923013010394962768e4,
)
U = (
    3.35617141647503099647e1,
    5.21357949780152679795e2,
    4.59432382970980127987e3,
    2.26290000613890934246e4,
    4.92673942608635921086e4,
)
#: ``erfc``'s from one to eight widths, and past them.
P = (
    2.46196981473530512524e-10,
    5.64189564831068821977e-1,
    7.46321056442269912687e0,
    4.86371970985681366614e1,
    1.96520832956077098242e2,
    5.26445194995477358631e2,
    9.34528527171957607540e2,
    1.02755188689515710272e3,
    5.57535335369399327526e2,
)
Q = (
    1.32281951154744992508e1,
    8.67072140885989742329e1,
    3.54937778887819891062e2,
    9.75708501743205489753e2,
    1.82390916687909736289e3,
    2.24633760818710981792e3,
    1.65666309194161350182e3,
    5.57535340817727675546e2,
)
R = (
    5.64189583547755073984e-1,
    1.27536670759978104416e0,
    5.01905042251180477414e0,
    6.16021097993053585195e0,
    7.40974269950448939160e0,
    2.97886665372100240670e0,
)
S = (
    2.26052863220117276590e0,
    9.39603524938001434673e0,
    1.20489539808096656605e1,
    1.70814450747565897222e1,
    9.60896809063285878198e0,
    3.36907645100081516050e0,
)
#: The square of the argument past which ``erfc`` is nothing: the logarithm of the largest double.
MAXLOG = 7.09782712893383996843e2
#: ``sqrt(pi)/2``, the inverse's slope at nought.
SLOPE = 0.8862269254527579
#: How close the search has to come, and how many steps it is given.
CLOSE, STEPS = 1e-14, 50


def _horner(total: Any, x: Any, coefficients: Any) -> Any:
    for coefficient in coefficients:
        total = fmuladd(total, x, np.full_like(x, coefficient))
    return total


def _ratio(x: Any, above: Any, below: Any, factor: Any) -> Any:
    """``factor * above(x) / below(x)``, the first coefficient below being an unwritten one."""
    top = _horner(np.full_like(x, above[0]), x, above[1:])
    return factor * top / _horner(x + below[0], x, below[1:])


def _inner(x: Any) -> Any:
    """``erf`` inside one width."""
    return _ratio(x * x, T, U, x)


def _outer(x: Any) -> Any:
    """``erfc`` past one width, on either side."""
    size = np.abs(x)
    found = np.zeros_like(x)
    for where, above, below in (
        (size < 8.0, P, Q),
        ((size >= 8.0) & (x * x <= MAXLOG), R, S),
    ):
        found[where] = _ratio(size[where], above, below, np.exp(-x[where] * x[where]))
    return np.where(x < 0, 2.0 - found, found)


def erf(x: Any) -> Any:
    """``ROOT::Math::erf`` of every element."""
    x = np.asarray(x, dtype=np.float64)
    inside = np.abs(x) <= 1.0
    found = np.empty_like(x)
    found[inside], found[~inside] = _inner(x[inside]), 1.0 - _outer(x[~inside])
    return found


def erfc(x: Any) -> Any:
    """``ROOT::Math::erfc`` of every element."""
    x = np.asarray(x, dtype=np.float64)
    inside = np.abs(x) < 1.0
    found = np.empty_like(x)
    found[inside], found[~inside] = 1.0 - _inner(x[inside]), _outer(x[~inside])
    return found


def erf_inverse(x: Any) -> Any:
    """``TMath::ErfInverse`` of every element, each of which is to be between -1 and 1."""
    x = np.asarray(x, dtype=np.float64)
    size = np.abs(x)
    found = SLOPE * size
    left = np.flatnonzero(size > CLOSE)
    last, step = erf(0.9 * found[left]), 0.1 * found[left]
    for _ in range(STEPS):
        now = 1.0 - erfc(found[left])
        short = size[left] - now
        going = np.abs(short) >= CLOSE
        left, short, now = left[going], short[going], now[going]
        if not len(left):
            break
        step = step[going] * (short / (now - last[going]))
        found[left] += step
        going = np.abs(step / found[left]) >= CLOSE
        left, step, last = left[going], step[going], now[going]
    return np.copysign(found, x)
