"""``SVWorkingSet``: the sequential minimal optimisation that trains TMVA's support vector machine.

Two events at a time have their multipliers moved along the line their constraint leaves
them, until no pair breaks the optimality conditions by more than twice the tolerance. Which
pair is taken next depends on the errors kept so far, and those are ``Float_t`` sums whose last
bits decide ties; so the support vectors are TMVA's only when every sum is taken in its order
and its precision, which is what is done here.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pymaths import contraction

from .floats import fused
from .hooks import TRandom3
from .log import Logger

__all__ = ["WorkingSet"]

f32 = np.float32
#: ``2**29 + 1``: a double times it parts into the 24 bits a float keeps, and the rest.
_PART = 536870913.0
#: Where the bounds start when every event's error is looked through for them.
_FAR = f32(1e30)
#: Two, as a float: a number of Python's would make a double of what it multiplies.
_TWO = f32(2)
#: The least relative change of a classifier's multiplier that counts as one.
_EPSILON = f32(1e-8)
#: How many events' errors are summed at a time, at most, and from how many on as arrays.
_MOST, _ARRAY = 512, 24


def _sum_one(products: Any) -> float:
    """A ``Float_t`` sum of products taken one after another, each step rounded to a float.

    The rounding is Veltkamp's splitting of the double sum, many times faster than a call.
    """
    total = 0.0
    for product in products:
        step = total + product
        scaled = step * _PART
        total = scaled - (scaled - step)
    return total


def _sums(factors: Any, rows: Any) -> Any:
    """``total += factor * row[k]`` over the events, in floats, for each column of ``rows``.

    A product of two floats is exact in a double, so adding it there and rounding the sum to a
    float is the fused step; where the compiler does not fuse, the product is rounded first.
    """
    products = factors.astype(np.float64)[:, None] * rows
    if not contraction.CONTRACTS:
        products = products.astype(f32).astype(np.float64)
    if rows.shape[1] < _ARRAY:
        return np.array([_sum_one(column) for column in products.T.tolist()], dtype=f32)
    total = np.zeros(rows.shape[1])
    for product in products:
        total = (total + product).astype(f32).astype(np.float64)
    return total.astype(f32)


class WorkingSet:
    """The events of a classification being trained on, their multipliers and their errors.

    ``kernel`` is every pair's, ``flags`` are -1 for the signal and 1 for the background, and
    ``costs`` the most each event's multiplier may be.
    """

    def __init__(self, kernel: Any, flags: Any, costs: Any, tolerance: float) -> None:
        self.kernel = np.asarray(kernel, dtype=f32)
        self.flags = np.asarray(flags, dtype=f32)
        self.costs = np.asarray(costs, dtype=f32)
        self.tolerance = f32(tolerance)
        self.size = len(self.flags)
        self.alpha, self.errors = np.zeros(self.size, f32), np.zeros(self.size, f32)
        #: 0 for an event whose multiplier is free, else which side of the bounds it is on.
        self.index = self.flags.copy()
        #: The errors summed since a multiplier last changed, from which event on.
        self.ahead, self.begin, self.width = self.errors[:0], 0, 1
        self._first_pair()

    def _first_pair(self) -> None:
        """A signal and a background event drawn at random, which the first steps start from."""
        self.b_low, self.b_up = f32(1.0), f32(-1.0)
        draw = TRandom3()
        chosen = draw.integer(self.size)
        while self.flags[chosen] != -1:
            chosen = draw.integer(self.size)
        self.low = chosen
        while self.flags[chosen] != 1:
            chosen = draw.integer(self.size)
        self.up = chosen

    @property
    def support(self) -> Any:
        """``GetSupportVectors``: the events with a multiplier."""
        return np.flatnonzero(self.alpha)

    @property
    def bias(self) -> float:
        """``GetBpar``: half way between the bounds."""
        return float(f32(0.5 * float(self.b_low + self.b_up)))

    def solve(self, most: int, log: Logger) -> None:
        """``Train``: rounds of every event, and of the free ones alone until they are settled."""
        changed, everyone = 0, True
        before, same, rounds = 0, 0, 0
        while changed > 0 or everyone:
            changed = self._all() if everyone else self._free()
            everyone = not everyone and (changed < 10 or same > 3)
            same = same + 1 if changed == before else 0
            before = changed
            rounds += 1
            if rounds >= most:
                log.warning(
                    "Max number of iterations exceeded. "
                    "Training may not be completed. Try use less Cost parameter"
                )
                break

    def _all(self) -> int:
        return sum(self.examine(j) for j in range(self.size))

    def _free(self) -> int:
        """The events with a multiplier examined, until the bounds are as near as they need be."""
        changed = 0
        for j in range(self.size):
            if self.alpha[j] > 0:
                changed += self.examine(j)
                if self.b_up > self.b_low - _TWO * self.tolerance:
                    return 0
        return changed

    def _summed(self, j: int) -> Any:
        """What the other events' multipliers make of event ``j``.

        The next events will be asked for too, and theirs hold until a multiplier changes; so
        ever more are summed at once as long as none does.
        """
        if not self.begin <= j < self.begin + len(self.ahead):
            stop = min(j + self.width, self.size)
            factors = self.alpha * self.flags
            active = np.flatnonzero(factors)
            self.ahead = _sums(factors[active], self.kernel[active, j:stop])
            self.begin, self.width = j, min(2 * self.width, _MOST)
        return self.ahead[j - self.begin]

    def examine(self, j: int) -> bool:
        """``ExamineExample``: step with event ``j`` if it breaks the conditions."""
        side = self.index[j]
        if side == 0:
            error = self.errors[j]
        else:
            error = self.errors[j] = self._summed(j) - self.flags[j]
            if side == 1 and error < self.b_up:
                self.b_up, self.up = error, j
            elif side == -1 and error > self.b_low:
                self.b_low, self.low = error, j
        other = self._partner(side, self.b_low - error, error - self.b_up)
        return other is not None and self.step(other, j)

    def _partner(self, side: Any, below: Any, above: Any) -> int | None:
        """The event to step with: the one the conditions are broken by the most against."""
        room = _TWO * self.tolerance
        under, over = side >= 0 and below > room, side <= 0 and above > room
        if not (under or over):
            return None
        if side == 0:
            return self.low if below > above else self.up
        return self.up if over else self.low

    def _limits(self, i: int, j: int) -> tuple[Any, Any]:
        """The ends of the line the second multiplier may move on."""
        cost_i, cost_j = self.costs[i], self.costs[j]
        if self.flags[i] == self.flags[j]:
            gamma = self.alpha[i] + self.alpha[j]
            low = f32(0) if gamma < cost_i else gamma - cost_i
            return low, gamma if gamma < cost_j else cost_j
        gamma = self.alpha[i] - self.alpha[j]
        if gamma > 0:
            return f32(0), cost_i - gamma if gamma >= cost_i - cost_j else cost_j
        return -gamma, cost_j if cost_i - cost_j >= gamma else cost_i - gamma

    def _moved(self, i: int, j: int, kernels: tuple[Any, Any, Any]) -> Any:
        """Where the second multiplier goes: the optimum on its line, or the better end."""
        low, high = self._limits(i, j)
        if low == high:
            return self.alpha[j]
        eta = _TWO * kernels[1] - kernels[0] - kernels[2]
        slope = self.flags[j] * (self.errors[j] - self.errors[i])
        if eta < 0:
            best = self.alpha[j] + slope / eta
            return low if best < low else min(best, high)
        half, linear = eta / _TWO, -slope - eta * self.alpha[j]
        at_low = fused(half * low, low, linear * low)
        at_high = fused(half * high, high, linear * high)
        if at_low > at_high + _EPSILON:
            return low
        return high if at_low < at_high - _EPSILON else self.alpha[j]

    def step(self, i: int, j: int) -> bool:
        """``TakeStep``: the two multipliers moved together, and every free event's error."""
        if i == j:
            return False
        kernels = self.kernel[i, i], self.kernel[i, j], self.kernel[j, j]
        old_i, old_j = self.alpha[i], self.alpha[j]
        new_j = self._moved(i, j, kernels)
        if abs(new_j - old_j) < _EPSILON * (new_j + old_j + _EPSILON):
            return False
        new_i, new_j = self._balanced(i, j, new_j)
        shift_i = self.flags[i] * (new_i - old_i)
        shift_j = self.flags[j] * (new_j - old_j)
        error_i, error_j = self.errors[i], self.errors[j]
        self._shift(i, j, shift_i, shift_j)
        self.alpha[i], self.alpha[j] = new_i, new_j
        self._place(i)
        self._place(j)
        self.errors[i] = fused(shift_j, kernels[1], fused(shift_i, kernels[0], error_i))
        self.errors[j] = fused(shift_j, kernels[2], fused(shift_i, kernels[1], error_j))
        self._bounds(i, j)
        # No error summed before holds any longer.
        self.ahead, self.width = self.ahead[:0], 1
        return True

    def _balanced(self, i: int, j: int, new_j: Any) -> tuple[Any, Any]:
        """The first multiplier that keeps the constraint, both put back inside the bounds."""
        sign = self.flags[i] * self.flags[j]
        new_i = self.alpha[i] - sign * (new_j - self.alpha[j])
        if new_i < 0:
            return f32(0), new_j + sign * new_i
        if new_i > self.costs[i]:
            return self.costs[i], new_j + sign * (new_i - self.costs[i])
        return new_i, new_j

    def _shift(self, i: int, j: int, shift_i: Any, shift_j: Any) -> None:
        """The free events' errors, moved by what the two multipliers moved."""
        at = np.flatnonzero(self.index == 0)
        self.errors[at] += fused(shift_i, self.kernel[i, at], shift_j * self.kernel[j, at])

    def _place(self, i: int) -> None:
        """``SetIndex``: whether an event is free, and on which side if not."""
        if 0 < self.alpha[i] < self.costs[i]:
            self.index[i] = 0
        elif self.alpha[i] == 0:
            self.index[i] = self.flags[i]
        elif self.alpha[i] == self.costs[i]:
            self.index[i] = -self.flags[i]

    def _bounds(self, i: int, j: int) -> None:
        """The largest and the smallest error of the free events, and of the two just moved."""
        self.b_low, self.b_up = -_FAR, _FAR
        free = np.flatnonzero(self.index == 0)
        if len(free):
            errors = self.errors[free]
            self.low, self.up = int(free[np.argmax(errors)]), int(free[np.argmin(errors)])
            self.b_low, self.b_up = self.errors[self.low], self.errors[self.up]
        error_i, error_j = self.errors[i], self.errors[j]
        larger = max(error_i, error_j)
        if self.b_low < larger:
            self.low = i if error_i > self.b_low else j
            self.b_low = self.errors[self.low]
        if self.b_up > larger:
            self.up = i if error_i < self.b_low else j
            self.b_up = self.errors[self.up]
