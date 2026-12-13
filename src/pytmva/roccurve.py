"""A ROC curve over every output value, as ``TMVA::ROCCurve`` works it out.

No histogram is in it: the events are put in the order of their outputs, and
each of them is a point of the curve. Its area is summed a trapezium at a time
as the compiled loop sums it, which is why it is a running sum and not NumPy's.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pymaths.contraction import accumulate

from . import libcxxsort
from .pdf import spline1

__all__ = ["Curve"]

#: How many trapeziums ROOT's compiled loop adds at a time.
STRIDE = 8


class Curve:
    """Outputs, weights and which events are signal, in the order a threshold passes them."""

    def __init__(self, values: Any, signal: Any, weights: Any = None) -> None:
        self.values = np.asarray(values, dtype=np.float32)
        self.signal = np.asarray(signal, dtype=bool)
        given = np.ones(len(self.values)) if weights is None else weights
        self.weights = np.asarray(given, dtype=np.float32).astype(np.float64)

    @classmethod
    def ordered(cls, values: Any, signal: Any, weights: Any = None) -> Curve:
        """The curve of events in any order: ``std::sort`` puts them in that of their outputs."""
        made = cls(values, signal, weights)
        order = libcxxsort.order(made.values)
        made.values, made.signal = made.values[order], made.signal[order]
        made.weights = made.weights[order]
        return made

    def sensitivity(self) -> Any:
        """``ComputeSensitivity``: the share of the signal at or above each output."""
        passed = np.cumsum(np.where(self.signal, self.weights, 0.0)[::-1])[::-1]
        total = passed[0] if len(passed) else 0.0
        return np.concatenate(([1.0], _shares(passed, total), [0.0]))

    def specificity(self) -> Any:
        """``ComputeSpecificity``: the share of the background at or below each output."""
        stopped = np.cumsum(np.where(self.signal, 0.0, self.weights))
        total = stopped[-1] if len(stopped) else 0.0
        return np.concatenate(([0.0], _shares(stopped, total), [1.0]))

    def integral(self) -> float:
        """``GetROCIntegral``: the trapeziums under (1 - FNR, specificity).

        ROOT's loop is compiled to do eight steps at a time, which multiplies before it adds;
        only the steps left over are each a fused multiply-add, where the processor has one.
        """
        widths, heights = 0.5 * np.diff(1.0 - self.sensitivity()), self.specificity()
        sums = heights[:-1] + heights[1:]
        whole = len(widths) - len(widths) % STRIDE
        products = np.concatenate(([0.0], widths[:whole] * sums[:whole]))
        return accumulate(float(np.add.accumulate(products)[-1]), widths[whole:], sums[whole:])

    def eff_s_for_eff_b(self, level: float) -> float:
        """``GetEffSForEffB``: the signal efficiency where the background's is ``level``."""
        eff_b, eff_s = (1.0 - self.specificity())[::-1], self.sensitivity()[::-1]
        return float(spline1(eff_b, eff_s, np.array([level]))[0])


def _shares(sums: Any, total: float) -> Any:
    """Running sums as shares of the whole - none at all of a sample that weighs nothing."""
    return sums / total if total > np.finfo(np.float64).tiny else np.zeros_like(sums)
