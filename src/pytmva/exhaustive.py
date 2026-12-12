"""``TrainNodeFull``: a node cut between any two of its events, as ``nCuts=-1`` asks for."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from .libcxxsort import order

__all__ = ["best_between"]

#: ``fPMin``: how far apart two values must be, for their size, to be cut between.
_APART = 1.0e-6


def best_between(
    values: Any, signal: Any, weights: Any, use: Any, least: float, gain: Callable[..., Any]
) -> tuple[float, int, float, int]:
    """The gain, the variable, the cut and the kind of the cut that parts the events best.

    ``gain`` is the separation gain of a part's signal and background, given the node's. The
    events are sorted by one variable after another, each time as the last left them, and the
    event just past a cut is counted to the part before it, which is how TMVA counts it.
    """
    best = (-1.0, -1, 0.0, 0)
    now = np.arange(len(weights))
    counts = np.arange(1, len(now))
    roomy = (counts >= least) & (len(now) - counts >= least)
    for variable in np.flatnonzero(use):
        now = now[order(values[now, variable])]
        ordered = values[now, variable].astype(np.float64)
        s = np.add.accumulate(np.where(signal[now], weights[now], 0.0))
        b = np.add.accumulate(np.where(signal[now], 0.0, weights[now]))
        step, size = np.diff(ordered), np.abs(ordered[1:] + ordered[:-1])
        allowed = roomy & (np.abs(step / (0.5 * size + 1)) > _APART)
        found = np.where(allowed, gain(s[1:], b[1:], s[-1], b[-1]), -1.0)
        at = int(np.argmax(np.nan_to_num(found, nan=-1.0)))
        if found[at] > best[0]:
            kind = int(s[at + 1] / s[-1] > b[at + 1] / b[-1])
            best = (float(found[at]), int(variable), float(ordered[at + 1] - 0.5 * step[at]), kind)
    return best
