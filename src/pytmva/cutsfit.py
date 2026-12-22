"""The rectangular cut optimisation of ``MethodCuts``: the efficiencies of a box, and its fitters.

Each variable's cut is a lower edge and a width - with ``FMax`` only the
lower edge is fitted, the width reaching past the top; with ``FMin`` only
the width, the edge fixed at the bottom - and a box's signal and background
efficiencies are the weighted fractions of the training events inside it
(``lower < x <= upper`` in every variable, as ``BinarySearchTree::InVolume``
has it), in TMVA's single precision. Every box tried is kept if it has the
least background efficiency yet seen in its bin of signal efficiency: that
table of 100 bins is what the method is. The Monte Carlo fitter draws its
boxes from ``TRandom3(Seed)`` exactly as TMVA's ``MCFitter`` does, and here
evaluates them a batch at a time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pymaths.contraction import fmuladd

from .genetic import Interval
from .hooks import TRandom3

__all__ = ["CutTable", "Sample", "draw_mc"]

#: ``fgMaxAbsCutVal``: the cut that is no cut.
MAX_CUT = 1.0e30
#: How many boxes are evaluated at once.
BATCH = 2000


@dataclass
class Sample:
    """The events the efficiencies are counted over: values, and each class's weights."""

    values: Any
    signal: Any
    weights: Any

    def efficiencies(self, lower: Any, upper: Any) -> tuple[Any, Any]:
        """``GetEffsfromSelection`` of every box - rows of ``lower`` and ``upper`` - at once."""
        inside = np.ones((len(lower), len(self.values)), dtype=bool)
        for index in range(self.values.shape[1]):
            column = self.values[:, index][None, :]
            inside &= (lower[:, index][:, None] < column) & (upper[:, index][:, None] >= column)
        found = []
        for mask in (self.signal, ~self.signal):
            weights = self.weights[mask].astype(np.float32).astype(np.float64)
            selected = (inside[:, mask] * weights).sum(axis=1).astype(np.float32)
            total = np.float32(np.sum(weights))
            found.append((selected / total).astype(np.float64) if total else np.zeros(len(lower)))
        return found[0], found[1]


@dataclass
class CutTable:
    """``fEffBvsSLocal`` and ``fCutMin``/``fCutMax``: the best box in each signal-efficiency bin."""

    nbins: int = 100
    nvar: int = 0
    effb: Any = field(init=False)
    lower: Any = field(init=False)
    upper: Any = field(init=False)
    #: How often a bin has been set: once each to begin with, and for every box kept since.
    entries: int = field(init=False)

    def __post_init__(self) -> None:
        """Every bin empty - a background efficiency of -0.1 - and its cuts at 0."""
        self.effb = np.full(self.nbins, -0.1)
        self.lower = np.zeros((self.nbins, self.nvar))
        self.upper = np.zeros((self.nbins, self.nvar))
        self.entries = self.nbins

    def bins(self, effs: Any) -> Any:
        """``FindBin`` of each signal efficiency, from 1."""
        return np.where(
            effs < 1.0, (np.floor(np.asarray(effs) * self.nbins)).astype(int) + 1, self.nbins + 1
        )

    @property
    def kept(self) -> Any:
        """The background efficiencies as the histogram of floats TMVA keeps them in has them."""
        return self.effb.astype(np.float32).astype(np.float64)

    def offer(self, effs: Any, effb: Any, lower: Any, upper: Any) -> None:
        """Each box, in order, kept where its background efficiency beats its bin's."""
        where = self.bins(effs) - 1
        for index in np.unique(where[(where >= 0) & (where < self.nbins)]):
            rows = np.flatnonzero(where == index)
            known = np.inf if self.effb[index] < 0 else self.effb[index]
            least = np.minimum.accumulate(np.concatenate(([known], effb[rows])))
            better = rows[least[1:] < least[:-1]]
            if len(better):
                self.entries += len(better)
                best = better[-1]
                self.effb[index] = effb[best]
                self.lower[index], self.upper[index] = lower[best], upper[best]


def draw_mc(intervals: list[Interval], samples: int, seed: int) -> Any:
    """Every parameter set ``MCFitter`` tries, drawn from its ``TRandom3(seed)`` in its order."""
    random = TRandom3(seed)
    random.rndm()
    drawn = sum(1 for i in intervals if i.nbins > 0 or i.low != i.high)
    if not drawn:
        return np.tile([i.low for i in intervals], (samples, 1))
    random.rndm(drawn)
    draws = np.asarray(random.rndm(drawn * samples)).reshape(samples, drawn)
    parameters = np.empty((samples, len(intervals)))
    column = 0
    for index, interval in enumerate(intervals):
        if interval.nbins > 0:
            positions = (draws[:, column] * interval.nbins).astype(int)
            parameters[:, index] = [interval.GetElement(p) for p in positions]
            column += 1
        elif interval.low == interval.high:
            parameters[:, index] = interval.low
        else:
            width = interval.high - interval.low
            parameters[:, index] = fmuladd(width, draws[:, column], interval.low)
            column += 1
    return parameters
