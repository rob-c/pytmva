"""``KNN``: TMVA's k nearest neighbours, as ``ModulekNN`` finds them.

Each variable is scaled by the width of the central ``ScaleFrac`` of its
training values (from the 10% to the 90% point by default), and an event's
output is the weight of signal among its ``nkNN`` nearest training events
over their total weight - or, for a regression, their weighted mean
target. ``UseKernel`` weighs each neighbour by a Gaussian (``Kernel=Gaus``)
or a polynomial (``Poln``) of its distance, as TMVA's formulas do, the
query taken unscaled where TMVA takes it so. TMVA looks for two more than
``nkNN``, for the kernels to use in place of events no distance away, and
:mod:`pytmva.neighbours` finds those its k-d tree finds.

A regression's sums are ``Float_t`` ones, rounded after every neighbour:
they are taken here one neighbour after another, for all events at once.
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
from pymaths.contraction import fmuladd
from pyrandom import libm

from ..dataset import Events
from ..log import Logger
from ..method import CLASSIFICATION, REGRESSION, Method
from ..neighbours import Neighbourhood
from ..xmlfile import Node, children, floats, number

__all__ = ["MethodKNN", "scale_widths"]

#: How many more neighbours than it was asked for TMVA looks for.
SPARE = 2


def scale_widths(values: Any, fraction: int) -> Any:
    """``ComputeMetric``: each variable's width, its ``(100 - f)/2`` to ``100 - that`` point."""
    size = len(values)
    low, high = (100 - fraction) // 2, 100 - (100 - fraction) // 2
    positions = (100 * np.arange(size)) // size
    ordered = np.sort(values, axis=0)
    first = np.flatnonzero(positions == low)
    last = np.flatnonzero(positions == high)
    if not len(first) or not len(last):
        return ordered[-1] - ordered[0]
    return ordered[last[0]] - ordered[first[0]]


def _gaussian(scaled: Any, query: Any, used: Any, factor: float) -> Any:
    """``GausKernel`` of each neighbour, as wide as ``getRMS`` finds the ``used`` ones spread."""
    difference = (scaled - query[:, None, :]).astype(np.float64)
    spread = np.zeros((len(query), query.shape[1]))
    for place in range(used.shape[1]):
        square = fmuladd(difference[:, place], difference[:, place], spread)
        spread = np.where(used[:, place, None], square, spread)
    sigma = abs(factor) * np.sqrt(spread / np.maximum(used.sum(axis=1), 1)[:, None])
    sigma = np.where(sigma > 0, sigma, 1.0)[:, None, :]
    terms = difference * difference / (2.0 * sigma * sigma)
    return libm.exp(-np.cumsum(terms, axis=2)[:, :, -1])


def _polynomial(distance: Any, used: Any) -> Any:
    """``PolnKernel`` of each neighbour's distance over that of the furthest ``used`` one."""
    furthest = np.where(used, distance, 0.0).max(axis=1, keepdims=True)
    part = np.sqrt(distance) * (1.0 / np.sqrt(np.where(furthest > 0, furthest, 1.0)))
    product = fmuladd(-(part * part), part, 1.0)
    return np.where(part < 1.0, product * product * product, 0.0)


class MethodKNN(Method):
    """``TMVA::MethodKNN``."""

    type_name = "KNN"
    analyses = frozenset({CLASSIFICATION, REGRESSION})
    defaults: ClassVar[dict[str, Any]] = {
        "nkNN": 20,
        "BalanceDepth": 6,
        "ScaleFrac": 0.8,
        "SigmaFact": 1.0,
        "Kernel": "Gaus",
        "Trim": False,
        "UseKernel": False,
        "UseWeight": True,
        "UseLDA": False,
    }

    def process_options(self) -> None:
        self.k = max(int(self.opt("nkNN")), 1)
        # A ``Float_t``, whose hundredfold may be short of the whole percentage it was meant as.
        self.fraction = float(np.float32(min(max(float(self.opt("ScaleFrac")), 0.0), 1.0)))

    def train(self, events: Events) -> None:
        self.log.header("<Train> start...")
        if self.opt("IgnoreNegWeightsInTraining"):
            events = events.take(events.weights > 0)
        self.log.info(f"Reading {len(events)} events")
        signal = events.classes == self.dsi.GetSignalClassIndex()
        self.log.info(f"Number of signal events {float(np.sum(events.weights[signal])):g}")
        self.log.info(f"Number of background events {float(np.sum(events.weights[~signal])):g}")
        self.values = np.asarray(events.values, dtype=np.float32)
        self.types = np.where(signal, 1, 2)
        self.weights = np.asarray(events.weights, dtype=np.float64)
        self.targets = np.asarray(events.targets, dtype=np.float32)
        self._make()

    def _make(self) -> None:
        """``MakeKNN``: the training events scaled, and TMVA's account of the tree it builds."""
        self.log.info(f"Creating kd-tree with {len(self.values)} events")
        self.scales = np.ones(self.values.shape[1])
        percent = int(100.0 * self.fraction)
        if percent > 0:
            low, high = (100 - percent) // 2, 100 - (100 - percent) // 2
            self.log.info(
                "Computing scale factor for 1d distributions: "
                f"(ifrac, bottom, top) = ({percent}%, {low}%, {high}%)"
            )
            self.scales = np.asarray(scale_widths(self.values.astype(np.float64), percent))
        self.scaled = self._scale(self.values)
        depth = int(self.opt("BalanceDepth"))
        self.neighbourhood = Neighbourhood(self.scaled, self.weights, depth)
        Logger("ModulekNN").header(
            f"Optimizing tree for {self.values.shape[1]} variables with {len(self.values)} values"
        )
        for kind in (1, 2):
            count = int(np.sum(self.types == kind))
            if count:
                self.log.info(f"<Fill> Class {kind} has {count:>8d} events")

    def _scale(self, values: Any) -> Any:
        """``Scale``: floats over the widths, which are doubles, rounded to floats again."""
        return (np.asarray(values, dtype=np.float32) / self.scales).astype(np.float32)

    def _kernel(self, values: Any, index: Any, distance: Any) -> Any:
        """What multiplies each neighbour's weight: one, or the kernel's ``Gaus`` or ``Poln``."""
        if not self.opt("UseKernel"):
            return np.ones(index.shape)
        # An event no distance away counts for neither kernel's width, and the spare ones may.
        apart = distance > 0
        used = apart & (np.cumsum(apart, axis=1) <= self.k)
        if str(self.opt("Kernel")) == "Poln":
            return _polynomial(distance.astype(np.float64), used)
        raw = np.asarray(values, dtype=np.float32)
        factor = float(np.float32(self.opt("SigmaFact")))
        return _gaussian(self.scaled[index], raw, used, factor)

    def evaluate(self, values: Any) -> Any:
        index, distance = self.neighbourhood.find(self._scale(values), self.k + SPARE)
        near = index[:, : self.k]
        if self.analysis == REGRESSION:
            return self.handler.inverse_targets(self._regression(near))
        weight = np.ones(near.shape)
        if self.opt("UseWeight"):
            weight = self.weights[near] * self._kernel(values, index, distance)[:, : self.k]
        signal = np.where(self.types[near] == 1, weight, 0.0)
        total = np.cumsum(weight, axis=1)[:, -1]
        if not (total > 0).all():
            raise self.log.fatal("kNN result total weight is not positive")
        return np.cumsum(signal, axis=1)[:, -1] / total

    def _regression(self, near: Any) -> Any:
        """``GetRegressionValues``: the mean target, which the kernel has no say in."""
        weight = self.weights[near] if self.opt("UseWeight") else np.ones(near.shape)
        found = np.zeros((len(near), self.targets.shape[1]), dtype=np.float32)
        for place in range(near.shape[1]):
            target = self.targets[near[:, place]].astype(np.float64)
            total = fmuladd(target, weight[:, place, None], found.astype(np.float64))
            found = total.astype(np.float32)
        return (found / np.cumsum(weight, axis=1)[:, -1:]).astype(np.float32)

    def add_weights(self, node: Node) -> None:
        weights = node.add(
            "Weights",
            NEvents=len(self.values),
            NVar=self.values.shape[1],
            NTgt=self.targets.shape[1],
        )
        for row in range(len(self.values)):
            numbers = [*self.values[row], *self.targets[row]]
            event = weights.add(
                "Event", Type=int(self.types[row]), Weight=number(self.weights[row])
            )
            event.text = " ".join(number(value) for value in numbers)

    def read_weights(self, node: Any) -> None:
        nvar, ntgt = int(node.get("NVar")), int(node.get("NTgt", 0))
        rows = [floats(item) for item in children(node, "Event")]
        table = np.array(rows, dtype=np.float64).reshape(len(rows), nvar + ntgt)
        self.values = table[:, :nvar].astype(np.float32)
        self.targets = table[:, nvar:].astype(np.float32)
        self.types = np.array([int(str(item.get("Type"))) for item in children(node, "Event")])
        self.weights = np.array(
            [float(str(item.get("Weight"))) for item in children(node, "Event")]
        )
        self._make()
