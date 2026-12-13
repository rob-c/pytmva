"""Growing one of TMVA's decision trees: ``DecisionTree::BuildTree`` and ``TrainNodeFast``.

A node is split where TMVA splits it: every variable's range in the node is cut into
``nCuts + 1`` bins, the events' weights are summed per bin in the order of the sample, and
the cut between two bins with the largest separation gain is taken - the first of equals,
the lowest variable first. The sums are running sums in that order, not NumPy's pairwise
ones, so a gain here is the gain TMVA compares, to the last bit.

A tree is grown to separate the classes when it is given a separation index, and to fit a
target - as all the trees of gradient boosting are - when it is not.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from itertools import pairwise, starmap
from typing import Any

import numpy as np
from pymaths.contraction import CONTRACTS, accumulate, accumulate_at, fmuladd

from .exhaustive import best_between
from .hooks import TRandom3
from .trees import Tree

__all__ = ["SEPARATIONS", "Grown", "Plan", "Sample", "grow", "running_sum"]

#: ``SeparationBase::fPrecisionCut``: a gain below it is no gain.
PRECISION = float(np.sqrt(np.finfo(np.float64).eps))
#: ``almost_equal_float``'s units in the last place.
ULPS = 4
#: How near the best gain another cut's is for the last bit of the sums to choose between them.
NEAR = 1e-10


#: The gain no cut has been found with. A cut may lose, by the rounding of what it gains.
NO_CUT = -1.0


def running_sum(values: Any) -> float:
    """The sum of ``values`` added up one after another, as a loop adds them."""
    return float(np.add.accumulate(values)[-1]) if len(values) else 0.0


def _shares(size: int, pieces: int) -> list[slice]:
    """What each of ``pieces`` threads is given of ``size`` events."""
    ends = [int(piece / pieces * size) for piece in range(pieces + 1)]
    return list(starmap(slice, pairwise(ends)))


def _totals(sample: Sample, pieces: int) -> tuple[float, float]:
    """The weights of a node's signal and of its background: each piece's, then those."""
    s, b = [], []
    for share in _shares(len(sample), pieces):
        weights, signal = sample.weights[share], sample.signal[share]
        s.append(running_sum(weights[signal]))
        b.append(running_sum(weights[~signal]))
    return running_sum(s), running_sum(b)


def _gini(s: Any, b: Any) -> Any:
    total = s + b
    return np.where((s <= 0) | (b <= 0), 0.0, 2 * s * b / total / total)


def _gini_laplace(s: Any, b: Any) -> Any:
    total = s + b + 2
    return np.where((s <= 0) | (b <= 0), 0.0, (fmuladd(s, b, s) + b + 1) / total / total)


def _cross_entropy(s: Any, b: Any) -> Any:
    p = s / (s + b)
    index = -fmuladd(p, np.log2(p), (1 - p) * np.log2(1 - p))
    return np.where((p > 0) & (p < 1), index, 0.0)


def _misclassification(s: Any, b: Any) -> Any:
    p = s / (s + b)
    return np.where(p >= 1 - p, 1 - p, p)


def _significance(s: Any, b: Any) -> Any:
    return s / np.sqrt(s + b)


#: ``SeparationType``: each index of a node's separation, of its signal and its background.
SEPARATIONS: dict[str, Callable[[Any, Any], Any]] = {
    "giniindex": _gini,
    "giniindexwithlaplace": _gini_laplace,
    "crossentropy": _cross_entropy,
    "misclassificationerror": _misclassification,
    "sdivsqrtsplusb": _significance,
}


@dataclass
class Plan:
    """How the trees are grown: the options of the method that are the tree's."""

    max_depth: int = 3
    #: ``MinNodeSize``, the least share of the sample a node may hold.
    min_node: float = 0.05
    #: How many cuts of each variable are tried: between any two events when none.
    cuts: int = 20
    #: A name in :data:`SEPARATIONS`, or none for a tree fitted to a target.
    separation: str | None = "giniindex"
    purity_limit: float = 0.5
    #: How many variables, drawn for each node, are looked at: all of them when none.
    nvars: int | None = None
    poisson_nvars: bool = True
    #: The variables declared integers, whose bins are their values.
    integers: tuple[int, ...] = ()
    #: How many threads share a node's events between them, and each sum them by itself.
    threads: int = 1

    def pieces(self, variables: int, events: int) -> int:
        """How many pieces ``TrainNodeFast`` sums a node's events in: where they are few beside
        the cuts, the threads share out the variables instead and each sums every event."""
        return self.threads if events >= variables * self.cuts * self.threads * 2 else 1


@dataclass
class Sample:
    """The events a tree is grown on, an event drawn twice being two of its rows."""

    values: Any
    signal: Any
    weights: Any
    target: Any = None

    def take(self, rows: Any) -> Sample:
        target = None if self.target is None else self.target[rows]
        return Sample(self.values[rows], self.signal[rows], self.weights[rows], target)

    def __len__(self) -> int:
        return len(self.weights)


@dataclass
class Grown:
    """The tree being grown, a node per row in the order TMVA makes them."""

    plan: Plan
    random: Any
    min_size: float
    importance: Any
    rows: list[dict[str, Any]] = field(default_factory=list)

    def tree(self) -> Tree:
        """The finished tree, its nodes' values in the single precision TMVA keeps them in."""
        single = {
            name: np.array([row[name] for row in self.rows], dtype=np.float32).astype(np.float64)
            for name in ("cut", "response", "purity", "rms")
        }
        whole = {
            name: np.array([row[name] for row in self.rows], dtype=np.int64)
            for name in ("var", "ctype", "left", "right", "ntype", "depth")
        }
        return Tree(
            whole["var"],
            single["cut"],
            whole["ctype"],
            whole["left"],
            whole["right"],
            single["response"],
            single["purity"],
            whole["ntype"],
            whole["depth"],
            single["rms"],
        )


def grow(plan: Plan, sample: Sample, seed: int = 0) -> tuple[Tree, Any]:
    """A tree grown on ``sample``, and ``GetVariableImportance`` of its variables."""
    size = sample.values.shape[1]
    minimum = plan.min_node * len(sample)
    made = Grown(plan, TRandom3(seed) if plan.nvars else None, minimum, np.zeros(size))
    with np.errstate(divide="ignore", invalid="ignore"):
        _build(made, sample, 0)
    total = running_sum(made.importance)
    if total > np.finfo(np.float64).eps:
        return made.tree(), made.importance / total
    return made.tree(), np.zeros(size)


def _build(made: Grown, sample: Sample, depth: int) -> int:
    """``BuildTree``: a node of the sample and, the right side first, everything below it."""
    s, b = _totals(sample, made.plan.threads)
    purity = _purity(np.float32(s), np.float32(b))
    row: dict[str, Any] = {
        "var": -1, "cut": 0.0, "ctype": 1, "left": -1, "right": -1, "depth": depth,
        "purity": purity, "response": -99.0, "rms": 0.0, "ntype": 0,
    }  # fmt: skip
    index = len(made.rows)
    made.rows.append(row)
    if made.plan.separation is None:
        _fit_target(row, sample, s + b, made.plan.threads)
    gain = _best_cut(made, row, sample, (s, b)) if _divisible(made, sample, s, b, depth) else 0.0
    if gain < np.finfo(np.float64).eps:
        # A leaf that answers a target is of no class, and keeps the type of a node just made.
        row["ntype"] = 1 if purity > made.plan.purity_limit else -1
        if made.plan.separation is None:
            row["ntype"] = -99
        return index
    right = (sample.values[:, row["var"]] >= np.float32(row["cut"])) == (row["ctype"] == 1)
    row["right"] = _build(made, sample.take(right), depth + 1)
    row["left"] = _build(made, sample.take(~right), depth + 1)
    return index


def _purity(s: Any, b: Any) -> Any:
    """``SetPurity``: the signal's share, of the two weights as the floats a node keeps."""
    return s / (s + b) if s + b > 0 else np.float32(0.5)


def _fit_target(row: dict[str, Any], sample: Sample, total: float, pieces: int) -> None:
    """The mean of the target in a node, its response, and its spread."""
    product, shares = sample.weights * sample.target, _shares(len(sample), pieces)
    first, second = (
        running_sum([accumulate(0.0, heads[share], sample.target[share]) for share in shares])
        for heads in (sample.weights, product)
    )
    _respond(row, first, second, total)


def _respond(row: dict[str, Any], first: float, second: float, total: float) -> None:
    """The response of a node whose target's sum is ``first``, and its square's ``second``.

    ``BuildTree`` sums them event by event; ``TrainNodeFast``, if it finds a cut, gives the
    node what its first variable's bins add up to, which is rounded otherwise.
    """
    row["response"], row["rms"] = first / total, 0.0
    mean, square = first / total * first / total, second / total
    if not _almost_equal(square, mean, np.float64):
        row["rms"] = np.sqrt(square - mean)


def _respond_by_bins(
    row: dict[str, Any], binned: Binned, sample: Sample, shares: list[slice], total: float
) -> None:
    """The response a node is given once it has a cut: what the first variable's bins sum to."""
    sums = _fused_sums(binned, sample, shares, 1) if CONTRACTS else binned.sums
    _respond(row, float(sums["t"][0, -1]), float(sums["t2"][0, -1]), total)


def _almost_equal(x: Any, y: Any, kind: Any) -> Any:
    """``almost_equal_float`` and ``almost_equal_double``: within four units in the last place."""
    info = np.finfo(kind)
    apart = np.abs(x - y)
    return (apart < info.eps * np.abs(x + y) * ULPS) | (apart < info.tiny)


def _divisible(made: Grown, sample: Sample, s: float, b: float, depth: int) -> bool:
    """Whether a node has the events for two, and anything left to separate."""
    least = 2 * made.min_size
    if len(sample) < least or s + b < least or depth >= made.plan.max_depth:
        return False
    if made.plan.separation is None:
        return s + b != 0
    return s != 0 and b != 0


def _chosen_variables(made: Grown, size: int) -> Any:
    """``GetRandomisedVariables``: which variables this node looks at."""
    wanted = made.plan.nvars
    if wanted is None:
        return np.ones(size, dtype=bool)
    if made.plan.poisson_nvars and made.plan.cuts > 0:
        wanted = min(size, max(1, int(made.random.poisson(wanted))))
    use = np.zeros(size, dtype=bool)
    while int(use.sum()) < wanted:
        use[int(made.random.rndm() * size)] = True
    return use


@dataclass
class Binned:
    """A node's events summed per bin of every variable looked at, and then up to each cut."""

    variables: Any
    cuts: Any
    bins: Any
    #: How many cuts each variable has; the rest of its row is not its own.
    counts: Any
    sums: dict[str, Any]


def _best_cut(
    made: Grown, row: dict[str, Any], sample: Sample, totals: tuple[float, float]
) -> float:
    """``TrainNodeFast``: the cut that separates best, put into the node; its gain.

    A cut that gains nothing is still written into the node, which stays a leaf: TMVA sets
    the node's variable and cut before it looks at what the cut was worth.
    """
    use = _chosen_variables(made, sample.values.shape[1])
    if made.plan.cuts <= 0:
        return _any_cut(made, row, sample, use, _totals(sample, 1))
    low, high = sample.values.min(axis=0), sample.values.max(axis=0)
    use &= ~_almost_equal(high, low, np.float32)
    if not use.any():
        return 0.0
    pieces = made.plan.pieces(len(use), len(sample))
    if pieces != made.plan.threads:
        totals = _totals(sample, pieces)
    shares = _shares(len(sample), pieces)
    binned = _binned(made.plan, sample, np.flatnonzero(use), (low, high), shares)
    gains = _gains(made, binned, len(sample), totals)
    if made.plan.separation is None and CONTRACTS and _undecided(binned, gains):
        binned.sums.update(_fused_sums(binned, sample, shares, len(binned.variables)))
        gains = _gains(made, binned, len(sample), totals)
    at = int(np.argmax(gains))
    gain = float(gains.flat[at])
    if made.plan.separation is None and gain > NO_CUT:
        _respond_by_bins(row, binned, sample, shares, sum(totals))
    return _written(made, row, binned, (*divmod(at, gains.shape[1]), gain), totals)


def _written(
    made: Grown,
    row: dict[str, Any],
    binned: Binned,
    best: tuple[int, int, float],
    totals: tuple[float, float],
) -> float:
    """The best cut put into the node, if there is one; its gain."""
    place, cut, gain = best
    if gain <= NO_CUT:
        return 0.0
    row["var"], row["cut"] = int(binned.variables[place]), float(binned.cuts[place, cut])
    total = totals[0] + totals[1]
    made.importance[row["var"]] += gain * gain * total * total
    if made.plan.separation is None:
        if binned.variables[0] != 0:  # TMVA reads the node's target off its first variable's bins
            row["response"] = row["rms"] = 0.0
        return gain
    signal, background = (binned.sums[name][place, cut] for name in ("s", "b"))
    row["ctype"] = int(signal / totals[0] > background / totals[1])
    return gain


def _any_cut(
    made: Grown, row: dict[str, Any], sample: Sample, use: Any, totals: tuple[float, float]
) -> float:
    """The cut of ``nCuts=-1``, put into the node if there is one; its gain."""
    index = SEPARATIONS[str(made.plan.separation)]
    gain, variable, cut, kind = best_between(
        sample.values,
        sample.signal,
        sample.weights,
        use,
        made.min_size,
        partial(_class_gain, index),
    )
    if variable < 0:
        return 0.0
    row.update(var=variable, cut=cut, ctype=kind)
    total = totals[0] + totals[1]
    made.importance[variable] += gain * gain * total * total
    return gain


def _binned(plan: Plan, sample: Sample, variables: Any, ends: Any, shares: list[slice]) -> Binned:
    """The bins of each variable, and the running sums of the events up to each cut."""
    low, high = (end[variables].astype(np.float64) for end in ends)
    whole = np.isin(variables, plan.integers)
    nbins = np.where(whole, high - low + 1, plan.cuts + 1).astype(np.int64)
    width = np.where(whole, 1.0, (high - low) / nbins)
    wide = int(nbins.max())
    cuts = fmuladd(np.arange(1.0, wide)[None, :], width[:, None], low[:, None])
    place = ((sample.values[:, variables] - low) * np.where(whole, 1.0, 1.0 / width)).astype(int)
    bins = np.clip(place, 0, nbins - 1) + np.arange(len(variables)) * wide
    found = Binned(variables, cuts, bins, nbins - 1, {})
    everyone = np.ones(len(sample), dtype=bool)
    for name, of, weights in (
        ("s", sample.signal, sample.weights),
        ("b", ~sample.signal, sample.weights),
        ("ns", sample.signal, None),
        ("nb", ~sample.signal, None),
    ):
        _sum_bins(found, name, of, weights, shares)
    if plan.separation is None:
        product = sample.weights * sample.target
        _sum_bins(found, "t", everyone, product, shares)
        _sum_bins(found, "t2", everyone, product * sample.target, shares)
    return found


def _sum_bins(binned: Binned, name: str, of: Any, weights: Any, shares: list[slice]) -> None:
    """``name`` summed in the events' order per bin, then bin after bin up to each cut."""
    size, wide = len(binned.variables), binned.cuts.shape[1] + 1
    cells: Any = 0
    for share in shares:
        within = of[share]
        repeated = None if weights is None else np.repeat(weights[share][within], size)
        cells = cells + np.bincount(binned.bins[share][within].ravel(), repeated, size * wide)
    binned.sums[name] = np.add.accumulate(cells.reshape(size, wide), axis=1)


def _fused_sums(binned: Binned, sample: Sample, shares: list[slice], size: int) -> dict[str, Any]:
    """The target's sums again for the first ``size`` variables, each product added with one
    rounding as the machine adds it."""
    wide, found = binned.cuts.shape[1] + 1, {}
    product = sample.weights * sample.target
    for name, heads in (("t", sample.weights), ("t2", product)):
        cells = np.zeros(size * wide)
        for share in shares:
            summed, target = np.zeros(size * wide), np.repeat(sample.target[share], size)
            accumulate_at(
                summed, binned.bins[share, :size].ravel(), np.repeat(heads[share], size), target
            )
            cells += summed
        found[name] = np.add.accumulate(cells.reshape(size, wide), axis=1)
    return found


def _undecided(binned: Binned, gains: Any) -> bool:
    """Whether the last bits of the sums choose between two ways of parting the events.

    Cuts of one variable with no event between them part the events alike and sum them
    alike, so the first is always taken; any other cut as good as the best to within
    :data:`NEAR` is one the rounding of the sums may put before it. So is every cut where
    none gains: there the target is the same throughout, and the gains are rounding alone.
    """
    best = float(gains.max())
    if best <= 0:
        return True
    places, cuts = np.nonzero(gains >= best * (1 - NEAR))
    held = (binned.sums["ns"] + binned.sums["nb"])[places, cuts]
    return bool(np.any(places != places[0]) or np.any(held != held[0]))


def _gains(made: Grown, binned: Binned, size: int, totals: tuple[float, float]) -> Any:
    """Each cut's separation gain; minus one where a side would have too few events."""
    sums = {name: cells[:, :-1] for name, cells in binned.sums.items()}
    s, b = sums["s"], sums["b"]
    count = sums["ns"] + sums["nb"]
    least = made.min_size
    other = (totals[0] - s) + (totals[1] - b)
    allowed = (count >= least) & (size - count >= least) & (s + b >= least) & (other >= least)
    allowed &= np.arange(s.shape[1]) < binned.counts[:, None]
    if made.plan.separation is None:
        ends = (binned.sums[name][:, -1:] for name in ("t", "t2"))
        gain = _variance_gain(s + b, sums["t"], sums["t2"], totals[0] + totals[1], *ends)
    else:
        gain = _class_gain(SEPARATIONS[made.plan.separation], s, b, *totals)
    return np.where(allowed & ~np.isnan(gain), gain, NO_CUT)


def _class_gain(index: Any, s: Any, b: Any, total_s: float, total_b: float) -> Any:
    """``SeparationBase::GetSeparationGain``."""
    total = total_s + total_b
    left = ((total_s - s) + (total_b - b)) / total * index(total_s - s, total_b - b)
    right = (s + b) / total * index(s, b)
    gain = index(np.float64(total_s), np.float64(total_b)) - left - right
    halves = (total_s - s == s) & (total_b - b == b)
    return np.where(halves | (gain < PRECISION), 0.0, gain)


def _variance_gain(
    size: Any, target: Any, square: Any, total: float, total_target: Any, total_square: Any
) -> Any:
    """``RegressionVariance::GetSeparationGain``."""

    def index(n: Any, t: Any, t2: Any) -> Any:
        return (t2 - t * t / n) / n

    parent = total * index(total, total_target, total_square)
    left = (total - size) * index(total - size, total_target - target, total_square - square)
    right = size * index(size, target, square)
    gain = (parent - left - right) / parent
    return np.where((size == total) | (size == 0), 0.0, gain)
