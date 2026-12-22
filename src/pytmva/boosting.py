"""TMVA's boosting of its decision trees: AdaBoost, bagging and gradient boosting.

What ``MethodBDT`` does between trees is done here in its order - the classes'
weights normalised to each other first, a Poisson-drawn bagged sample from
``TRandom3(100 * trees + 1234)`` for every tree, the AdaBoost weight
``beta * ln((1 - err) / err)`` and its reweighting of each drawn occurrence in
turn, the gradient boosting's residuals and leaf responses, the Huber loss's
transition point - and the trees between are :mod:`.growing`'s. Sums run over
the events in the sample's order, one after another, because a forest is grown
from its own rounding: the boost weights of one tree decide the cuts of the next.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pymaths.contraction import accumulate

from .growing import Plan, Sample, grow, running_sum
from .hooks import TRandom3
from .log import CONFIG
from .trees import Tree

__all__ = ["UNGRIDDED", "Forest", "Settings", "bagged"]

#: How many cuts of each variable a tree fitted to a target tries, if asked to try them all.
UNGRIDDED = 200


@dataclass
class Settings:
    """The options the boosting and the trees are grown with."""

    ntrees: int = 800
    max_depth: int = 3
    min_node: float = 0.05
    boost: str = "AdaBoost"
    beta: float = 0.5
    shrinkage: float = 1.0
    bagged: bool = False
    fraction: float = 0.6
    yes_no: bool = True
    purity_limit: float = 0.5
    cuts: int = 20
    separation: str = "giniindex"
    randomised: bool = False
    nvars: int = 2
    poisson_nvars: bool = True
    integers: tuple[int, ...] = ()
    loss: str = "huber"
    huber_quantile: float = 0.7
    r2_loss: str = "quadratic"
    inverse_negative: bool = True
    #: ``SigToBkgFraction``: the signal's weight for each unit of the background's.
    signal_share: float = 1.0
    #: Are the classes weighted to ``signal_share`` before the first tree?
    normalise: bool = True

    def plan(self, classify: bool) -> Plan:
        """What one tree is grown with: to part the classes, or to fit a target."""
        return Plan(
            self.max_depth,
            self.min_node,
            self.cuts if self.cuts > 0 or classify else UNGRIDDED,
            self.separation if classify else None,
            self.purity_limit,
            self.nvars if self.randomised else None,
            self.poisson_nvars,
            self.integers,
            CONFIG.GetNCpu(),
        )


@dataclass
class Forest:
    """A trained forest: its trees, their boost weights, and what the boosting recorded."""

    trees: list[Tree] = field(default_factory=list)
    weights: list[float] = field(default_factory=list)
    errors: list[float] = field(default_factory=list)
    importance: Any = None
    #: ``fBoostWeight`` and ``fErrorFraction`` as each tree left them, for the monitoring.
    monitored: list[tuple[float, float]] = field(default_factory=list)
    #: Every boost weight AdaBoost gave - of a tree, or in a regression of an event.
    factors: list[float] = field(default_factory=list)


def bagged(size: int, trees: int, fraction: float) -> Any:
    """``GetBaggedSubSample``: each event's draws, as TMVA draws them for tree ``trees``."""
    return np.asarray(TRandom3(100 * trees + 1234).poisson_d(fraction, size), dtype=np.float64)


def normalised(signal: Any, weights: Any, share: float = 1.0) -> Any:
    """``InitEventSample``: boost weights making signal and background each half the events,
    or the signal ``share`` times the background."""
    total = float(len(weights))
    sum_s, sum_b = running_sum(weights[signal]), running_sum(weights[~signal])
    if not sum_s or not sum_b:
        return np.ones(len(weights))
    return np.where(
        signal, total / ((1 + share) * sum_s) * share, total / ((1 + share) * sum_b)
    )


def _geometric(factor: Any, counts: Any) -> Any:
    """``f + f**2 + ... + f**c``: what ``c`` occurrences add to the sum, each boosted in turn."""
    with np.errstate(divide="ignore", invalid="ignore"):
        series = factor * (factor**counts - 1) / (factor - 1)
    return np.where(np.isclose(factor, 1.0), counts, series)


class Booster:
    """One forest being grown: the events, their boost weights, the bagged sample, the trees."""

    def __init__(self, settings: Settings, values: Any, weights: Any) -> None:
        self.settings = settings
        self.values = np.asarray(values, dtype=np.float32)
        self.weights = np.asarray(weights, float)
        self.boost = np.ones(len(values))
        self.forest = Forest()
        self.importance = np.zeros(values.shape[1])
        #: What AdaBoost last recorded, which no other boosting ever writes.
        self.recorded = (0.0, 0.0)
        self.counts = self._bag()

    def _bag(self) -> Any:
        """How often each event is drawn: once, or as the next tree's bagged sample has it."""
        if not self.settings.bagged:
            return np.ones(len(self.values), dtype=np.int64)
        drawn = bagged(len(self.values), len(self.forest.trees), self.settings.fraction)
        return drawn.astype(np.int64)

    @property
    def counts(self) -> Any:
        return self._counts

    @counts.setter
    def counts(self, counts: Any) -> None:
        self._counts = counts
        #: The event each row of the sample is: an event drawn twice is two rows together.
        self.rows = np.repeat(np.arange(len(counts)), counts)

    def sample(self, signal: Any, target: Any = None) -> Sample:
        """The drawn events as the next tree sees them, weighted and boosted."""
        rows = self.rows
        drawn = None if target is None else np.float32(target[rows]).astype(np.float64)
        return Sample(
            self.values[rows], signal[rows], self.weights[rows] * self.boost[rows], drawn
        )

    def add(self, tree: Tree, importance: Any, weight: float) -> None:
        """A tree grown and boosted: kept with its weight, and the next bagged sample drawn."""
        self.forest.trees.append(tree)
        self.forest.weights.append(weight)
        self.forest.monitored.append(self.recorded)
        self.importance += weight * importance
        self.counts = self._bag()

    def finish(self) -> Forest:
        importance = np.sqrt(self.importance)
        total = running_sum(importance)
        self.forest.importance = importance / total if total > 0 else importance
        return self.forest

    def scale(self, factor: Any, rows: Any, kept_as: Any = np.float64) -> Any:
        """``SetBoostWeight(GetBoostWeight() * factor)`` for each of ``rows`` in turn.

        An event drawn twice is boosted twice, the second time from what the first made of
        it. The weight each row is left with is returned, in the order of the rows.
        """
        left = np.empty(len(rows))
        turn = np.arange(len(rows)) - np.searchsorted(rows, rows)
        for time in range(int(turn.max(initial=-1)) + 1):
            now = turn == time
            events = rows[now]
            made = np.maximum(LEAST_BOOST, self.boost[events]) * factor[now]
            self.boost[events] = made.astype(kept_as)
            left[now] = self.boost[events]
        return left


#: ``Event::GetBoostWeight``: no boost weight is ever read as less than this.
LEAST_BOOST = 0.0001


def _ada_error(booster: Booster, signal: Any, output: Any) -> tuple[float, Any, Any]:
    """The weighted error of a tree, the sign of each event's truth, and its tree output."""
    settings, rows = booster.settings, booster.rows
    occurrence = booster.weights[rows] * booster.boost[rows]
    total = running_sum(occurrence)
    truth = np.where(signal, 1.0, -1.0)
    if settings.yes_no:
        wrong = (output > settings.purity_limit) != signal
        return running_sum(occurrence[wrong[rows]]) / total, truth, wrong
    scaled = (output - 0.5) * 2.0
    return accumulate(0.0, occurrence * truth[rows], scaled[rows]) / total, truth, scaled


def _ada_boost(booster: Booster, signal: Any, output: Any, nodes: int) -> float:
    """``MethodBDT::AdaBoost``: the tree's boost weight, and every drawn event reweighted."""
    settings = booster.settings
    error, truth, what = _ada_error(booster, signal, output)
    if error >= 0.5 and settings.yes_no:
        if nodes != 1:
            return -1.0
        error = 0.5
    # A tree that is never wrong weighs infinitely much, which Python's own float refuses.
    error = np.float64(abs(error))
    with np.errstate(divide="ignore"):
        odds = (1.0 - error) / error if settings.yes_no else (1.0 + error) / (1.0 - error)
        weight = float(np.log(odds)) * settings.beta
    if settings.yes_no:
        factor = np.where(what, np.exp(weight), 1.0)
    else:
        factor = np.exp(-1 * weight * truth * what)
    _reweight(booster, signal, factor)
    booster.forest.errors.append(float(error))
    booster.recorded = (weight, float(error))
    booster.forest.factors.append(weight)
    return weight


def _reweight(booster: Booster, signal: Any, factor: Any) -> None:
    """Every drawn occurrence boosted in turn, then all scaled to weigh one each on average."""
    settings, rows = booster.settings, booster.rows
    if settings.inverse_negative:
        factor = np.where(booster.weights > 0, factor, 1.0 / factor)
    unchanged = factor == 1.0
    kept = booster.boost.copy()
    left = booster.scale(factor[rows], rows)
    if settings.yes_no:  # an event the tree has right is not written to at all
        booster.boost[unchanged] = kept[unchanged]
        left = np.where(unchanged[rows], kept[rows], left)
    norm = len(rows) / running_sum(booster.weights[rows] * left)
    share = np.where(signal, norm * settings.signal_share, norm)
    for time in range(int(booster.counts.max(initial=0))):
        again = booster.counts > time
        booster.boost[again] *= share[again]


def adaboost(settings: Settings, values: Any, signal: Any, weights: Any) -> Forest:
    """AdaBoost, RealAdaBoost or bagging of classifying trees, as ``MethodBDT::Train`` has it."""
    booster = Booster(settings, values, weights)
    if settings.normalise:
        booster.boost = normalised(signal, booster.weights, settings.signal_share)
    plan = settings.plan(True)
    for itree in range(settings.ntrees):
        tree, importance = grow(plan, booster.sample(signal), itree)
        if settings.yes_no:
            tree = tree.cleaned(settings.purity_limit)
        if settings.boost == "Bagging":
            weight = 1.0
            booster.forest.errors.append(0.0)
        else:
            output = tree.respond(booster.values, settings.yes_no, "purity")
            weight = _ada_boost(booster, signal, output, len(tree.var))
        booster.add(tree, importance, max(weight, 0.0))
        if weight <= 0:
            break
    return booster.finish()


def _leaf_responses(tree: Tree, sample: Sample, target: Any, factors: tuple[float, ...]) -> None:
    """``GradBoost``: each leaf's response, the shrunken ratio of two sums over its events."""
    leaves = tree.leaves(sample.values)
    size = np.abs(target)
    spread = size * (1.0 - size)
    for leaf in np.unique(leaves):
        here = leaves == leaf
        top = accumulate(0.0, target[here], sample.weights[here])
        bottom = max(accumulate(0.0, spread[here], sample.weights[here]), 1e-30)
        shrinkage, above, classes = factors
        tree.response[leaf] = np.float32(shrinkage * above / classes * top / bottom)


def gradboost(settings: Settings, values: Any, signal: Any, weights: Any) -> Forest:
    """``BoostType=Grad`` for two classes: the binomial log-likelihood, TMVA's residuals."""
    booster = Booster(settings, values, weights)
    if settings.normalise:
        booster.boost = normalised(signal, booster.weights, settings.signal_share)
    label = signal.astype(np.float64)
    residual = np.zeros(len(values))
    target = label - 0.5
    plan = settings.plan(False)
    for itree in range(settings.ntrees):
        sample = booster.sample(signal, target)
        tree, importance = grow(plan, sample, itree)
        _leaf_responses(tree, sample, sample.target, (settings.shrinkage, 1.0, 2.0))
        residual += tree.respond(booster.values, False)
        chance = 1.0 / (1.0 + np.exp(-2.0 * residual))
        target = np.where(signal, 1.0 - chance, -chance)
        booster.forest.errors.append(0.0)
        booster.add(tree, importance, 1.0)
    return booster.finish()


def softmax(scores: Any) -> Any:
    """Each row's class probabilities, ``exp(F_k) / sum exp(F_i)``."""
    exponentials = np.exp(scores)
    return exponentials / np.add.accumulate(exponentials, axis=1)[:, -1:]


def multiclass(
    settings: Settings, values: Any, classes: Any, weights: Any, nclasses: int
) -> Forest:
    """``BoostType=Grad`` for several classes: a tree per class per step, softmax residuals.

    Every tree of a step is cut where the *first* class's residuals part best: TMVA's
    ``BuildTree`` reads target 0 whatever the tree's class is, and only the leaves'
    responses are the class's own.
    """
    booster = Booster(settings, values, weights)
    truth = (classes[:, None] == np.arange(nclasses)).astype(np.float64)
    target = np.where(truth == 1.0, 1 - 1.0 / nclasses, -1.0 / nclasses)
    residual = np.zeros((len(values), nclasses))
    factors = (settings.shrinkage, nclasses - 1.0, float(nclasses))
    plan = settings.plan(False)
    for step in range(settings.ntrees):
        for cls in range(nclasses):
            sample = booster.sample(truth[:, cls] == 1.0, target[:, 0])
            tree, importance = grow(plan, sample, step * nclasses + 1)
            own = np.float32(target[booster.rows, cls]).astype(np.float64)
            _leaf_responses(tree, sample, own, factors)
            residual[:, cls] += tree.respond(booster.values, False)
            if cls == nclasses - 1:
                chance = softmax(residual)
                target = np.where(truth == 1.0, 1.0 - chance, -chance)
            booster.forest.errors.append(0.0)
            booster.add(tree, importance, 1.0)
    return booster.finish()


def _first_past(ordered: Any, level: float) -> int:
    """How many weights are added up, one after another, before their sum is above ``level``."""
    before = np.concatenate(([0.0], np.add.accumulate(ordered)))
    past = np.flatnonzero(before > level)
    return int(past[0]) if len(past) else len(ordered)


def _weighted_quantile(residuals: Any, weights: Any, quantile: float) -> float:
    """``HuberLossFunction::CalculateQuantile``: the residual where the weight passes it."""
    order = np.argsort(residuals, kind="stable")
    ordered = residuals[order]
    if quantile == 0 or len(ordered) == 1:
        return float(ordered[0])
    index = _first_past(weights[order], running_sum(weights) * quantile)
    return float(ordered[min(index, len(ordered) - 1)])


def _weighted_mean(residuals: Any, weights: Any) -> float:
    """``LeastSquaresLossFunctionBDT::Fit``."""
    return accumulate(0.0, weights, residuals) / running_sum(weights)


def _weighted_median(residuals: Any, weights: Any) -> float:
    """``AbsoluteDeviationLossFunctionBDT::Fit``: the residual past half the weight, or
    nothing at all where only the last takes the sum there."""
    order = np.argsort(residuals, kind="stable")
    index = _first_past(weights[order], running_sum(weights) * 0.5)
    return float(residuals[order][index]) if index < len(order) else 0.0


class RegressionLoss:
    """``HuberLossFunctionBDT``, ``LeastSquaresLossFunctionBDT`` or ``AbsoluteDeviation...``."""

    def __init__(self, name: str, quantile: float) -> None:
        self.name, self.quantile = name.lower(), quantile
        self.transition = 0.0

    def initial(self, residuals: Any, weights: Any) -> float:
        """``Init``: the constant the boosting starts from - a weighted median, or mean.

        TMVA copies the events behind as many empty ones, whose residual of no weight is
        zero; they are kept, as the median can fall among them.
        """
        residuals = np.concatenate((np.zeros(len(residuals)), residuals))
        weights = np.concatenate((np.zeros(len(weights)), weights))
        if self.name == "leastsquares":
            return _weighted_mean(residuals, weights)
        if self.name == "absolutedeviation":
            return _weighted_median(residuals, weights)
        return _weighted_quantile(residuals, weights, 0.5)

    def targets(self, residuals: Any, weights: Any) -> Any:
        """``SetTargets``: what the next tree is fitted to."""
        if self.name == "leastsquares":
            return residuals
        if self.name == "absolutedeviation":
            return np.where(residuals < 0, -1.0, 1.0)
        size = np.abs(residuals)
        self.transition = _weighted_quantile(size, weights, self.quantile)
        if self.transition == 0 and np.any(size != 0):
            self.transition = float(size[size != 0].min())
        return np.clip(residuals, -self.transition, self.transition)

    def fit(self, residuals: Any, weights: Any) -> float:
        """``Fit``: a leaf's response, from the residuals of the drawn events in it."""
        if self.name == "leastsquares":
            return _weighted_mean(residuals, weights)
        if self.name == "absolutedeviation":
            return _weighted_median(residuals, weights)
        median = _weighted_quantile(residuals, weights, 0.5)
        difference = np.sort(residuals, kind="stable") - median
        sign = np.where(difference < 0, -1.0, 1.0)
        held = np.minimum(self.transition, np.abs(difference))
        return median + accumulate(0.0, 1.0 / len(residuals) * sign, held)


def regression(settings: Settings, values: Any, target: Any, weights: Any) -> Forest:
    """``BoostType=Grad`` for a regression: TMVA's loss functions, fitted leaf by leaf.

    The targets are set for the events the last tree was grown on, before the next ones are
    drawn. An event drawn now and not then is fitted to what it was last given - to its own
    target, if it was never drawn - which is how ``UpdateTargetsRegression`` leaves it.
    """
    booster = Booster(settings, values, weights)
    loss = RegressionLoss(settings.loss, settings.huber_quantile)
    start = loss.initial(target, booster.weights)
    predicted = np.full(len(values), start)
    current = np.array(target, dtype=np.float64)
    signal = np.ones(len(values), dtype=bool)  # a regression has one class, the signal
    plan = settings.plan(False)
    for itree in range(settings.ntrees):
        if itree == 0:
            _set_targets(loss, booster, current, target - predicted)
        sample = booster.sample(signal, current)
        tree, importance = grow(plan, sample, itree)
        _leaf_fits(loss, tree, booster, target - predicted, settings.shrinkage)
        predicted = predicted + tree.respond(booster.values, False)
        _set_targets(loss, booster, current, target - predicted)
        booster.forest.errors.append(0.0)
        booster.add(tree, importance, start if itree == 0 else 1.0)
    return booster.finish()


def _set_targets(loss: RegressionLoss, booster: Booster, current: Any, residuals: Any) -> None:
    rows = booster.rows
    if len(rows):
        current[rows] = loss.targets(residuals[rows], booster.weights[rows])


def _leaf_fits(
    loss: RegressionLoss, tree: Tree, booster: Booster, residuals: Any, shrinkage: float
) -> None:
    """Each leaf's fit over its drawn events - an event drawn twice counting twice."""
    rows = booster.rows
    leaves = tree.leaves(booster.values[rows])
    for leaf in np.unique(leaves):
        here = rows[leaves == leaf]
        fit = loss.fit(residuals[here], booster.weights[here])
        tree.response[leaf] = np.float32(shrinkage * fit)


def adaboost_r2(settings: Settings, values: Any, target: Any, weights: Any) -> Forest:
    """``BoostType=AdaBoostR2``: regression trees, reweighted by how far each is off - or
    bagged, and each worth the same."""
    booster = Booster(settings, values, weights)
    signal = np.ones(len(values), dtype=bool)  # a regression has one class, the signal
    plan = settings.plan(False)
    for itree in range(settings.ntrees):
        tree, importance = grow(plan, booster.sample(signal, target), itree)
        if settings.boost == "Bagging":
            booster.forest.errors.append(0.0)
            booster.add(tree, importance, 1.0)
            continue
        deviation = np.abs(tree.respond(booster.values, False) - target)
        weight = _r2_boost(booster, deviation, len(tree.var))
        booster.add(tree, importance, max(weight, 0.0))
        if weight <= 0:
            break
    return booster.finish()


def _r2_error(loss: str, occurrence: Any, deviation: Any, largest: float) -> float:
    """The weighted loss of a tree over the drawn events, as a share of their weight."""
    total = running_sum(occurrence)
    if loss == "linear":
        return accumulate(0.0, occurrence, deviation) / largest / total
    if loss == "exponential":
        return running_sum(occurrence * (1 - np.exp(-deviation / largest)) / total)
    return accumulate(0.0, occurrence * deviation, deviation) / largest / largest / total


def _r2_boost(booster: Booster, deviation: Any, nodes: int) -> float:
    """``MethodBDT::AdaBoostR2``: the loss-weighted error, and each event's new weight."""
    rows = booster.rows
    occurrence = booster.weights[rows] * booster.boost[rows]
    largest = float(np.max(deviation[rows], initial=0.0)) or 1.0
    error = _r2_error(booster.settings.r2_loss, occurrence, deviation[rows], largest)
    if error >= 0.5:
        if nodes != 1:
            return -1.0
        error = 0.5
    error = abs(error)
    ratio = error / (1.0 - error)
    factor = ratio ** (1.0 - deviation / largest)
    factor = np.where(booster.weights > 0, factor, 1.0 / factor)
    left = booster.scale(factor[rows], rows, np.float32)
    norm = running_sum(occurrence) / running_sum(booster.weights[rows] * left)
    booster.scale(np.full(len(rows), norm), rows)
    booster.forest.errors.append(error)
    booster.recorded = (ratio, error)
    booster.forest.factors.extend(ratio ** (1.0 - deviation[rows] / largest))
    return float(np.log(1.0 / ratio))
