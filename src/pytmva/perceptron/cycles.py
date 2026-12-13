"""The training: ``NCycles`` epochs of either kind, and what TMVA notes of them on the way.

Every ``TestRate`` epochs the estimator of the training and of the test sample are worked
out, put in the histograms ``estimatorHistTrain`` and ``estimatorHistTest``, and tested for
convergence if that is asked for. The same estimator sets the noise the regulator assumes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pymaths.contraction import accumulate, fmuladd
from pyrandom import libm

from .. import hists
from ..log import Logger
from .monitoring import EpochMonitor
from .network import Perceptron
from .quasinewton import LineSearchFailed, QuasiNewton
from .regulator import Regulator
from .samples import Sample, draw_events
from .stepping import BackPropagation

__all__ = ["Convergence", "Cycles", "Settings", "estimator"]

#: Of the epochs, how many have passed when the learning rate falls faster.
LATE = 0.95
#: A regulator is updated once an epoch gains less than this share of what those since its
#: last update have.
SETTLED = 0.1
#: The epochs a regulator is left alone after the curvature was forgotten.
PATIENCE = 5
#: The share of the epochs in which the curvature is forgotten every ``ResetStep``.
FORGETFUL = 0.5


@dataclass
class Settings:
    """``MethodMLP``'s options that say how to train."""

    epochs: int = 500
    bfgs: bool = False
    learning_rate: float = 0.02
    decay_rate: float = 0.01
    test_rate: int = 10
    #: The events of a batch, or nought to change the weights after every event.
    batch: int = 0
    reset_step: int = 50
    tau: float = 3.0
    regulate: bool = False
    update_limit: int = 10000
    weight_range: float = 1.0
    sampling: float = 1.0
    sampling_epochs: float = 1.0
    sample_training: bool = True
    sample_testing: bool = False
    improvement: float = 1e-30
    steps: int = -1


def _deviations(answers: Any, sample: Sample, kind: str) -> Any:
    """How far each event's answer is from what it should be, as ``CalculateEstimator`` has it."""
    desired = sample.desired[sample.used]
    if kind == "entropy":
        with np.errstate(divide="ignore", invalid="ignore"):
            signal, output = desired[:, 0], answers[:, 0]
            logs = fmuladd(signal, libm.log(output), (1.0 - signal) * libm.log(1.0 - output))
            return -2.0 * logs
    off = desired - answers
    if kind == "softmax":
        # Each class's deviation replaces that of the one before, so the last one's is kept.
        return off[:, -1] * off[:, -1]
    total = np.zeros(len(off))
    for column in off.T:
        total = fmuladd(column, column, total)
    return total


def estimator(
    network: Perceptron, sample: Sample, kind: str, weight_range: float = 1.0
) -> float:
    """``CalculateEstimator``: the events' mean deviation from what they should be."""
    found = _deviations(network.outputs(sample.inputs[sample.used]), sample, kind)
    weights = sample.weights[sample.used]
    if np.float32(weight_range) >= 1:
        return accumulate(0.0, found, weights) / float(sample.total)
    # TMVA sorts the events by their deviation, behind as many of nothing at all, and keeps
    # those whose weights make up the range.
    single, weighing = found.astype(np.float32), weights.astype(np.float32)
    order = np.lexsort((weighing, single))
    reached = np.add.accumulate(weighing[order])
    whole = np.float32(np.float32(weight_range) * sample.total)
    kept = order[reached <= whole]
    shares = (weighing[kept] * single[kept]).astype(np.float64)
    return float(np.add.accumulate(np.append(0.0, shares))[-1]) / float(whole)


class Convergence:
    """``ConvergenceTest``: has the estimator stopped falling?"""

    def __init__(self, steps: int, improvement: float) -> None:
        self.steps, self.improvement = steps, np.float32(improvement)
        self.counter, self.value = -1, np.float32(np.finfo(np.float32).max)

    def reached(self, estimate: float) -> bool:
        """``HasConverged``, given the newest value."""
        if self.steps < 0 or self.improvement < 0:
            return False
        current = np.float32(estimate)
        if self.counter < 0:
            self.value = current
        if self.value - current <= self.improvement:
            self.counter += 1
        else:
            self.counter, self.value = 0, current
        return self.counter >= self.steps


@dataclass
class Cycles:
    """A network and what it is trained with; :meth:`run` trains it."""

    network: Perceptron
    kind: str
    settings: Settings
    training: Sample
    testing: Sample
    #: The method's generator, which has drawn the first weights and now orders the events.
    random: Any
    #: The data set's generator, which draws the events of an epoch that is not to see all.
    sampler: Any
    log: Logger
    #: Shown every estimate's network and sample, for ``EpochMonitoring``.
    watch: EpochMonitor | None = None
    #: The estimators noted: the epoch, the training sample's and the test sample's.
    history: list[tuple[int, float, float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.regulator = Regulator(self.network) if self.settings.regulate else None
        self.entropy = self.kind == "entropy"
        self.seen = {"training": self.training, "testing": self.testing}
        self.updates, self.gained = 0, 0.0

    def estimate(self, name: str, epoch: int = 0) -> float:
        """``CalculateEstimator``."""
        self._watched(name, epoch)
        return estimator(self.network, self.seen[name], self.kind, self.settings.weight_range)

    def _watched(self, name: str, epoch: int) -> None:
        if self.watch is not None:
            self.watch(self.network, self.seen[name], name, epoch)

    def run(self) -> None:
        """``BackPropagationMinimize`` or ``BFGSMinimize``."""
        settings = self.settings
        if settings.steps > 0:
            self.log.info("Inaccurate progress timing for MLP... ")
        train = self._quasi_newton() if settings.bfgs else self._back_propagation()
        converged = Convergence(settings.steps, settings.improvement)
        epoch = 0
        while epoch < settings.epochs:
            share = np.float32(np.float32(epoch) / np.float32(settings.epochs))
            sampling = share < np.float32(settings.sampling_epochs)
            self._choose(epoch, bool(sampling))
            with np.errstate(all="ignore"):  # a network may run off to infinity, as TMVA's does
                train(epoch)
            if (epoch + 1) % settings.test_rate == 0:
                found = self.estimate("training", epoch), self.estimate("testing", epoch)
                self.history.append((epoch + 1, *found))
                if converged.reached(found[1]):
                    if not sampling:
                        break
                    # All the events are still to be seen.
                    epoch = int(np.float32(settings.sampling_epochs) * np.float32(settings.epochs))
                    converged.counter = 0
            epoch += 1

    def _choose(self, epoch: int, sampling: bool) -> None:
        """The events this epoch sees of each sample, drawn anew whenever they are tested."""
        settings = self.settings
        if not sampling:
            self.seen = {"training": self.training, "testing": self.testing}
        elif epoch == 0 or (epoch + 1) % settings.test_rate == 0:
            if settings.sample_training:
                self.seen["training"] = self._drawn(self.training)
            if settings.sample_testing:
                self.seen["testing"] = self._drawn(self.testing)

    def _drawn(self, sample: Sample) -> Sample:
        events = draw_events(sample.count, self.settings.sampling, self.sampler)
        return sample if events is None else sample.chosen(events)

    # -- back propagation ----------------------------------------------------------------------

    def _back_propagation(self) -> Any:
        settings = self.settings
        steps = BackPropagation(
            self.network,
            self.kind,
            settings.learning_rate,
            settings.decay_rate,
            settings.batch,
        )
        late = int(settings.epochs * LATE) - 1

        def train(epoch: int) -> None:
            sample = self.seen["training"]
            steps.epoch(sample, self._order(sample.count))
            steps.slow_down(epoch >= late)

        return train

    def _order(self, count: int) -> list[int]:
        """``Shuffle``: each event in turn changes places with one drawn from all but the last."""
        order = list(range(count))
        drawn = (self.random.random(count) * (count - 1)).astype(np.int64).tolist()
        for position, other in enumerate(drawn):
            order[other], order[position] = order[position], order[other]
        return order

    # -- BFGS ----------------------------------------------------------------------------------

    def _quasi_newton(self) -> Any:
        settings = self.settings
        search = QuasiNewton(self.network, self.entropy, self.regulator, self.log)
        search.growth = settings.tau

        def train(epoch: int) -> None:
            early = epoch < FORGETFUL * settings.epochs
            reset = epoch % settings.reset_step == 0 and early
            try:
                gain = search.step(self.seen["training"], reset)
            except LineSearchFailed:
                raise self.log.fatal("Line search failed! Huge troubles somewhere...") from None
            if gain < 0:
                self.log.warning(f"\nnegative dError={gain:g}")
            self.gained += gain
            self._regulate(search, gain)

        return train

    def _regulate(self, search: QuasiNewton, gain: float) -> None:
        """The regulators brought up to date, once the epochs since the last time gain little."""
        settled = search.learned >= PATIENCE and abs(gain) < SETTLED * self.gained
        if self.regulator is None or self.updates >= self.settings.update_limit or not settled:
            return
        self.update(self.regulator)
        search.inverse, search.learned = np.eye(len(self.network.weights)), 0
        self.updates, self.gained = self.updates + 1, 0.0

    def update(self, regulator: Regulator) -> None:
        """``UpdateRegulators``, which estimates both samples afterwards to say what changed."""
        regulator.update(self.seen["training"], self.entropy, lambda: self.estimate("training"))
        self._watched("training", 0)
        self._watched("testing", 0)

    # -- what is written -----------------------------------------------------------------------

    def histograms(self) -> list[Any]:
        """``estimatorHistTrain`` and ``estimatorHistTest``: a bin for each time they were noted."""
        settings = self.settings
        rate, bins = settings.test_rate, settings.epochs // settings.test_rate
        low, made = rate // 2, []
        for name, title, column in (("Train", "training", 1), ("Test", "test", 2)):
            histogram = hists.book_empty(
                f"estimatorHist{name}", f"{title} estimator", bins, low, bins * rate + low
            )
            if self.history:
                noted = np.array(self.history, dtype=np.float64)
                histogram.fill(noted[:, 0], weight=noted[:, column])
            made.append(histogram)
        return made
