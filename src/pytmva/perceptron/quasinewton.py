"""``BFGSMinimize``: all the weights changed at once, along a direction that learns the curvature.

Each epoch takes the slope of the sample's error, turns it with an estimate of the inverse
Hessian that every epoch improves, and looks along the direction that gives for the lowest
error: in steps three times as long each time, and then at the bottom of a parabola.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pymaths.contraction import accumulate, fmuladd
from pymaths.linalg.product import multiply
from pyrandom import libm

from ..log import Logger
from .network import Perceptron, summed_events
from .regulator import Regulator
from .samples import Sample

__all__ = ["LineSearchFailed", "QuasiNewton", "event_errors", "sample_error"]

#: The steps a line search tries before it gives up, half of them the other way.
TRIES = 100
#: The shortest first step, the longest one, and the longest step there is.
SHORTEST, LONGEST, FARTHEST = 0.01, 2.0, 10000.0
#: The first step after a search that found nothing either way.
AFTER_FAILURE = 0.05


class LineSearchFailed(Exception):
    """Two line searches in a row found nothing lower, which TMVA ends the training for."""


def event_errors(answers: Any, desired: Any, entropy: bool) -> Any:
    """``GetCEErr``, or ``GetMSEErr`` of every output: how wrong the answers to each event are."""
    if entropy:
        with np.errstate(divide="ignore", invalid="ignore"):
            signal, output = desired[:, 0], answers[:, 0]
            return -fmuladd(signal, libm.log(output), (1.0 - signal) * libm.log(1.0 - output))
    total = np.zeros(len(answers))
    for answer, target in zip(answers.T, desired.T, strict=True):
        total = total + 0.5 * (answer - target) * (answer - target)
    return total


def sample_error(network: Perceptron, sample: Sample, entropy: bool) -> float:
    """``GetError``: the events' errors, weighted and added up, without the regulator's prior."""
    used = sample.used
    answers, weights = network.outputs(sample.inputs[used]), sample.weights[used]
    network.errors[:] = output_errors(answers[-1:], sample, used[-1:], entropy)[0]
    return accumulate(0.0, event_errors(answers, sample.desired[used], entropy), weights)


def output_errors(answers: Any, sample: Sample, used: Any, entropy: bool) -> Any:
    """``SimulateEvent``: the errors the output neurons are given for each event."""
    desired, weights = sample.desired[used], sample.weights[used, None]
    if entropy:
        with np.errstate(divide="ignore"):
            return -weights / (answers - 1.0 + desired)
    return (answers - desired) * weights


class QuasiNewton:
    """The search, and what it has learned of the error's shape."""

    def __init__(
        self, network: Perceptron, entropy: bool, regulator: Regulator | None, log: Logger
    ) -> None:
        self.network, self.entropy, self.regulator, self.log = network, entropy, regulator, log
        count = len(network.weights)
        self.slopes, self.moved = np.zeros(count), np.zeros(count)
        self.inverse, self.direction = np.eye(count), np.zeros(count)
        self.last_step = 0.0
        #: Epochs since the curvature was last forgotten, which regulating waits for.
        self.learned = 0

    def error(self, sample: Sample) -> float:
        prior = self.regulator.prior if self.regulator is not None else 0.0
        return sample_error(self.network, sample, self.entropy) + prior

    def gradient(self, sample: Sample) -> Any:
        """``ComputeDEDw``: the mean change of the error with each weight."""
        used = sample.used
        active, sums = self.network.forward(sample.inputs[used])
        errors = output_errors(active[-1], sample, used, self.entropy)
        self.network.errors[:] = errors[-1]
        deltas = self.network.backward(active, sums, errors)
        pairs = zip(active[:-1], deltas, strict=True)
        total = np.concatenate([summed_events(one, delta).ravel() for one, delta in pairs])
        if self.regulator is not None:
            total = total + self.regulator.slopes
        return total / len(used)

    def restart(self) -> None:
        """Down the steepest slope, with nothing known of the curvature."""
        self.direction = -self.slopes
        self.inverse, self.learned = np.eye(len(self.slopes)), 0

    def improve(self, change: Any) -> bool:
        """``GetHessian``: the inverse Hessian corrected by what the last step did to the slope."""
        across = _column(change[None], self.moved)[0]
        if across == 0.0:
            return False
        turned, back = _column(self.inverse, change), multiply(change[None], self.inverse)[0]
        inverted = 1.0 / float(across)
        factor = fmuladd(float(_column(change[None], turned)[0]), inverted, 1.0)
        result = np.outer(self.moved, self.moved) * factor
        result -= np.outer(self.moved, back) + np.outer(turned, self.moved)
        result *= inverted
        self.inverse = self.inverse + result
        return True

    def step(self, sample: Sample, reset: bool) -> float:
        """One epoch, the weights moved to the lowest error found: how much lower it is."""
        if self.regulator is not None:
            self.regulator.update_prior()
            self.learned += 1
        before, self.slopes = self.slopes, self.gradient(sample)
        change = -before + self.slopes
        if reset or not self.improve(change):
            self.restart()
        else:
            self.direction = -_column(self.inverse, self.slopes)
        if accumulate(0.0, self.direction, self.slopes) > 0:
            self.restart()
        gained = self.search(sample)
        if gained is None:
            self.restart()
            gained = self.search(sample)
        if gained is None:
            raise LineSearchFailed
        return gained

    # -- the line search -----------------------------------------------------------------------

    def move(self, origin: Any, step: float) -> None:
        """``SetDirWeights``."""
        self.network.weights[:] = fmuladd(self.direction, step, origin)
        if self.regulator is not None:
            self.regulator.update_prior()

    def search(self, sample: Sample) -> float | None:
        """``LineSearch``: the relative gain of the step taken, or nothing if none was found."""
        origin = self.network.weights.copy()
        at_origin = self.error(sample)
        first = min(max(self.last_step, SHORTEST), LONGEST)

        def error_at(step: float) -> float:
            self.move(origin, step)
            return self.error(sample)

        bracket = self._bracket(error_at, at_origin, first)
        if bracket is None:
            self.move(origin, 0.0)
            return None
        # Only three steps the right way make a parabola worth its bottom.
        best = _bottom(*bracket) if min(step for step, _ in bracket) > 0 else bracket[1][0]
        self.last_step = min(best, FARTHEST)
        found = error_at(self.last_step)
        if found > bracket[0][1]:
            self._worse(bracket, found)
        self.moved = self.network.weights - origin
        return (at_origin - found) / found

    def _worse(self, bracket: Any, found: float) -> None:
        (near, low), (step, _), (far, _) = bracket
        self.log.warning(
            f"Line search increased error! Something is wrong.fLastAlpha={self.last_step:g}"
            f"al123={near:g} {step:g} {far:g} err1={low:g} errfinal={found:g}"
        )

    def _bracket(self, error_at: Any, at_origin: float, first: float) -> Any:
        """Three steps and their errors, the middle one the lowest, or nothing."""
        points = [(0.0, at_origin), (first, error_at(first))]
        if at_origin > points[1][1]:
            return self._outwards(error_at, points)
        return self._inwards(error_at, points[0], points[1], first)

    def _outwards(self, error_at: Any, points: Any) -> Any:
        for _ in range(TRIES):
            step = points[-1][0] * self.growth
            points.append((step, error_at(step)))
            if points[-1][1] > points[-2][1]:
                return points[-3:]
        return None

    def _inwards(self, error_at: Any, origin: Any, far: Any, first: float) -> Any:
        step = far[0]
        for tried in range(TRIES):
            step /= self.growth
            if tried == TRIES // 2:
                self.log.warning(
                    "linesearch, starting to investigate direction opposite of steepestDIR"
                )
                step = -first
            found = (step, error_at(step))
            if origin[1] > found[1]:
                return [origin, found, far]
            far = found
        self.log.warning("linesearch, failed even in opposite direction of steepestDIR")
        self.last_step = AFTER_FAILURE
        return None

    #: ``Tau``: how many times longer each step of a search is than the one before.
    growth = 3.0


def _column(matrix: Any, vector: Any) -> Any:
    """``matrix`` times a matrix of one column, whose every product is fused into its sum -
    unlike a vector's, which the compiled loop takes several at a time."""
    return multiply(matrix, vector[:, None])[:, 0]


def _bottom(near: Any, middle: Any, far: Any) -> float:
    """Where the parabola through three points is lowest."""
    (a, at_a), (b, at_b), (c, at_c) = near, middle, far
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = np.float64(at_c - at_b) / (c - b) - np.float64(at_b - at_a) / (b - a)
        return float(0.5 * (a + c - np.float64(at_c - at_a) / slope))
