"""``RuleFitParams``: the coefficients of the rules and linear terms, by a gradient-directed path.

The model is ``F = a0 + sum a_k r_k + sum b_j l_j``; its risk is the ramp loss ``(y - H(F))^2``,
``H`` clipping ``F`` to ``[-1, 1]`` and ``y`` being +1 for signal and -1 for background. Each
step moves the coefficients whose gradient is within ``tau`` of the largest along it - ``tau =
0`` is ridge-like, ``tau = 1`` lasso-like - and the path ends where the risk of the validation
events has been least. This is Friedman and Popescu's algorithm as TMVA has it, step for step:

* with ``GDTau=-1`` as many paths as ``GDTauPrec`` asks for are followed side by side for a
  thousand steps, those falling behind the best being given up at each look, and the path goes
  on from where the best of them is rather than from nothing;
* the offset follows the rules' averages alone, the linear terms' averages being taken before
  they have a coefficient and so nothing.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pymaths.contraction import fmuladd

from .log import Logger

__all__ = ["Events", "GradientPath", "Terms"]

#: How many steps apart the risks are looked at.
CHECK = 100
#: ``fGDTauScan``: how many steps the paths of different cut-offs are followed for.
SCAN = 1000
#: How few cut-offs left in the running end the scan.
FEW = 3
#: How often the path's risk may rise before its evolution is called chaotic.
RISES = 3
#: How many of the last risks tell whether it was still falling at the end.
LAST = 5

#: Why a path ended, as TMVA says it.
REASONS = ("clear minima found", "chaotic behaviour of risk", "end of loop reached")


@dataclass
class Events:
    """Some events as a path sees them: their terms' values, what each is, and its weight."""

    rules: Any
    linear: Any
    truth: Any
    weights: Any
    #: The events' whole weight, summed one by one.
    total: float = field(init=False)

    def __post_init__(self) -> None:
        self.total = float(np.add.accumulate(self.weights)[-1])

    def scores(self, terms: Terms) -> Any:
        """The model's value for each event - and for each of several models, a column each."""
        return self.rules @ terms.rules + self.linear @ terms.scaled + terms.offset

    def risk(self, terms: Terms) -> Any:
        """``Risk``: the mean loss of each model."""
        missed = (self.truth - np.clip(self.scores(terms), -1.0, 1.0).T) ** 2
        return missed @ self.weights / self.total


@dataclass
class Terms:
    """A model's coefficients, or those of several models at once, a column of each array each."""

    rules: Any
    linear: Any
    #: What each linear term is scaled by, a column if the models are several.
    norm: Any
    offset: Any

    @property
    def scaled(self) -> Any:
        return self.linear * self.norm

    def copy(self) -> Terms:
        return Terms(self.rules.copy(), self.linear.copy(), self.norm, self.offset)

    def only(self, which: Any) -> Terms:
        """Those of several models that ``which`` says, or the one it numbers."""
        norm = self.norm[:, 0] if np.ndim(which) == 0 else self.norm
        return Terms(self.rules[:, which], self.linear[:, which], norm, self.offset[which])


def _largest(gradient: Any) -> Any:
    """The largest gradient of any term of each model, or nothing where a model has no term."""
    return np.abs(gradient).max(axis=0) if len(gradient) else np.zeros(gradient.shape[1:])


class GradientPath:
    """The path that is followed over some events, and stopped by the risk of some others."""

    def __init__(
        self, path: Events, valid: Events, norm: Any, options: dict[str, Any], log: Logger
    ) -> None:
        self.path, self.valid, self.log = path, valid, log
        self.norm = np.asarray(norm, dtype=np.float64)
        self.steps = int(options["GDNSteps"])
        self.rate, self.scale = float(options["GDStep"]), float(options["GDErrScale"])
        self.tau, self.precision = float(options["GDTau"]), float(options["GDTauPrec"])
        self.average = path.weights @ path.rules / path.total
        sign = path.weights @ path.truth / path.total
        size = (path.rules.shape[1], path.linear.shape[1])
        self.terms = Terms(np.zeros(size[0]), np.zeros(size[1]), self.norm, -float(sign))

    def fit(self) -> Terms:
        """``MakeGDPath``: the model where the validation events' risk was least."""
        self.log.info(
            "GD path scan - the scan stops when the max num. of steps is reached or a min is found"
        )
        scanned = self._scan() if self.tau < 0 and int(1.0 / self.precision) >= 1 else 0
        self.log.info("Fitting model...")
        followed = _Followed(self)
        followed.run()
        followed.describe(scanned)
        return followed.best

    def _step(self, terms: Terms, tau: Any) -> None:
        """``MakeGradientVector`` and ``UpdateCoefficients``, of one model or several."""
        path = self.path
        scores = path.scores(terms)
        missed = (path.truth - scores.T) * (2.0 / path.total) * path.weights
        pull = np.where(np.abs(scores) < 1.0, missed.T, 0.0)
        gradients = path.rules.T @ pull, (path.linear.T @ pull) * terms.norm
        largest = np.maximum(_largest(gradients[0]), _largest(gradients[1]))
        rules, linear = (np.where(np.abs(g) >= largest * tau, g, 0.0) for g in gradients)
        terms.rules = fmuladd(self.rate, rules, terms.rules)
        terms.linear = terms.linear + self.rate * linear / terms.norm
        moved = largest > 0
        terms.offset = np.where(moved, -(self.average @ terms.rules), terms.offset)

    def _scan(self) -> int:
        """``FindGDTau``: the cut-off of least validation risk, its path the one to go on with."""
        self.log.info(
            "Estimating the cutoff parameter tau. The estimated time is a pessimistic maximum."
        )
        count = min(int(1.0 / self.precision) + 1, 100000)
        taus = np.minimum(np.arange(count) * (1.0 / (count - 1)), 1.0)
        start = self.terms
        terms = Terms(
            np.zeros((len(start.rules), count)),
            np.zeros((len(start.linear), count)),
            self.norm[:, None],
            np.full(count, start.offset),
        )
        best, started = 0, time.perf_counter()
        for step in range(SCAN):
            self._step(terms, taus)
            if step == 0 or (step + 1) % CHECK == 0:
                best, kept = _nearest(self.valid.risk(terms))
                best = int(np.count_nonzero(kept[:best]))
                taus, terms = taus[kept], terms.only(kept)
                if len(taus) <= FEW:
                    break
        self.tau, self.terms = float(taus[best]), terms.only(best)
        took = time.perf_counter() - started
        self.log.info(f"Best path found with tau = {self.tau:4.4f} after {took:.3g} sec      ")
        return SCAN


def _nearest(risks: Any) -> tuple[int, Any]:
    """``RiskPerfTst``: the first of the least risks, and which lie within a spread of it.

    The spread of risks that are all one may round to the root of less than nothing, which as
    in ROOT is no number, and none is further away than that.
    """
    count, total = len(risks), float(np.sum(risks))
    variance = (float(risks @ risks) - total * total / count) / (count - 1) if count > 1 else 0.0
    spread = np.sqrt(variance) if variance >= 0 else np.nan
    best = int(np.argmin(risks))
    return best, ~(risks > risks[best] + spread)


class _Followed:
    """A path being followed: the best model met, and the risks that say when to stop."""

    def __init__(self, path: GradientPath) -> None:
        self.path, self.log = path, path.log
        self.best, self.least, self.at = path.terms.copy(), 1e32, -1
        self.risk, self.rises, self.reason = 1e32, 0, 0
        self.last: list[tuple[float, float]] = []
        self.started = time.perf_counter()

    def run(self) -> None:
        """Steps until the validation risk has risen clear of its least, or the path gives out."""
        path, check = self.path, min(CHECK, self.path.steps)
        for step in range(path.steps):
            path._step(path.terms, path.tau)
            if (step == 0 or (step + 1) % check == 0) and self._looked(step):
                return
        self.reason = 2

    def _looked(self, step: int) -> bool:
        """Whether the path ends here, its risks seen."""
        path = self.path
        chaotic = self._rising(float(path.path.risk(path.terms)))
        error = float(path.valid.risk(path.terms))
        if error <= self.least:
            self.best, self.least, self.at = path.terms.copy(), error, step
        self.last = [*self.last[1 - LAST :], (step * path.rate, error)]
        if error > path.scale * self.least:
            return True
        self.reason = int(chaotic)
        return chaotic

    def _rising(self, risk: float) -> bool:
        """Whether the path's own risk has now risen once too often."""
        rose, self.risk = risk > self.risk, risk
        if not rose:
            return False
        self.rises += 1
        say = self.log.warning if self.rises == 1 else self.log.info
        say("Risk(i+1)>=Risk(i) in path")
        if self.rises <= RISES:
            return False
        self.log.warning("Chaotic behaviour of risk evolution")
        self.log.info("--- STOPPING MINIMISATION ---")
        self.log.info("This may be OK if minimum is already found")
        return True

    def _falling(self) -> bool:
        """Whether a line through the last risks slopes down."""
        x, y = np.array(self.last).T
        return bool(len(x) * float(x @ y) - float(x.sum()) * float(y.sum()) < 0)

    def describe(self, scanned: int) -> None:
        """What TMVA says of the path once it has ended."""
        log, dashes = self.log, "-" * 64
        (log.info if self.rises else log.warning)("")
        took = time.perf_counter() - self.started
        log.info(f"Minimisation elapsed time : {took:.3g} sec                      ")
        log.info(dashes)
        log.info(f"Found minimum at step {self.at + 1} with error = {self.least:g}")
        log.info(f"Reason for ending loop: {REASONS[self.reason]}")
        log.info(dashes)
        if self.at / (scanned + self.path.steps) < 0.05:
            log.warning("Reached minimum early in the search")
            log.info("Check results and maybe decrease GDStep size")
        if self._falling():
            log.info("The error rate was still decreasing at the end of the path")
            log.info("Increase number of steps (GDNSteps).")
