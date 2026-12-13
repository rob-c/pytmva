"""The Bayesian regulator: a prior on the weights, as strong as the training says it should be.

Each input has a regulator of its own, on the weights of its synapses, and each hidden layer
one for all of its. ``UpdateRegulators`` sets them from how well the events fix the weights,
which the inverse of the Hessian says.
"""

from __future__ import annotations

import sys
from typing import Any

import numpy as np
from pymaths.contraction import accumulate, fmuladd
from pymaths.linalg.lu import Singular, decompose_lu, invert_lu

from .network import Perceptron, summed_events
from .samples import Sample

__all__ = ["Regulator", "inverse_hessian"]

#: Added to the Hessian's diagonal where no regulator is, so that it can be inverted.
NUDGE = 1e-6


class Regulator:
    """``fRegulators``, ``fPrior`` and ``fPriorDev``."""

    def __init__(self, network: Perceptron) -> None:
        self.network = network
        inputs = network.shapes[0][0]
        owners = [np.repeat(np.arange(inputs), network.shapes[0][1])]
        for layer, (before, after) in enumerate(network.shapes[1:]):
            owners.append(np.full(before * after, inputs + layer))
        self.owner = np.concatenate(owners)
        self.strengths = np.zeros(inputs + len(network.shapes) - 1)
        self.prior, self.slopes = 0.0, np.zeros(len(network.weights))

    def update_prior(self) -> None:
        """``UpdatePriors``: what the weights as they are cost, and how that changes with them."""
        weights, strengths = self.network.weights, self.strengths[self.owner]
        self.prior = accumulate(0.0, 0.5 * strengths * weights, weights)
        self.slopes = strengths * weights

    def update(self, sample: Sample, entropy: bool, estimate: Any) -> None:
        """``UpdateRegulators``."""
        weights, strengths = self.network.weights, self.strengths[self.owner]
        diagonal = np.diag(inverse_hessian(self.network, sample, entropy, strengths))
        gamma = np.float32(0)
        for kept in fmuladd(-strengths, diagonal, 1.0).tolist():
            gamma = np.float32(float(gamma) + kept)
        variance = 1.0 if entropy else self._variance(sample, gamma, estimate())
        for index in range(len(self.strengths)):
            mine = self.owner == index
            trace = float(np.add.accumulate(diagonal[mine])[-1])
            size = accumulate(0.0, weights[mine], weights[mine])
            below = fmuladd(variance, trace, size)
            above = float(np.float32(variance * int(mine.sum())))
            self.strengths[index] = max(above / below, 0.0)

    @staticmethod
    def _variance(sample: Sample, gamma: Any, estimator: float) -> float:
        """The noise of the targets: the estimator, over the share of the events not fitted."""
        if sample.count > gamma:
            share = np.float32(1) - np.float32(gamma / np.float32(sample.count))
            return float(np.float32(estimator / float(share)))
        return float(np.float32(estimator))


def inverse_hessian(
    network: Perceptron, sample: Sample, entropy: bool, strengths: Any = None
) -> Any:
    """``GetApproxInvHessian``: the Hessian of the first output, from its slopes, inverted."""
    active, sums = network.forward(sample.inputs)
    errors = np.tile(network.errors, (sample.count, 1))
    errors[:, 0] = 1.0 / network.last.slope(sums[-1], active[-1])[:, 0]
    network.errors[:] = errors[-1]
    deltas = network.backward(active, sums, errors)
    slopes = np.hstack(
        [
            (one[:, :, None] * delta[:, None, :]).reshape(sample.count, -1)
            for one, delta in zip(active[:-1], deltas, strict=True)
        ]
    )
    scale = active[-1][:, :1] * (1.0 - active[-1][:, :1]) if entropy else 1.0
    hessian = summed_events(scale * slopes, slopes)
    hessian[np.diag_indices(len(hessian))] += NUDGE if strengths is None else strengths
    return _inverted(hessian)


def _inverted(matrix: Any) -> Any:
    """``TMatrixD::Invert``, which a matrix too near to having no inverse is left half done by.

    With a pivot below the tolerance it says so and stops, and the matrix is then its own
    triangular factors, whose diagonal the regulators are worked out from all the same.
    """
    tolerance = float(np.finfo(np.float64).eps)
    try:
        factors = decompose_lu(matrix, tolerance)
    except Singular:
        print("Error in <TDecompLU::InvertLU>: matrix is singular", file=sys.stderr)
        return matrix
    if not factors.zeros:
        return invert_lu(factors)
    print(
        f"Error in <TDecompLU::InvertLU>: matrix is singular, {factors.zeros} diag elements "
        f"< tolerance of {tolerance:.4e}",
        file=sys.stderr,
    )
    return factors.lu
