"""``LD`` and ``Fisher``: the linear discriminants, worked out in closed form as TMVA does.

``LD`` is the least-squares fit of the class (1 for signal, 0 for
background) - or of the targets, for a regression - to a linear function of
the variables; ``Fisher`` projects onto the axis that best separates the
class means given the covariance within the classes (``Method=Fisher``) or
of all events (``Mahalanobis``). Both are TMVA's sums and inversions,
event weights and all, so the coefficients are TMVA's to the last digits.
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
from pymaths.contraction import accumulate, fmuladd
from pymaths.linalg.lu import decompose_lu, invert_lu
from pymaths.linalg.product import multiply

from ..dataset import Events
from ..log import Logger
from ..method import CLASSIFICATION, REGRESSION, Method
from ..xmlfile import Node, children, number

__all__ = ["MethodFisher", "MethodLD", "coefficient_table", "formatted_values"]


def coefficient_table(labels: list[str], values: list[float]) -> list[str]:
    """The coefficients' table: ``Variable:  Coefficient:`` and the rows."""
    return formatted_values(labels, values, "Variable", "Coefficient", "{:+1.3f}")


def formatted_values(
    labels: list[str], values: list[float], title_vars: str, title_values: str, fmt: str
) -> list[str]:
    """``Tools::FormattedOutput`` of values: a titled column of names and one of values."""
    width = max([7, len(title_vars), *(len(label) for label in labels)])
    column = max(len(title_values) + 1, width)
    rule = "-" * (width + column + 3)
    rows = [rule, title_vars.rjust(width) + ":" + title_values.rjust(column + 1) + ":", rule]
    for label, value in zip(labels, values, strict=False):
        rows.append(label.rjust(width) + ":" + fmt.format(value).rjust(column + 1))
    return [*rows, rule]


def _print_coefficients(method: Method, title: str, values: list[float]) -> None:
    """``PrintCoefficients``: the table, and the transformations it applies to, as TMVA prints."""
    method.log.header(f"Results for {title} coefficients:")
    if method.handler.transforms:
        method.log.info("NOTE: The coefficients must be applied to TRANFORMED variables")
        method.log.info("  List of the transformation: ")
        for transform in method.handler.transforms:
            method.log.info(f"  -- {transform.name}")
    labels = [*(variable.label for variable in method.dsi.variables), "(offset)"]
    for line in coefficient_table(labels, values):
        method.log.info(line)


def _checked_inverse(matrix: Any, log: Logger, where: str) -> Any:
    """The inverse, after TMVA's warning of a nearly singular matrix, or its refusal of one."""
    determinant = abs(float(np.linalg.det(matrix)))
    if determinant < 10e-24:
        log.warning(
            f"<{where}> matrix is almost singular with determinant={determinant:g} did you use "
            "the variables that are linear combinations or highly correlated?"
        )
    if determinant < 10e-120:
        raise log.fatal(
            f"<{where}> matrix is singular with determinant={determinant:g} did you use the "
            "variables that are linear combinations?"
        )
    return invert_lu(decompose_lu(matrix, float(np.finfo(np.float64).eps)))


def _weighted_sums(left: Any, right: Any, weights: Any) -> Any:
    """``sum += a * b * weight`` over the events, for a column ``a`` and ``b`` of each matrix.

    The values are ``Float_t``, and so is the product of two of them; the sum is a double.
    """
    rows = [
        [accumulate(0.0, np.float32(a * b).astype(np.float64), weights) for b in right.T]
        for a in left.T
    ]
    return np.array(rows)


class MethodLD(Method):
    """``TMVA::MethodLD``: the linear discriminant, for classification and regression."""

    type_name = "LD"
    analyses = frozenset({CLASSIFICATION, REGRESSION})
    needs_data = True

    def train(self, events: Events) -> None:
        weights = events.weights
        if self.opt("IgnoreNegWeightsInTraining"):
            events = events.take(weights > 0)
            weights = events.weights
        weights = np.asarray(weights, dtype=np.float64)
        design = np.column_stack([np.ones(len(events)), events.values]).astype(np.float32)
        sums = _weighted_sums(design, design, weights)
        if self.analysis == REGRESSION:
            targets = np.asarray(events.targets, dtype=np.float32)
        else:
            targets = (events.classes == self.dsi.GetSignalClassIndex()).astype(np.float64)[:, None]
        right = np.array(
            [
                [accumulate(0.0, column, weights * target) for target in targets.T]
                for column in design.astype(np.float64).T
            ]
        )
        coefficients = multiply(_checked_inverse(sums, self.log, "GetCoeff"), right)
        if self.analysis != REGRESSION:
            parts = coefficients[1:, 0] * sums[0, 1:] / sums[0, 0]
            coefficients[0, 0] = float(np.add.accumulate(parts)[-1]) / -2.0
        self.coefficients = coefficients.T
        _print_coefficients(self, "LD", [*self.coefficients[0, 1:], self.coefficients[0, 0]])

    def evaluate(self, values: Any) -> Any:
        """``GetRegressionValues``: a ``Float_t``, rounded as each variable's part is added."""
        values = np.asarray(values, dtype=np.float32).astype(np.float64)
        output = np.tile(self.coefficients[:, 0].astype(np.float32), (len(values), 1))
        for index, column in enumerate(values.T, start=1):
            total = fmuladd(
                column[:, None], self.coefficients[None, :, index], output.astype(float)
            )
            output = total.astype(np.float32)
        if self.analysis != REGRESSION:
            return output[:, 0]
        return self.handler.inverse_targets(output)

    def ranking(self) -> tuple[str, list[tuple[str, float]]]:
        labels = [variable.label for variable in self.dsi.variables]
        return "Discr. power", list(zip(labels, np.abs(self.coefficients[0, 1:]), strict=False))

    def add_weights(self, node: Node) -> None:
        nout, ncoeff = self.coefficients.shape
        weights = node.add("Weights", NOut=nout, NCoeff=ncoeff)
        for out in range(nout):
            for index in range(ncoeff):
                weights.add(
                    "Coefficient",
                    IndexOut=out,
                    IndexCoeff=index,
                    Value=number(self.coefficients[out, index]),
                )

    def read_weights(self, node: Any) -> None:
        nout, ncoeff = int(node.get("NOut", 1)), int(node.get("NCoeff"))
        self.coefficients = np.zeros((nout, ncoeff))
        for item in children(node, "Coefficient"):
            out, index = int(item.get("IndexOut", 0)), int(item.get("IndexCoeff", 0))
            self.coefficients[out, index] = float(str(item.get("Value")))


class MethodFisher(Method):
    """``TMVA::MethodFisher``: Fisher's discriminant; with ``Method=Mahalanobis``, Mahalanobis'."""

    type_name = "Fisher"
    defaults: ClassVar[dict[str, Any]] = {"Method": "Fisher"}
    loose: ClassVar[dict[str, str]] = {"Fisher": "Method", "Mahalanobis": "Method"}

    def train(self, events: Events) -> None:
        signal = events.classes == self.dsi.GetSignalClassIndex()
        classes = _Classes(events.values, events.weights, signal)
        within, between = classes.within(), classes.between()
        covariance = within + between
        chosen = covariance if str(self.opt("Method")) == "Mahalanobis" else within
        inverse = _checked_inverse(chosen, self.log, "GetFisherCoeff")
        total_s, total_b = classes.totals
        factor = np.sqrt(total_s * total_b) / (total_s + total_b)
        mean_s, mean_b = classes.means
        self.coefficients = inverse @ (mean_s - mean_b) * factor
        self.offset = -float(np.dot(self.coefficients, mean_s + mean_b)) / 2.0
        diagonal = np.diag(covariance)
        self.power = np.where(
            diagonal != 0, np.diag(between) / np.where(diagonal != 0, diagonal, 1), 0
        )
        _print_coefficients(self, "Fisher", [*self.coefficients, self.offset])

    def evaluate(self, values: Any) -> Any:
        return self.offset + np.asarray(values) @ self.coefficients

    def ranking(self) -> tuple[str, list[tuple[str, float]]]:
        labels = [variable.label for variable in self.dsi.variables]
        return "Discr. power", list(zip(labels, self.power, strict=False))

    def add_weights(self, node: Node) -> None:
        weights = node.add("Weights", NCoeff=len(self.coefficients) + 1)
        weights.add("Coefficient", Index=0, Value=number(self.offset))
        for index, value in enumerate(self.coefficients, start=1):
            weights.add("Coefficient", Index=index, Value=number(value))

    def read_weights(self, node: Any) -> None:
        values = {
            int(str(item.get("Index"))): float(str(item.get("Value"))) for item in children(node)
        }
        self.offset = values.get(0, 0.0)
        self.coefficients = np.array([values[index] for index in range(1, len(values))])
        self.power = np.zeros(len(self.coefficients))


def _scatter(values: Any, weights: Any, mean: Any) -> Any:
    centred = values - mean
    return (centred * weights[:, None]).T @ centred


class _Classes:
    """``GetMean``: the signal's and background's weights and means, and the mean of all events."""

    def __init__(self, values: Any, weights: Any, signal: Any) -> None:
        self.parts = ((values[signal], weights[signal]), (values[~signal], weights[~signal]))
        self.totals = tuple(float(np.sum(w)) for _, w in self.parts)
        self.means = tuple(w @ v / t for (v, w), t in zip(self.parts, self.totals, strict=False))
        (v_s, w_s), (v_b, w_b) = self.parts
        self.mean = (w_s @ v_s + w_b @ v_b) / (self.totals[0] + self.totals[1])

    def within(self) -> Any:
        """``GetCov_WithinClass``: each class's scatter about its mean, over its weight, summed."""
        (v_s, w_s), (v_b, w_b) = self.parts
        within = _scatter(v_s, w_s, self.means[0]) / self.totals[0]
        return within + _scatter(v_b, w_b, self.means[1]) / self.totals[1]

    def between(self) -> Any:
        """``GetCov_BetweenClass``: the class means' scatter about the mean of all, weighted."""
        (total_s, total_b), (mean_s, mean_b), mean = self.totals, self.means, self.mean
        between = total_s * np.outer(mean_s - mean, mean_s - mean)
        return (between + total_b * np.outer(mean_b - mean, mean_b - mean)) / (total_s + total_b)
