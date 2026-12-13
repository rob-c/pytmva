"""``SVM``: TMVA's support vector machine, trained by its own sequential minimal optimisation.

``Kernel=RBF`` (``K = exp(-Gamma |x - y|^2)``), ``Polynomial``, ``MultiGauss``, or the ``Prod``
or ``Sum`` of those in ``KernelList``; the cost ``C``, weighted per class by the ratio of their
numbers of events and per event by its weight; and the tolerance ``Tol``. The output is
``1 / (1 + exp(f))`` of ``f = sum(alpha y K) - b``, or ``sum(alpha K) + b`` for a regression.
Everything is worked out in ``Float_t``, as TMVA keeps it, so the support vectors are TMVA's.
"""

from __future__ import annotations

import time
from typing import Any, ClassVar

import numpy as np

from ..dataset import Events
from ..floats import dot
from ..log import Logger
from ..method import CLASSIFICATION, REGRESSION, Method
from ..workingset import WorkingSet
from ..xmlfile import Node, children, floats, number

__all__ = ["Kernel", "MethodSVM"]

f32 = np.float32
#: How many events are put through the kernel at a time, so that their pairs fit in memory.
_CHUNK = 2000
#: What parts the kernels of a ``KernelList``, for each way of putting them together.
_JOINED = {"Prod": "*", "Sum": "+"}


class Kernel:
    """``SVKernelFunction``: the kernel between events, in the precision TMVA works it out in."""

    def __init__(self, kinds: list[str], join: str, gamma: float, gammas: list[float]) -> None:
        self.kinds, self.join = kinds, join
        self.gamma, self.gammas = f32(gamma), np.asarray(gammas, dtype=f32)
        self.theta, self.order = f32(1), 3

    def __call__(self, a: Any, b: Any) -> Any:
        """The kernel between every row of ``a`` and every row of ``b``."""
        a, b = np.asarray(a, dtype=f32), np.asarray(b, dtype=f32)
        made = [getattr(self, f"_{kind.lower()}")(a, b) for kind in self.kinds]
        total = made[0]
        for other in made[1:]:
            total = total + other if self.join == "Sum" else total * other
        return total

    def _apart(self, a: Any, b: Any) -> Any:
        return (x[:, None] - y[None, :] for x, y in zip(a.T, b.T, strict=True))

    def _rbf(self, a: Any, b: Any) -> Any:
        norm = dot(f32(0), ((apart, apart) for apart in self._apart(a, b)))
        return np.exp((-norm * self.gamma).astype(np.float64)).astype(f32)

    def _multigauss(self, a: Any, b: Any) -> Any:
        result = np.ones((len(a), len(b)), f32)
        for apart, gamma in zip(self._apart(a, b), self.gammas, strict=False):
            factor = np.exp((-apart * apart * gamma).astype(np.float64))
            result = (result.astype(np.float64) * factor).astype(f32)
        return result

    def _polynomial(self, a: Any, b: Any) -> Any:
        columns = zip(a.T, b.T, strict=True)
        product = dot(self.theta, ((x[:, None], y[None, :]) for x, y in columns))
        return np.power(product.astype(np.float64), self.order).astype(f32)


class MethodSVM(Method):
    """``TMVA::MethodSVM``."""

    type_name = "SVM"
    analyses = frozenset({CLASSIFICATION, REGRESSION})
    defaults: ClassVar[dict[str, Any]] = {
        "Kernel": "RBF",
        "Gamma": 1.0,
        "Order": 3,
        "Theta": 1.0,
        "GammaList": "",
        "Tune": "All",
        "KernelList": "None",
        "Loss": "hinge",
        "C": 1.0,
        "Tol": 0.01,
        "MaxIter": 1000,
    }

    def process_options(self) -> None:
        if self.analysis == REGRESSION and not self.options.given("C"):
            self.option_values["C"] = 0.002
        self.kind = str(self.opt("Kernel"))
        self.gamma, self.gamma_list = float(f32(self.opt("Gamma"))), str(self.opt("GammaList"))
        if self.kind == "MultiGauss" and not self.gamma_list:
            self.gamma_list = ",".join(["1"] * self.dsi.GetNVariables())
        self.theta, self.order = float(f32(self.opt("Theta"))), int(self.opt("Order"))
        self.kernel = self._kernel(self.kind)

    def _kernel(self, join: str) -> Kernel:
        """The kernel the options name, refused if one of those it is made of is not TMVA's."""
        kinds = [self.kind]
        if self.kind in _JOINED:
            kinds = str(self.opt("KernelList")).split(_JOINED[self.kind])
        for kind in kinds:
            if kind not in ("RBF", "Polynomial", "MultiGauss"):
                raise self.log.fatal(f"{kind} is not a recognised kernel function.")
        gammas = [float(x) for x in self.gamma_list.split(",") if x.strip()]
        if "MultiGauss" in kinds and len(gammas) < self.dsi.GetNVariables():
            raise self.log.fatal("Fewer gammas than input variables!")
        made = Kernel(kinds, join, self.gamma, gammas)
        made.theta, made.order = f32(self.theta), self.order
        return made

    def _costs(self, signal: Any, weights: Any) -> Any:
        """Each event's cost: the rarer class's are ``C``, the other's scaled by their ratio."""
        cost, nsig = float(f32(self.opt("C"))), int(signal.sum())
        nbkg = len(signal) - nsig
        scaled = cost * (nsig / nbkg)
        costs = (cost, scaled) if nsig < nbkg else (scaled, cost)
        chosen = np.where(signal, f32(costs[0]), f32(costs[1])).astype(np.float64)
        return (chosen * weights).astype(f32)

    def train(self, events: Events) -> None:
        if self.options.flag("IgnoreNegWeightsInTraining", False):
            raise self.log.fatal(
                "Mechanism to ignore events with negative weights in training not yet available "
                'for method: SVM --> please remove "IgnoreNegWeightsInTraining" option from '
                "booking string."
            )
        kept = events.weights != 0
        self.log.info(f"Building SVM Working Set...with {int(kept.sum())} event instances")
        train = self._train_regression if self.analysis == REGRESSION else self._train_classes
        train(events, kept)

    def _train_classes(self, events: Events, kept: Any) -> None:
        """The support vectors TMVA's own optimisation finds, which it starts from nothing."""
        signal = events.classes == self.dsi.GetSignalClassIndex()
        costs = self._costs(signal, events.weights)[kept]
        flags, values = np.where(signal, -1, 1)[kept], np.asarray(events.values, f32)[kept]
        start = time.perf_counter()
        matrix = np.concatenate([self.kernel(part, values) for part in _chunks(values)])
        working = WorkingSet(matrix, flags, costs, float(self.opt("Tol")))
        elapsed = time.perf_counter() - start
        self.log.info(f"Elapsed time for Working Set build: {elapsed:.3g} sec")
        self.log.info("Sorry, no computing time forecast available for SVM, please wait ...")
        start = time.perf_counter()
        working.solve(int(self.opt("MaxIter")), Logger("SVWorkingSet"))
        self.log.info(f"Elapsed time: {time.perf_counter() - start:.3g} sec" + " " * 42)
        self.places, self.bias = working.support, working.bias
        self.alphas, self.flags = working.alpha[self.places], working.flags[self.places]
        self.primed, self.vectors = np.zeros_like(self.alphas), values[self.places]

    def _train_regression(self, events: Events, kept: Any) -> None:
        """The support vectors of a regression, as scikit-learn finds them.

        ROOT's own training of one ends in a segmentation violation - it counts the events of
        a background class the data has not - so there is no answer of TMVA's to give.
        """
        try:
            from sklearn.svm import SVR
        except ImportError as why:  # pragma: no cover - scikit-learn comes with the tmva extra
            raise self.log.fatal(
                "Training an SVM regression needs scikit-learn, which is not installed; "
                "pip install xrdroot[tmva] installs it"
            ) from why
        values = np.asarray(events.values, f32)[kept]
        fitted = SVR(kernel=self.kernel, C=float(self.opt("C")), tol=float(self.opt("Tol")))
        fitted.fit(values, events.targets[kept, 0], sample_weight=events.weights[kept])
        dual = np.asarray(fitted.dual_coef_, dtype=f32)[0]
        self.places, self.bias = fitted.support_, float(f32(fitted.intercept_[0]))
        self.alphas, self.primed = np.maximum(dual, 0), np.maximum(-dual, 0)
        self.flags, self.vectors = np.full(len(dual), -1), values[self.places]

    @property
    def coefficients(self) -> Any:
        """What each support vector's kernel is multiplied by in the standalone class."""
        return (self.alphas - self.primed) * self.flags

    def _decision(self, values: Any) -> Any:
        """Every support vector's kernel times its factor, added up one after another."""
        factors = self.alphas * self.flags
        if self.analysis == REGRESSION:
            factors = self.alphas - self.primed
        sums = [np.zeros(0)]
        for part in _chunks(values):
            terms = factors[:, None] * self.kernel(self.vectors, part)
            sums.append(np.add.reduce(terms, 0, np.float64))
        return np.concatenate(sums)

    def evaluate(self, values: Any) -> Any:
        f = self._decision(values)
        if self.analysis == REGRESSION:
            return self.handler.inverse_targets((f + self.bias)[:, None])
        return 1.0 / (1.0 + np.exp(f - self.bias))

    def _ranges(self) -> tuple[Any, Any]:
        """Each variable's lowest and highest value, as the last transformation left them."""
        stats = self.handler.stats
        if stats is not None:
            return stats[2], stats[3]
        infos = self.dsi.variables
        return [info.minimum for info in infos], [info.maximum for info in infos]

    def add_weights(self, node: Node) -> None:
        weights = node.add(
            "Weights",
            fBparm=number(self.bias),
            fGamma=number(self.gamma),
            fGammaList=self.gamma_list if self.kind != "RBF" else "",
            fTheta=number(self.theta),
            fOrder=self.order,
            NSupVec=len(self.alphas),
        )
        columns = (self.places, self.flags, self.alphas, self.primed)
        for *head, vector in zip(*columns, self.vectors, strict=True):
            row = [*head, *vector]
            weights.add("SupportVector", Rows=1, Columns=len(row)).block(row, 15)
        infos = self.dsi.variables
        lows, highs = self._ranges()
        for tag, values in (("Maxima", highs), ("Minima", lows)):
            named = {f"Var{i}": number(value) for i, value in enumerate(values[: len(infos)])}
            weights.add(tag, **named)

    def read_weights(self, node: Any) -> None:
        self.bias, self.gamma = float(node.get("fBparm")), float(node.get("fGamma"))
        self.gamma_list = node.get("fGammaList") or self.gamma_list
        self.theta, self.order = float(node.get("fTheta")), int(node.get("fOrder"))
        # A product of kernels is read back as their sum: TMVA's own reading makes it so.
        self.kernel = self._kernel("Sum")
        rows = np.array([floats(item) for item in children(node, "SupportVector")], dtype=f32)
        if not len(rows):
            raise Logger("SVM").fatal("The weight file holds no support vectors")
        self.places, self.flags = rows[:, 0].astype(int), rows[:, 1]
        self.alphas, self.primed, self.vectors = rows[:, 2], rows[:, 3], rows[:, 4:]


def _chunks(values: Any) -> list[Any]:
    """``values``' rows, so many at a time."""
    return [values[at : at + _CHUNK] for at in range(0, len(values), _CHUNK)]
