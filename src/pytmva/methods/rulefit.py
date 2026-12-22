"""``RuleFit``: a linear model of rules - the nodes of a forest of trees - and of the variables.

The rules come from :mod:`pytmva.rules`, the coefficients from :mod:`pytmva.rulefitting`'s
gradient-directed path, both TMVA's own, step for step; each variable's linear term is the
variable clipped to its ``LinQuantile`` quantiles and scaled to a spread of 0.4. Terms whose
importance - ``|a| sqrt(s(1 - s))`` for a rule of support ``s`` - is below ``MinImp`` of the
largest are dropped. Friedman's own program (``RuleFitModule=RFFriedman``) is not run.
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
from pymaths.contraction import accumulate

from .. import hists
from ..dataset import Events
from ..growing import Sample, running_sum
from ..method import Method
from ..rulefitting import Events as Terms
from ..rulefitting import GradientPath
from ..rules import Rule, distinct, make_forest, rule_matrix, tree_rules
from ..xmlfile import Node
from .rulefitio import (
    distances_histogram,
    print_model,
    print_summary,
    rule_columns,
    rules_apart,
)

__all__ = ["MethodRuleFit"]

#: The models there are: rules, rules and linear terms, linear terms.
MODELS = {"modrule": (True, False), "modrulelinear": (True, True), "modlinear": (False, True)}
#: The spread the rules are taken to have before their support is known.
SIGMA = 0.4
#: The average support of no rules.
SUPPORT = 0.8


def _quantile_edges(ordered: Any, weights: Any, wanted: float) -> tuple[float, float]:
    """``MakeLinearTerms``' clipping points: where ``wanted`` of the weight lies below, above."""
    last = len(ordered) - 1
    low = int(np.argmax(np.append(np.add.accumulate(weights) >= wanted, True)))
    high = int(np.argmax(np.append(np.add.accumulate(weights[::-1]) >= wanted, True)))
    return float(ordered[min(low, last)]), float(ordered[max(last - high, 0)])


class MethodRuleFit(Method):
    """``TMVA::MethodRuleFit``."""

    type_name = "RuleFit"
    defaults: ClassVar[dict[str, Any]] = {
        "GDTau": -1.0,
        "GDTauPrec": 0.01,
        "GDStep": 0.01,
        "GDNSteps": 10000,
        "GDErrScale": 1.1,
        "LinQuantile": 0.025,
        "GDPathEveFrac": 0.5,
        "GDValidEveFrac": 0.5,
        "fEventsMin": 0.1,
        "fEventsMax": 0.9,
        "nTrees": 20,
        "ForestType": "AdaBoost",
        "RuleMinDist": 0.001,
        "MinImp": 0.01,
        "Model": "ModRuleLinear",
        "RuleFitModule": "RFTMVA",
        "RFWorkDir": "./rulefit",
        "RFNrules": 2000,
        "RFNendnodes": 4,
    }

    def process_options(self) -> None:
        for name in ("RuleFitModule", "Model", "ForestType"):
            self.option_values[name] = str(self.opt(name)).lower()
        module = self.opt("RuleFitModule")
        if module != "rftmva":
            raise self.log.refuse(
                f"RuleFitModule={self.opt('RuleFitModule')} is Friedman's own RuleFit program, "
                "which xrdroot does not run; it has TMVA's module, RuleFitModule=RFTMVA"
            )
        model = self.opt("Model")
        if model not in MODELS:
            raise self.log.fatal(
                f"Model={self.opt('Model')} is not a RuleFit model; the models "
                "are ModRule, ModRuleLinear and ModLinear"
            )
        self.use_rules, self.use_linear = MODELS[model]
        self.rules: list[Rule] = []
        self.average_support, self.average_sigma = SUPPORT, SIGMA
        #: The linear terms as they were filled, the signal's and the background's of each.
        self.lin_hists: list[Any] = []

    # -- training -------------------------------------------------------------------------

    def train(self, events: Events) -> None:
        sample = Sample(
            np.asarray(events.values, dtype=np.float32),
            events.classes == self.dsi.GetSignalClassIndex(),
            np.asarray(events.weights, dtype=np.float64),
        )
        size = sample.values.shape[1]
        stats = self.handler.stats
        self.spreads = np.zeros(size) if stats is None else stats[1][:size]
        self.first = events.classes == 0
        generated, forest = 0, make_forest(sample, self.first, self.option_values, self.log)
        if self.use_rules:
            rules = [rule for tree in forest.trees for rule in tree_rules(tree)]
            generated = len(rules)
            self.rules = distinct(rules, self.spreads, float(self.opt("RuleMinDist")))
        self._linear_terms(sample)
        self.inside = rule_matrix(self.rules, sample.values)
        self._support(sample)
        print_summary(self, forest, generated)
        self._fit(sample)
        self._importance()
        print_model(self)
        if self.has_output:  # whose variables' directory TMVA looks for where it no longer is
            self.log.warning("No input variable directory found - BUG?")

    def _linear_terms(self, sample: Sample) -> None:
        """``MakeLinearTerms``: where each variable is clipped, and what it is scaled by."""
        size = sample.values.shape[1] if self.use_linear else 0
        self.lin_dm, self.lin_dp, self.lin_norm = (np.zeros(size) for _ in range(3))
        self.lin_coef, self.lin_importance = np.zeros(size), np.zeros(size)
        self.lin_ok, self.lin_hists = np.ones(size, dtype=bool), []
        total = running_sum(sample.weights)
        for v in range(size):
            column = sample.values[:, v].astype(np.float64)
            order = np.lexsort((~self.first, sample.weights, column))
            column, weights, first = column[order], sample.weights[order], self.first[order]
            low, high = _quantile_edges(column, weights, float(self.opt("LinQuantile")) * total)
            self.lin_dm[v], self.lin_dp[v] = low, high
            clipped = np.clip(column, low, high)
            mean = accumulate(0.0, weights, clipped)
            square = accumulate(0.0, weights * clipped, clipped)
            spread = np.sqrt((square - mean * mean / total) / (total - total / len(column)))
            self.lin_norm[v] = SIGMA / spread if spread > 0 else 1.0
            self._book_linear(v, clipped, weights * (1.0 / total), first)

    def _book_linear(self, v: int, clipped: Any, weights: Any, first: Any) -> None:
        """A variable as its linear term has it, of the second class and of the first, which TMVA
        takes for the signal and the background."""
        for name, title, chosen in (("sigvar", "sig", ~first), ("bkgvar", "bkg", first)):
            axis = hists.auto_axis(40, self.lin_dm[v], self.lin_dp[v], clipped[chosen])
            made = hists.book(f"{name}{v}", f"{title} temphist", *axis)
            made.fill(clipped[chosen], weight=weights[chosen])
            self.lin_hists.append(made)

    def _support(self, sample: Sample) -> None:
        """``CalcRuleSupport``: the share of the events each rule accepts, and of signal in it."""
        total, inside = running_sum(sample.weights), self.inside
        accepted = sample.weights @ inside
        signal = (sample.weights * sample.signal) @ inside
        for rule, every, kept in zip(self.rules, accepted, signal, strict=True):
            rule.support, rule.accepted = float(every / total), float(every)
            rule.sigma = float(np.sqrt(max(rule.support * (1.0 - rule.support), 0.0)))
            rule.purity = float(kept / every) if every > 0 else 0.0
        if self.rules:
            average = running_sum(np.array([rule.support for rule in self.rules]))
            self.average_support = average / len(self.rules)
            self.average_sigma = float(np.sqrt(self.average_support * (1.0 - self.average_support)))

    def _fit(self, sample: Sample) -> None:
        """``FitCoefficients``: the path followed over the first events, judged by the last."""
        values = sample.values.astype(np.float64)
        linear = np.zeros((len(sample), 0))
        if self.use_linear:
            linear = np.clip(values, self.lin_dm, self.lin_dp)
        truth, last = np.where(sample.signal, 1.0, -1.0), len(sample) - 1

        def of(rows: slice) -> Terms:
            return Terms(self.inside[rows], linear[rows], truth[rows], sample.weights[rows])

        path = of(slice(0, int(last * float(self.opt("GDPathEveFrac"))) + 1))
        valid = of(slice(last - int(last * float(self.opt("GDValidEveFrac"))), None))
        found = GradientPath(path, valid, self.lin_norm, self.option_values, self.log).fit()
        self.offset, self.lin_coef = float(found.offset), found.linear
        for rule, value in zip(self.rules, found.rules, strict=True):
            rule.coefficient = float(value)

    def _importance(self) -> None:
        """``CalcImportance``: each term's weight times its spread; weak ones dropped."""
        self.lin_importance = self.average_sigma * np.abs(self.lin_coef)
        for rule in self.rules:
            rule.importance = abs(rule.coefficient) * rule.sigma
        found = [*(rule.importance for rule in self.rules), *self.lin_importance]
        largest = float(max(found, default=0.0))
        self.reference = largest if largest > 0 else 1.0
        cut = float(self.opt("MinImp"))
        if self.rules and cut > 0:
            self._drop_weak(cut)
        self.lin_ok = self.lin_importance / self.reference > cut

    def _drop_weak(self, cut: float) -> None:
        """``CleanupRules``: the rules of less than ``cut`` of the largest importance go."""
        before = len(self.rules)
        strong = np.array([rule.importance / self.reference >= cut for rule in self.rules])
        self.rules = [rule for rule, kept in zip(self.rules, strong, strict=True) if kept]
        self.inside = self.inside[:, strong]
        self.log.info(
            f"Removed {before - len(self.rules)} out of a total of {before} rules with "
            f"importance < {cut:g}"
        )

    # -- evaluation -----------------------------------------------------------------------

    def evaluate(self, values: Any) -> Any:
        values = np.asarray(values, dtype=np.float64)
        output = np.full(len(values), self.offset)
        if self.rules:
            coefficients = np.array([rule.coefficient for rule in self.rules])
            output += rule_matrix(self.rules, values) @ coefficients
        if self.use_linear:
            clipped = np.clip(values, self.lin_dm, self.lin_dp)
            output += clipped @ (self.lin_coef * self.lin_ok * self.lin_norm)
        return output

    def variable_importance(self) -> Any:
        """``CalcVarImportance``: each rule's importance shared among its variables, plus linear."""
        found = np.zeros(self.dsi.GetNVariables())
        for rule in self.rules:
            for index in rule.cuts:
                found[index] += rule.importance / len(rule.cuts)
        if self.use_linear:
            found += self.lin_importance * self.lin_ok
        return found * (1.0 / found.max()) if found.max() > 0 else found

    def monitoring(self, output: Any, directory: str) -> None:
        """``MakeDebugHists`` and the ``MonitorNtuple``: the linear terms, how far the rules left
        are from one another, and what each of them is."""
        if output.silent:
            return
        self.log.info(f"{output.GetName()}:/{directory}")
        apart = rules_apart(self.rules, self.spreads)
        for histogram in [*self.lin_hists, distances_histogram(apart["dist"])]:
            output.write(directory, histogram)
        output.write_tree(directory, "RuleDistNtuple", apart, "RuleDist ntuple")
        monitored = rule_columns(self.rules, self.reference, self.inside.astype(bool), self.first)
        output.write_tree(directory, "MonitorNtuple_RuleFit", monitored, "RuleFit variables")

    def ranking(self) -> tuple[str, list[tuple[str, float]]]:
        labels = [v.label for v in self.dsi.variables]
        return "Importance", list(zip(labels, self.variable_importance(), strict=False))

    # -- the weight file ------------------------------------------------------------------

    def add_weights(self, node: Node) -> None:
        from .rulefitio import add_weights

        add_weights(self, node)

    def read_weights(self, node: Any) -> None:
        from .rulefitio import read_weights

        read_weights(self, node)
