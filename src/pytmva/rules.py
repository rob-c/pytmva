"""The rules of ``RuleFit``: every node of a forest of trees, as the cuts that lead to it.

A rule is a box - per variable an optional lower and upper cut, ``min < x`` and ``x < max`` as
``RuleCut::EvalEvent`` has them - and is 1 inside, 0 outside. The forest is grown as TMVA's
``RuleFit::MakeForest`` grows it, with the trees of :mod:`.growing`: ``nTrees`` of them, each's
nodes holding at least a share of the events drawn uniformly between ``fEventsMin`` and half
``fEventsMax``, the events reweighted by AdaBoost between trees.

Two of TMVA's ways are kept though they look like mistakes, because the model is made of what
they leave. A path that cuts a variable twice on one side keeps the *looser* of the two cuts;
and the daughter called right is taken to be above the cut, which it is not for a node whose
signal lies below it. Rules nearer one another than ``RuleMinDist`` - the cuts' distance in
units of each variable's RMS - are thinned to one, which of the two goes being a draw of the
session's ``gRandom``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pymaths.contraction import fmuladd

from .growing import Plan, Sample, grow, running_sum
from .hooks import TRandom3, global_random
from .log import CONFIG, Logger
from .shuffle import DefaultRandomEngine, shuffle
from .trees import Tree

__all__ = ["Forest", "Rule", "distance", "distinct", "make_forest", "rule_matrix", "tree_rules"]

#: ``Event::GetBoostWeight``: no boost weight is ever read as less than this.
LEAST_BOOST = 0.0001
#: How often a tree is grown again that has no cut, another share of the events drawn each time.
TRIES = 10
#: ``MethodRuleFit::Init``'s ``fNCuts``: how many cuts of each variable a node tries.
CUTS = 20

#: What TMVA says of a forest short of a tree.
FAILED = (
    "------------------------------------------------------------------",
    f" Failed growing a tree even after {TRIES} trials",
    " Possible solutions: ",
    "   1. increase the number of training events",
    "   2. set a lower min fraction cut (fEventsMin)",
    "   3. maybe also decrease the max fraction cut (fEventsMax)",
    " If the above warning occurs rarely only, it can be ignored",
    "------------------------------------------------------------------",
)


@dataclass
class Rule:
    """One rule: its cuts, ``{variable: (low, high)}`` with ``None`` for no cut, and its fit."""

    cuts: dict[int, tuple[float | None, float | None]] = field(default_factory=dict)
    coefficient: float = 0.0
    importance: float = 0.0
    support: float = 0.0
    sigma: float = 0.0
    #: The signal's share of what the rule accepts, and the weight of all it accepts.
    purity: float = 0.0
    accepted: float = 0.0

    @property
    def ncuts(self) -> int:
        """``GetNcuts``: how many limits the rule has, a variable having one or two."""
        return sum(limit is not None for cut in self.cuts.values() for limit in cut)

    @property
    def norm(self) -> float:
        """``fNorm``: one over the rule's spread, or one where it has none."""
        return 1.0 / self.sigma if self.sigma > 0 else 1.0

    def shape(self) -> tuple[tuple[int, bool, bool], ...]:
        """Which variables the rule cuts, and on which sides."""
        return tuple((k, low is None, high is None) for k, (low, high) in self.cuts.items())


def _loosest(path: list[tuple[int, float, int]]) -> dict[int, tuple[float | None, float | None]]:
    """``RuleCut::MakeCuts``: the cuts of a path, by variable, the looser of two on one side."""
    cuts: dict[int, tuple[float | None, float | None]] = {}
    for variable, value, side in sorted(path):
        low, high = cuts.get(variable, (None, None))
        if side > 0:
            low = value if low is None else min(low, value)
        else:
            high = value if high is None else max(high, value)
        cuts[variable] = (low, high)
    return cuts


def tree_rules(tree: Tree) -> list[Rule]:
    """``AddRule``: every node below the root, right before left, as the rule of its path."""
    found: list[Rule] = []
    stack: list[tuple[int, list[tuple[int, float, int]]]] = [(0, [])]
    while stack:
        node, path = stack.pop()
        if path:
            found.append(Rule(_loosest(path)))
        if tree.left[node] < 0:
            continue
        variable, value = int(tree.var[node]), float(tree.cut[node])
        stack.append((int(tree.left[node]), [*path, (variable, value, -1)]))
        stack.append((int(tree.right[node]), [*path, (variable, value, 1)]))
    return found


@dataclass
class Forest:
    """``RuleFit::MakeForest``: the trees, and how many events each was grown on."""

    trees: list[Tree]
    sampled: int


class _Grower:
    """The forest being grown: the events in the order they are drawn, and their boost weights."""

    def __init__(self, sample: Sample, first: Any, options: dict[str, Any], log: Logger) -> None:
        self.sample, self.first, self.log = sample, first, log
        self.boosted = str(options["ForestType"]).lower() != "random"
        self.low, self.high = float(options["fEventsMin"]), 0.5 * float(options["fEventsMax"])
        self.boost = np.ones(len(sample))
        self.random, self.engine = TRandom3(4357), DefaultRandomEngine()
        self.order = list(range(len(sample)))
        shuffle(self.order, self.engine)
        size = len(sample)
        share = 1.0 if self.boosted else min(0.5, (100.0 + 6.0 * np.sqrt(size)) / size)
        self.drawn = int(size * share)

    def tree(self) -> Tree | None:
        """A tree with a cut at least, or none if ten in a row have none."""
        if not self.boosted:
            shuffle(self.order, self.engine)
        size = self.sample.values.shape[1]
        for _ in range(TRIES):
            share = np.float32(100 * float(self.random.uniform(self.low, self.high)))
            plan = Plan(
                max_depth=9999999,
                min_node=float(share) / 100.0,
                cuts=CUTS,
                nvars=None if self.boosted else int(np.sqrt(size) + 0.6),
                poisson_nvars=False,
                threads=CONFIG.GetNCpu(),
            )
            rows = np.array(self.order[: self.drawn])
            weights = self.sample.weights * self.boost
            drawn = Sample(self.sample.values[rows], self.first[rows], weights[rows])
            made, _importance = grow(plan, drawn)
            if len(made.var) >= 3:
                return made
        for line in FAILED:
            self.log.warning(line)
        return None

    def reweight(self, tree: Tree) -> None:
        """``RuleFit::Boost``: what the tree has wrong weighs more, and all as much as before."""
        weights = self.sample.weights * self.boost
        wrong = (tree.respond(self.sample.values, True) > 0.5) != self.sample.signal
        total = running_sum(weights)
        error = running_sum(weights[wrong]) / total
        factor = (1.0 - error) / error if error > 0 else 1000.0
        held = np.maximum(LEAST_BOOST, self.boost)
        self.boost = np.where(wrong, held * factor, self.boost)
        scale = total / running_sum(self.sample.weights * self.boost)
        self.boost = np.maximum(LEAST_BOOST, self.boost) * scale


def make_forest(sample: Sample, first: Any, options: dict[str, Any], log: Logger) -> Forest:
    """The forest of ``sample``, its trees parting the events of the ``first`` class from others."""
    grower = _Grower(sample, first, options, log)
    trees = []
    for _ in range(int(options["nTrees"])):
        tree = grower.tree()
        if tree is not None:
            trees.append(tree)
            if grower.boosted:
                grower.reweight(tree)
    return Forest(trees, grower.drawn)


def distance(one: Rule, other: Rule, spreads: Any) -> float:
    """``Rule::RuleDist``: how far apart two rules' cuts are, or -1 where they cut otherwise.

    TMVA takes the variables' RMS where a transformation left them, so that where there is none
    every RMS is nothing, and any two rules cutting the same sides of the same variables are no
    distance apart.
    """
    if one.shape() != other.shape():
        return -1.0
    total = 0.0
    for variable, sides in one.cuts.items():
        spread = float(spreads[variable])
        apart = [
            (mine - theirs) / spread
            if spread > 0 and mine is not None and theirs is not None
            else 0.0
            for mine, theirs in zip(sides, other.cuts[variable], strict=True)
        ]
        total += fmuladd(apart[0], apart[0], apart[1] * apart[1])
    return float(np.sqrt(total))


def distinct(rules: list[Rule], spreads: Any, least: float) -> list[Rule]:
    """``RemoveSimilarRules``: one of each two rules nearer than ``least``, whichever is drawn.

    A rule drawn out is still compared with those after it, as TMVA goes on to compare it.
    """
    gone = np.zeros(len(rules), dtype=bool)
    for i, rule in enumerate(rules):
        if gone[i]:
            continue
        for k in range(i + 1, len(rules)):
            if not gone[k] and 0 <= distance(rule, rules[k], spreads) < least:
                gone[k if float(global_random().rndm()) > 0.5 else i] = True
    return [rule for rule, out in zip(rules, gone, strict=True) if not out]


def rule_matrix(rules: list[Rule], values: Any) -> Any:
    """Each rule's value for every event: a column of 0s and 1s per rule, all rules at once."""
    values = np.asarray(values, dtype=np.float64)
    inside = np.ones((len(values), len(rules)), dtype=bool)
    for column, rule in enumerate(rules):
        for index, (lower, upper) in rule.cuts.items():
            if lower is not None:
                inside[:, column] &= values[:, index] > lower
            if upper is not None:
                inside[:, column] &= values[:, index] < upper
    return inside.astype(np.float64)
