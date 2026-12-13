"""What ``RuleFit`` prints of its ensemble and model, and its weight file, in TMVA's formats."""

from __future__ import annotations

from typing import Any

import numpy as np

from .. import hists
from ..rules import Forest, Rule, distance
from ..xmlfile import Node, children, number

__all__ = [
    "add_weights",
    "distances_histogram",
    "print_model",
    "print_summary",
    "read_weights",
    "rule_columns",
    "rules_apart",
]

#: ``ELearningModel``, as the weight file numbers it.
LEARNING = {(True, True): 0, (True, False): 1, (False, True): 2}
#: The members of the linear terms, against the attribute of the weight file each is.
LINEAR = {
    "lin_coef": "Coeff",
    "lin_norm": "Norm",
    "lin_dm": "DM",
    "lin_dp": "DP",
    "lin_importance": "Importance",
}
#: What is said in place of the weight of a linear term that was dropped.
LOW = "-> importance below threshold =  "
#: A rule of ``=`` signs.
BAR = "================================================================"
#: A rule of ``-`` signs.
DASHES = "----------------------------------------------------------------"


def _spread(values: Any) -> float:
    """The square root of ``ComputeVariance``, which of fewer than two values is nothing."""
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def print_summary(method: Any, forest: Forest, generated: int) -> None:
    """``PrintRuleGen``: the ensemble's summary."""
    log = method.log
    cuts = np.array([rule.ncuts for rule in method.rules], dtype=np.float64)
    log.header("-------------------RULE ENSEMBLE SUMMARY------------------------")
    boosted = method.opt("ForestType") != "random"
    log.info(f"Tree training method               : {'AdaBoost' if boosted else 'Random'}")
    log.info(f"Number of events per tree          : {forest.sampled}")
    log.info(f"Number of trees                    : {len(forest.trees)}")
    log.info(f"Number of generated rules          : {generated}")
    log.info(f"Idem, after cleanup                : {len(method.rules)}")
    log.info(f"Average number of cuts per rule    : {cuts.mean() if len(cuts) else 0:8.2f}")
    log.info(f"Spread in number of cuts per rules : {_spread(cuts):8.2f}")
    log.info(DASHES)
    log.info("")


def rules_apart(rules: list[Rule], spreads: Any) -> dict[str, Any]:
    """``RuleDistNtuple``: how far apart each two rules are that cut the same sides of the same
    variables, and how many cuts and variables the first of them has."""
    found = [
        (distance(rule, other, spreads), rule.ncuts, len(rule.cuts))
        for at, rule in enumerate(rules)
        for other in rules[at + 1 :]
    ]
    kept = np.array([row for row in found if row[0] > -0.5], dtype=np.float64).reshape(-1, 3)
    return {"dist": kept[:, 0], "ncuts": kept[:, 1], "nvars": kept[:, 2]}


def distances_histogram(distances: Any) -> Any:
    """``RuleDist``: the distances of the rules left, on an axis from the least to the largest -
    or, of none, between the numbers those were to be found from."""
    if len(distances):
        axis = hists.auto_axis(100, min(distances), max(distances), distances)
        made = hists.book("RuleDist", "Rule distances", *axis)
        made.fill(distances)
        return made
    made = hists.book("RuleDist", "Rule distances", 100, 0.0, 1.0)
    made._core["fXaxis"].update(fXmin=1000000.0, fXmax=-1.0)
    return made


def rule_columns(rules: list[Rule], reference: float, inside: Any, first: Any) -> dict[str, Any]:
    """``MonitorNtuple_RuleFit``: each rule's fit, and how the events it accepts are tagged - as
    signal, the first class, or as background - and what they are."""
    tagged = inside.sum(axis=0)
    share = (inside & first[:, None]).sum(axis=0) / np.maximum(tagged, 1)
    signal = np.array([rule.purity > 0.5 for rule in rules], dtype=bool)
    wrong = (tagged - (inside & first[:, None]).sum(axis=0)) / np.maximum(tagged, 1)
    return {
        "importance": np.array([rule.importance / reference for rule in rules]),
        "support": np.array([rule.support for rule in rules]),
        "coefficient": np.array([rule.coefficient for rule in rules]),
        "ncuts": np.array([rule.ncuts for rule in rules], dtype=np.int32),
        "nvars": np.array([len(rule.cuts) for rule in rules], dtype=np.int32),
        "type": np.where(signal, 1, -1).astype(np.int32),
        "ptag": tagged / len(first),
        "pss": np.where(signal, share, 0.0),
        "psb": np.where(signal, wrong, 0.0),
        "pbs": np.where(signal, 0.0, share),
        "pbb": np.where(signal, 0.0, wrong),
        "soversb": np.array([rule.purity for rule in rules]),
    }


def _cut_line(rule: Rule, labels: list[str]) -> list[str]:
    lines = []
    for number_, (index, (low, high)) in enumerate(sorted(rule.cuts.items()), start=1):
        text = f"            Cut {number_:2d} : "
        text += f"{low:10.3g} < " if low is not None else "             "
        text += labels[index]
        text += f" < {high:10.3g}" if high is not None else "             "
        lines.append(text)
    return lines


def print_model(method: Any) -> None:
    """``RuleEnsemble::Print``: the offset, the linear terms, and the ten most important rules."""
    log, labels = method.log, [v.label for v in method.dsi.variables]
    for line in ("", BAR, "                          M o d e l                             ", BAR):
        log.info(line)
    log.header(f"Offset (a0) = {method.offset:g}")
    if method.use_linear:
        _print_linear(method, labels)
    else:
        log.info("Linear terms were disabled")
    if method.use_rules and method.rules:
        _print_rules(method, labels)
    elif not method.use_rules:
        log.info("Rule terms were disabled")
    else:
        log.info("Even though rules were included in the model, none passed! 0")
    log.info(BAR)
    log.info("")


def _print_linear(method: Any, labels: list[str]) -> None:
    """The linear terms' table: each variable's weight and its share of the largest importance."""
    log, width = method.log, max(len(label) for label in labels)
    rule_ = "------------------------------------"
    log.info(rule_)
    log.info("Linear model (weights unnormalised)")
    log.info(rule_)
    log.info(f"{'Variable':>{width}} : {' Weights':>11} : Importance")
    log.info(rule_)
    for index, label in enumerate(labels):
        weight = method.lin_coef[index] * method.lin_norm[index]
        share = method.lin_importance[index] / method.reference
        told = f" :  {weight:10.3e} :  " if method.lin_ok[index] else LOW
        log.info(f"{label:>{max(width, 8)}}{told}{share:3.3f}")
    log.info(rule_)


def _print_rules(method: Any, labels: list[str]) -> None:
    """The ten most important rules, each's importance and cuts, and how many were not shown."""
    log = method.log
    log.info(f"Number of rules = {len(method.rules)}")
    shown = min(10, len(method.rules))
    log.info(f"Printing the first {shown} rules, ordered in importance.")
    ranked = sorted(((rule.importance, at) for at, rule in enumerate(method.rules)), reverse=True)
    for place, (_, at) in enumerate(ranked[:shown], start=1):
        rule = method.rules[at]
        log.info(f"Rule {place:4d} : Importance  = {rule.importance / method.reference:1.4f}")
        for line in _cut_line(rule, labels):
            log.info(line)
    rest = len(method.rules) - shown
    log.info("All rules printed" if not rest else f"Skipping the next {rest} rules")


def add_weights(method: Any, node: Node) -> None:
    """``RuleFit::AddXMLTo``: the ensemble, its rules and its linear terms."""
    weights = node.add(
        "Weights",
        NRules=len(method.rules),
        NLinear=len(method.lin_norm),
        LearningModel=LEARNING[(method.use_rules, method.use_linear)],
        ImportanceCut=number(method.opt("MinImp")),
        LinQuantile=number(method.opt("LinQuantile")),
        AverageSupport=number(method.average_support),
        AverageRuleSigma=number(method.average_sigma),
        Offset=number(method.offset),
    )
    for rule in method.rules:
        _add_rule(weights, rule, method.reference)
    _add_linear(weights, method)


def _add_rule(weights: Node, rule: Rule, reference: float) -> None:
    """``Rule::AddXMLTo``: a rule's fit and each of its cuts."""
    made = weights.add(
        "Rule",
        Importance=number(rule.importance),
        Ref=number(reference),
        Coeff=number(rule.coefficient),
        Support=number(rule.support),
        Sigma=number(rule.sigma),
        Norm=number(rule.norm),
        SSB=number(rule.purity),
        SSBNeve=number(rule.accepted),
        Nvars=len(rule.cuts),
    )
    for index, (low, high) in sorted(rule.cuts.items()):
        made.add(
            "Cut",
            Selector=index,
            Min=number(low or 0.0),
            Max=number(high or 0.0),
            DoMin="T" if low is not None else "F",
            DoMax="T" if high is not None else "F",
        )


def _add_linear(weights: Node, method: Any) -> None:
    """The linear terms, each marked ``OK`` unless it was dropped."""
    for v in range(len(method.lin_norm)):
        weights.add(
            "Linear",
            OK=int(method.lin_ok[v]),
            Coeff=number(method.lin_coef[v]),
            Norm=number(method.lin_norm[v]),
            DM=number(method.lin_dm[v]),
            DP=number(method.lin_dp[v]),
            Importance=number(method.lin_importance[v]),
        )


def read_weights(method: Any, node: Any) -> None:
    """``RuleFit::ReadFromXML``: TMVA's weight files as well as xrdroot's."""
    method.offset = float(node.get("Offset"))
    method.average_support = float(node.get("AverageSupport"))
    method.average_sigma = float(node.get("AverageRuleSigma"))
    method.rules = [_read_rule(item) for item in children(node, "Rule")]
    linear = children(node, "Linear")
    model = int(node.get("LearningModel"))
    method.use_rules, method.use_linear = next(k for k, at in LEARNING.items() if at == model)
    method.lin_ok = np.array([item.get("OK") == "1" for item in linear], dtype=bool)
    for name, key in LINEAR.items():
        setattr(method, name, np.array([float(str(item.get(key))) for item in linear]))


def _read_rule(item: Any) -> Rule:
    """One ``<Rule>``: its fit, and its cuts - those it does not make ``None``."""
    rule = Rule(
        coefficient=float(item.get("Coeff")),
        importance=float(item.get("Importance")),
        support=float(item.get("Support")),
        sigma=float(item.get("Sigma")),
        purity=float(item.get("SSB")),
        accepted=float(item.get("SSBNeve")),
    )
    for cut in children(item, "Cut"):
        low = float(str(cut.get("Min"))) if cut.get("DoMin") == "T" else None
        high = float(str(cut.get("Max"))) if cut.get("DoMax") == "T" else None
        rule.cuts[int(str(cut.get("Selector")))] = (low, high)
    return rule
