"""RuleFit: its answers are ROOT 6.40.04's, for the samples of :mod:`trees`.

A forest is made of events in a shuffled order and of cuts drawn one after another, rules are
thinned by draws of ``gRandom``, and the path stops where one risk is less than another: any
of these done otherwise gives other rules, so the answers are the test of all of them.
"""

from __future__ import annotations

import array

import numpy as np
import pytest
from pymaths import contraction

from pytmva import Factory, Reader, Types, hooks
from pytmva.growing import Sample
from pytmva.log import CONFIG, Logger, TMVAError
from pytmva.methods.rulefitio import distances_histogram
from pytmva.output import Output
from pytmva.rulefitting import Events, GradientPath, _Followed, _nearest
from pytmva.rules import Rule, _loosest, distance, distinct, make_forest
from pytmva.shuffle import DefaultRandomEngine, draw_below, shuffle
from test_against_root import answers
from trees import VARIABLES, Folder, counting_loader, loader, negative_loader, trained, written

#: A path quick to follow.
PATH = {"GDStep": 0.01, "GDNSteps": 300, "GDErrScale": 1.1, "GDTau": 0.0, "GDTauPrec": 0.01}


@pytest.fixture(autouse=True)
def fresh(tmp_path, monkeypatch) -> None:
    """A folder to write to, fused sums as ROOT's arm64 build has them, and ``gRandom`` anew."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(contraction, "CONTRACTS", True)
    monkeypatch.setattr(hooks, "_GLOBAL_RANDOM", None)
    monkeypatch.setattr(hooks, "_OWN_RANDOM", None)


@pytest.mark.parametrize(
    ("data", "options", "expected"),
    [
        (
            loader,
            "nTrees=20:MinImp=0.001",
            [-0.26845647180587784, 0.4837280090115902, 0.17456362654129542, 0.7213305796494579],
        ),
        (
            loader,
            "Model=ModRule:nTrees=5:GDTau=0.4",
            [-0.36297358556963444, -0.36297358556963444, 0.8366783518330596, 0.38783967427102017],
        ),
        (
            loader,
            "Model=ModLinear:nTrees=5",
            [0.26969111098326054, 0.28359034258154797, 0.29401476628026363, 0.3044391899789792],
        ),
        (
            counting_loader,
            "nTrees=10",
            [0.5183920741705977, 0.5059863439400016, 0.3526707593283317, 0.7904571440810309],
        ),
        (
            negative_loader,
            "nTrees=10",
            [0.6656916992286787, 0.6692543645617265, 0.6719263635615124, 0.32296748881667303],
        ),
        (
            loader,
            "nTrees=4:GDNSteps=250:GDStep=0.1:RuleMinDist=0",
            [-0.17010092387013903, -0.2918708432024414, 1.4594011316553204, 0.4755974643563936],
        ),
        (
            loader,
            "nTrees=10:GDStep=2",
            [-0.2764984396934334, -0.2755246533070983, 1.2960576181654475, 5.2452147293101685],
        ),
    ],
)
def test_a_rule_fit_answers_as_roots_does(data, options, expected):
    trained(Types.kRuleFit, options, data())
    assert answers("EvaluateMVA", VARIABLES).tolist() == pytest.approx(expected, rel=1e-11)


def test_a_weight_file_is_read_back_whole():
    method = trained(Types.kRuleFit, "nTrees=5:MinImp=0.2:VarTransform=N")
    assert not method.lin_ok.all()
    reader = Reader("Silent:!Color")
    for name in VARIABLES:
        reader.AddVariable(name, array.array("f", [0.0]))
    read = reader.BookMVA("M", "ds/weights/job_M.weights.xml")
    assert read.rules == method.rules
    assert read.lin_ok.tolist() == method.lin_ok.tolist()
    assert read.average_support == method.average_support
    assert 'OK="0"' in written("weights.xml")


def test_a_random_forest_draws_its_events_and_its_variables_for_each_tree():
    method = trained(Types.kRuleFit, "ForestType=Random:nTrees=4:GDTau=0.5")
    assert method.rules


def _told(options: str, capsys, output: object = None) -> str:
    factory = Factory("job", output, "!V:!Silent:!Color:AnalysisType=Classification")
    CONFIG.silent = False
    factory.BookMethod(loader(), Types.kRuleFit, "M", options)
    capsys.readouterr()
    factory.TrainAllMethods()
    return capsys.readouterr().out


def test_what_is_dropped_from_the_model_is_told(capsys):
    printed = _told("nTrees=5:MinImp=0.5", capsys)
    assert "-> importance below threshold =  0." in printed
    assert "rules with importance < 0.5" in printed
    assert "No input variable directory found" not in printed


def test_a_rising_risk_is_warned_of_once_and_then_ends_the_path(capsys, monkeypatch):
    monkeypatch.setattr(CONFIG, "silent", False)
    line = _events(np.array([[1.0], [-1.0]]), np.array([1.0, -1.0]))
    followed = _Followed(GradientPath(line, line, np.ones(1), PATH, Logger("RuleFit")))
    assert [followed._rising(risk) for risk in (1.0, 2.0, 1.5, 2.5, 3.0)] == [False] * 5
    assert followed._rising(4.0)
    printed = capsys.readouterr().out
    assert [rose.startswith("<WARNING>") for rose in printed.splitlines() if "Risk(" in rose] == [
        *(True, False, False, False)
    ]
    assert "Chaotic behaviour of risk evolution" in printed


@pytest.mark.parametrize(
    ("options", "said"),
    [
        ("RuleFitModule=RFFriedman", "Friedman's own RuleFit"),
        ("Model=ModTree", "not a RuleFit model"),
    ],
)
def test_a_module_or_a_model_there_is_not_is_refused(options, said):
    with pytest.raises(TMVAError, match=said):
        trained(Types.kRuleFit, options)


def test_a_training_with_a_file_looks_in_vain_for_the_variables_directory(capsys, monkeypatch):
    monkeypatch.setattr(hooks, "_SPEC_OF", None)
    hooks.use_io_hooks(spec_of=lambda *_: None)
    printed = _told("nTrees=3:GDTau=0", capsys, _File())
    assert "No input variable directory found - BUG?" in printed
    assert "out.root:/ds/Method_RuleFit/M" in printed


def test_a_path_cut_short_says_it_was_still_falling(capsys):
    printed = _told("nTrees=5:GDTau=0.2:GDNSteps=300", capsys)
    assert "Reason for ending loop: end of loop reached" in printed
    assert "Increase number of steps (GDNSteps)." in printed


class _File(Folder):
    """A file in memory that a Factory writes to."""

    def __init__(self) -> None:
        super().__init__("out.root", {})


def test_the_rules_the_linear_terms_and_their_distances_are_written(monkeypatch):
    monkeypatch.setattr(hooks, "_SPEC_OF", None)
    hooks.use_io_hooks(spec_of=lambda *_: None)
    method = trained(Types.kRuleFit, "nTrees=10:MinImp=0:RuleMinDist=0.2:VarTransform=N")
    file = _File()
    method.monitoring(Output(file), "here")
    rules = file.kept["out.root/here/MonitorNtuple_RuleFit"]
    assert len(rules["support"]) == len(method.rules)
    told = rules["pss"] + rules["psb"] + rules["pbs"] + rules["pbb"]
    assert told == pytest.approx((rules["ptag"] > 0).astype(float))
    assert set(rules["type"]) == {-1, 1}
    assert max(rules["importance"]) <= 1.0
    apart = file.kept["out.root/here/RuleDistNtuple"]
    assert len(apart["dist"]) > 0 and min(apart["dist"]) >= 0.2
    assert file.kept["out.root/here/RuleDist"].entries == len(apart["dist"])
    terms = [file.kept[f"out.root/here/{side}var0"] for side in ("sig", "bkg")]
    assert [term.entries for term in terms] == [100, 100]


def test_nothing_is_written_where_there_is_no_file():
    trained(Types.kRuleFit, "nTrees=3:GDTau=0").monitoring(Output(None), "here")


def test_the_distances_of_no_rules_are_between_the_numbers_they_were_sought_from():
    empty = distances_histogram([])
    axis = empty._core["fXaxis"]
    assert (axis["fXmin"], axis["fXmax"]) == (1000000.0, -1.0)


def test_a_rule_keeps_the_looser_of_two_cuts_on_one_side_and_counts_every_limit():
    path = [(0, 1.0, 1), (0, 2.0, 1), (0, 3.0, -1), (0, 2.5, -1), (1, 0.5, -1)]
    rule = Rule(_loosest(path))
    assert rule.cuts == {0: (1.0, 3.0), 1: (None, 0.5)}
    assert rule.ncuts == 3 and rule.norm == 1.0


def test_rules_are_apart_by_their_cuts_in_spreads_and_not_at_all_if_they_cut_otherwise():
    one, other = Rule({0: (0.0, 1.0)}), Rule({0: (3.0, 5.0)})
    assert distance(one, other, [1.0]) == 5.0
    assert distance(one, other, [0.5]) == 10.0
    assert distance(one, other, [0.0]) == 0.0
    assert distance(one, Rule({0: (0.0, None)}), [1.0]) == -1.0


def test_a_rule_drawn_out_is_still_compared_with_those_after_it(monkeypatch):
    class Draws:
        def rndm(self) -> float:
            return 0.4

    monkeypatch.setattr(hooks, "_GLOBAL_RANDOM", None)
    hooks.use_random(Draws)
    rules = [Rule({0: (None, float(at))}) for at in (0, 0, 0, 5)]
    assert distinct(rules, [1.0], 0.001) == rules[2:]


def test_a_forest_that_cannot_cut_says_what_might_be_done(capsys, monkeypatch):
    monkeypatch.setattr(CONFIG, "silent", False)
    same = Sample(np.ones((20, 1), np.float32), np.arange(20) < 10, np.ones(20))
    options = {"ForestType": "adaboost", "fEventsMin": 0.1, "fEventsMax": 0.9, "nTrees": 2}
    forest = make_forest(same, same.signal, options, Logger("RuleFit"))
    assert forest.trees == []
    assert capsys.readouterr().out.count("Failed growing a tree even after 10 trials") == 2


def test_a_tree_with_nothing_wrong_weighs_what_it_has_right_as_before():
    values = np.arange(40, dtype=np.float32)[:, None]
    parted = Sample(values, values[:, 0] < 20, np.ones(40))
    options = {"ForestType": "adaboost", "fEventsMin": 0.1, "fEventsMax": 0.9, "nTrees": 2}
    assert len(make_forest(parted, parted.signal, options, Logger("RuleFit")).trees) == 2


def _events(features: object, truth: object) -> Events:
    return Events(np.zeros((len(truth), 0)), features, truth, np.ones(len(truth)))


def test_a_model_of_no_terms_stays_at_its_offset(monkeypatch):
    monkeypatch.setattr(CONFIG, "silent", True)
    truth = np.array([1.0, 1.0, 1.0, -1.0])
    nothing = _events(np.zeros((4, 0)), truth)
    options = {**PATH, "GDTau": -1.0}
    found = GradientPath(nothing, nothing, np.zeros(0), options, Logger("RuleFit")).fit()
    assert found.offset == -0.5 and len(found.rules) == 0


def test_one_cut_off_alone_is_not_searched_for(monkeypatch):
    monkeypatch.setattr(CONFIG, "silent", True)
    truth = np.array([1.0, 1.0, -1.0, -1.0])
    line = _events(np.array([[1.0], [0.5], [-0.5], [-1.0]]), truth)
    options = {**PATH, "GDTau": -1.0, "GDTauPrec": 2.0}
    path = GradientPath(line, line, np.ones(1), options, Logger("RuleFit"))
    assert path.fit().linear[0] > 0 and path.tau == -1.0


def test_risks_that_are_all_one_leave_every_cut_off_in_the_running():
    best, kept = _nearest(np.full(101, 0.1234567))
    assert best == 0 and kept.all()
    assert _nearest(np.array([0.5]))[1].tolist() == [True]


def test_the_default_random_engine_shuffles_as_libcxx_does():
    """``std::shuffle`` of 0 to 9 with a ``std::default_random_engine``."""
    engine, order = DefaultRandomEngine(), list(range(10))
    assert [engine() for _ in range(3)] == [48271, 182605794, 1291394886]
    shuffle(order, DefaultRandomEngine())
    assert order == [1, 6, 0, 3, 2, 5, 4, 9, 8, 7]


def test_the_only_value_there_is_takes_no_draw():
    assert draw_below(None, 1) == 0


def test_a_value_past_the_last_whole_run_of_bits_is_drawn_again():
    engine = DefaultRandomEngine()
    draws = iter([2147483646, 5])
    engine.__class__ = type("Told", (DefaultRandomEngine,), {"__call__": lambda _: next(draws)})
    assert engine.bits(30) == 4
