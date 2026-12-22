"""What a training writes beside its weights, against the histograms ROOT 6.40.04 writes."""

from __future__ import annotations

import numpy as np
import pytest

from pytmva import Factory, Types, genetic, hists, hooks, pdf
from pytmva.cutsfit import CutTable
from pytmva.handler import TransformationHandler
from pytmva.log import CONFIG, Logger
from pytmva.plots import plot_variables
from trees import Folder, loader, multiclass_loader, trained


@pytest.fixture(autouse=True)
def _here(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(CONFIG, "silent", False)  # as a silent factory before this leaves it not
    monkeypatch.setattr(hooks, "_SPEC_OF", lambda name, values: None)


def booked(kind: int, options: str, sample: object, analysis: str = "Classification") -> dict:
    """What a training leaves in the output file, all of it."""
    kept: dict = {}
    factory = Factory("job", Folder("out", kept), f"!V:!Color:AnalysisType={analysis}")
    factory.BookMethod(sample, kind, "M", options)
    factory.TrainAllMethods()
    factory.TestAllMethods()
    factory.EvaluateAllMethods()
    return kept


def test_the_cuts_histogram_counts_every_box_that_was_ever_the_best():
    left = booked(Types.kCuts, "FitMethod=MC:SampleSize=3000:Seed=5", loader())
    found = {path.rpartition("/")[2]: what for path, what in left.items()}
    assert found["MVA_M_effBvsSLocal"]._core["fEntries"] == 239.0
    # Set once to begin with and once when evaluated; the training's only where a bin holds its own.
    assert found["MVA_M_effBvsS"]._core["fEntries"] == 200.0
    training = found["MVA_M_trainingEffBvsS"]
    held = np.count_nonzero(hists.bins(training)[1:-1] != np.float32(-0.1))
    assert training._core["fEntries"] == 100.0 + held


def test_a_box_no_better_than_its_bins_is_not_counted():
    table = CutTable(nbins=4, nvar=1)
    box = np.zeros((5, 1))
    table.offer(np.full(5, 0.3), np.array([0.5, 0.5, 0.2, 0.4, 0.1]), box, box + 1)
    assert table.entries == 4 + 3 and table.effb[1] == 0.1


def test_the_inputs_are_plotted_with_the_weights_rounded_to_floats():
    sample = loader()
    events = sample.dataset().train
    events.weights = events.weights / 3.0
    stats = [np.array(one) for one in ([0.0] * 3, [1.0] * 3, [-5.0] * 3, [5.0] * 3)]
    made = plot_variables(sample.info, events, stats)
    profile = next(one for one in made.correlations if one.classname == "TProfile")
    single = events.weights[events.classes == 0].astype(np.float32).astype(np.float64)
    assert np.sum(profile.bin_entries()) == pytest.approx(single.sum(), rel=1e-12)


def test_the_list_of_ranked_inputs_is_headed_among_several_classes_though_empty(capsys):
    booked(Types.kMLP, "NCycles=1:HiddenLayers=2", multiclass_loader(), "Multiclass")
    assert "Ranking input variables (method unspecific)..." in capsys.readouterr().out


class _Steps(genetic.IFitterTarget):
    """How many whole steps a straight line is from eleven points: a fit with many equals."""

    tried = 0

    def EstimatorFunction(self, parameters):
        self.tried += 1
        return float(sum(abs(int(parameters[0] * x + parameters[1] - 3.0 * x)) for x in range(11)))


def test_the_genetic_fitter_takes_roots_path_once_its_store_is_not_seeded_by_the_clock(monkeypatch):
    """ROOT seeds the population that collects each cycle's best with 0, a new seed every run."""
    real = genetic.GeneticAlgorithm
    monkeypatch.setattr(
        genetic,
        "GeneticAlgorithm",
        lambda target, size, ranges, seed=0: real(target, size, ranges, seed or 11),
    )
    target, found = _Steps(), genetic.FactorVector()
    ranges = [genetic.Interval(-10, 10), genetic.Interval(-10, 10)]
    options = "Cycles=2:PopSize=30:SaveBestGen=2:Steps=5:Seed=7"
    assert genetic.GeneticFitter(target, "fit", ranges, options).Run(found) == 6.0
    assert (target.tried, list(found)) == (556, [3.3452153764665127, -1.2099737906828523])


def test_the_variables_are_plotted_as_the_method_left_them_transformed():
    """A likelihood asks for the background's transformation last, and so plots with it."""
    sample = loader()
    left = booked(Types.kLikelihood, "VarTransform=PCA:PDFInterpol=Spline2:Nsmooth=0", sample)
    plotted = left["out/ds/Method_Likelihood/M/x__Signal"]
    handler = TransformationHandler(sample.info, "check")
    handler.create("PCA", Logger("check"))
    handler.prepare(sample.dataset().train)
    of_background = handler.apply(sample.dataset().test, 1).values[:, 0]
    assert plotted.axes[0].low == np.float32(of_background.min())


def test_the_point_below_is_the_one_lower_bound_comes_upon_where_they_are_out_of_order():
    """The answers of ``TMVA::TSpline1``'s search, of four points of which the second is lowest."""
    xs, ys = np.array([0.2, 0.1, 0.4, 0.3]), np.array([1.0, 2.0, 4.0, 8.0])
    x = np.array([0.15, 0.25, 0.35, 0.45])
    assert pdf.spline1(xs, ys, x).tolist() == [
        2.333333333333333,
        3,
        3.6666666666666661,
        2.0000000000000009,
    ]


def test_the_words_a_rule_fit_is_asked_for_are_written_small():
    method = trained(Types.kRuleFit, "Model=ModRuleLinear:nTrees=5")
    assert method.opt("Model") == "modrulelinear" and method.opt("ForestType") == "adaboost"
