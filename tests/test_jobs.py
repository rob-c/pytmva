"""Whole jobs and the corners of the methods: what is settled, warned of, refused and written."""

from __future__ import annotations

import numpy as np
import pytest
from pymaths import contraction

from pytmva import Factory, Types, errfunc, floats, hists, libcxxsort
from pytmva.boosting import RegressionLoss
from pytmva.envelope import Classification
from pytmva.experimental import Compute, RReader
from pytmva.genetic import GeneticPopulation, Interval
from pytmva.growing import Plan, Sample, grow
from pytmva.log import Logger, TMVAError
from pytmva.methods.crossvalidation import MethodCrossValidation
from pytmva.workingset import WorkingSet
from trees import Folder, loader, multiclass_loader, regression_loader, trained, written


@pytest.fixture(autouse=True)
def _here(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def said(capsys) -> str:
    """Everything printed so far, its line breaks and margins dropped."""
    return " ".join(capsys.readouterr().out.split())


def booked(options: str, data=None, analysis: str = "Classification"):
    """A boosted decision tree booked aloud."""
    factory = Factory("job", None, f"!V:!Silent:!Color:AnalysisType={analysis}")
    return factory, factory.BookMethod(data or loader(), Types.kBDT, "M", options)


def test_randomised_trees_look_at_some_of_the_variables_and_are_not_pruned(capsys):
    factory, method = booked("NTrees=4:MaxDepth=3:UseRandomisedTrees:UseNvars=1")
    factory.TrainAllMethods()
    assert "Randomised trees use no pruning" in said(capsys)
    assert len({int(tree.var[0]) for tree in method.forest.trees}) > 1


@pytest.mark.parametrize("poisson", [True, False])
def test_a_tree_of_a_variable_a_node_uses_no_other_in_that_node(poisson):
    rng = np.random.default_rng(1)
    values = rng.normal(size=(200, 4)).astype(np.float32)
    sample = Sample(values, values.sum(axis=1) > 0, np.ones(200))
    plan = Plan(nvars=1, poisson_nvars=poisson, separation="misclassificationerror")
    tree, importance = grow(plan, sample, 5)
    assert len(tree.var) > 1
    assert importance.sum() == pytest.approx(1.0)


def test_a_sample_with_no_room_for_a_cut_is_one_leaf():
    same = Sample(np.zeros((20, 2), np.float32), np.arange(20) % 2 == 0, np.ones(20))
    for cuts in (20, -1):
        tree, importance = grow(Plan(cuts=cuts), same)
        assert len(tree.var) == 1
        assert not importance.any()


def test_a_regression_asked_for_every_cut_is_given_twenty(capsys):
    _, method = booked("NTrees=2:nCuts=-1", regression_loader(), "Regression")
    assert "I switch do default nCuts = 20" in said(capsys)
    assert method.settings().cuts == 20


def test_gradient_boosting_asked_for_every_cut_tries_two_hundred_and_says_so(capsys):
    factory, _ = booked("NTrees=2:BoostType=Grad:nCuts=-1")
    factory.TrainAllMethods()
    assert said(capsys).count("as this doesn't exist yet, I set it to 200 and use the grid") == 2


def test_the_envelope_trains_each_method_in_silence_and_writes_its_files(capsys, tmp_path):
    made = Classification(loader(), "!V:!Silent")
    made.BookMethod("Fisher", "F", "Fisher")
    made.BookMethod(Types.kCuts, "C", "FitMethod=MC:SampleSize=200")
    made.Evaluate()
    assert "Loading booked method: Fisher F" in said(capsys)
    assert {result.GetMethodTitle() for result in made.GetResults()} == {"F", "C"}
    files = {path.name for path in (tmp_path / "ds/weights").iterdir()}
    assert {"Classification_F.weights.xml", "Classification_F.class.C"} <= files


def test_an_envelope_told_to_keep_no_model_writes_none(tmp_path):
    made = Classification(loader(), "!V:Silent:!ModelPersistence")
    made.BookMethod("Fisher", "F", "Fisher")
    made.Evaluate()
    assert not list(tmp_path.rglob("*.weights.xml"))


def test_a_category_trains_a_method_for_each_region():
    factory = Factory("job", None, "!V:Silent:!Color:AnalysisType=Classification")
    method = factory.BookMethod(loader(spectator=True), Types.kCategory, "M", "")
    method.AddMethod("x<0", "x:y", Types.kFisher, "Low", "Fisher")
    method.AddMethod("x>=0", "", Types.kFisher, "High", "Fisher")
    factory.TrainAllMethods()
    text = written("weights.xml")
    assert 'Cut="x&lt;0"' in text and 'Variables="x:y"' in text
    first, second = (sub["method"] for sub in method.subs)
    assert first.n_train + second.n_train == 200


def test_the_options_of_a_method_the_declarations_do_not_name_are_listed_after_them():
    factory = Factory("job", None, "!V:Silent:!Color:AnalysisType=Classification")
    method = factory.BookMethod(loader(), Types.kCategory, "M", "")
    method.option_values["Extra"] = 3
    assert ("Extra", False, [3], "") in method.written_options()


@pytest.mark.parametrize(
    ("options", "complaint"),
    [
        ("Kernel=Cubic", "Cubic is not a recognised kernel function"),
        ("Kernel=MultiGauss:GammaList=1,2", "Fewer gammas than input variables"),
        ("IgnoreNegWeightsInTraining", "not yet available for method: SVM"),
    ],
)
def test_a_support_vector_machine_refuses_what_it_cannot_do(options, complaint, capsys):
    with pytest.raises(TMVAError, match=complaint):
        trained(Types.kSVM, options)


def test_a_regression_by_support_vectors_follows_its_target():
    method = trained(Types.kSVM, "Gamma=1:C=10:VarTransform=N", regression_loader(), "Regression")
    train = method.loader.dataset().train
    answers = np.ravel(method.mva(train))
    assert np.corrcoef(answers, train.targets[:, 0])[0, 1] > 0.9
    assert "<SupportVector " in written("weights.xml")


def test_support_vectors_of_variables_left_as_they_are_are_written_with_their_ranges():
    method = trained(Types.kSVM, "Gamma=0.25:MaxIter=2:VarTransform=None")
    assert method.handler.stats is None
    lowest = min(info.minimum for info in method.dsi.variables[:1])
    assert f'<Minima Var0="{lowest:.16e}"' in written("weights.xml")


def test_a_column_function_answers_numbers_and_a_batch_a_vector_for_each_entry():
    method = trained(Types.kFisher, "Fisher")
    train = method.loader.dataset().train
    read = RReader("ds/weights/job_M.weights.xml")
    function = Compute[2, "float"](read)
    columns = [train.values[:5, at] for at in range(len(read.names))]
    plain, rows = function(*columns), function.batched(*columns)
    assert plain.dtype == np.float32 and [row.tolist() for row in rows] == [[one] for one in plain]
    assert plain == pytest.approx(np.ravel(method.mva(train))[:5], rel=1e-6)


@pytest.mark.parametrize("fuses", [True, False])
def test_four_products_are_rounded_each_and_a_fifth_as_the_machine_adds_it(monkeypatch, fuses):
    monkeypatch.setattr(contraction, "CONTRACTS", fuses)
    f32 = np.float32
    a, b = f32(1.0) + f32(2.0**-12), f32(1.0) - f32(2.0**-12)
    exact = float(a) * float(b)
    assert floats.dot(f32(-1.0), [(a, b)]) == (f32(exact - 1.0) if fuses else f32(exact) - f32(1))
    assert floats.dot(f32(0.0), [(a, b)] * 4) == f32(4) * f32(exact)
    assert floats.fused(np.array([a]), b, f32(-1)).dtype == np.float32


def test_the_inverse_error_function_undoes_the_error_function():
    x = np.array([-0.999, -0.3, 0.0, 1e-9, 0.5, 0.99999])
    assert errfunc.erf(errfunc.erf_inverse(x)) == pytest.approx(x, abs=1e-9)


def test_a_working_set_stops_at_the_most_rounds_it_is_allowed(capsys):
    method = trained(Types.kSVM, "Gamma=0.25:MaxIter=1:VarTransform=Norm")
    capsys.readouterr()
    Factory("job", None, "!V:!Silent:!Color:AnalysisType=Classification")
    method.train(method.handler.apply(method.loader.dataset().train))
    assert "Max number of iterations exceeded" in said(capsys)


@pytest.mark.parametrize("fuses", [True, False])
def test_a_separable_working_set_is_settled_on_its_nearest_events(monkeypatch, fuses):
    monkeypatch.setattr(contraction, "CONTRACTS", fuses)
    places = np.array([-3.0, -1.0, 1.0, 3.0] * 2, np.float32)
    flags = np.where(places < 0, -1, 1)
    made = WorkingSet(
        np.outer(places, places).astype(np.float32), flags, np.ones(8, np.float32), 0.001
    )
    made.solve(100, Logger("SVWorkingSet"))
    slope = float(np.sum(made.alpha * flags * places))
    assert abs(slope) == pytest.approx(1.0, abs=0.01)
    assert made.bias == pytest.approx(0.0, abs=0.01)


def test_a_population_is_sorted_as_the_library_sorts():
    population = GeneticPopulation([Interval(0.0, 1.0)], 30)
    fitness = [float(index % 3) for index in range(30)]
    for genes, value in zip(population.genes, fitness, strict=True):
        genes.fitness = value
    before = list(population.genes)
    population.Sort()
    assert population.genes == [before[index] for index in libcxxsort.order(fitness)]


def test_a_likelihood_of_many_bins_has_its_nice_histograms_rebinned():
    class Kept:
        def __init__(self):
            self.made = []

        def GetName(self):
            return "out.root"

        def write(self, where, histogram):
            self.made.append(histogram)

    method, output = trained(Types.kLikelihood, "NAvEvtPerBin=1:Nbins=200"), Kept()
    method.monitoring(output, "here")
    nice = [h for h in output.made if h.name.endswith("_nice")]
    assert nice and all(h.axes[0].nbins == 40 for h in nice)
    assert isinstance(nice[0], hists.Histogram)


def writing(kind: int, options: str, data=None, analysis: str = "Classification", regions=()):
    """What a Factory writes of one method from its booking to its evaluation."""
    kept: dict = {}
    factory = Factory("job", Folder("out", kept), f"!V:Silent:!Color:AnalysisType={analysis}")
    method = factory.BookMethod(data or loader(), kind, "M", options)
    for cut in regions:
        method.AddMethod(cut, "", Types.kFisher, f"F{cut[1]}", "Fisher")
    factory.TrainAllMethods()
    factory.TestAllMethods()
    factory.EvaluateAllMethods()
    return kept


def test_the_boosting_of_several_classes_leaves_an_empty_ntuple(monkeypatch):
    seen = {}
    monkeypatch.setattr(
        "pytmva.output.Output.write_tree",
        lambda self, path, name, columns, title="": seen.update({name: columns}),
    )
    options = "NTrees=3:MaxDepth=2:BoostType=Grad"
    kept = writing(Types.kBDT, options, multiclass_loader(), "Multiclass")
    assert len(seen["MonitorNtuple"]["iTree"]) == 0
    assert any("/Method_BDT/M/" in path for path in kept)


def test_a_region_writes_its_method_beneath_the_category(monkeypatch):
    monkeypatch.setattr("pytmva.output.Output.write_tree", lambda *_, **__: None)
    kept = writing(Types.kCategory, "", regions=("x<0", "x>=0"))
    assert any(path.startswith("out/ds/Method_Category/M") for path in kept)


@pytest.mark.parametrize("boost", ["AdaBoost", "Grad"])
def test_boosting_that_skips_the_normalisation_starts_from_the_weights_given(boost):
    found = []
    for more in ("", ":SkipNormalization"):
        data = loader()
        data.PrepareTrainingAndTestTree("", "nTrain_Signal=50:SplitMode=Random:NormMode=None:!V")
        trained(Types.kBDT, f"NTrees=3:BoostType={boost}{more}", data)
        found.append(written("weights.xml").partition("<Weights")[2])
    assert found[0] != found[1]


@pytest.mark.parametrize(
    ("model", "missing"), [("ModRule", "NO LINEAR TERMS"), ("ModLinear", "NO RULES")]
)
def test_a_rule_fit_of_one_kind_of_term_says_in_its_class_it_has_none_of_the_other(model, missing):
    trained(Types.kRuleFit, f"Model={model}:nTrees=10:MinImp=0.5")
    assert missing in written("class.C")


def test_a_kernel_of_gaussians_is_of_one_width_unless_told():
    assert trained(Types.kSVM, "Kernel=MultiGauss:VarTransform=Norm").gamma_list == "1,1,1"


def test_events_of_both_classes_in_one_place_go_to_the_better_end_of_their_line():
    places = np.array([-1.0, -1.0, 1.0, 1.0, 0.5, 0.5, -0.5], np.float32)
    flags = np.array([-1, 1, 1, -1, 1, -1, -1])
    made = WorkingSet(
        np.outer(places, places).astype(np.float32), flags, np.ones(7, np.float32), 0.001
    )
    made.solve(50, Logger("SVWorkingSet"))
    assert np.all((made.alpha >= 0) & (made.alpha <= 1))
    assert float(np.sum(made.alpha * flags)) == pytest.approx(0.0, abs=1e-5)


def test_a_cross_validation_answers_events_and_not_bare_values():
    made = Factory("job", None, "!V:Silent:!Color:AnalysisType=Classification").BookMethod(
        loader(), Types.kFisher, "M", "Fisher"
    )
    method = MethodCrossValidation("job", "CV", made.dsi, "", "", made.analysis)
    with pytest.raises(TMVAError, match="which carry their spectators"):
        method.evaluate(np.zeros((1, 3)))


def test_a_tree_that_passes_over_its_first_variable_forgets_the_mean_of_its_target():
    values = np.column_stack([np.zeros(50), np.linspace(0, 1, 50)]).astype(np.float32)
    # The target changes just past the eleventh of the 21 bins' edges, so a cut can part it.
    sample = Sample(values, np.ones(50, bool), np.ones(50), values[:, 1] > 11 / 21)
    tree, _ = grow(Plan(separation=None, max_depth=1), sample)
    assert tree.var[0] == 1
    assert tree.response[0] == 0.0
    assert sorted(tree.response[1:]) == pytest.approx([0.0, 1.0])


def test_a_huber_loss_of_mostly_exact_answers_bounds_by_the_least_miss():
    loss = RegressionLoss("huber", 0.5)
    residuals = np.array([0.0] * 8 + [0.5, -3.0])
    assert list(loss.targets(residuals, np.ones(10))[-2:]) == [0.5, -0.5]


def test_the_bins_of_a_table_of_cuts_are_written_as_the_floats_and_edges_tmva_keeps():
    trained(Types.kCuts, "FitMethod=MC:SampleSize=50")
    text = written("weights.xml")
    assert 'ibin="36" effS="3.5000000000000003e-01"' in text
    assert 'effB="-1.0000000149011612e-01"' in text
    assert "NotEnforced NotEnforced NotEnforced" in text


def test_a_transformation_tmva_has_no_text_for_is_declared_and_given_no_body():
    trained(Types.kFisher, "Fisher:VarTransform=I")
    text = written("class.C")
    assert "void InitTransform_1();" in text and "::InitTransform_1()" not in text


@pytest.mark.filterwarnings("ignore:invalid value:RuntimeWarning")
def test_trees_that_are_never_wrong_weigh_infinitely_much_and_answer_nothing():
    # ROOT 6.40.04 writes the same three infinities for this sample, and its Reader answers nan.
    method = trained(Types.kBDT, "NTrees=3:MaxDepth=2", loader(shift=30.0))
    assert written("weights.xml").count('boostWeight="inf"') == 3
    assert np.isnan(method.evaluate(np.zeros((1, 3)))).all()


#: A small network of dense layers, trained for one epoch.
NETWORK = (
    "Layout=TANH|4,LINEAR:RandomSeed=7:ValidationSize=40:VarTransform=N:"
    "TrainingStrategy=BatchSize=20,MaxEpochs=1,TestRepetitions=1"
)


def test_a_deep_network_says_in_what_batches_it_is_evaluated_and_what_its_events_become(capsys):
    factory = Factory("job", None, "!V:!Silent:!Color:AnalysisType=Classification")
    factory.BookMethod(loader(), Types.kDL, "M", NETWORK)
    factory.TrainAllMethods()
    batches = "Evaluate deep neural network on CPU using batches with size = "
    # What was trained on at once, after the first of the two headers; the events are known.
    told = said(capsys)
    assert f"on training sample (200 events) : {batches}20 : <HEADER> M : [ds]" in told
    factory.TestAllMethods()
    # Read back from its file, it is put to a thousand events, or as many as there are.
    told = said(capsys)
    assert (
        f"on testing sample (200 events) : {batches}200 : <HEADER> TFHandler_M : Variable" in told
    )
    factory.EvaluateAllMethods()
    told = said(capsys)
    assert told.count(batches) == 1 and told.count("TFHandler_M : Variable") == 1
    assert told.index("Loop over test events") < told.index(batches) < told.index("TFHandler_M")


def test_a_deep_network_of_very_many_inputs_is_evaluated_in_smaller_batches(monkeypatch):
    monkeypatch.setattr("pytmva.methods.deep.MANY_INPUTS", 2)
    trained(Types.kDL, NETWORK)
    reader = RReader("ds/weights/job_M.weights.xml")
    assert reader.method.deep.network.batch == 100


def test_the_cumulative_distributions_of_a_gaussian_transformation_are_named_by_their_class():
    trained(Types.kFisher, "Fisher:VarTransform=G")
    text = written("weights.xml")
    for cls in range(3):
        assert f'Name="GaussTransform var1 cls{cls}"' in text
        assert f'Name="Cumulative_Var1_cls{cls}_' in text
    # They are declared without the options of a kernel estimate.
    assert text.count('KDE_type="0" KDE_iter="1" KDE_border="1"') == 9
    assert text.count('KDE_finefactor="0.0000000000000000e+00"') == 9


def test_the_chance_of_being_signal_is_read_at_the_output_before_it_is_rounded():
    factory = Factory("job", None, "!V:Silent:!Color:AnalysisType=Classification")
    data = loader()
    method = factory.BookMethod(data, Types.kFisher, "M", "Fisher:CreateMVAPdfs")
    factory.TrainAllMethods()
    (item,) = factory.booked["ds"]
    exact = method.mva(data.dataset().train)
    assert np.any(exact != exact.astype(np.float32))
    expected = np.asarray(method.proba(exact, 0.5), dtype=np.float32)
    assert np.array_equal(item.extra["prob_train"], expected)
