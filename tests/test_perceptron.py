"""The perceptron's sums, its searches, and what it says and leaves in the output file."""

from __future__ import annotations

import ctypes
import math

import numpy as np
import pytest
from pymaths import contraction

from pytmva import Factory, TMVAError, Types, floats, hists
from pytmva.log import CONFIG, Logger
from pytmva.methods.mlp import MethodMLP
from pytmva.perceptron import Cycles, Perceptron, Sample, Settings, rounding
from pytmva.perceptron import regulator as regulators
from pytmva.perceptron.activations import ACTIVATIONS, Linear, Sigmoid, Tanh
from pytmva.perceptron.cycles import estimator
from pytmva.perceptron.quasinewton import LineSearchFailed, QuasiNewton, event_errors
from pytmva.perceptron.regulator import Regulator
from pytmva.perceptron.stepping import entropy_errors, softmax_errors
from test_against_root import answers
from trees import VARIABLES, Folder, loader, multiclass_loader, regression_loader, trained


@pytest.fixture(autouse=True)
def _here(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(CONFIG, "silent", False)  # as a silent factory before this leaves it not


def booked(options: str, sample: object = None, analysis: str = "Classification") -> dict:
    """What a perceptron trained by a Factory with a file leaves in it."""
    kept: dict = {}
    factory = Factory(
        "job", Folder("out", kept), f"!V:!Silent:!Color:!DrawProgressBar:AnalysisType={analysis}"
    )
    factory.BookMethod(sample or loader(), Types.kMLP, "M", options)
    factory.TrainAllMethods()
    start = "out/ds/Method_MLP/M/"
    return {path.removeprefix(start): what for path, what in kept.items() if start in path}


# -- the sums ------------------------------------------------------------------------------


@pytest.mark.parametrize("count", [1, 3, 8, 119])
@pytest.mark.parametrize("way", ["fused", "worked out", "rounded twice"])
def test_a_product_and_a_sum_are_rounded_as_the_compiler_has_them(count, way, monkeypatch):
    monkeypatch.setattr(contraction, "CONTRACTS", way != "rounded twice")
    if way == "worked out":
        monkeypatch.setattr(rounding, "_pairs_fuse", lambda count: False)
    rng = np.random.default_rng(count)
    a, b = rng.normal(size=(2, count))
    c, found = -a * b * (1 + rng.integers(-2, 3, count) * 2.0**-52), np.zeros(count)
    rounding.MultiplyAdd(count).into(a, b, c, found)
    expected = a * b + c if way == "rounded twice" else contraction.fma(a, b, c)
    assert found.tolist() == np.asarray(expected).tolist()


def test_the_exponential_of_a_float_is_the_c_librarys_or_else_the_doubles(monkeypatch):
    x = np.linspace(-3, 3, 50, dtype=np.float32)
    assert floats.expf(x) == pytest.approx(np.exp(x.astype(np.float64)), rel=1e-7)

    def missing(*_: object) -> None:
        raise OSError

    monkeypatch.setattr(ctypes, "CDLL", missing)
    assert floats._c_expf()(0.5) == float(np.float32(math.exp(0.5)))


def test_errors_too_large_for_a_number_are_what_c_makes_of_them():
    assert softmax_errors([1.0, 1.0], [1.0, 0.0], 2.0) == [-1.0, 1.0]
    assert np.isnan(softmax_errors([1000.0, 1000.0], [1.0, 0.0], 1.0)).all()
    assert entropy_errors([1.0], [0.0], 1.0) == [-math.inf]


# -- the searches ---------------------------------------------------------------------------


class _Wall(Sigmoid):
    """An activation with a slope that says the wrong way, or none at all, is down."""

    def __init__(self, steep: float) -> None:
        self.steep = steep

    def slope(self, x, value):
        return np.full_like(x, self.steep)


def small(steep: float | None = None) -> tuple[Perceptron, Sample]:
    """A network of one neuron, and four events it can tell apart."""
    network = Perceptron([1, 1], Tanh(), Sigmoid() if steep is None else _Wall(steep))
    network.weights[:] = [0.5, 0.1]
    inputs = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    desired = np.array([[0.0], [1.0], [0.0], [1.0]])
    return network, Sample(inputs, np.ones(4), desired, desired[:, 0] > 0)


def test_a_search_that_finds_nothing_lower_goes_the_other_way_and_says_so(capsys):
    network, sample = small(-1e-9)
    search = QuasiNewton(network, True, None, Logger("MLP"))
    before = search.error(sample)
    search.slopes = search.gradient(sample)
    search.restart()
    search.direction *= 1e9
    search.growth = 1.5
    assert search.search(sample) > 0 and search.error(sample) < before
    assert "direction opposite of steepestDIR" in capsys.readouterr().out
    assert search.last_step < 0


def test_a_search_with_no_slope_to_go_down_ends_the_training(capsys):
    network, sample = small(0.0)
    search = QuasiNewton(network, True, None, Logger("MLP"))
    with pytest.raises(LineSearchFailed):
        search.step(sample, True)
    assert "failed even in opposite direction" in capsys.readouterr().out
    assert search.last_step == 0.05
    cycles = Cycles(
        network, "entropy", Settings(epochs=1, bfgs=True), sample, sample, None, None, Logger("M")
    )
    with pytest.raises(TMVAError, match="Line search failed! Huge troubles somewhere"):
        cycles.run()


def test_an_error_that_only_ever_falls_has_no_lowest_point_to_step_to():
    network, _ = small()
    search = QuasiNewton(network, True, None, Logger("MLP"))
    assert search._outwards(lambda step: -step, [(0.0, 0.0), (1.0, -1.0)]) is None


def test_a_step_that_ends_higher_than_it_began_is_warned_of(monkeypatch, capsys):
    network, sample = small()
    search = QuasiNewton(network, True, None, Logger("MLP"))
    search.direction = np.zeros(2)
    errors = iter([3.0, 5.0])
    monkeypatch.setattr(search, "error", lambda sample: next(errors))
    steps = ((1.0, 3.0), (2.0, 1.0), (4.0, 4.0))
    monkeypatch.setattr(search, "_bracket", lambda *_: steps)
    assert search.search(sample) == pytest.approx((3.0 - 5.0) / 5.0)
    said = capsys.readouterr().out
    assert "Line search increased error! Something is wrong.fLastAlpha=" in said
    assert "al123=1 2 4 err1=3 errfinal=5" in said


def test_a_direction_that_goes_up_is_given_up_for_the_steepest_one(monkeypatch):
    network, sample = small()
    search = QuasiNewton(network, True, None, Logger("MLP"))
    search.step(sample, True)

    def upside_down(change):
        search.inverse = -np.eye(2)
        return True

    monkeypatch.setattr(search, "improve", upside_down)
    search.step(sample, False)
    assert search.inverse.tolist() == np.eye(2).tolist()


def test_a_slope_that_does_not_change_teaches_nothing_of_the_curvature():
    network, _ = small()
    search = QuasiNewton(network, True, None, Logger("MLP"))
    assert not search.improve(np.zeros(2))


def test_an_epoch_that_gains_less_than_nothing_is_warned_of(monkeypatch, capsys):
    network, sample = small()
    monkeypatch.setattr(QuasiNewton, "step", lambda self, sample, reset: -0.25)
    settings = Settings(epochs=1, bfgs=True)
    Cycles(network, "entropy", settings, sample, sample, None, None, Logger("M")).run()
    assert "negative dError=-0.25" in capsys.readouterr().out


# -- the regulator and the estimator ------------------------------------------------------------


def test_the_noise_is_the_whole_estimate_where_every_event_is_fitted():
    _, sample = small()
    assert Regulator._variance(sample, np.float32(2), 0.5) == 1.0
    assert Regulator._variance(sample, np.float32(4), 0.5) == 0.5


def test_a_hessian_with_no_inverse_is_left_as_it_is_and_told_of(capsys):
    matrix = np.zeros((2, 2))
    assert regulators._inverted(matrix) is matrix
    assert "<TDecompLU::InvertLU>: matrix is singular" in capsys.readouterr().err


def test_a_hessian_next_to_having_no_inverse_is_left_as_its_factors(capsys):
    found = regulators._inverted(np.array([[1.0, 0.5], [0.0, 1e-20]]))
    assert found.tolist() == [[1.0, 0.5], [0.0, 1e-20]]
    assert "1 diag elements < tolerance of 2.2204e-16" in capsys.readouterr().err


def test_the_deviations_of_a_regression_are_those_of_every_target():
    network = Perceptron([1, 2], Tanh(), Linear())
    sample = Sample(np.zeros((2, 1)), np.ones(2), np.array([[1.0, 2.0], [3.0, 0.0]]), np.ones(2))
    assert estimator(network, sample, "regression") == (5.0 + 9.0) / 2
    assert event_errors(np.zeros((2, 2)), sample.desired, False).tolist() == [2.5, 4.5]


def test_a_network_with_no_event_to_learn_from_weighs_nothing():
    assert (
        floats.np.float32(0)
        == Sample(np.zeros((0, 1)), np.zeros(0), np.zeros((0, 1)), np.zeros(0)).total
    )


# -- the options, and what is written ----------------------------------------


@pytest.mark.parametrize(
    ("options", "why"),
    [
        ("NeuronType=swish", "no Activation function of type swish found"),
        ("NeuronInputType=product", "no Neuron input of type product found"),
        ("TrainingMethod=GA", "TrainingMethod=GA looks for each weight of an MLP no farther"),
    ],
)
def test_a_perceptron_that_cannot_be_is_refused_when_it_is_booked(options, why):
    with pytest.raises(Exception, match=why):
        booked(options)


def test_a_network_of_more_weights_than_events_is_warned_of(capsys):
    booked("NCycles=1:HiddenLayers=60")
    assert "ANN too complicated: #events=200\t#synapses=301" in capsys.readouterr().out


def test_a_network_trained_on_every_event_at_once_is_one_batch_an_epoch():
    trained(Types.kMLP, "NCycles=4:HiddenLayers=2:BPMode=batch")
    whole = answers("EvaluateMVA", VARIABLES)
    trained(Types.kMLP, "NCycles=4:HiddenLayers=2:BPMode=batch:BatchSize=200")
    assert answers("EvaluateMVA", VARIABLES).tolist() == whole.tolist()


#: A training of seven epochs, tested after every second of them.
WATCHED = (
    "RandomSeed=3:NCycles=7:HiddenLayers=3:NeuronType=tanh:TestRate=2:TrainingMethod=BFGS:"
    "UseRegulator:EpochMonitoring"
)


def test_the_estimators_and_the_weights_are_roots_histograms(monkeypatch, capsys):
    monkeypatch.setattr(contraction, "CONTRACTS", True)
    left = booked(WATCHED)
    found = left["estimatorHistTrain"]
    assert found.classname == "TH1F" and found.axes[0].low == 1.0 and found.axes[0].high == 7.0
    # The contents ROOT 6.40.04 writes of the same training, floats all of them.
    train = [0.5405815243721008, 0.4649384915828705, 0.4300570785999298]
    test = [0.6263360977172852, 0.5106489658355713, 0.5199353098869324]
    assert hists.bins(found)[1:-1].tolist() == train
    assert hists.bins(left["estimatorHistTest"])[1:-1].tolist() == test
    weights = left["weights_hist01"]
    assert weights.classname == "TH2F" and weights._core["fEntries"] == 12.0
    contents = hists.bins(weights).reshape(6, 6, order="F")[1:-1, 1:-1]
    assert contents[0].tolist() == [0.2261935919523239, -1.3410136699676514, 0.4768832325935364, 0]
    said = capsys.readouterr().out
    assert "Finalizing handling of Regulator terms, trainE=" in said
    assert "Done with handling of Regulator terms" in said


#: What ``EpochMonitoring`` leaves of one epoch.
STEMS = (
    "convergencetest___mlp_train_epoch_{}_S",
    "convergencetest___mlp_test_epoch_{}_S",
    "convergencetest___mlp_train_epoch_{}_B",
    "convergencetest___mlp_test_epoch_{}_B",
    "epochmonitoring___epoch_{}_weights_hist01",
    "epochmonitoring___epoch_{}_weights_hist12",
)


def test_each_test_of_the_training_leaves_its_answers_and_weights_if_asked(monkeypatch):
    monkeypatch.setattr(MethodMLP, "monitored", 0)
    left = booked(WATCHED)
    monitored = {path for path in left if path.startswith("EpochMonitoring/")}
    epochs = ("0001", "0003", "0005", "0000")
    assert monitored == {f"EpochMonitoring/{one.format(at)}" for one in STEMS for at in epochs}
    signal = left["EpochMonitoring/convergencetest___mlp_train_epoch_0001_S"]
    assert signal._core["fEntries"] == 100.0


def test_every_perceptron_but_the_first_numbers_the_directory_of_its_epochs(monkeypatch):
    monkeypatch.setattr(MethodMLP, "monitored", 1)
    left = booked("NCycles=1:HiddenLayers=2:EpochMonitoring")
    assert any(path.startswith("EpochMonitoring_   1/") for path in left)


def test_a_regulated_regression_asks_for_its_noise_and_a_regression_is_not_watched():
    options = "NCycles=12:HiddenLayers=3:NeuronType=tanh:VarTransform=N:TrainingMethod=BFGS"
    left = booked(f"{options}:UseRegulator:EpochMonitoring", regression_loader(), "Regression")
    assert "estimatorHistTrain" in left
    assert not any(path.startswith("EpochMonitoring/") for path in left)


def test_a_training_never_tested_has_roots_histogram_of_one_bin_and_no_width():
    left = booked("NCycles=2:TestRate=10:HiddenLayers=2", multiclass_loader(), "Multiclass")
    axis = left["estimatorHistTrain"]._core["fXaxis"]
    assert (axis["fNbins"], axis["fXmin"], axis["fXmax"]) == (1, 5.0, 5.0)


def test_a_training_that_converges_says_its_progress_is_a_guess(capsys):
    booked("NCycles=8:HiddenLayers=2:TestRate=1:ConvergenceTests=2:ConvergenceImprove=10")
    assert "Inaccurate progress timing for MLP..." in capsys.readouterr().out


def test_every_activation_has_its_slope():
    x = np.array([-1.5, -0.2, 0.3, 2.0])
    for function in ACTIVATIONS.values():
        near = (function.value(x + 1e-6) - function.value(x - 1e-6)) / 2e-6
        assert function.slope(x, function.value(x)) == pytest.approx(near, abs=1e-8)


def test_a_training_that_converges_among_a_sample_goes_on_with_every_event_until_it_does_again():
    method = trained(
        Types.kMLP,
        "NCycles=20:HiddenLayers=2:TestRate=1:SamplingEpoch=0.5:!SamplingTraining:"
        "ConvergenceTests=2:ConvergenceImprove=10",
    )
    # Two tests more without an improvement of ten, in the epochs of every event as of few.
    assert [epoch for epoch, *_ in method.cycles.history] == [1, 2, 3, 12, 13]
