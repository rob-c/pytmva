"""Perceptrons trained here and by ROOT 6.40.04 on the same events from the same first weights.

The answers are what ROOT's own ``Reader`` gave at four points, and the weights what its
``Factory`` wrote, for every way there is to train one. That ROOT was built for arm64, where a
product and a sum written together are rounded once, and a training is some thousands of them
one upon another: so these are trained rounding as that ROOT did, whatever the machine.
"""

from __future__ import annotations

import platform
import xml.etree.ElementTree as ET
from typing import Any

import numpy as np
import pytest
from pymaths import contraction

from pytmva import Types
from test_against_root import answers
from trees import (
    VARIABLES,
    loader,
    multiclass_loader,
    negative_loader,
    regression_loader,
    trained,
    written,
)

#: Is this the C library that ROOT ran on? Another's ``tanh`` and ``exp`` differ in the last bit,
#: which the thousands of steps of a training, each made from the one before, carry further up.
ROOTS_LIBRARY = platform.system() == "Darwin"
#: How near an answer is to ROOT's: to rounding there, and to what those bits grow to elsewhere,
#: which is most - 2e-12 of an answer, 1e-9 of a weight - where the inverse Hessian multiplies it.
ANSWER_REL, WEIGHT_REL = (1e-13, 0.0) if ROOTS_LIBRARY else (1e-10, 1e-7)

CLASSIFIERS = [
    # Back propagation, after every event and after a batch of them.
    (
        "RandomSeed=3:NCycles=6:HiddenLayers=N+2:NeuronType=tanh:VarTransform=N",
        [0.18077772876855303, 0.5875330961440098, 0.8024387628530486, 0.8351568741037446],
    ),
    (
        "RandomSeed=3:NCycles=6:HiddenLayers=4,3",
        [0.4632644135258224, 0.5117677360422578, 0.5925122482149053, 0.68163456760553],
    ),
    (
        "RandomSeed=5:NCycles=6:HiddenLayers=4:NeuronType=ReLU:LearningRate=0.005:"
        "BPMode=batch:BatchSize=16",
        [0.9557939067657768, 0.2821591526514163, 0.165899671088282, 0.09144112586472167],
    ),
    # A sum of squares soon leaves nothing to learn from, and the weights are then no numbers.
    (
        "RandomSeed=3:NCycles=1:HiddenLayers=4:NeuronType=tanh:NeuronInputType=abssum",
        [0.9999995984969245, 0.9999995449356788, 0.9999993651644588, 0.9999995819981451],
    ),
    (
        "RandomSeed=3:NCycles=1:HiddenLayers=4:NeuronType=tanh:NeuronInputType=sqsum",
        [0.5, 0.5, 0.5, 0.5],
    ),
    # All the weights at once, with the regulators and without.
    (
        "RandomSeed=3:NCycles=6:HiddenLayers=4:NeuronType=radial:TrainingMethod=BFGS",
        [0.3718697188768253, 0.4818527029170158, 0.6049795253972503, 0.6567727208496869],
    ),
    (
        "RandomSeed=5:NCycles=5:HiddenLayers=N+2:NeuronType=tanh:NeuronInputType=sqsum:"
        "TrainingMethod=BFGS",
        [0.9988243953193433, 0.9914821185719388, 0.969240191429438, 0.9977108711879024],
    ),
    (
        "RandomSeed=3:NCycles=12:HiddenLayers=N+2:NeuronType=tanh:VarTransform=N:"
        "TrainingMethod=BFGS:UseRegulator",
        [0.5337048009439713, 0.7500583776106907, 0.8204024773296819, 0.8288222133567218],
    ),
    (
        "RandomSeed=3:NCycles=9:HiddenLayers=N+2,4:NeuronType=tanh:VarTransform=N:"
        "TrainingMethod=BFGS:UseRegulator:ResetStep=8:Tau=2",
        [0.5634155981413204, 0.8069300550609358, 0.873927767221618, 0.8896393910702031],
    ),
    # Only some of the events, until the estimator no longer falls.
    (
        "RandomSeed=3:NCycles=20:HiddenLayers=N+2:NeuronType=tanh:VarTransform=N:"
        "TrainingMethod=BFGS:Sampling=0.3:SamplingEpoch=0.8:ConvergenceImprove=1e-2:ConvergenceTests=2:TestRate=2",
        [0.6602291986412999, 0.749005420239537, 0.795563867867696, 0.8274871461899205],
    ),
    (
        "RandomSeed=3:NCycles=30:HiddenLayers=N+2:NeuronType=tanh:VarTransform=N:"
        "Sampling=0.3:SamplingEpoch=0.8:SamplingTesting:WeightRange=0.8:ConvergenceImprove=1e-2:ConvergenceTests=2:TestRate=2",
        [0.23038351019453915, 0.65480742690125, 0.8212031782519016, 0.8308875787237255],
    ),
]


@pytest.fixture(autouse=True)
def _as_on_an_arm(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(contraction, "CONTRACTS", True)


@pytest.mark.parametrize(("options", "expected"), CLASSIFIERS)
def test_a_perceptron_answers_what_roots_does(options, expected):
    trained(Types.kMLP, options)
    assert answers("EvaluateMVA", VARIABLES) == pytest.approx(expected, rel=ANSWER_REL)


def test_events_of_negative_weight_are_left_out_of_the_training_if_asked():
    trained(
        Types.kMLP,
        "RandomSeed=3:NCycles=6:HiddenLayers=N+2:NeuronType=tanh:IgnoreNegWeightsInTraining",
        negative_loader(),
    )
    assert answers("EvaluateMVA", VARIABLES) == pytest.approx(
        [0.2508487230907888, 0.8622415509418859, 0.9237210343595748, 0.817121109790117],
        rel=ANSWER_REL,
    )


@pytest.mark.parametrize(
    ("training", "expected"),
    [
        ("NCycles=6", [37.1028442, 24.6563663, 14.5491514, 3.35627294]),
        (
            "NCycles=12:TrainingMethod=BFGS:UseRegulator",
            [37.6432991, 24.2407341, 14.6829853, 5.30108023],
        ),
    ],
)
def test_a_perceptrons_regression_answers_what_roots_does(training, expected):
    # Back propagation gives each event's outputs the errors of a classifier's as well as of
    # several classes', since ROOT asks whether there are several classes and forgets the rest.
    options = f"RandomSeed=3:HiddenLayers=N+2:NeuronType=tanh:VarTransform=N:{training}"
    trained(Types.kMLP, options, regression_loader(), "Regression")
    assert answers("EvaluateRegression", VARIABLES[:2]) == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize(
    ("training", "expected"),
    [
        (
            "HiddenLayers=N+2,4:TestRate=5",
            [
                [0.463114798, 0.486147106, 0.0507381037],
                [0.0955969542, 0.759559691, 0.144843325],
                [0.098772727, 0.819207788, 0.0820195079],
                [0.270620167, 0.687061429, 0.0423184112],
            ],
        ),
        (
            "HiddenLayers=N+2:TrainingMethod=BFGS",
            [
                [0.459232926, 0.324411362, 0.216355711],
                [0.338452369, 0.409666836, 0.251880795],
                [0.290810138, 0.406872332, 0.30231753],
                [0.309564114, 0.31508714, 0.375348717],
            ],
        ),
    ],
)
def test_a_perceptron_of_several_classes_answers_what_roots_does(training, expected):
    options = f"RandomSeed=3:NCycles=6:NeuronType=tanh:{training}"
    trained(Types.kMLP, options, multiclass_loader(), "Multiclass")
    found = answers("EvaluateMulticlass", VARIABLES)
    assert found == pytest.approx(np.array(expected), rel=1e-8)


def numbers(tag: str) -> Any:
    """Every number of the weight file's elements of one kind."""
    rows = ET.fromstring(written("weights.xml")).iter(tag)
    return np.array([float(word) for row in rows for word in (row.text or "").split()])


def test_the_weights_and_the_inverse_hessian_are_roots_to_the_last_digit():
    trained(
        Types.kMLP,
        "RandomSeed=3:NCycles=30:HiddenLayers=2:NeuronType=tanh:VarTransform=N:"
        "TrainingMethod=BFGS:UseRegulator",
        loader(),
    )
    assert numbers("Neuron").tolist() == pytest.approx([
        0.6599727963067639,
        -0.06758612535333379,
        2.347036804611418,
        -0.7121181598842343,
        0.8116999146153339,
        -3.0834650781597905,
        0.27860041104336497,
        -0.5550018712488519,
        2.305087259334762,
        -3.284048572115686,
        -1.394977841839935,
    ], rel=WEIGHT_REL, abs=0.0)  # fmt: skip
    assert numbers("Row")[:11].tolist() == pytest.approx([
        1.7265327396412595,
        0.39428212407904717,
        2.8078637304027527,
        -0.5345558512924753,
        -0.0724696944828617,
        1.2111314861368427,
        0.32075846299299987,
        0.2733510345094892,
        -2.930349054822422,
        -1.9268100359805258,
        -0.09153702023105222,
    ], rel=WEIGHT_REL, abs=0.0)  # fmt: skip


def test_the_inputs_are_ranked_by_the_weighted_mean_or_spread_of_what_they_were_given():
    """As ROOT prints the ranking of the same training, the background's events being weighted."""
    kind, found = trained(Types.kMLP, "NCycles=3:HiddenLayers=4:VarTransform=N").ranking()
    assert kind == "Importance"
    assert [(name, f"{value:.3e}") for name, value in found] == [
        ("x", "9.650e-01"),
        ("y", "8.700e-01"),
        ("z", "6.332e-01"),
    ]


def test_the_ranking_of_a_regression_which_has_no_signal_is_of_no_numbers():
    made = trained(Types.kMLP, "NCycles=2:HiddenLayers=3", regression_loader(), "Regression")
    assert all(np.isnan(value) for _, value in made.ranking()[1])
