"""Deep networks trained here and by ROOT 6.40.04 on the same events from the same seed.

The numbers are what ROOT's own ``Reader`` answered at four points of the weight file its
``Factory`` wrote. Both work in single precision, but add a matrix product's terms up in an
order of their own, so the answers agree to a few units in the last place of a ``float``.
"""

from __future__ import annotations

import numpy as np
import pytest

from pytmva import Types
from pytmva.log import CONFIG
from test_against_root import answers
from trees import VARIABLES, multiclass_loader, regression_loader, trained, written

#: How the weights start, the events' shape, the layers, the training, and ROOT's answers.
CLASSIFIERS = [
    (
        "XAVIER",
        "3|1",
        "LSTM|4|1|3|0|1,RESHAPE|FLAT,DENSE|5|TANH,LINEAR",
        "LearningRate=1e-2",
        [0.416919351, 0.559830904, 0.724155426, 0.689862907],
    ),
    (
        "XAVIERUNIFORM",
        "3|1",
        "LSTM|4|1|3|0|0,RESHAPE|FLAT,DENSE|5|TANH,LINEAR",
        "LearningRate=1e-2",
        [0.44911626, 0.506065011, 0.531513155, 0.533495605],
    ),
    (
        "XAVIER",
        "3|1",
        "RNN|4|1|3|0|1,RESHAPE|FLAT,DENSE|5|TANH,LINEAR",
        "LearningRate=1e-2,Optimizer=SGD,Momentum=0.5",
        [0.644186556, 0.772011817, 0.563790143, 0.596752942],
    ),
    (
        "XAVIER",
        "3|1",
        "GRU|4|1|3|0|1,RESHAPE|FLAT,DENSE|5|TANH,LINEAR",
        "LearningRate=1e-2,Optimizer=RMSPROP,Momentum=0.2",
        [0.336153954, 0.680804312, 0.923815191, 0.726636171],
    ),
    (
        "XAVIER",
        "3|1",
        "GRU|4|1|3|0|1|1,RESHAPE|FLAT,DENSE|5|TANH,LINEAR",
        "LearningRate=1e-2",
        [0.386611283, 0.644409657, 0.889465809, 0.651032627],
    ),
    (
        "XAVIER",
        "1|3|1",
        "CONV|2|3|1|1|1|1|0|TANH,BNORM,MAXPOOL|2|1|1|1,RESHAPE|FLAT,DENSE|5|TANH,LINEAR",
        "LearningRate=1e-2",
        [0.763826489, 0.744337559, 0.830305994, 0.537064135],
    ),
    (
        "XAVIER",
        "1|3|1",
        "CONV|3|2|1|1|1|0|0|RELU,RESHAPE|FLAT,DENSE|5|TANH,LINEAR",
        "LearningRate=1e-2,Optimizer=ADAGRAD",
        [0.0911594182, 0.186734974, 0.587177515, 0.775161266],
    ),
    (
        "GAUSS",
        "3",
        "DENSE|6|TANH,BNORM,DENSE|5|RELU,LINEAR",
        "LearningRate=1e-2,Regularization=L2,WeightDecay=1e-2",
        [0.895525932, 0.773547769, 0.772261381, 0.586300433],
    ),
    (
        "UNIFORM",
        "3",
        "DENSE|6|TANH,BNORM|0.9|0.001,DENSE|5|TANH,LINEAR",
        "LearningRate=1e-2,Regularization=L1,WeightDecay=1e-2",
        [0.389421672, 0.481803983, 0.593615532, 0.667842805],
    ),
    (
        "XAVIER",
        "3",
        "DENSE|4|TANH,BNORM,DENSE|5|TANH,LINEAR",
        "LearningRate=20,Optimizer=ADADELTA",
        [0.497124016, 0.604144096, 0.572962224, 0.593224704],
    ),
    (
        "XAVIER",
        "3",
        "DENSE|4|TANH,BNORM,DENSE|5|TANH,LINEAR",
        "LearningRate=1e-2,ADAM_beta1=0.8,ADAM_eps=1e-4|LearningRate=1e-3,BatchSize=20,MaxEpochs=2,TestRepetitions=1",
        [0.432088196, 0.565717757, 0.606938124, 0.661862552],
    ),
    (
        "XAVIER",
        "3",
        "DENSE|4|TANH,BNORM,DENSE|5|TANH,LINEAR",
        "LearningRate=1e-2|LearningRate=1e-3,BatchSize=10,MaxEpochs=2,TestRepetitions=1",
        [0.460142821, 0.573667645, 0.588152587, 0.635569096],
    ),
]
REGRESSION = [
    (
        "XAVIER",
        "2|1",
        "LSTM|4|1|2|0|1,RESHAPE|FLAT,DENSE|5|TANH,LINEAR",
        "LearningRate=1e-2",
        [1.41393709, 1.28090703, 2.11873651, 2.04408097],
    ),
]
SEVERAL = [
    (
        "XAVIER",
        "3|1",
        "LSTM|4|1|3|0|1,RESHAPE|FLAT,DENSE|5|TANH,LINEAR",
        "LearningRate=1e-2",
        [
            [0.281556636, 0.335790336, 0.382652968],
            [0.336812258, 0.313477218, 0.349710524],
            [0.287659407, 0.341953695, 0.370386958],
            [0.20118387, 0.463978022, 0.334838063],
        ],
    ),
]
#: A few units in the last place of a float, which two epochs of training make a few more.
FLOAT_REL = 3e-6

#: The events as they come, through dense layers alone: the layouts TMVA's own tutorials use.
DENSE = (
    "RandomSeed=7:ValidationSize=40:"
    "TrainingStrategy=BatchSize=20,MaxEpochs=3,TestRepetitions=1,LearningRate="
)


@pytest.fixture(autouse=True)
def _here(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def options(start: str, shape: str, layout: str, strategy: str) -> str:
    return (
        f"RandomSeed=7:WeightInitialization={start}:ValidationSize=40:InputLayout={shape}:"
        f"Layout={layout}:TrainingStrategy=BatchSize=20,MaxEpochs=2,TestRepetitions=1,{strategy}"
    )


@pytest.mark.parametrize(("start", "shape", "layout", "strategy", "expected"), CLASSIFIERS)
def test_a_deep_classifier_answers_what_roots_does(start, shape, layout, strategy, expected):
    trained(Types.kDL, options(start, shape, layout, strategy))
    assert answers("EvaluateMVA", VARIABLES) == pytest.approx(expected, rel=FLOAT_REL)


@pytest.mark.parametrize(("start", "shape", "layout", "strategy", "expected"), REGRESSION)
def test_a_deep_regression_answers_what_roots_does(start, shape, layout, strategy, expected):
    booked = options(start, shape, layout, strategy)
    trained(Types.kDL, booked, regression_loader(), "Regression")
    found = answers("EvaluateRegression", VARIABLES[:2])
    assert found == pytest.approx(expected, rel=FLOAT_REL)


@pytest.mark.parametrize(("start", "shape", "layout", "strategy", "expected"), SEVERAL)
def test_a_deep_network_of_several_classes_answers_what_roots_does(
    start, shape, layout, strategy, expected
):
    booked = options(start, shape, layout, strategy) + ":ErrorStrategy=MUTUALEXCLUSIVE"
    trained(Types.kDL, booked, multiclass_loader(), "Multiclass")
    found = answers("EvaluateMulticlass", VARIABLES)
    assert found == pytest.approx(np.array(expected), rel=FLOAT_REL)
    assert 'OutputFunction="M"' in written("weights.xml")


def test_dense_layers_alone_are_trained_in_tmvas_batches_from_its_first_weights():
    trained(
        Types.kDL,
        f"{DENSE}1e-2:WeightInitialization=XAVIERUNIFORM:VarTransform=N:"
        "Layout=TANH|6,DENSE|5|RELU,LINEAR",
    )
    assert answers("EvaluateMVA", VARIABLES) == pytest.approx(
        [0.3541533053, 0.4512503743, 0.6067293286, 0.7180298567], rel=FLOAT_REL
    )
    trained(
        Types.kDL,
        f"{DENSE}1e-2:WeightInitialization=XAVIER:ErrorStrategy=CROSSENTROPY:Layout=TANH|6,LINEAR",
        multiclass_loader(),
        "Multiclass",
    )
    assert answers("EvaluateMulticlass", VARIABLES) == pytest.approx(
        np.array(
            [
                [0.211360365, 0.304674089, 0.483965576],
                [0.255371958, 0.376613259, 0.368014842],
                [0.34345457, 0.331675857, 0.324869603],
                [0.413833976, 0.259725064, 0.32644096],
            ]
        ),
        rel=FLOAT_REL,
    )


def test_a_regression_by_dense_layers_alone_takes_its_target_back_through_the_gaussian():
    trained(
        Types.kDL,
        f"{DENSE}1e-1:WeightInitialization=XAVIER:VarTransform=G:ErrorStrategy=SUMOFSQUARES:"
        "Layout=TANH|6,LINEAR",
        regression_loader(),
        "Regression",
    )
    # The inverse of the Gaussian transformation is a table's, steep between its entries.
    assert answers("EvaluateRegression", VARIABLES[:2]) == pytest.approx(
        [1.44833446, -0.607757807, 5.78653622, -9.20665646], rel=1e-5
    )


@pytest.mark.parametrize(
    ("threads", "expected"),
    [
        (1, [0.47149771451950073, 0.59729278087615967, 0.68811541795730591, 0.75883889198303223]),
        (4, [0.52290934324264526, 0.61805576086044312, 0.68284189701080322, 0.73464846611022949]),
    ],
)
def test_inputs_are_dropped_by_the_numbers_roots_threads_draw(monkeypatch, threads, expected):
    monkeypatch.setattr(CONFIG, "threads", lambda: threads)
    trained(
        Types.kDL,
        "RandomSeed=7:ValidationSize=40:Layout=TANH|64,TANH|64,LINEAR:VarTransform=N:"
        "TrainingStrategy=BatchSize=40,MaxEpochs=5,TestRepetitions=1,LearningRate=1e-2,"
        "DropConfig=0.2+0.5+0.5",
    )
    assert answers("EvaluateMVA", VARIABLES) == pytest.approx(expected, rel=1e-5)
