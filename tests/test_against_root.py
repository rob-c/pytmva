"""Methods trained here and by ROOT 6.40.04 on the same events, and asked about the same points.

The numbers are what ROOT's own TMVA answered, its ``Reader`` reading the weight file its
``Factory`` wrote, for the samples of :mod:`trees` filled into trees of doubles. That ROOT
was built for arm64, where a product and a sum written together are rounded once, and a
support vector machine's training takes other steps where they are rounded twice: so these
methods are trained rounding as that ROOT did, whatever machine the tests are run on.
"""

from __future__ import annotations

import array
import re

import numpy as np
import pytest
from pymaths import contraction

from pytmva import Reader, Types, growing
from pytmva.log import CONFIG, TMVAError
from trees import (
    VARIABLES,
    counting_loader,
    loader,
    multiclass_loader,
    negative_loader,
    regression_loader,
    trained,
    written,
)

CLASSIFIERS = [
    (
        "BDT",
        "NTrees=20:MaxDepth=3",
        [-0.19104859169449498, 0.35070372709564657, 0.35070372709564657, 0.23697583013961543],
    ),
    (
        "BDT",
        "NTrees=20:MaxDepth=2:BoostType=Grad:Shrinkage=0.3",
        [-0.5735594628532683, 0.7666180740963042, 0.6194059133726295, 0.4686586218342941],
    ),
    (
        "BDT",
        "NTrees=20:MaxDepth=2:BoostType=RealAdaBoost:UseYesNoLeaf=False:"
        "SeparationType=CrossEntropy",
        [0.38897066177107187, 0.6010133604237243, 0.5456723711467223, 0.6500080424273099],
    ),
    (
        "BDT",
        "NTrees=10:MaxDepth=3:SeparationType=GiniIndexWithLaplace:nCuts=-1",
        [-0.3545675320049795, 0.4311109532034299, 0.3436224693447894, 0.06208695610562287],
    ),
    (
        "BDT",
        "NTrees=10:MaxDepth=3:SeparationType=SDivSqrtSPlusB:DoBoostMonitor",
        [-0.2887436515948197, 0.13121678659518596, 0.29840762691324846, 0.2909882634017936],
    ),
    (
        "BDT",
        "NTrees=10:MaxDepth=3:UseBaggedBoost:BaggedSampleFraction=0.6",
        [0.1747357540852601, 0.5955624297691162, 0.37908012648345324, 0.2466542880629648],
    ),
    (
        "BDT",
        "NTrees=20:MaxDepth=3:PruneMethod=CostComplexity:PruneStrength=2",
        [-0.19104859169449498, 0.35070372709564657, 0.35070372709564657, 0.23697583013961543],
    ),
    (
        "BDT",
        "NTrees=20:MaxDepth=3:NegWeightTreatment=IgnoreNegWeightsInTraining",
        [-0.19104859169449498, 0.35070372709564657, 0.35070372709564657, 0.23697583013961543],
    ),
    (
        "SVM",
        "Gamma=0.25:VarTransform=Norm",
        [0.4889635863557128, 0.5660427811592412, 0.5988886604103378, 0.6036434504175598],
    ),
    (
        "SVM",
        "Kernel=Polynomial:Order=2:Theta=1:C=0.5:Tol=0.001:VarTransform=Norm",
        [0.4866381286229193, 0.5860673252420769, 0.6074622646918062, 0.585136868079784],
    ),
    (
        "SVM",
        "Kernel=MultiGauss:GammaList=0.5,1,2:VarTransform=Norm",
        [0.449110777155436, 0.6312264964302596, 0.6933334604809005, 0.671020329747191],
    ),
    (
        "SVM",
        "Kernel=Sum:KernelList=RBF+Polynomial:Gamma=0.5:VarTransform=Norm",
        [0.4342525609381986, 0.6347949534370827, 0.694269425226198, 0.657166712215992],
    ),
    (
        "BDT",
        "NTrees=5:MaxDepth=3:nEventsMin=20",
        [-0.24924752838151681, 1.0, 0.24924752838151681, 0.24924752838151681],
    ),
    (
        "BDT",
        "NTrees=5:NNodesMax=9:UseNTrainEvents=100:UseBaggedGrad:BoostType=Grad",
        [-0.39398702178888567, 0.9364707562441834, 0.9092955704961183, 0.492286764024785],
    ),
    (
        "BDT",
        "NTrees=5:MaxDepth=3:BoostType=Grad:nCuts=-1",
        [-0.9298513497223873, 0.7858782042175485, 0.6491785993928754, 0.5722636426096464],
    ),
    (
        "KNN",
        "nkNN=10",
        [0.43382789734255933, 0.9101499709814053, 0.5901455731482781, 0.8873331406998491],
    ),
    (
        "KNN",
        "nkNN=7:UseKernel:Kernel=Gaus:ScaleFrac=0.7",
        [0.4453303349228046, 0.9441040308292733, 0.9567971335032855, 1.0],
    ),
    (
        "KNN",
        "nkNN=7:UseKernel:Kernel=Poln",
        [0.3022055163837316, 0.9997164141070612, 0.9982584990065345, 1.0],
    ),
    (
        "KNN",
        "nkNN=7:!UseWeight:BalanceDepth=0:ScaleFrac=0",
        [0.42857142857142855, 0.8571428571428571, 0.7142857142857143, 0.8571428571428571],
    ),
    ("LD", "", [0.0468331016600132, 0.06316614151000977, 0.07541591674089432, 0.08766569197177887]),
]

REGRESSIONS = [
    (
        "BDT",
        "NTrees=20:MaxDepth=3:BoostType=Grad:Shrinkage=0.3",
        [21.729393005371094, 2.221550226211548, 6.437568664550781, 9.800604820251465],
    ),
    (
        "BDT",
        "NTrees=20:MaxDepth=3:BoostType=AdaBoostR2",
        [22.845521926879883, 14.13290023803711, 14.13290023803711, 12.893256187438965],
    ),
    (
        "BDT",
        "NTrees=20:MaxDepth=3:BoostType=Grad:RegressionLossFunctionBDTG=LeastSquares",
        [8.748385429382324, -7.1314778327941895, 2.547583818435669, -3.8348519802093506],
    ),
    (
        "BDT",
        "NTrees=20:MaxDepth=3:BoostType=Grad:"
        "RegressionLossFunctionBDTG=AbsoluteDeviation:UseBaggedBoost:"
        "BaggedSampleFraction=0.5",
        [37.65616989135742, 13.46743392944336, 3.4051384925842285, 11.571834564208984],
    ),
    (
        "BDT",
        "NTrees=10:MaxDepth=3:BoostType=Bagging",
        [31.449113845825195, 12.649961471557617, 12.649961471557617, 19.17589569091797],
    ),
    (
        "BDT",
        "NTrees=10:MaxDepth=3:BoostType=AdaBoostR2:AdaBoostR2Loss=Linear",
        [20.224489212036133, 14.349021911621094, 14.349021911621094, 14.349021911621094],
    ),
    (
        "BDT",
        "NTrees=10:MaxDepth=3:BoostType=AdaBoostR2:AdaBoostR2Loss=Exponential",
        [26.656476974487305, 12.44503402709961, 12.44503402709961, 12.44503402709961],
    ),
    (
        "BDT",
        "NTrees=5:MaxDepth=3:BoostType=AdaBoostR2:nCuts=-1",
        [34.04145431518555, 10.208490371704102, 10.208490371704102, 10.208490371704102],
    ),
    ("KNN", "nkNN=10", [26.1686821, 7.45372152, 5.85455179, 8.90099621]),
    ("KNN", "nkNN=5:!UseWeight", [25.1307049, 6.06009722, 3.84088135, 9.29113293]),
    ("PDERS", "NEventsMin=10:NEventsMax=20", [24.8423691, 11.1285925, 8.05408096, 10.1682329]),
    ("LD", "", [13.4598627, -0.655953944, -11.242815, -21.8296776]),
    ("LD", "VarTransform=N", [13.4598598, -0.655953944, -11.2428131, -21.8296719]),
]

#: Events at whole numbers, many of them the same way from a point: which of them are the
#: nearest is which TMVA's tree comes to first.
TIED = [
    ("nkNN=10", [0.5741051084737651, 0.8002274086998148, 0.7500323773687162, 1.0]),
    ("nkNN=5:BalanceDepth=2", [0.16424665506784655, 0.8632924409502986, 0.5798395863594842, 1.0]),
]

#: Each point's chance of being of each of the three classes.
SEVERAL = [
    (
        "BDT",
        "NTrees=10:MaxDepth=2:BoostType=Grad:Shrinkage=0.3",
        [
            [0.32734423875808716, 0.5564723610877991, 0.11618341505527496],
            [0.18933790922164917, 0.611981213092804, 0.19868089258670807],
            [0.15016506612300873, 0.5185768604278564, 0.331258088350296],
            [0.3737870156764984, 0.5142393708229065, 0.1119735985994339],
        ],
    ),
    (
        "BDT",
        "NTrees=5:MaxDepth=3:BoostType=Grad:UseBaggedBoost:BaggedSampleFraction=0.6:nCuts=-1",
        [
            [0.047343574464321136, 0.9096856117248535, 0.04297080636024475],
            [0.362334281206131, 0.5359143018722534, 0.1017514243721962],
            [0.01188520435243845, 0.6820608377456665, 0.30605393648147583],
            [0.12550796568393707, 0.6537250280380249, 0.22076699137687683],
        ],
    ),
]


@pytest.fixture(autouse=True)
def _here(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(contraction, "CONTRACTS", True)


def answers(call: str, variables: tuple[str, ...]) -> list:
    """What a ``Reader`` of the weight file just written answers at the four points."""
    reader = Reader("Silent:!Color")
    cells = {name: array.array("f", [0.0]) for name in variables}
    for name, cell in cells.items():
        reader.AddVariable(name, cell)
    reader.BookMVA("M", "ds/weights/job_M.weights.xml")
    found = []
    for at in (-1.5, -0.5, 0.25, 1.0):
        for cell, value in zip(cells.values(), (at, 0.5 - at, 0.5 * at), strict=False):
            cell[0] = value
        found.append(np.ravel(list(np.ravel(getattr(reader, call)("M")))))
    return np.squeeze(found)


@pytest.mark.parametrize(("kind", "options", "expected"), CLASSIFIERS)
def test_a_classifier_answers_what_roots_does(kind, options, expected):
    trained(getattr(Types, f"k{kind}"), options)
    assert answers("EvaluateMVA", VARIABLES) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize(("options", "expected"), TIED)
def test_of_events_equally_near_those_roots_tree_meets_first_are_taken(options, expected):
    trained(Types.kKNN, options, counting_loader())
    assert answers("EvaluateMVA", VARIABLES) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    ("data", "options", "expected"),
    [
        (
            loader,
            "",
            [0.5633988676960241, 0.5747902575316357, 0.6268823743997343, 0.674603350439926],
        ),
        (
            negative_loader,
            "NEventsMin=20:NEventsMax=40",
            [0.5998936889221725, 0.8158826779996241, 0.8580425119634452, 0.8632152086096286],
        ),
        (
            counting_loader,
            "NEventsMin=10:NEventsMax=20",
            [0.5741051097400262, 0.8437959940097643, 0.7500323834841124, 1.0],
        ),
    ],
)
def test_a_box_grows_to_the_edge_roots_does_and_holds_the_same_events(data, options, expected):
    trained(Types.kPDERS, options, data())
    assert answers("EvaluateMVA", VARIABLES) == pytest.approx(expected, rel=1e-12)


def test_neighbours_that_all_weigh_nothing_are_refused_as_tmva_refuses_them():
    # The ten nearest of the third point are equally far, and the kernel gives the furthest none.
    trained(Types.kKNN, "nkNN=10:UseKernel:Kernel=Poln", counting_loader())
    with pytest.raises(TMVAError, match="kNN result total weight is not positive"):
        answers("EvaluateMVA", VARIABLES)


@pytest.mark.parametrize(("kind", "options", "expected"), REGRESSIONS)
def test_a_regression_answers_what_roots_does(kind, options, expected):
    trained(getattr(Types, f"k{kind}"), options, regression_loader(), "Regression")
    assert answers("EvaluateRegression", VARIABLES[:2]) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize(("kind", "options", "expected"), SEVERAL)
def test_a_classifier_of_several_classes_answers_what_roots_does(kind, options, expected):
    trained(getattr(Types, f"k{kind}"), options, multiclass_loader(), "Multiclass")
    assert answers("EvaluateMulticlass", VARIABLES) == pytest.approx(np.array(expected), rel=1e-6)


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        (
            "NTrees=60:MaxDepth=3",
            [-0.25008463562149386, 0.32239260993924285, 0.33200096131314438, 0.24415847954114547],
        ),
        (
            "NTrees=60:MaxDepth=3:nCuts=2",
            [-0.058580785949737188, 0.23246837032636775, 0.087513402953861091, 0.36142302759202316],
        ),
    ],
)
def test_trees_grown_by_four_threads_answer_what_roots_do(monkeypatch, options, expected):
    # ``ROOT::EnableImplicitMT(4)``: with two cuts a variable the threads share the events out,
    # and with twenty the variables.
    monkeypatch.setattr(CONFIG, "threads", lambda: 4)
    trained(Types.kBDT, options)
    assert answers("EvaluateMVA", VARIABLES) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("fused", [True, False])
def test_a_regression_grown_by_four_threads_answers_what_roots_does(monkeypatch, fused):
    monkeypatch.setattr(CONFIG, "threads", lambda: 4)
    monkeypatch.setattr(growing, "CONTRACTS", fused)
    trained(
        Types.kBDT,
        "NTrees=40:MaxDepth=3:nCuts=4:BoostType=AdaBoostR2",
        regression_loader(),
        "Regression",
    )
    assert answers("EvaluateRegression", VARIABLES[:2]) == pytest.approx(
        [33.481575, 13.5537519, 12.775013, 12.775013], rel=1e-6
    )


def test_each_thread_sums_the_events_it_is_given_before_they_are_summed_together():
    weights = np.array([1e16, 1.0, 1.0, 1.0, 1.0, 1.0])
    sample = growing.Sample(np.zeros((6, 1), np.float32), np.ones(6, bool), weights)
    # Added to the first of them one by one, the others are lost.
    assert growing._totals(sample, 1) == (1e16, 0.0)
    assert growing._totals(sample, 2) == (1e16 + 4.0, 0.0)


def test_a_node_whose_target_is_the_same_throughout_names_the_cut_root_names():
    trained(
        Types.kBDT,
        "NTrees=30:MaxDepth=4:MinNodeSize=1%:BoostType=Grad:"
        "RegressionLossFunctionBDTG=AbsoluteDeviation:Shrinkage=0.3",
        regression_loader(),
        "Regression",
    )
    assert answers("EvaluateRegression", VARIABLES[:2]) == pytest.approx(
        [21.8450298, 9.28736782, 6.37112904, 14.9402895], rel=1e-6
    )
    nodes = re.findall(r'<Node [^>]*IVar="(-?\d)"[^>]*>', written("weights.xml"))
    # 278 nodes are cut, and three leaves have a cut that gains them nothing.
    assert len(nodes) == 586 and len(nodes) - nodes.count("-1") == 281


@pytest.mark.parametrize("fused", [True, False])
def test_where_no_cut_gains_the_rounding_of_the_sums_picks_one(monkeypatch, fused):
    monkeypatch.setattr(growing, "CONTRACTS", fused)
    rng = np.random.default_rng(2)
    values, weights = rng.normal(size=(60, 2)).astype(np.float32), rng.uniform(0.5, 1.5, 60)
    sample = growing.Sample(values, np.ones(60, bool), weights, np.full(60, 0.33845499157905579))
    tree, _ = growing.grow(growing.Plan(separation=None, max_depth=1), sample)
    assert tree.var[0] == 1 and tree.response[0] == np.float32(0.33845499157905579)
    assert tree.rms[0] == 0.0
