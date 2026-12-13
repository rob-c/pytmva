"""``BDT``: boosted decision trees, grown and boosted as TMVA does it.

``BoostType=AdaBoost`` (the default for classification), ``RealAdaBoost``,
``Bagging`` and ``Grad`` for classification; ``Grad`` for several classes;
``AdaBoostR2`` (the default) and ``Grad`` for regression - each with TMVA's
options: ``NTrees``, ``MaxDepth``, ``MinNodeSize`` (a leaf's least share of
the weight), ``nCuts``, ``AdaBoostBeta``, ``Shrinkage``, ``UseBaggedBoost``
and ``BaggedSampleFraction``, ``SeparationType``,
``UseRandomisedTrees``/``UseNvars``, ``RegressionLossFunctionBDTG`` and
``HuberQuantile``. The trees are :mod:`~pytmva.growing`'s, which cuts where
TMVA cuts, so a forest trained here is the forest TMVA trains. It is written
as TMVA's ``<BinaryTree>`` XML, and TMVA's own weight files are read too.
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np

from .. import boosting, hists
from ..dataset import Events
from ..log import Logger
from ..method import CLASSIFICATION, MULTICLASS, REGRESSION, Method
from ..trees import Packed, read_tree
from ..xmlfile import Node, children

__all__ = ["MethodBDT"]

#: The options a regression's forest has other defaults of, as ``MethodBDT::Init`` sets them.
REGRESSION_DEFAULTS = {
    "MaxDepth": 50,
    "BoostType": "AdaBoostR2",
    "MinNodeSize": "0.2%",
    "SeparationType": "RegressionVariance",
}
#: What each regression loss function calls itself.
LOSSES = {
    "huber": "Huber",
    "leastsquares": "LeastSquares",
    "absolutedeviation": "AbsoluteDeviation",
}
#: The options ``ProcessOptions`` puts in lower case, as they are then written out.
LOWERED = (
    "AdaBoostR2Loss",
    "NegWeightTreatment",
    "PruneMethod",
    "RegressionLossFunctionBDTG",
    "SeparationType",
)


class MethodBDT(Method):
    """``TMVA::MethodBDT``."""

    type_name = "BDT"
    analyses = frozenset({CLASSIFICATION, REGRESSION, MULTICLASS})
    #: ``ProcessOptions`` asks the data set whether it has negative weights.
    needs_data = True
    defaults: ClassVar[dict[str, Any]] = {
        "NTrees": 800,
        "MaxDepth": 3,
        "MinNodeSize": "5%",
        "nCuts": 20,
        "BoostType": "AdaBoost",
        "AdaBoostR2Loss": "Quadratic",
        "UseBaggedBoost": False,
        "Shrinkage": 1.0,
        "AdaBoostBeta": 0.5,
        "UseRandomisedTrees": False,
        "UseNvars": 2,
        "UsePoissonNvars": True,
        "BaggedSampleFraction": 0.6,
        "UseYesNoLeaf": True,
        "NegWeightTreatment": "InverseBoostNegWeights",
        "NodePurityLimit": 0.5,
        "SeparationType": "GiniIndex",
        "RegressionLossFunctionBDTG": "Huber",
        "HuberQuantile": 0.7,
        "DoBoostMonitor": False,
        "UseFisherCuts": False,
        "SigToBkgFraction": 1.0,
        "PruneMethod": "NoPruning",
        "PruneStrength": 0.0,
        "SkipNormalization": False,
    }

    def process_options(self) -> None:
        regression = self.analysis == REGRESSION
        given = self.options.given
        for name, value in REGRESSION_DEFAULTS.items() if regression else ():
            if not given(name):
                self.option_values[name] = value
        if not given("UseNvars"):
            self.option_values["UseNvars"] = int(np.sqrt(self.dsi.GetNVariables()) + 0.6)
        boost = str(self.opt("BoostType"))
        self.boost = "AdaBoost" if boost == "RealAdaBoost" else boost
        self.yes_no = bool(self.opt("UseYesNoLeaf")) and boost not in ("RealAdaBoost", "AdaCost")
        if regression:
            self.yes_no = False
        self.forest = boosting.Forest()
        self._settle(boost)

    def _settle(self, boost: str) -> None:
        """The options as ``ProcessOptions`` leaves them, which is how they are written out."""
        options = self.option_values
        options.update(BoostType=self.boost, UseYesNoLeaf=self.yes_no)
        #: Was the treatment of negative weights one gradient boosting does not have?
        self.prays = boost == "Grad" and options["NegWeightTreatment"] == "InverseBoostNegWeights"
        if self.prays:
            options["NegWeightTreatment"] = "Pray"
        for name in LOWERED:
            options[name] = str(options[name]).lower()
        self._settle_deprecated()
        #: Was a regression asked to try every cut, which it cannot?
        self.ungridded = self.analysis == REGRESSION and options["nCuts"] < 0
        if self.ungridded:
            options["nCuts"] = 20
        if self.boost == "Bagging" or options["UseBaggedGrad"]:
            options["UseBaggedBoost"] = True

    def _settle_deprecated(self) -> None:
        """The options that say in an older way what another one says now."""
        options = self.option_values
        # Both names are of one variable, which keeps what either of them last set it to.
        fraction = options["BaggedSampleFraction"]
        if self.options.given("GradBaggingFraction"):
            fraction = options["GradBaggingFraction"]
        options.update(BaggedSampleFraction=fraction, GradBaggingFraction=fraction)
        if options["NNodesMax"] > 0:
            nodes, options["MaxDepth"] = 1, 0
            while nodes < options["NNodesMax"]:
                nodes *= 3
                options["MaxDepth"] += 1

    def _warn_deprecated(self) -> None:
        """What ``ProcessOptions`` says of the deprecated options it was given."""
        options = self.option_values
        if options["NNodesMax"] > 0:
            self.log.warning(
                f"You have specified a deprecated option *NNodesMax={options['NNodesMax']}* \n "
                f"this has been translated to MaxDepth={options['MaxDepth']}"
            )
        if options["UseNTrainEvents"] > 0:
            fraction = options["UseNTrainEvents"] / len(self.loader.dataset().train)
            options.update(BaggedSampleFraction=fraction, GradBaggingFraction=fraction)
            self.log.warning(
                "You have specified a deprecated option "
                f"*UseNTrainEvents={options['UseNTrainEvents']}* \n this has been translated to "
                f"BaggedSampleFraction={fraction:g}(%)"
            )
        if options["UseBaggedGrad"]:
            self.log.warning(
                "You have specified a deprecated option *UseBaggedGrad* --> please use  "
                "*UseBaggedBoost* instead"
            )

    def _absolute_size(self) -> None:
        """``nEventsMin``: a least number of events in a node, read as a share of the sample."""
        count = self.option_values["nEventsMin"]
        if count <= 0:
            return
        share = float(np.float32(count * 100.0 / len(self.loader.dataset().train)))
        self.log.warning(
            f"You have explicitly set ** nEventsMin = {count} ** the min absolute number \n"
            "of events in a leaf node. This is DEPRECATED, please use the option \n"
            "*MinNodeSize* giving the relative number as percentage of training \n"
            f"events instead. \nnEventsMin={count}--> MinNodeSize={share:g}%"
        )
        self.log.warning(
            "Note also that explicitly setting *nEventsMin* so far OVERWRITES the option "
            f"recommended \n *MinNodeSize* = {self.opt('MinNodeSize')} option !!"
        )
        self.option_values["MinNodeSize"] = f"{share:g}"

    def booked(self) -> None:
        self._absolute_size()
        if self.prays:
            self.log.info(
                "the option NegWeightTreatment=InverseBoostNegWeights does not exist for "
                "BoostType=Grad"
            )
            self.log.info("--> change to new default NegWeightTreatment=Pray")
        self._warn_deprecated()
        if self.ungridded:
            self.log.warning(
                "Sorry, the option of nCuts<0 using a more elaborate node splitting algorithm "
            )
            self.log.warning("is not implemented for regression analysis ! ")
            self.log.warning("--> I switch do default nCuts = 20 and use standard node splitting")
        if self.opt("UseRandomisedTrees"):
            self.log.info(" Randomised trees use no pruning")
        super().booked()

    def settings(self) -> boosting.Settings:
        text = str(self.opt("MinNodeSize")).rstrip("%")
        return boosting.Settings(
            ntrees=int(self.opt("NTrees")),
            max_depth=int(self.opt("MaxDepth")),
            min_node=float(np.float32(text)) / 100.0,
            boost=self.boost,
            beta=float(self.opt("AdaBoostBeta")),
            shrinkage=float(self.opt("Shrinkage")),
            bagged=bool(self.opt("UseBaggedBoost")) or self.boost == "Bagging",
            fraction=float(self.opt("BaggedSampleFraction")),
            yes_no=self.yes_no,
            purity_limit=float(self.opt("NodePurityLimit")),
            cuts=int(self.opt("nCuts")),
            separation=str(self.opt("SeparationType")).lower(),
            randomised=bool(self.opt("UseRandomisedTrees")),
            nvars=int(self.opt("UseNvars")),
            poisson_nvars=bool(self.opt("UsePoissonNvars")),
            integers=tuple(
                i for i, variable in enumerate(self.dsi.variables) if variable.vartype == "I"
            ),
            signal_share=float(self.opt("SigToBkgFraction")),
            loss=str(self.opt("RegressionLossFunctionBDTG")),
            normalise=not self.opt("SkipNormalization"),
            huber_quantile=float(self.opt("HuberQuantile")),
            r2_loss=str(self.opt("AdaBoostR2Loss")).lower(),
            inverse_negative=str(self.opt("NegWeightTreatment")).lower()
            == "inverseboostnegweights",
        )

    def train(self, events: Events) -> None:
        events = events.take(events.weights != 0)
        if self.opt("IgnoreNegWeightsInTraining"):
            events = events.take(events.weights > 0)
        settings = self.settings()
        signal = events.classes == self.dsi.GetSignalClassIndex()
        if self.analysis == CLASSIFICATION and settings.normalise:
            self._announce(signal, events.weights)
        if self.analysis == REGRESSION:
            self.log.info(f"Regression Loss Function: {LOSSES.get(settings.loss, settings.loss)}")
        self.log.info(f"Training {settings.ntrees} Decision Trees ... patience please")
        if settings.cuts <= 0 and settings.boost == "Grad":
            for _ in range(settings.ntrees * self._trees_a_step()):
                Logger("DecisionTree").warning(
                    f" You had chosen the training mode using optimal cuts, not\n"
                    f" based on a grid of {boosting.UNGRIDDED} by setting the option NCuts < 0\n"
                    f" as this doesn't exist yet, I set it to {boosting.UNGRIDDED} and use the grid"
                )
        self.forest = self._grow(settings, events, signal)

    def _trees_a_step(self) -> int:
        return self.dsi.GetNClasses() if self.analysis == MULTICLASS else 1

    def _announce(self, signal: Any, weights: Any) -> None:
        boost = boosting.normalised(signal, weights, float(self.opt("SigToBkgFraction")))
        reweighted_s = float(np.sum((weights * boost)[signal]))
        reweighted_b = float(np.sum((weights * boost)[~signal]))
        self.log.header(f"#events: (reweighted) sig: {reweighted_s:g} bkg: {reweighted_b:g}")
        self.log.info(f"#events: (unweighted) sig: {int(signal.sum())} bkg: {int((~signal).sum())}")

    def _grow(self, settings: boosting.Settings, events: Events, signal: Any) -> boosting.Forest:
        values, weights = events.values, events.weights
        if self.analysis == MULTICLASS:
            if settings.boost != "Grad":
                raise self.log.fatal(
                    "Multiclass is currently only supported by gradient boost. "
                    "Please change boost option accordingly (BoostType=Grad)."
                )
            return boosting.multiclass(
                settings, values, events.classes, weights, self.dsi.GetNClasses()
            )
        if self.analysis == REGRESSION:
            target = events.targets[:, 0]
            if settings.boost == "Grad":
                return boosting.regression(settings, values, target, weights)
            return boosting.adaboost_r2(settings, values, target, weights)
        if settings.boost == "Grad":
            return boosting.gradboost(settings, values, signal, weights)
        if settings.boost not in ("AdaBoost", "Bagging"):
            raise self.log.fatal(f"<Boost> unknown boost option {settings.boost} called")
        return boosting.adaboost(settings, values, signal, weights)

    # -- the output -----------------------------------------------------------------------

    def evaluate(self, values: Any) -> Any:
        values = np.asarray(values, dtype=np.float32)
        weights = np.asarray(self.forest.weights, dtype=np.float64)
        if self.analysis == MULTICLASS:
            return self._multiclass(values)
        if self.analysis == REGRESSION:
            return self._regression(values)[:, None]
        if self.boost == "Grad":
            total = self._responses(values).sum(axis=0)
            return 2.0 / (1.0 + np.exp(-2.0 * total)) - 1.0
        what = "ntype" if self.yes_no else "purity"
        total = weights @ self._responses(values, what)
        norm = float(np.sum(weights))
        return total / norm if norm > np.finfo(np.float64).eps else np.zeros(len(values))

    def _responses(self, values: Any, what: str = "response") -> Any:
        """Every tree's leaf value for every event, the forest packed once for all calls."""
        packed = getattr(self, "_packed", None)
        if (
            packed is None
            or packed.trees is not self.forest.trees
            or len(packed.offsets) != len(self.forest.trees)
        ):
            packed = self._packed = Packed(self.forest.trees)
        return packed.responses(values, what)

    def _multiclass(self, values: Any) -> Any:
        nclasses = self.dsi.GetNClasses()
        responses = self._responses(values)
        scores = np.stack([responses[k::nclasses].sum(axis=0) for k in range(nclasses)], axis=1)
        return boosting.softmax(scores)

    def _regression(self, values: Any) -> Any:
        weights = np.asarray(self.forest.weights, dtype=np.float64)
        responses = self._responses(values)
        if self.boost == "Grad":
            output = responses.sum(axis=0) + weights[0]
        elif self.boost == "AdaBoostR2":
            output = _weighted_median(responses, weights)
        else:
            output = (weights[:, None] * responses).sum(axis=0) / np.sum(weights)
        return self.handler.inverse_targets(output[:, None])[:, 0]

    def ranking(self) -> tuple[str, list[tuple[str, float]]] | None:
        if self.forest.importance is None:
            return None
        labels = [variable.label for variable in self.dsi.variables]
        return "Variable Importance", list(zip(labels, self.forest.importance, strict=False))

    def monitoring(self, output: Any, directory: str) -> None:
        """``WriteMonitoringHistosToFile``: the ``MonitorNtuple`` of each tree's boosting."""
        if output.silent:
            return
        self.log.info(f"{output.GetName()}:/{directory}")
        monitored = np.array(self.forest.monitored).reshape(-1, 2)
        if self.analysis == MULTICLASS:
            monitored = monitored[:0]  # nothing is recorded of the trees of several classes
        columns = {
            "iTree": np.arange(len(monitored), dtype=np.int32),
            "boostWeight": monitored[:, 0],
            "errorFraction": monitored[:, 1],
        }
        output.write_tree(directory, "MonitorNtuple", columns, "BDT variables")

    def training_results(self) -> list[Any]:
        """What ``Train`` books to watch the boosting: the weights, the errors, the sizes."""
        if self.analysis == MULTICLASS:
            return []
        name, forest, ntrees = self.dsi.name, self.forest, int(self.opt("NTrees"))
        high, title = 30.0, "AdaBooost weight distribution"
        if self.analysis == REGRESSION:
            high, title = 1.0, "Boost event weights distribution"
        weights = hists.book(f"{name}_BoostWeight", f"{title};boost weight", 100, 0.0, high)
        weights.fill(np.asarray(forest.factors, dtype=np.float64))
        return [weights, *self._by_tree(ntrees)]

    def _by_tree(self, ntrees: int) -> list[Any]:
        """The weight, the error and the sizes of each tree, a bin a tree."""
        name, forest = self.dsi.name, self.forest
        sizes = [len(tree.var) for tree in forest.trees]
        boosted = [entry for entry in forest.monitored if entry != (0.0, 0.0)]
        shown = [1.0 / weight if self.analysis == REGRESSION else weight for weight, _ in boosted]
        made = []
        for stem, what, label, values, kind in (
            ("BoostWeightVsTree", "Boost weights vs tree", "boost weight", shown, "F"),
            (
                "ErrFractHist",
                "error fraction vs tree number",
                "error fraction",
                [error for _, error in boosted],
                "F",
            ),
            (f"{name}_NodesBeforePruning", "nodes before pruning", "#tree nodes", sizes, "I"),
            (f"{name}_NodesAfterPruning", "nodes after pruning", "#tree nodes", sizes, "I"),
        ):
            histogram = hists.book(stem, f"{what};#tree;{label}", ntrees, 0.0, float(ntrees), kind)
            contents = np.zeros(ntrees + 2)
            contents[1 : len(values) + 1] = values
            hists.set_bins(histogram, contents, entries=len(values))
            made.append(histogram)
        return made

    # -- the weight file ------------------------------------------------------------------

    def add_weights(self, node: Node) -> None:
        # A tree that is fitted to a target is a regression's, whatever the forest is for.
        kind = CLASSIFICATION
        if self.boost == "Grad" or self.analysis == REGRESSION:
            kind = REGRESSION
        weights = node.add("Weights", NTrees=len(self.forest.trees), AnalysisType=kind)
        for index, (tree, weight) in enumerate(
            zip(self.forest.trees, self.forest.weights, strict=False)
        ):
            tree.add_xml(weights, weight, index, {})

    def read_weights(self, node: Any) -> None:
        trees = [read_tree(item) for item in children(node, "BinaryTree")]
        weights = [
            float(np.float32(item.get("boostWeight"))) for item in children(node, "BinaryTree")
        ]
        self.forest = boosting.Forest(trees, weights)
        if not trees:
            raise Logger("BDT").fatal("The weight file holds no trees")


def _weighted_median(responses: Any, weights: Any) -> Any:
    """``AdaBoostR2``'s answer: the mean of the responses around each event's weighted median."""
    ntrees = len(weights)
    order = np.argsort(responses, axis=0, kind="stable")
    ordered = np.take_along_axis(responses, order, axis=0)
    cumulative = np.cumsum(weights[order], axis=0)
    total = float(np.sum(weights))
    first = np.argmax(cumulative > total / 2.0, axis=0) + 1
    # TMVA's lower end is ``UInt_t(t - n/6 - 0.5)``: one below ``t - n/6``, so that the tree
    # the median falls in is always among those averaged - even in a forest of under six.
    low = np.maximum(first - ntrees // 6 - 1, 0)
    high = np.minimum(first + ntrees // 6, ntrees)
    answer = np.empty(responses.shape[1])
    for event in range(responses.shape[1]):
        answer[event] = ordered[low[event] : high[event], event].mean()
    return answer
