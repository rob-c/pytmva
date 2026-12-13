"""``MLP``: TMVA's multilayer perceptron, trained by back propagation or by BFGS.

``HiddenLayers=N+5`` (``N`` the number of variables, several layers
comma-separated), ``NeuronType=tanh`` for the hidden layers, a sigmoid
output with the cross entropy for a classification and a linear one with
the squared error otherwise, ``NCycles`` epochs of ``TrainingMethod``.
The network and its training are :mod:`..perceptron`'s; this is what the
options, the weight file and the monitoring make of them.
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
from pymaths.contraction import accumulate, fmuladd

from ..dataset import Events
from ..floats import class_shares
from ..growing import running_sum
from ..hooks import TRandom3, unsupported
from ..method import CLASSIFICATION, MULTICLASS, REGRESSION, Method
from ..perceptron import Cycles, Perceptron, Sample, Settings, from_xml
from ..perceptron.activations import ACTIVATIONS
from ..perceptron.monitoring import EpochMonitor, weight_histograms
from ..perceptron.network import COMBINED
from ..perceptron.regulator import inverse_hessian
from ..xmlfile import Node

__all__ = ["MethodMLP", "layer_sizes", "targets_of"]

#: What the network's answers are to be, for each analysis.
KINDS = {CLASSIFICATION: "entropy", REGRESSION: "regression", MULTICLASS: "softmax"}


def layer_sizes(spec: str, nvar: int, nout: int) -> list[int]:
    """``ParseLayoutString``: ``"N+5,N"`` as every layer's neurons, input and output included."""
    sizes = [nvar]
    for piece in (part.strip() for part in spec.split(",") if part.strip()):
        count = 0
        if piece[0] in "nN":
            count, piece = nvar, piece[1:]
        sizes.append(count + (int(piece) if piece else 0))
    return [*sizes, nout]


def targets_of(method: Method, events: Events) -> tuple[Any, str]:
    """What a network is trained towards, and the loss: the class, the classes, or the targets."""
    if method.analysis == REGRESSION:
        return events.targets, "mse"
    if method.analysis == MULTICLASS:
        classes = np.arange(method.dsi.GetNClasses())
        return (events.classes[:, None] == classes).astype(np.float64), "softmax"
    signal = events.classes == method.dsi.GetSignalClassIndex()
    return signal.astype(np.float64)[:, None], "ce"


def _moments(column: Any, weights: Any) -> tuple[float, float]:
    """``MethodBase::Statistics``: the weighted mean and spread of one class's values, which of
    a class with no events are not numbers."""
    if not len(weights):
        return np.nan, np.nan
    weights = np.asarray(weights, dtype=np.float64)
    total = running_sum(weights)
    mean = accumulate(0.0, weights, column) / total
    square = accumulate(0.0, weights * column, column) / total
    return mean, float(np.sqrt(fmuladd(-mean, mean, square)))


class MethodMLP(Method):
    """``TMVA::MethodMLP``."""

    type_name = "MLP"
    analyses = frozenset({CLASSIFICATION, REGRESSION, MULTICLASS})
    defaults: ClassVar[dict[str, Any]] = {
        "NCycles": 500,
        "HiddenLayers": "N,N-1",
        "NeuronType": "sigmoid",
        "TestRate": 10,
    }

    #: How many perceptrons have been monitored, which numbers the directories of their epochs.
    monitored: ClassVar[int] = 0

    def process_options(self) -> None:
        self._check()
        nout = {REGRESSION: self.dsi.GetNTargets(), MULTICLASS: self.dsi.GetNClasses()}
        self.sizes = layer_sizes(
            str(self.opt("HiddenLayers")), self.dsi.GetNVariables(), nout.get(self.analysis, 1)
        )
        self.output_name = "sigmoid" if self.analysis == CLASSIFICATION else "linear"
        # Whatever was asked for, the estimator is the one that goes with the output.
        self.option_values["EstimatorType"] = "CE" if self.output_name == "sigmoid" else "MSE"
        self.network = Perceptron(
            self.sizes, ACTIVATIONS[self.hidden], ACTIVATIONS[self.output_name], self.combined
        )
        self.random = TRandom3(int(self.opt("RandomSeed")))
        self.network.initialise(self.random)
        self.inverse: Any = None
        self.cycles: Cycles | None = None

    def _check(self) -> None:
        """The functions a neuron can have, and the trainings there are."""
        self.hidden = str(self.opt("NeuronType")).lower()
        if self.hidden not in ACTIVATIONS:
            raise self.log.fatal(f"no Activation function of type {self.opt('NeuronType')} found")
        self.combined = str(self.opt("NeuronInputType")).lower()
        if self.combined not in COMBINED:
            raise self.log.fatal(f"no Neuron input of type {self.opt('NeuronInputType')} found")
        if str(self.opt("TrainingMethod")).upper() == "GA":
            raise unsupported(
                "TrainingMethod=GA looks for each weight of an MLP no farther than the variable of "
                "the same number is wide and leaves nought for the rest, a network that answers "
                "every event alike; train it with TrainingMethod=BFGS or TrainingMethod=BP."
            )

    def booked(self) -> None:
        self.log.header("Building Network. ")
        self.log.info("Initializing weights")

    # -- the training --------------------------------------------------------------------------

    def settings(self, events: int) -> Settings:
        """The options of the training, for a sample of so many events."""
        batch = 0
        if str(self.opt("BPMode")).lower() == "batch":
            batch = int(self.opt("BatchSize"))
            batch = batch if 1 <= batch <= events else events
        return Settings(
            epochs=int(self.opt("NCycles")),
            bfgs=str(self.opt("TrainingMethod")).upper() == "BFGS",
            learning_rate=float(self.opt("LearningRate")),
            decay_rate=float(self.opt("DecayRate")),
            test_rate=int(self.opt("TestRate")),
            batch=batch,
            reset_step=int(self.opt("ResetStep")),
            tau=float(self.opt("Tau")),
            regulate=bool(self.opt("UseRegulator")),
            update_limit=int(self.opt("UpdateLimit")),
            weight_range=float(self.opt("WeightRange")),
            sampling=float(self.opt("Sampling")),
            sampling_epochs=float(self.opt("SamplingEpoch")),
            sample_training=bool(self.opt("SamplingTraining")),
            sample_testing=bool(self.opt("SamplingTesting")),
            improvement=float(self.opt("ConvergenceImprove")),
            steps=int(self.opt("ConvergenceTests")),
        )

    def _sample(self, events: Events) -> Sample:
        desired, _ = targets_of(self, events)
        return Sample(
            np.asarray(events.values, dtype=np.float64),
            np.asarray(events.weights, dtype=np.float64),
            np.asarray(desired, dtype=np.float64).reshape(len(events), -1),
            events.classes == self.dsi.GetSignalClassIndex(),
            bool(self.opt("IgnoreNegWeightsInTraining")),
        )

    def train(self, events: Events) -> None:
        self.log.info("Training Network")
        self.log.info("")
        training, synapses = self._sample(events), len(self.network.weights)
        if synapses > training.count:
            self.log.warning(f"ANN too complicated: #events={training.count}\t#synapses={synapses}")
        test = self.loader.dataset().test if self.loader is not None else events
        watched = bool(self.opt("EpochMonitoring")) and self.analysis != REGRESSION
        cycles = Cycles(
            self.network,
            KINDS[self.analysis],
            self.settings(training.count),
            training,
            self._sample(self.handler.apply(test)),
            self.random,
            TRandom3(int(self.opt("RandomSeed"))),
            self.log,
            EpochMonitor() if watched else None,
        )
        cycles.run()
        self._finish(cycles)
        self.cycles, self._statistics = cycles, events

    def _finish(self, cycles: Cycles) -> None:
        """The regulators' last word, and the inverse Hessian a regulated network is kept with."""
        train, test = (np.float32(cycles.estimate(name)) for name in ("training", "testing"))
        if cycles.regulator is not None:
            self.log.info(
                f"Finalizing handling of Regulator terms, trainE={train:g} testE={test:g}"
            )
            cycles.update(cycles.regulator)
            self.log.info("Done with handling of Regulator terms")
        if cycles.regulator is not None or self.opt("CalculateErrors"):
            self.inverse = inverse_hessian(self.network, cycles.seen["training"], cycles.entropy)

    # -- what it answers -----------------------------------------------------------------------

    def evaluate(self, values: Any) -> Any:
        found = self.network.outputs(values)
        if self.analysis == CLASSIFICATION:
            return found[:, 0]
        if self.analysis == REGRESSION:
            return self.handler.inverse_targets(found)
        return class_shares(found)

    def ranking(self) -> tuple[str, list[tuple[str, float]]]:
        """``MethodANNBase::CreateRanking``: each input's squared weights times its usual size
        squared, which is the classes' mean or, where that is more, their spread."""
        events = self._statistics
        signal = events.classes == self.dsi.GetSignalClassIndex()
        first = self.network.matrices[0]
        found = []
        for index, info in enumerate(self.dsi.variables):
            column = np.asarray(events.values[:, index], dtype=np.float64)
            means, spreads = zip(
                *(_moments(column[side], events.weights[side]) for side in (signal, ~signal)),
                strict=True,
            )
            usual = max(sum(map(abs, means)) / 2.0, sum(spreads) / 2.0)
            squares = accumulate(0.0, first[index], first[index])
            found.append((info.label, squares * (usual * usual)))
        return "Importance", found

    def monitoring(self, output: Any, directory: str) -> None:
        """``WriteMonitoringHistosToFile``: the estimators, the weights, and a directory of what
        each test left, which is empty but for ``EpochMonitoring``."""
        self.log.info(f"Write special histos to file: {output.GetName()}:/{directory}")
        if output.silent or self.cycles is None:
            return
        weights = weight_histograms(self.network, "weights_hist")
        for histogram in [*self.cycles.histograms(), *weights]:
            output.write(directory, histogram)
        number, MethodMLP.monitored = MethodMLP.monitored, MethodMLP.monitored + 1
        name = f"EpochMonitoring_{number:4d}" if number else "EpochMonitoring"
        output.directory(f"{directory}/{name}")
        for histogram in self.cycles.watch.histograms() if self.cycles.watch is not None else []:
            output.write(f"{directory}/{name}", histogram)

    # -- the weight file -----------------------------------------------------------------------

    def add_weights(self, node: Node) -> None:
        self.network.write(node, self.inverse)

    def read_weights(self, node: Any) -> None:
        self.log.header("Building Network. ")
        self.log.info("Initializing weights")
        self.network, self.inverse = from_xml(
            node, ACTIVATIONS[self.hidden], self.output_name, self.combined
        )
