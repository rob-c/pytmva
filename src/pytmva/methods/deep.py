"""What ``MethodDL`` does with a layout that has more than dense layers in it.

A network of dense layers alone is :mod:`..nettrain`'s; one with images, sequences or
normalisation in it is :mod:`..deepnet`'s, built, trained, described and written here.
"""

from __future__ import annotations

import sys
import time
from typing import TYPE_CHECKING, Any

from ..dataset import Events
from ..deepnet import DeepNetwork, Training, build, describe_phase, from_xml, input_shape
from ..deepnet.descent import Phase, read_phases
from ..deepnet.network import INITIALISATIONS
from ..hooks import TRandom3
from ..log import Logger
from ..method import CLASSIFICATION, MULTICLASS, REGRESSION
from ..xmlfile import Node
from .mlp import targets_of

if TYPE_CHECKING:
    from .dl import MethodDL

__all__ = ["Deep", "is_deep"]

#: The kinds of layer that only :mod:`..deepnet` has.
KINDS = ("CONV", "MAXPOOL", "BNORM", "RNN", "LSTM", "GRU")
#: ``ErrorStrategy``: the loss it is, and the letter a network is described with.
LOSSES = {
    "CROSSENTROPY": ("ce", "C"),
    "SUMOFSQUARES": ("mse", "R"),
    "MUTUALEXCLUSIVE": ("softmax", "M"),
}
#: The letter of the function the output is put through.
OUTPUTS = {"sigmoid": "S", "softmax": "T", "linear": "I"}


def is_deep(layout: str) -> bool:
    """Whether a ``Layout`` has a layer that is not a dense one or a change of shape."""
    return any(layer.split("|")[0].strip() in KINDS for layer in layout.split(","))


class Deep:
    """The deep network of one ``MethodDL``."""

    def __init__(self, method: MethodDL) -> None:
        self.method, self.log = method, method.log
        nvar, analysis = method.dsi.GetNVariables(), method.analysis
        strategy = str(method.opt("ErrorStrategy")).upper()
        if analysis == REGRESSION:
            strategy = "SUMOFSQUARES"
        self.kind, self.letter = LOSSES.get(strategy, LOSSES["CROSSENTROPY"])
        counts = {REGRESSION: method.dsi.GetNTargets(), MULTICLASS: method.dsi.GetNClasses()}
        shape = input_shape(str(method.opt("InputLayout")), nvar)
        if shape[0] * shape[1] * shape[2] != nvar:
            sides = " x ".join(map(str, shape))
            raise ValueError(f"the input layout {sides} does not hold the {nvar} input variables")
        layers = build(str(method.opt("Layout")), shape, nvar, counts.get(analysis, 1))
        output = {CLASSIFICATION: "sigmoid", MULTICLASS: "softmax"}.get(analysis, "linear")
        self.network = DeepNetwork(layers, shape, output)
        self.phases = read_phases(str(method.opt("TrainingStrategy")))
        if not self.phases:
            raise ValueError("a TrainingStrategy needs one training phase at the least")
        # A value per event is asked for batch by batch, several at once event by event.
        self.network.batch = self.phases[0].batch_size if analysis == CLASSIFICATION else 1

    def train(self, events: Events, valid: int) -> None:
        """``TrainDeepNet``: the phases one after another, each from the best of the last."""
        count, target = len(events) - valid, targets_of(self.method, events)[0]
        parts = events.values, target, events.weights
        seed, first = int(self.method.opt("RandomSeed")), self.phases[0].batch_size
        self.network.initialise(str(self.method.opt("WeightInitialization")), TRandom3(seed))
        for number, phase in enumerate(self.phases, 1):
            if phase.batch_size != first:
                self._refuse(first, phase.batch_size)
                break
            self._check(phase, count, valid)
            samples = [part[:count] for part in parts], [part[count:] for part in parts]
            training = Training(self.network, *samples, self.kind, phase)
            if number == 1:
                self._describe(phase)
            self.log.info(f"Using {count} events for training and {valid} for testing")
            self.log.info("Compute initial loss  on the validation data ")
            lowest = training.validate()
            self._header(number, phase, lowest)
            training.run(seed + number if seed else 0, lowest, _Report(self.method, phase, count))
            self.log.info("")

    def _refuse(self, first: int, size: int) -> None:
        """A later phase with batches of its own size ends the training, as it does TMVA's.

        The batches' layout is the first phase's, and is not made again.
        """
        shape = self.network.shape
        side = "height" if shape[0] == shape[1] == 1 else "depth"
        sys.stderr.write(
            f"Error in <TMVA::MethodDL::Train>: Given batch {side} of {first} (specified in "
            f"BatchLayout)  should be equal to given batch size {size}\n"
        )

    def _check(self, phase: Phase, train: int, valid: int) -> None:
        if min(train, valid) < phase.batch_size:
            raise self.log.fatal(
                f"Number of samples in the datasets are train: ({train}) test: ({valid}). One of "
                f"these is smaller than the batch size of {phase.batch_size}. Please increase the "
                "batch size to be at least the same size as the smallest of them."
            )

    def _describe(self, phase: Phase) -> None:
        """``TDeepNet::Print``, which goes past the logger."""
        self.log.info("*****   Deep Learning Network *****")
        layers, sides = self.network.layers, ", ".join(map(str, self.network.shape))
        lines = [
            f"DEEP NEURAL NETWORK:   Depth = {len(layers)}  Input = ( {sides} )  "
            f"Batch size = {phase.batch_size}  Loss function = {self.letter}"
        ]
        lines += [
            f"\tLayer {index}\t{layer.describe(phase.batch_size)}"
            for index, layer in enumerate(layers)
        ]
        sys.stdout.write("\n".join(lines) + "\n")

    def _header(self, number: int, phase: Phase, lowest: float) -> None:
        self.log.info(
            f"Training phase {number} of {len(self.phases)}:  Optimizer {describe_phase(phase)} "
            f"Learning rate = {phase.learning_rate:g} regularization {phase.regularization} "
            f"minimum error = {lowest:g}"
        )
        self.log.info("-" * 62)
        self.log.info(
            "     Epoch |   Train Err.   Val. Err.  t(s)/epoch   t(s)/Loss   nEvents/s Conv. Steps"
        )
        self.log.info("-" * 62)
        self.log.info("   Start epoch iteration ...")

    def write(self, node: Node) -> None:
        first = self.phases[0]
        self.network.dl_xml(
            node,
            self.letter,
            OUTPUTS[self.network.output],
            batch=first.batch_size,
            initialisation=INITIALISATIONS.get(
                str(self.method.opt("WeightInitialization")).upper(), "F"
            ),
            regularisation=first.regularization,
            decay=first.decay,
        )

    def read(self, node: Any) -> None:
        """The network a weight file holds, put through what its analysis puts it through."""
        read = from_xml(node)
        read.output, read.batch = self.network.output, self.network.batch
        self.network = read


class _Report:
    """What is said of each epoch tried, and the history it is kept in."""

    def __init__(self, method: MethodDL, phase: Phase, count: int) -> None:
        self.log: Logger = method.log
        self.history = method.history
        self.interval = phase.interval
        self.events = count // phase.batch_size * phase.batch_size * phase.interval
        self.start = time.perf_counter()

    def __call__(
        self, epoch: int, errors: tuple[float, float], improved: bool, since: int, tried: float
    ) -> None:
        """``tried`` is when the epochs ended and the validation began."""
        for name, error in zip(("trainingError", "valError"), errors, strict=True):
            self.history[name].append((epoch, error))
        if improved:
            self.log.info(f"{epoch:>10d} Minimum Test error found - save the configuration ")
        now = time.perf_counter()
        rate = self.events / max(tried - self.start, 1e-9)
        self.log.info(
            f"{epoch:>10d} | {errors[0]:>12.6g}{errors[1]:>12.6g}"
            f"{(now - self.start) / self.interval:>12.6g}{now - tried:>12.6g}"
            f"{rate:>12.6g}{since:>12d}"
        )
        self.start = time.perf_counter()
