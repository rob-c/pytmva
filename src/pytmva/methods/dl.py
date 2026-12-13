"""``DL`` - and its old name ``DNN`` - TMVA's deep network, as it is booked and answers.

``Layout=TANH|128,TANH|128,LINEAR`` gives each layer's activation and
width (a width may be written in ``N``, the number of inputs); the
``TrainingStrategy`` phases - ``LearningRate``, ``Momentum``,
``ConvergenceSteps``, ``BatchSize``, ``WeightDecay``, ``DropConfig``,
``Optimizer=ADAM`` or ``SGD``, ``MaxEpochs`` - are run in turn on the first
``1 - ValidationSize`` of the training events, stopping each once the rest
have not improved for ``ConvergenceSteps`` epochs. :mod:`.deep` builds the
network and trains it, whatever the layers are: TMVA has one training for
them all, its own random numbers and its own order of the events.
"""

from __future__ import annotations

from typing import Any, ClassVar

from ..dataset import Events
from ..log import CONFIG
from ..method import CLASSIFICATION, MULTICLASS, REGRESSION, Method
from ..xmlfile import Node
from .deep import Deep

__all__ = ["MethodDL", "MethodDNN"]

#: Where TMVA sends whoever asks for an architecture there is not.
SEE_GUIDE = "See the TMVA Users' Guide for instructions if you encounter problems."


class MethodDL(Method):
    """``TMVA::MethodDL``: a network of layers, trained in batches."""

    type_name = "DL"
    collects = True
    analyses = frozenset({CLASSIFICATION, REGRESSION, MULTICLASS})
    defaults: ClassVar[dict[str, Any]] = {
        "InputLayout": "0|0|0",
        "BatchLayout": "0|0|0",
        "Layout": "DENSE|(N+100)*2|SOFTSIGN,DENSE|0|LINEAR",
        "ErrorStrategy": "CROSSENTROPY",
        "WeightInitialization": "XAVIER",
        "RandomSeed": 0,
        "ValidationSize": "20%",
        "Architecture": "CPU",
        "TrainingStrategy": (
            "LearningRate=1e-3,Momentum=0.0,ConvergenceSteps=100,MaxEpochs=2000,Optimizer=ADAM,"
            "BatchSize=30,TestRepetitions=1,WeightDecay=0.0,Regularization=None,DropConfig=0.0"
        ),
    }

    loose: ClassVar[dict[str, str]] = {
        **dict.fromkeys(("CROSSENTROPY", "SUMOFSQUARES", "MUTUALEXCLUSIVE"), "ErrorStrategy"),
        **dict.fromkeys(
            ("XAVIER", "XAVIERUNIFORM", "GAUSS", "UNIFORM", "IDENTITY", "ZERO"),
            "WeightInitialization",
        ),
        **dict.fromkeys(("STANDARD", "CPU", "GPU", "OPENCL", "CUDNN"), "Architecture"),
    }

    def process_options(self) -> None:
        self.architecture = str(self.opt("Architecture")).upper()
        self.option_values["Architecture"] = "CPU"  # the one there is, whatever was asked for
        self.history: dict[str, list[tuple[int, float]]] = {"trainingError": [], "valError": []}
        #: The samples whose events have been transformed as one.
        self.collected: set[str] = set()
        try:
            self.deep = Deep(self)
        except ValueError as why:
            raise self.log.fatal(str(why)) from why

    def _validation_count(self, total: int) -> int:
        text = str(self.opt("ValidationSize")).strip()
        if text.endswith("%"):
            return int(total * (float(text[:-1]) / 100.0))
        fraction = float(text)
        return int(total * fraction) if fraction < 1 else int(fraction)

    def setup(self) -> None:
        if self.opt("V"):
            from ..optiondump import DL_OPTIONS, print_parsed

            print_parsed(self.log, self.options, DL_OPTIONS)
        super().setup()

    def booked(self) -> None:
        """``ProcessOptions``' word on the architecture, which is always the CPU here."""
        if self.architecture == "STANDARD":
            self.log.warning(
                "The STANDARD architecture is not supported anymore. Please use Architecture=CPU "
                f"or Architecture=CPU.{SEE_GUIDE}"
            )
            self.log.info("We will use instead the CPU architecture")
        if self.architecture == "OPENCL":
            self.log.error(
                "The OPENCL architecture has not been implemented yet. Please use "
                f"Architecture=CPU or Architecture=CPU for the time being. {SEE_GUIDE}"
            )
            self.log.info("We will try using the GPU-CUDA architecture if available")
        if self.architecture in ("GPU", "CUDNN", "OPENCL"):
            self.log.error(
                "CUDA backend not enabled. Please make sure you have CUDA installed and it was "
                "successfully detected by CMAKE by using -Dtmva-gpu=On  "
            )
            self.log.info("Will now use instead the CPU architecture !")
        self.log.info("Will now use the CPU architecture with BLAS and IMT support !")
        super().booked()

    def train(self, events: Events) -> None:
        nvalid = self._validation_count(len(events))
        self.log.info(
            "Start of deep neural network training on CPU using MT,  nthreads = "
            f"{CONFIG.GetNCpu()}"
        )
        self.log.info("")
        if self.handler.transforms:
            self.handler.print_stats(events)
        self.history = {"trainingError": [], "valError": []}
        self.collected.add("training")
        self.deep.train(events, nvalid)

    def evaluating(self, events: Events, kind: str) -> None:
        """``MethodDL::GetMvaValues``: the batches a sample is evaluated in, as many events as
        were trained on at once or, of a network read from its file, a number of TMVA's own;
        and what its events are transformed to, the first time they are."""
        size = min(self.deep.network.batch, len(events))
        self.log.info(f"Evaluate deep neural network on CPU using batches with size = {size}")
        self.log.info("")
        if self.handler.transforms and kind not in self.collected:
            self.handler.print_stats(self.handler.apply(events))
        self.collected.add(kind)

    def evaluate(self, values: Any) -> Any:
        found = self.deep.network(values)
        if self.analysis == CLASSIFICATION:
            return found[:, 0]
        if self.analysis == REGRESSION:
            return self.handler.inverse_targets(found)
        return found

    def add_weights(self, node: Node) -> None:
        self.deep.write(node)

    def read_weights(self, node: Any) -> None:
        self.deep.read(node)


class MethodDNN(MethodDL):
    """``TMVA::MethodDNN``: ``kDNN``, the deep network's old name, trained as ``DL`` is."""

    type_name = "DNN"
