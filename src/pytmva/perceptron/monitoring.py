"""What a perceptron leaves in the output file: its weights, and with ``EpochMonitoring`` how it
answered at every test of its training."""

from __future__ import annotations

from typing import Any

import numpy as np

from .. import hists
from .network import Perceptron
from .samples import Sample

__all__ = ["EpochMonitor", "weight_histograms"]

#: The bins of an epoch's answers, and how far from nought they reach on either side.
ANSWER_BINS, ANSWER_LIMIT = 100, 2.0


def weight_histograms(network: Perceptron, stem: str) -> list[Any]:
    """``CreateWeightMonitoringHists``: the weights between each two layers, a bin each."""
    made = []
    for index, weights in enumerate(network.matrices):
        before, after = weights.shape
        # The next layer's bias node is a neuron of it too, which no synapse leads to.
        bins = np.zeros((before, after + (index + 2 < len(network.sizes))))
        bins[:, :after] = weights
        made.append(
            hists.matrix(f"{stem}{index}{index + 1}", bins, entries=int(np.size(weights)))
        )
    return made


class EpochMonitor:
    """The histograms of each test: the signal's answers, the background's, and the weights."""

    def __init__(self) -> None:
        self.made: dict[str, list[Any]] = {"S": [], "B": [], "W": []}

    def __call__(self, network: Perceptron, sample: Sample, name: str, epoch: int) -> None:
        used = sample.used
        answers = network.outputs(sample.inputs[used])[:, -1].astype(np.float32)
        weights, signal = sample.weights[used].astype(np.float32), sample.signal[used]
        word = "train" if name == "training" else "test"
        for letter, mine in (("S", signal), ("B", ~signal)):
            title = f"convergencetest___mlp_{word}_epoch_{epoch:04d}_{letter}"
            spec = (ANSWER_BINS, -ANSWER_LIMIT, ANSWER_LIMIT)
            self.made[letter].append(hists.filled(title, title, spec, answers[mine], weights[mine]))
        if name == "training":
            stem = f"epochmonitoring___epoch_{epoch:04d}_weights_hist"
            self.made["W"].extend(weight_histograms(network, stem))

    def histograms(self) -> list[Any]:
        """All of them, the signal's first and the weights last, as TMVA writes them."""
        return [histogram for kind in self.made.values() for histogram in kind]
