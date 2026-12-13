"""``MethodMLP``'s network and the ways it is trained, sum for sum as TMVA has them.

:mod:`.network` is ``MethodANNBase``: the layers with their bias nodes, the weights
``TRandom3`` starts them from, the passes through them. :mod:`.stepping` is back
propagation, which changes the weights at every event; :mod:`.quasinewton` is ``BFGS``,
which changes them once for the whole sample; :mod:`.cycles` is the loop around either one,
with the estimator of the training and of the test sample, the convergence test and the
histograms; :mod:`.regulator` is the Bayesian regulator that keeps the weights small.
"""

from __future__ import annotations

from .cycles import Cycles, Settings
from .network import Perceptron, from_xml
from .samples import Sample

__all__ = ["Cycles", "Perceptron", "Sample", "Settings", "from_xml"]
