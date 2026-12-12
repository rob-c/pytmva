"""TMVA's deep network of every kind of layer: dense, convolutional, recurrent and the rest.

:mod:`.layers` and its neighbours are the layers - each works its output out, hands a
gradient back, describes itself and writes itself - :mod:`.layout` reads TMVA's option
strings into them, :mod:`.network` is the chain of them, and :mod:`.descent` trains it as
``MethodDL::TrainDeepNet`` does.
"""

from __future__ import annotations

from .descent import Training, describe_phase
from .layout import build, input_shape
from .network import DeepNetwork, from_xml

__all__ = ["DeepNetwork", "Training", "build", "describe_phase", "from_xml", "input_shape"]
