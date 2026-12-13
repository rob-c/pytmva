"""The deep network's layers: their gradients are those of what they work out."""

from __future__ import annotations

from functools import reduce
from typing import Any

import numpy as np
import pytest

from pytmva.deepnet import build, images, layers, recurrent

#: A layout, and the depth, height and width of an event given to it.
LAYOUTS = [
    ("DENSE|4|TANH,DENSE|3|SIGMOID", (1, 1, 5)),
    ("DENSE|4|SOFTSIGN,DENSE|3|GAUSS", (1, 1, 5)),
    ("DENSE|4|SYMMRELU,BNORM", (1, 1, 5)),
    ("CONV|2|3|3|1|1|1|1|TANH,BNORM,MAXPOOL|2|2|1|1,RESHAPE|FLAT,DENSE|2", (2, 4, 4)),
    ("CONV|2|2|2|2|2|0|0|RELU", (1, 4, 4)),
    ("RNN|3|4|3|0|1", (3, 1, 4)),
    ("RNN|3|4|3|0|0", (3, 1, 4)),
    ("LSTM|3|4|3|0|1", (3, 1, 4)),
    ("LSTM|3|4|3|0|0", (3, 1, 4)),
    ("GRU|3|4|3|0|1|0", (3, 1, 4)),
    ("GRU|3|4|3|0|1|1", (3, 1, 4)),
]


def forward(net: list[Any], x: Any) -> Any:
    for layer in net:
        x = layer.forward(x, True)
    return x


def slopes(total: Any, values: Any) -> Any:
    """The central differences of ``total()`` along every element of ``values``."""
    found, step = np.zeros_like(values), 1e-5
    for at in np.ndindex(values.shape):
        kept = values[at]
        values[at] = kept + step
        above = total()
        values[at] = kept - step
        found[at], values[at] = (above - total()) / (2 * step), kept
    return found


@pytest.mark.parametrize(("layout", "shape"), LAYOUTS)
def test_a_layers_gradients_are_the_slopes_of_its_output(monkeypatch, layout, shape):
    # In single precision a difference is mostly rounding, so the layers are run in double.
    for module in (layers, images, recurrent):
        monkeypatch.setattr(module, "f32", np.float64)
    rng, size = np.random.default_rng(3), int(np.prod(shape))
    net = build(layout, shape, size, 1)
    for layer in net:
        layer.initialise(lambda rows, columns: 0.5 * rng.normal(size=(rows, columns)))
    x = rng.normal(size=(6, size))
    along = rng.normal(size=forward(net, x).shape)
    gradient = reduce(lambda found, layer: layer.backward(found), reversed(net), along)
    learnt = [pair for layer in net for pair in zip(layer.learnt, layer.grads, strict=True)]

    def total() -> float:
        return float(np.sum(forward(net, x) * along))

    for values, found in [(x, gradient), *learnt]:
        assert found == pytest.approx(slopes(total, values), abs=1e-7)
