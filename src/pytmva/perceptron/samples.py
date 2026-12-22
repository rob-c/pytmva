"""The events a network is trained or tested on, and the ones of them an epoch looks at."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = ["Sample", "draw_events", "float_total"]

#: A ``Sampling`` above it takes every event.
WHOLE = 0.999999
#: A ``Sampling`` below it takes every event too.
NONE = 1e-7


def float_total(values: Any) -> Any:
    """``Float_t total = 0; for (i) total += values[i];`` of doubles."""
    values = np.asarray(values, dtype=np.float64)
    single = values.astype(np.float32)
    if np.array_equal(single, values):
        # Only then is adding the doubles the same as adding floats.
        return np.add.accumulate(single)[-1] if len(single) else np.float32(0)
    total = 0.0
    for value in values.tolist():
        total = float(np.float32(total + value))
    return np.float32(total)


@dataclass
class Sample:
    """Events as a network sees them: its inputs, what they weigh, and what it should answer."""

    inputs: Any
    weights: Any
    desired: Any
    #: Which events are the signal class's.
    signal: Any
    #: Leave the events of negative weight out, as ``IgnoreNegWeightsInTraining`` says?
    positive: bool = False

    def __post_init__(self) -> None:
        #: The events it has, those left out counted, as ``GetNEvents`` does.
        self.count = len(self.weights)
        self.used = np.arange(self.count)
        if self.positive:
            self.used = np.flatnonzero(~(np.asarray(self.weights) < 0))
        self.total = float_total(self.weights[self.used])

    def chosen(self, events: Any) -> Sample:
        """The sample of only these events."""
        return Sample(
            self.inputs[events],
            self.weights[events],
            self.desired[events],
            self.signal[events],
            self.positive,
        )


def draw_events(count: int, fraction: float, random: Any) -> Any:
    """``InitSampling`` and ``CreateSampling``: the events of ``count`` an epoch is to see.

    Numbers are drawn along the line of all the events' importances, each of which is one
    again whenever the events are drawn, and every event takes the lowest number left that it
    reaches. None is taken twice, so the last numbers may find no event.
    """
    if fraction > WHOLE or fraction < NONE:
        return None
    wanted = int(np.float32(np.float32(fraction) * np.float32(count)))
    drawn = np.sort((random.random(wanted) * float(count)).astype(np.float32)).tolist()
    found: list[int] = []
    total = np.float32(1e-9)
    for event in range(count):
        total = np.float32(total + np.float32(1))
        if len(found) < wanted and total >= drawn[len(found)]:
            found.append(event)
    return np.array(found, dtype=np.int64)
