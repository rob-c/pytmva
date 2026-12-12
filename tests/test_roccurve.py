"""The curve of every output value, against the numbers ROOT 6.40.04 gave on arm64.

The outputs are ones Python's generator draws, so that ROOT was given the very same ones: forty
of seven values, five hundred of thirty, three thousand all different, one, and sixty alike.
"""

from __future__ import annotations

import random

import numpy as np
import pytest

from pytmva import evaluation, multieval
from pytmva.roccurve import Curve

SAMPLES = ((40, 7), (500, 30), (3000, 10**9), (1, 3), (60, 1))
LEVELS = (0.01, 0.1, 0.3, 0.77)
#: ROOT adds the last trapeziums with a fused multiply-add, which other processors do not have.
FUSED_REL = 1e-15


def samples():
    drawn = random.Random(3)
    for count, levels in SAMPLES:
        first, _ = ([drawn.randrange(levels) / 7 for _ in range(count)] for _ in range(2))
        weights, _ = ([drawn.random() for _ in range(count)] for _ in range(2))
        yield first, [drawn.random() < 0.5 for _ in range(count)], weights


ROOTS = [
    (
        0,
        False,
        0.7348901098901099,
        [0.23615384615384616, 0.4, 0.7692307692307693, 0.8461538461538461],
    ),
    (
        0,
        True,
        0.7450804764506932,
        [0.2801921683788897, 0.38384507581650473, 0.7798332417982701, 0.8855152209263436],
    ),
    (
        1,
        False,
        0.4523127895007719,
        [0.0072413793103448375, 0.06465517241379311, 0.1956896551724138, 0.7672413793103449],
    ),
    (
        1,
        True,
        0.4506124996803793,
        [0.0045647950274453055, 0.07481022470201877, 0.19003296963500949, 0.7728216193617811],
    ),
    (
        2,
        False,
        0.4871172834015299,
        [0.010958904109589041, 0.09657534246575346, 0.2897260273972602, 0.7506849315068493],
    ),
    (
        2,
        True,
        0.48979351304951346,
        [0.010691407920923535, 0.10747828467790566, 0.2970710708711579, 0.7536138025230421],
    ),
    (3, False, 0.5, [0.01, 0.1, 0.3, 0.77]),
    (3, True, 0.5, [0.01, 0.1, 0.3, 0.77]),
    (
        4,
        False,
        0.5417130144605117,
        [0.0, 0.0379310344827586, 0.3896551724137931, 0.8575862068965517],
    ),
    (
        4,
        True,
        0.530902088372892,
        [0.0, 0.0709031284538182, 0.37287292090449203, 0.8383135078940647],
    ),
]


@pytest.mark.parametrize(("sample", "weighted", "area", "efficiencies"), ROOTS)
def test_the_area_and_the_efficiencies_are_roots(sample, weighted, area, efficiencies):
    values, signal, weights = list(samples())[sample]
    curve = Curve.ordered(values, signal, weights if weighted else None)
    assert curve.integral() == pytest.approx(area, rel=FUSED_REL, abs=0)
    found = [curve.eff_s_for_eff_b(level) for level in LEVELS]
    assert found == pytest.approx(efficiencies, rel=1e-14, nan_ok=True)
    used = weights if weighted else np.ones(len(values))
    assert evaluation.roc_integral(values, signal, used) == curve.integral()
    level = multieval.eff_s_for_eff_b(values, signal, used, 0.1)
    assert level == pytest.approx(found[1], rel=0, abs=0, nan_ok=True)


def test_the_curve_starts_at_every_signal_kept_and_ends_at_every_background_refused():
    kept, refused = evaluation.roc_curve([0.1, 0.7, 0.4], [False, True, True], [1, 1, 3])
    assert kept.tolist() == [1, 1, 1, 0.25, 0]
    assert refused.tolist() == [0, 1, 1, 1, 1]


def test_outputs_that_are_not_ordered_are_taken_as_they_come():
    assert Curve([0.7, 0.1], [False, True]).values.tolist() == [np.float32(0.7), np.float32(0.1)]


def test_no_events_at_all_are_a_curve_of_its_two_ends():
    curve = Curve([], [])
    assert curve.sensitivity().tolist() == [1, 0]
    assert curve.specificity().tolist() == [0, 1]
    assert curve.integral() == 0.5
