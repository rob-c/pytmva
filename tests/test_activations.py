"""The activations of a network, at the ends of what a number can be."""

from __future__ import annotations

import warnings

import numpy as np

from pytmva.networks import activate


def test_a_sigmoid_far_below_zero_is_zero_and_says_nothing_of_it():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = activate("sigmoid", np.array([-1000.0, 0.0, 1000.0]))
    assert found.tolist() == [0.0, 0.5, 1.0]
