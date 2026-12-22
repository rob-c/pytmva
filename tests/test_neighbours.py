"""Events left out for their weight, a sample too small to scale, and an option said twice."""

from __future__ import annotations

import numpy as np
import pytest

from pytmva import Types
from pytmva.log import CONFIG
from pytmva.methods.knn import scale_widths
from test_against_root import answers
from trees import VARIABLES, loader, negative_loader, trained

#: What ROOT 6.40.04 answers where a fifth of the events weigh less than nothing.
NEGATIVE = [
    ("KNN", "nkNN=10",
     [0.5479600202531844, 0.8865320394449856, 0.623969691326508, 0.8966450545966753]),
    ("KNN", "nkNN=10:IgnoreNegWeightsInTraining",
     [0.5479600202531844, 0.8865320394449854, 0.623969691326508, 0.8966450545966753]),
    ("LD", "",
     [0.08114688843488693, 0.09354756772518158, 0.10284808278083801, 0.11214859038591385]),
    ("LD", "IgnoreNegWeightsInTraining",
     [0.07845520973205566, 0.08987351506948471, 0.09843724220991135, 0.10700096935033798]),
]  # fmt: skip


@pytest.fixture(autouse=True)
def _here(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize(("kind", "options", "expected"), NEGATIVE)
def test_events_weighing_less_than_nothing_count_as_they_do_in_tmva(kind, options, expected):
    trained(getattr(Types, f"k{kind}"), options, negative_loader())
    assert answers("EvaluateMVA", VARIABLES) == pytest.approx(expected, rel=1e-6)


def test_a_sample_too_small_to_have_a_ninetieth_percentile_is_scaled_by_its_range():
    assert scale_widths(np.array([[3.0], [1.0], [5.0]]), 80).tolist() == [4.0]


def test_an_option_said_twice_is_warned_of_by_its_name_in_lower_case(capsys, monkeypatch):
    method = trained(Types.kKNN, "nkNN=7:NKNN=9", loader())
    monkeypatch.setattr(CONFIG, "silent", False)
    method.setup()
    assert ": Value for option nknn was previously set to 7\n" in capsys.readouterr().out
