"""The options a verbose method lists, as ROOT 6.40.04 writes them with colour and without."""

from __future__ import annotations

import pytest

from pytmva.log import CONFIG, Logger
from pytmva.optiondump import print_parsed
from pytmva.options import Options

DECLARED = (
    ("V", "False", "Verbose output"),
    ("Layout", "DENSE|0", "Layout of the network."),
    ("RandomSeed", "0", "Random seed"),
)
WITH_NONE = [
    "Parsing option string: ", '... "V:Layout=TANH|4"', "The following options are set:",
    "- By User:", "    <none>", "- Default:",
    '    Boost_num: "0" [Number of times the classifier will be boosted]',
]  # fmt: skip
WITH_GIVEN = [
    "Parsing option string: ", '... "V:Layout=TANH|4"', "The following options are set:",
    "- By User:", '    V: "True" [Verbose output]', '    Layout: "TANH|4" [Layout of the network.]',
    "- Default:", '    RandomSeed: "0" [Random seed]',
]  # fmt: skip


@pytest.mark.parametrize(("coloured", "tag"), [(True, ""), (False, "<VERBOSE> ")])
def test_a_listing_is_tagged_as_verbose_where_there_is_no_colour(
    coloured, tag, monkeypatch, capsys
):
    monkeypatch.setattr(CONFIG, "use_color", coloured)
    monkeypatch.setattr(CONFIG, "silent", False)  # as a silent factory before this leaves it not
    print_parsed(Logger("DL"), Options("V:Layout=TANH|4"), DECLARED)
    lines = capsys.readouterr().out.splitlines()
    assert lines == [f"{tag}{'':25}: {line}" for line in WITH_NONE + WITH_GIVEN]
