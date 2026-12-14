"""The options a verbose method lists, as ROOT 6.40.04 writes them with colour and without."""

from __future__ import annotations

import pytest

from pytmva import DataLoader, Factory, Types
from pytmva.log import CONFIG, Logger
from pytmva.optiondump import print_parsed
from pytmva.options import Options, spelled
from trees import VARIABLES, gaussian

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


def test_options_written_as_keywords_are_the_option_string_they_spell():
    """Each call that ends in an option string takes it as PyROOT's keywords too."""
    def booked(*job, factory, method, split):
        data = DataLoader("ds")
        for variable in VARIABLES:
            data.AddVariable(variable, "F")
        data.AddSignalTree(gaussian("signal", 1.0, 1))
        data.AddBackgroundTree(gaussian("background", -1.0, 2))
        data.PrepareTrainingAndTestTree("", "", *split[0], **split[1])
        made = Factory(*job, *factory[0], **factory[1])
        made.BookMethod(data, Types.kBDT, "BDT", *method[0], **method[1])
        return made.options.text, made.GetMethod("ds", "BDT").options.text, data.info.split_options

    strings = booked(
        "job", factory=(["!V:Silent:!Color:AnalysisType=Classification"], {}),
        method=(["!H:NTrees=5:MaxDepth=2:MinNodeSize=2.5%"], {}),
        split=(["nTrain_Signal=50:!V"], {}),
    )  # fmt: skip
    words = booked(
        "job",
        factory=([], {"V": False, "Silent": True, "Color": False,
                      "AnalysisType": "Classification"}),
        method=([], {"H": False, "NTrees": 5, "MaxDepth": 2, "MinNodeSize": "2.5%"}),
        split=([], {"nTrain_Signal": 50, "V": False}),
    )  # fmt: skip
    assert words == strings
    assert words[0] == "!V:Silent:!Color:AnalysisType=Classification"


def test_a_keyword_that_names_a_parameter_is_that_parameter():
    assert spelled({"V": False, "Color": True, "Shrinkage": 0.10, "VarTransform": None}) == (
        "!V:Color:Shrinkage=0.1:VarTransform=None"
    )
    made = Factory(job="named", Silent=True)
    assert (made.job, made.options.flag("Silent", False)) == ("named", True)
