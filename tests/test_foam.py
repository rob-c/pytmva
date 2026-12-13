"""PDE-Foam: what its foams answer is what ROOT 6.40.04's do, and what is written of them.

The answers are ROOT's own for the samples of :mod:`trees`, as in :mod:`test_against_root`: a
foam explores its cells with two thousand numbers of a generator seeded as TMVA seeds it, so a
sum rounded otherwise anywhere would cut other cells.
"""

from __future__ import annotations

import array

import numpy as np
import pytest
from pymaths import contraction

from pytmva import Reader, Types, hooks
from pytmva.foam import Density, Foam
from pytmva.log import CONFIG, TMVAError
from pytmva.methods.pdefoamio import pdefoam_columns
from test_against_root import answers
from trees import VARIABLES, ArrayTree, multiclass_loader, regression_loader, trained

#: A foam small enough to be quick, and deep enough to have cut every variable.
SMALL = "nActiveCells=30:nSampl=300:Nmin=10"


class Disk:
    """Files in memory: the trees, and the foams, written to each path."""

    def __init__(self) -> None:
        self.trees: dict[str, dict[str, ArrayTree]] = {}
        self.foams: dict[str, list] = {}

    def create(self, path: str) -> Disk:
        self.open = self.trees.setdefault(path, {})
        return self

    def read(self, path: str) -> Disk:
        return self.create(path)

    def write_foams(self, path: str, foams: list) -> None:
        """Keep the foams themselves, beside the trees a method reads its weights back from."""
        self.foams[path] = foams
        self.trees[path] = {foam.name: ArrayTree(foam.name, foam.columns()) for foam in foams}

    def __enter__(self) -> Disk:
        return self

    def __exit__(self, *_: object) -> None:
        """Nothing is held open."""

    def __getitem__(self, name: str) -> ArrayTree:
        return self.open[name]

    def tree(self, name: str, specs: dict, title: str) -> Disk:
        self.name = name
        return self

    def extend(self, columns: dict) -> None:
        self.open[self.name] = ArrayTree(self.name, columns)


@pytest.fixture(autouse=True)
def disk(tmp_path, monkeypatch) -> Disk:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(contraction, "CONTRACTS", True)
    made = Disk()
    for name in ("_OPEN_ROOT", "_CREATE_ROOT", "_SPEC_OF", "_WRITE_FOAMS"):
        monkeypatch.setattr(hooks, name, None)
    hooks.use_io_hooks(create=made.create, open_root=made.read, spec_of=lambda *_: None)
    return made


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        (
            SMALL,
            [
                (0.027768624946475029, 0.11295922100543976),
                (0.91840183734893799, 0.26681959629058838),
                (0.78005856275558472, 0.27515855431556702),
                (1.0, 0.40824830532073975),
            ],
        ),
        (
            f"SigBgSeparate=T:{SMALL}",
            [
                (0.29456731749215859, 0.10050440837722044),
                (0.97336364401756637, 0.089333056357351781),
                (0.74663025177522591, 0.088210589046458676),
                (0.74663025177522591, 0.088210589046458676),
            ],
        ),
    ],
)
def test_a_foam_answers_what_roots_does_and_with_its_error(options, expected):
    trained(Types.kPDEFoam, options)
    reader = Reader("Silent:!Color:Error")
    cells = {name: array.array("f", [0.0]) for name in VARIABLES}
    for name, cell in cells.items():
        reader.AddVariable(name, cell)
    reader.BookMVA("M", "ds/weights/job_M.weights.xml")
    found = []
    for at in (-1.5, -0.5, 0.25, 1.0):
        for cell, value in zip(cells.values(), (at, 0.5 - at, 0.5 * at), strict=True):
            cell[0] = value
        found.append((float(reader.EvaluateMVA("M")), float(reader.GetMVAError())))
    assert np.array(found) == pytest.approx(np.array(expected), rel=1e-6)


def test_the_foams_of_several_classes_answer_what_roots_do():
    trained(Types.kPDEFoam, SMALL, multiclass_loader(), "Multiclass")
    expected = [
        [0.29111445, 0.415548295, 0.293337256],
        [0.355056643, 0.254409194, 0.390534163],
        [0.271600485, 0.402407855, 0.32599166],
        [0.310858637, 0.365056664, 0.324084699],
    ]
    assert answers("EvaluateMulticlass", VARIABLES) == pytest.approx(np.array(expected), rel=1e-7)


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        (SMALL, [20.0910606, 20.0910606, 10.1261711, 10.1261711]),
        (  # cells so small that some are empty, and answer as their neighbours do
            "nActiveCells=150:nSampl=40:nBin=4:Nmin=0:VolFrac=0.02",
            [31.3921204, 9.29881573, 11.3036861, 11.3036861],
        ),
    ],
)
def test_a_foam_of_targets_answers_what_roots_does(options, expected):
    trained(Types.kPDEFoam, options, regression_loader(), "Regression")
    assert answers("EvaluateRegression", VARIABLES[:2]) == pytest.approx(expected, rel=1e-7)


def test_an_empty_cell_answers_as_the_cells_past_its_faces_do():
    options = "nActiveCells=150:nSampl=40:nBin=4:Nmin=0:VolFrac=0.02"
    trained(Types.kPDEFoam, options, regression_loader(), "Regression")
    reader = Reader("Silent:!Color")
    x, y = array.array("f", [0.0625]), array.array("f", [0.0])
    reader.AddVariable("x", x)
    reader.AddVariable("y", y)
    reader.BookMVA("M", "ds/weights/job_M.weights.xml")
    found = []
    for y[0] in (1.1875, 1.8125, 2.6875, 3.4375):
        found.extend(reader.EvaluateRegression("M"))
    assert found == pytest.approx([40.8912582, 38.6625252, 55.4290047, 89.7856293], rel=1e-7)


def test_a_foam_no_deeper_than_asked_answers_yes_or_no():
    trained(Types.kPDEFoam, "UseYesNoCell=T:MaxDepth=3:nActiveCells=30:nSampl=300:Nmin=0")
    assert list(answers("EvaluateMVA", VARIABLES)) == [-1.0, 1.0, 1.0, 1.0]


def test_a_host_that_streams_foams_is_given_them_as_they_were_grown(disk):
    hooks.use_io_hooks(write_foams=disk.write_foams)
    trained(Types.kPDEFoam, SMALL, multiclass_loader(), "Multiclass")
    (foams,) = disk.foams.values()
    assert [(foam.name, foam.number) for foam in foams] == [
        ("MultiClassFoam0", 0),
        ("MultiClassFoam1", 1),
        ("MultiClassFoam2", 2),
    ]
    assert foams[0].variables == list(VARIABLES)
    # ROOT's fHistEdg[1], of the cell it explored last.
    edge = foams[0].edges()[1]
    assert edge.name == "MultiClassFoam0_HistEdge_1"
    assert edge.values() == pytest.approx(
        [360.86623184, 522.23008083, 292.22572488, 211.5880703, 238.79193456], rel=1e-9
    )


def test_a_streamed_foam_of_one_cell_has_a_cell_without_parent_or_daughters():
    nothing = {"TObject": {"fUniqueID": 0, "fBits": 0}}
    cell = {"TObject": {"fUniqueID": 0, "fBits": 0}, "fSerial": 0, "fStatus": 1, "fBest": -1}
    cell |= {"fXdiv": 0.5, "fIntegral": 1.0, "fDrive": 0.0, "fElement": None}
    cell |= {"fParent": nothing, "fDaught0": nothing, "fDaught1": nothing}
    columns = pdefoam_columns({"fCells": [cell]})
    assert (columns["parent"], columns["dau0"], columns["dau1"]) == ([-1], [-1], [-1])


def test_a_root_cell_nothing_is_found_in_is_refused_as_tmva_refuses_it():
    with pytest.raises(TMVAError, match="No events were found during exploration of root cell"):
        trained(Types.kPDEFoam, "nActiveCells=12:nSampl=20:Nmin=0")


def test_a_root_cell_of_less_than_no_events_is_warned_of(capsys, monkeypatch):
    monkeypatch.setattr(CONFIG, "silent", False)
    options = {"nActiveCells": 1, "nSampl": 20, "nBin": 2, "Nmin": 0, "MaxDepth": 0}
    points = np.linspace(0.1, 0.9, 9)[:, None]
    density = Density(points, np.full(9, -1.0), np.array([0.5]), "event")
    foam = Foam("Lone", np.zeros(1), np.ones(1), density, options)
    foam.grow()
    assert "Negative number of events found during exploration of root" in capsys.readouterr().out
