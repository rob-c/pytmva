"""The standalone C++ class of every method, compiled here and asked what the method answers."""

from __future__ import annotations

import shutil
import subprocess

import numpy as np
import pytest

from pytmva import Types
from pytmva.dataset import Events
from trees import VARIABLES, loader, trained, written

COMPILER = shutil.which("c++")

DRIVER = """\
#include <cstdio>
#include <string>
#include <vector>
#include "ds/weights/job_M.class.C"

int main() {
   std::vector<std::string> names = {"x", "y", "z"};
   ReadM method(names);
   for (double at : {-1.5, -0.5, 0.25, 1.0}) {
      std::vector<double> event = {at, 0.5 - at, 0.5 * at};
      std::printf("%.12g\\n", method.GetMvaValue(event));
   }
}
"""


@pytest.fixture(autouse=True)
def _here(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def compiled(tmp_path) -> np.ndarray:
    """What the class the Factory wrote answers at four points, once compiled."""
    (tmp_path / "driver.cxx").write_text(DRIVER)
    command = [str(COMPILER), "-std=c++17", "-O0", "-w", "driver.cxx", "-o", "driver"]
    subprocess.run(command, check=True, cwd=tmp_path)
    run = subprocess.run(["./driver"], check=True, cwd=tmp_path, capture_output=True, text=True)
    return np.array([float(line) for line in run.stdout.split()])


def points() -> Events:
    """The same four points, as events."""
    at = np.array([-1.5, -0.5, 0.25, 1.0], dtype=np.float32)
    values = np.column_stack([at, np.float32(0.5) - at, np.float32(0.5) * at])
    return Events(values, np.zeros((4, 0)), np.zeros((4, 0)), np.zeros(4, int), np.ones(4))


METHODS = [
    ("BDT", "NTrees=20:MaxDepth=3"),
    ("BDT", "NTrees=20:MaxDepth=2:BoostType=Grad:Shrinkage=0.3"),
    ("BDT", "NTrees=10:MaxDepth=2:BoostType=Bagging:UseYesNoLeaf=False"),
    ("Fisher", "Fisher"),
    ("Fisher", "Mahalanobis:VarTransform=Norm"),
    ("LD", "VarTransform=D"),
    ("Likelihood", "TransformOutput:PDFInterpol=Spline2:NSmoothSig[0]=20:NAvEvtPerBin=10"),
    ("Likelihood", "VarTransform=PCA"),
    ("MLP", "NCycles=3:HiddenLayers=4,3:NeuronType=tanh"),
    ("MLP", "NCycles=3:HiddenLayers=4:NeuronType=relu:VarTransform=G"),
    ("SVM", "Gamma=0.25:VarTransform=Norm"),
    ("FDA", "Formula=(0)+(1)*x0+(2)*x1:ParRanges=(-1,1);(-5,5);(-5,5):FitMethod=MC:SampleSize=50"),
    ("RuleFit", "Model=ModRuleLinear:nTrees=10"),
    ("Fisher", "VarTransform=U"),
]


@pytest.mark.skipif(COMPILER is None, reason="there is no C++ compiler here")
@pytest.mark.parametrize(("kind", "options"), METHODS)
def test_a_class_answers_as_the_method_it_was_written_from(tmp_path, kind, options):
    method = trained(getattr(Types, f"k{kind}"), options)
    direct = np.ravel(method.mva(points()))
    assert compiled(tmp_path) == pytest.approx(direct, rel=1e-4, abs=1e-5)


@pytest.mark.skipif(COMPILER is None, reason="there is no C++ compiler here")
def test_a_class_transforms_with_all_the_events_whatever_class_the_method_was_given(tmp_path):
    method = trained(Types.kFisher, "Fisher:VarTransform=D_Signal,P_Background")
    direct = np.ravel(method.evaluate(method.handler.apply_values(points().values, -1)))
    assert compiled(tmp_path) == pytest.approx(direct, rel=1e-4, abs=1e-5)


@pytest.mark.parametrize("kind", ["Cuts", "KNN", "PDERS"])
def test_a_method_that_cannot_be_written_says_so_in_its_class(kind):
    trained(getattr(Types, f"k{kind}"), "FitMethod=MC:SampleSize=100" if kind == "Cuts" else "")
    assert '   // not implemented for class: "ReadM"' in written("class.C")


def test_a_class_names_the_spectators_and_the_options_given(tmp_path):
    trained(Types.kFisher, "Fisher:VarTransform=N", loader(spectator=True))
    text = written("class.C")
    assert "twice" in text and 'VarTransform: "N"' in text
    assert all(f'"{name}"' in text for name in VARIABLES)
