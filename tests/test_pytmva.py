"""Standalone tests for ``pytmva`` without ``xrdroot``."""

from __future__ import annotations

import array
import sys

import numpy as np

import pytmva
from pytmva import DataLoader, Factory, Reader, Types


class _ArrayTree:
    def __init__(self, name: str, cols: dict[str, np.ndarray]) -> None:
        self._name = name
        self._cols = cols

    def GetName(self) -> str:
        return self._name

    def GetEntries(self) -> int:
        return len(next(iter(self._cols.values())))

    def __len__(self) -> int:
        return self.GetEntries()

    def arrays(self, names: list[str] | None = None) -> dict[str, np.ndarray]:
        if names is None:
            return dict(self._cols)
        return {k: self._cols[k] for k in names}


def test_standalone_fisher_bdt_xml_roundtrip_without_xrdroot(monkeypatch, tmp_path) -> None:
    monkeypatch.setitem(sys.modules, "xrdroot", None)
    monkeypatch.chdir(tmp_path)

    rng = np.random.default_rng(7)
    n = 300
    sig = _ArrayTree("sig", {"x": rng.normal(1.5, 0.8, n), "y": rng.normal(1.0, 0.8, n)})
    bkg = _ArrayTree("bkg", {"x": rng.normal(-1.5, 0.8, n), "y": rng.normal(-1.0, 0.8, n)})

    loader = DataLoader("ds")
    loader.AddVariable("x", "F")
    loader.AddVariable("y", "F")
    loader.AddSignalTree(sig, 1.0)
    loader.AddBackgroundTree(bkg, 1.0)
    loader.PrepareTrainingAndTestTree(
        "",
        "nTrain_Signal=150:nTrain_Background=150:SplitMode=Random:!V",
    )

    factory = Factory("TMVAClassification", None, "!V:Silent:!Color:AnalysisType=Classification")
    factory.BookMethod(loader, Types.kFisher, "Fisher", "!H:!V:Fisher")
    factory.BookMethod(loader, Types.kBDT, "BDT", "!H:!V:NTrees=20:MaxDepth=2")
    factory.TrainAllMethods()
    factory.TestAllMethods()
    factory.EvaluateAllMethods()

    assert factory.GetROCIntegral(loader, "Fisher") > 0.9
    assert factory.GetROCIntegral(loader, "BDT") > 0.9

    # XML weights round-trip via Reader
    reader = Reader("!Color:Silent")
    vx = array.array("f", [0.0])
    vy = array.array("f", [0.0])
    reader.AddVariable("x", vx)
    reader.AddVariable("y", vy)
    weights = tmp_path / "ds" / "weights" / "TMVAClassification_Fisher.weights.xml"
    reader.BookMVA("Fisher", str(weights))

    vx[0], vy[0] = 2.0, 1.5
    sig_score = reader.EvaluateMVA("Fisher")
    vx[0], vy[0] = -2.0, -1.5
    bkg_score = reader.EvaluateMVA("Fisher")
    assert sig_score > bkg_score
    assert pytmva.__all__
