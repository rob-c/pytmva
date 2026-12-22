"""Small samples in memory, a Factory run over them, and the pieces the tests look at."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from pytmva import DataLoader, Factory

#: The variables every sample here has.
VARIABLES = ("x", "y", "z")


class ArrayTree:
    """A tree of columns, and of expressions of them, as a ``DataLoader`` asks for them."""

    def __init__(self, name: str, columns: dict[str, Any]) -> None:
        self._name, self._columns = name, columns

    def GetName(self) -> str:
        return self._name

    def GetEntries(self) -> int:
        return len(next(iter(self._columns.values())))

    def arrays(self, names: list[str] | None = None) -> dict[str, Any]:
        return {name: eval(name, {}, self._columns) for name in names or self._columns}

    def __len__(self) -> int:
        return self.GetEntries()


def gaussian(name: str, shift: float, seed: int, count: int = 200) -> ArrayTree:
    """Three Gaussian variables apart from zero by ``shift``, and a weight beside them."""
    rng = np.random.default_rng(seed)
    columns = {v: rng.normal(shift * (i + 1) / 3, 1.0, count) for i, v in enumerate(VARIABLES)}
    return ArrayTree(name, {**columns, "weight": rng.uniform(0.5, 1.5, count)})


def loader(name: str = "ds", spectator: bool = False, shift: float = 1.0) -> DataLoader:
    """A signal and a background of 200 events each, half of either to train on."""
    made = DataLoader(name)
    for variable in VARIABLES:
        made.AddVariable(variable, "F")
    if spectator:
        made.AddSpectator("twice := 2*x", "Twice", "cm", "F")
    made.AddSignalTree(gaussian("signal", shift, 1))
    made.AddBackgroundTree(gaussian("background", -shift, 2))
    made.SetBackgroundWeightExpression("weight")
    made.PrepareTrainingAndTestTree("", "SplitMode=Random:NormMode=NumEvents:!V")
    return made


def negative_loader(name: str = "ds") -> DataLoader:
    """The signal and the background of :func:`loader`, a fifth of the events weighing less
    than nothing."""
    made = DataLoader(name)
    for variable in VARIABLES:
        made.AddVariable(variable, "F")
    made.AddSignalTree(gaussian("signal", 1.0, 1))
    made.AddBackgroundTree(gaussian("background", -1.0, 2))
    made.SetWeightExpression("weight-0.7")
    made.PrepareTrainingAndTestTree("", "SplitMode=Random:NormMode=NumEvents:!V")
    return made


def counting_loader(name: str = "ds") -> DataLoader:
    """The signal and the background with their variables cut to whole numbers, so that many
    events are the same distance from a point; the signal's weights are the background's."""
    made = DataLoader(name)
    for variable in VARIABLES:
        made.AddVariable(variable, "F")
    for title, shift, seed in (("signal", 1.0, 1), ("background", -1.0, 2)):
        columns = gaussian(title, shift, seed).arrays()
        whole = {name: np.round(columns[name]) for name in VARIABLES}
        tree = ArrayTree(f"{title}_counts", {**whole, "weight": columns["weight"]})
        getattr(made, f"Add{title.capitalize()}Tree")(tree)
    made.SetWeightExpression("weight")
    made.PrepareTrainingAndTestTree("", "SplitMode=Random:NormMode=NumEvents:!V")
    return made


def regression_loader(name: str = "ds") -> DataLoader:
    """400 events whose target is a smooth function of two variables."""
    rng = np.random.default_rng(7)
    x, y = rng.uniform(0, 5, 400), rng.uniform(0, 5, 400)
    made = DataLoader(name)
    made.AddVariable("x", "F")
    made.AddVariable("y", "F")
    made.AddTarget("t")
    tree = ArrayTree("tree", {"x": x, "y": y, "t": 10 * x + 5 * y * y + rng.normal(0, 1, 400)})
    made.AddRegressionTree(tree, 1.0)
    made.PrepareTrainingAndTestTree("", "SplitMode=Random:NormMode=NumEvents:!V")
    return made


def trained(
    kind: Any, options: str, data: DataLoader | None = None, analysis: str = "Classification"
) -> Any:
    """The method ``M`` of a Factory ``job``, trained in silence over ``data``."""
    factory = Factory("job", None, f"!V:Silent:!Color:AnalysisType={analysis}")
    method = factory.BookMethod(data or loader(), kind, "M", options)
    factory.TrainAllMethods()
    return method


def written(suffix: str, dataset: str = "ds") -> str:
    """The text of the method's weight file, or of its standalone class."""
    return Path(dataset, "weights", f"job_M.{suffix}").read_text()


def multiclass_loader(name: str = "ds") -> DataLoader:
    """Three classes of 200 events each, half of each to train on."""
    made = DataLoader(name)
    for variable in VARIABLES:
        made.AddVariable(variable, "F")
    for seed, (title, shift) in enumerate((("low", -1.0), ("middle", 0.5), ("high", 1.5))):
        made.AddTree(gaussian(title, shift, seed + 3), title)
    made.PrepareTrainingAndTestTree("", "SplitMode=Random:NormMode=NumEvents:!V")
    return made


class Folder:
    """A directory of a file in memory, or the file: what is written to it, under its path."""

    def __init__(self, path: str, kept: dict) -> None:
        self.path, self.kept = path, kept

    def GetName(self) -> str:
        return self.path

    def GetDirectory(self, name: str) -> None:
        return None

    def mkdir(self, name: str, title: str) -> Folder:
        return Folder(f"{self.path}/{name}", self.kept)

    def _writable(self) -> Folder:
        return self

    def _note_key(self, *_: object) -> None:
        """Nothing lists the keys here."""

    @property
    def _xrd(self) -> Folder:
        return self

    def tree(self, name: str, specs: dict, title: str) -> Folder:
        """A tree to be written there: its own folder, which takes its columns."""
        return Folder(f"{self.path}/{name}", self.kept)

    def extend(self, columns: dict) -> None:
        self.kept[self.path] = columns

    def write(self, name: str, what: object, title: str = "") -> None:
        self.kept[f"{self.path}/{name}"] = what
