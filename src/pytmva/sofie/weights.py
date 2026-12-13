"""A model's weights in a file of their own, and the C++ that reads them back.

The file is text - a tensor's name, how many numbers it has, and the numbers in the nine digits
that give them back exactly - or a ROOT file with a directory of vectors, which is written by
whoever knows how to write one.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from pytmva.sofie.shapes import float_text

if TYPE_CHECKING:
    from pytmva.sofie.model import Model
    from pytmva.sofie.tensors import Initialized

__all__ = ["BinaryWriter", "output", "reading", "weights", "weights_text"]

#: Writes named vectors into a directory of a ROOT file that may have others already.
BinaryWriter = Callable[[str, str, dict[str, np.ndarray[Any, Any]]], None]


def weights(model: Model) -> Iterator[tuple[str, Initialized]]:
    """The tensors that go into the file, by the names they have in the code."""
    for name, held in model.initialized.items():
        if held.weight:
            yield f"tensor_{name}", held


def reading(model: Model) -> str:
    """The lines of the constructor that read the weights."""
    return _reading_root(model) if model.weight_file == "root" else _reading_text(model)


def _reading_text(model: Model) -> str:
    lines = [
        "   std::ifstream f;\n",
        "   f.open(filename);\n",
        "   if (!f.is_open()) {\n",
        '      throw std::runtime_error("tmva-sofie failed to open file " + filename + '
        '" for input weights");\n',
        "   }\n",
        "" if model.place is None else f"   f.seekg({model.place});\n",
        "   using TMVA::Experimental::SOFIE::ReadTensorFromStream;\n",
    ]
    for name, held in weights(model):
        lines.append(f'   ReadTensorFromStream(f, {name}, "{name}", {held.data.size});\n')
    return "".join([*lines, "   f.close();\n"])


def _reading_root(model: Model) -> str:
    folder = f"{model.name}_weights"
    lines = [
        "  {\n",
        '   std::unique_ptr<TFile> rootFile(TFile::Open(filename.c_str(), "READ"));\n',
        "   if (!rootFile->IsOpen()) {\n",
        '      throw std::runtime_error("tmva-sofie failed to open ROOT file for input '
        'weights");\n',
        "   }\n",
        f'   if (!rootFile->GetKey("{folder}")) {{\n',
        '      throw std::runtime_error("tmva-sofie failed to open ROOT directory for input '
        'weights");\n',
        "   }\n",
    ]
    for name, _ in weights(model):
        lines.append(
            f"  {{\n      fT{name[1:]} = *reinterpret_cast<std::vector<float>*>"
            f'(rootFile->Get("{folder}/{name}"));\n  }}\n'
        )
    return "".join([*lines, "  }\n"])


def weights_text(model: Model) -> str:
    """The text file: a line for a tensor's name and size, and a line for its numbers."""
    lines = []
    for name, held in weights(model):
        lines.append(f"{name} {held.data.size}\n")
        lines.append(" ".join(_number(one) for one in held.data) + "\n" * bool(held.data.size))
    return "".join(lines)


def _number(value: np.float32) -> str:
    """A number as it is written: one too small to be a normal float is written as zero."""
    if value != 0 and abs(value) < np.finfo(np.float32).tiny:
        return "0"
    return float_text(value)


def output(
    model: Model, name: str = "", append: bool = False, binary: BinaryWriter | None = None
) -> list[str]:
    """``OutputGenerated``: write the header and, beside it, the weights; the files' names."""
    code = name or f"{model.name}.hxx"
    with Path(code).open("a" if append and name else "w") as file:
        file.write(model.code)
    if not model.use_weight_file:
        return [code]
    stem = code.replace(".hxx", "", 1)
    if model.weight_file == "text":
        Path(f"{stem}.dat").write_text(weights_text(model))
        return [code, f"{stem}.dat"]
    if binary is None:
        raise RuntimeError(
            "SOFIE was not built with ROOT file support: pass a writer of ROOT files, or "
            "generate the model without Options::kRootBinaryWeightFile"
        )
    found = {one: held.data for one, held in weights(model)}
    binary(f"{stem}.root", f"{model.name}_weights", found)
    return [code, f"{stem}.root"]
