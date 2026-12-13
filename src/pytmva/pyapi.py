"""PyMVA's interpreter: ``TMVA::PyMethodBase`` and ``TMVA::Python_Executable``.

PyMVA's methods embed a Python interpreter so that a user's Keras or PyTorch
model file can be imported and trained. xrdroot is itself a Python process, so
the interpreter PyMVA starts and stops is already there: ``PyInitialize`` and
``PyFinalize`` have nothing to do, and a test that calls them is doing nothing
more than saying which kind of method it is about to book.

What is not nothing is the executable a PyMVA test shells out to when it
generates its model file (``gSystem->Exec(TMVA::Python_Executable() + " gen.py")``):
TMVA answers ``python3``, trusting ``PATH`` to find the one it embeds. That is the
answer here too wherever it finds the interpreter running this, which is the only one
sure to import the packages the model needs, and that one's own path where it does not.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

__all__ = ["PyMethodBase", "Python_Executable"]


def Python_Executable() -> str:
    """What a shell starts the interpreter running this with: ``python3``, as TMVA has it,
    or its path if that would start another."""
    found = shutil.which("python3")
    here = found is not None and Path(found).parent == Path(sys.executable).parent
    return "python3" if here else sys.executable


class PyMethodBase:
    """``TMVA::PyMethodBase``: the base of PyMVA's methods, whose interpreter is this process."""

    @staticmethod
    def PyInitialize() -> None:
        """Start the embedded interpreter, which xrdroot already is."""

    @staticmethod
    def PyFinalize() -> None:
        """Shut the embedded interpreter down, which belongs to whoever started xrdroot."""
