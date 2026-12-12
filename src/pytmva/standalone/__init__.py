"""``MakeClass``: a trained classifier written out as a C++ class that needs no TMVA.

Beside every weight file TMVA writes ``<job>_<method>.class.C``, a class ``Read<method>``
whose ``GetMvaValue`` gives the classifier's response from nothing but the standard library,
with the method's options and variables in a comment above it. This package writes the same
file: :mod:`.frame` the class every method has, :mod:`.transforms` the variable
transformations it applies, and :mod:`.boosted`, :mod:`.linear`, :mod:`.densities`,
:mod:`.neural` and :mod:`.others` what is a method's own.

The text is TMVA's, for what reads such a file is C++ written against it.
"""

from __future__ import annotations

from .frame import standalone_class

__all__ = ["standalone_class"]
