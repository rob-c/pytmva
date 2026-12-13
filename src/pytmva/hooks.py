"""Host extension hooks for ``pytmva`` (ROOT I/O, plotting plugins, and formula dialects)."""

from __future__ import annotations

from typing import Any

from pyformula import compile_formula as _default_compile
from pyformula.functions import CASTS as _DEFAULT_CASTS
from pyformula.ops import cast as _default_cast
from pyrandom.mersenne import MersenneTwister

__all__ = [
    "TRandom3",
    "use_io_hooks",
    "use_plugin_require",
    "use_formula_hooks",
    "use_random",
    "global_random",
    "require_plugin",
    "open_root",
    "create_root",
    "update_root",
    "spec_of",
    "obj_string",
    "foam_writer",
    "compile_formula",
    "formula_casts",
    "formula_cast",
]

_PLUGIN_REQUIRE: Any = None
_OPEN_ROOT: Any = None
_CREATE_ROOT: Any = None
_UPDATE_ROOT: Any = None
_SPEC_OF: Any = None
_OBJ_STRING: Any = None
_WRITE_FOAMS: Any = None
_GLOBAL_RANDOM: Any = None
_OWN_RANDOM: Any = None
_COMPILE_FORMULA: Any = _default_compile
_FORMULA_CASTS: Any = _DEFAULT_CASTS
_FORMULA_CAST: Any = _default_cast


def unsupported(text: str) -> Exception:
    """The refusal to raise for what is not done here, of the kind the host installed."""
    from .log import _TMVA_UNSUPPORTED

    return _TMVA_UNSUPPORTED(text)


def use_plugin_require(fn: Any) -> None:
    """Install the host plugin resolver (used for optional ROC graph/canvas builders)."""
    global _PLUGIN_REQUIRE
    _PLUGIN_REQUIRE = fn


def require_plugin(point: str, reason: str = "") -> Any:
    """Resolve an optional host plotting plugin or raise ``TMVAUnsupported``."""
    if _PLUGIN_REQUIRE is not None:
        return _PLUGIN_REQUIRE(point, reason) if reason else _PLUGIN_REQUIRE(point)
    from .log import _TMVA_UNSUPPORTED

    raise _TMVA_UNSUPPORTED(
        f"Plugin {point!r} is not registered in standalone pytmva; "
        "wire a host plugin provider or use pytmva.evaluation.roc_curve() directly."
    )


def use_io_hooks(
    *,
    open_root: Any = None,
    create: Any = None,
    update: Any = None,
    spec_of: Any = None,
    obj_string: Any = None,
    write_foams: Any = None,
) -> None:
    """Install host ROOT file / TTree reader & writer callables.

    ``write_foams(path, foams)`` makes a file of grown foams as the objects TMVA streams; without
    one each foam is a tree of its cells.
    """
    global _OPEN_ROOT, _CREATE_ROOT, _UPDATE_ROOT, _SPEC_OF, _OBJ_STRING, _WRITE_FOAMS
    if write_foams is not None:
        _WRITE_FOAMS = write_foams
    if open_root is not None:
        _OPEN_ROOT = open_root
    if create is not None:
        _CREATE_ROOT = create
    if update is not None:
        _UPDATE_ROOT = update
    if spec_of is not None:
        _SPEC_OF = spec_of
    if obj_string is not None:
        _OBJ_STRING = obj_string


def _need_io(name: str, fn: Any) -> Any:
    if fn is not None:
        return fn
    from .log import _TMVA_UNSUPPORTED

    raise _TMVA_UNSUPPORTED(
        f"ROOT file I/O ({name}) requires a host ROOT I/O provider registered via "
        "pytmva.hooks.use_io_hooks() (installed automatically by xrdroot)."
    )


def open_root(*args: Any, **kwargs: Any) -> Any:
    return _need_io("open_root", _OPEN_ROOT)(*args, **kwargs)


def create_root(*args: Any, **kwargs: Any) -> Any:
    return _need_io("create", _CREATE_ROOT)(*args, **kwargs)


def update_root(*args: Any, **kwargs: Any) -> Any:
    return _need_io("update", _UPDATE_ROOT)(*args, **kwargs)


def spec_of(*args: Any, **kwargs: Any) -> Any:
    return _need_io("spec_of", _SPEC_OF)(*args, **kwargs)


def obj_string(*args: Any, **kwargs: Any) -> Any:
    if _OBJ_STRING is not None:
        return _OBJ_STRING(*args, **kwargs)
    return str(args[0]) if args else ""


def foam_writer() -> Any:
    """The host's writer of foams as TMVA's objects, or nothing where it has none."""
    return _WRITE_FOAMS


def use_random(provider: Any) -> None:
    """Install what gives the session's generator, ROOT's ``gRandom``, at the time it is asked."""
    global _GLOBAL_RANDOM
    _GLOBAL_RANDOM = provider


def global_random() -> Any:
    """The session's generator: the host's, or one of this package's seeded as ROOT's is."""
    global _OWN_RANDOM
    if _GLOBAL_RANDOM is not None:
        return _GLOBAL_RANDOM()
    if _OWN_RANDOM is None:
        _OWN_RANDOM = TRandom3(4357)
    return _OWN_RANDOM


def use_formula_hooks(
    *,
    compile_formula: Any = None,
    casts: Any = None,
    cast: Any = None,
) -> None:
    """Install host formula compiler/cast tables (e.g. ROOT's TMath::* extensions)."""
    global _COMPILE_FORMULA, _FORMULA_CASTS, _FORMULA_CAST
    if compile_formula is not None:
        _COMPILE_FORMULA = compile_formula
    if casts is not None:
        _FORMULA_CASTS = casts
        import sys

        fda = sys.modules.get("pytmva.fdaformula")
        if fda is not None and hasattr(fda, "register_casts"):
            fda.register_casts(casts)
    if cast is not None:
        _FORMULA_CAST = cast


def compile_formula(*args: Any, **kwargs: Any) -> Any:
    return _COMPILE_FORMULA(*args, **kwargs)


def formula_casts() -> Any:
    return _FORMULA_CASTS


def formula_cast(*args: Any, **kwargs: Any) -> Any:
    return _FORMULA_CAST(*args, **kwargs)


class TRandom3(MersenneTwister):
    """Mersenne Twister carrying ROOT's ``rndm`` and ``poisson_d`` method spellings."""

    def rndm(self, n: int | None = None) -> Any:
        return self.random(n)

    def poisson_d(self, mean: float, n: int | None = None) -> Any:
        return self.poisson_float(mean, n)
