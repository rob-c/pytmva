"""The histograms TMVA books, as :class:`xrdroot.Histogram` objects ready to be written.

TMVA works with ``TH1F`` and ``TH1D`` throughout - its reference
histograms, its PDFs, the distributions of every classifier's output - and
writes them into the output file. These helpers book them the way TMVA's
constructors do, fill them with its weights, and set their bins directly the
way ``SetBinContent`` does, so that what is written is what TMVA writes.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pycanvas.limits import find_good_limits
from pyhist.hist import Histogram

__all__ = [
    "auto_axis",
    "book",
    "book_edges",
    "book_empty",
    "bins",
    "centers",
    "filled",
    "find_bin",
    "matrix",
    "renamed",
    "set_bins",
]


def matrix(name: str, values: Any, entries: int) -> Histogram:
    """``TH2F(name, name, rows, 0, rows, columns, 0, columns)``, its bins set
    by so many calls of ``SetBinContent``."""
    rows, columns = values.shape
    axes = ((count, 0.0, float(count)) for count in (rows, columns))
    made = Histogram.book(name, *axes, title=name, kind="F")
    cells = np.zeros((rows + 2, columns + 2))
    cells[1:-1, 1:-1] = values
    return set_bins(made, cells.reshape(-1, order="F"), entries=entries)


def auto_axis(nbins: int, low: float, high: float, values: Any) -> tuple[int, float, float]:
    """An axis as TMVA books it - or, if it has no width, the one ROOT's buffer finds for it.

    ROOT takes an axis whose low end is not below its high one - a constant
    variable, or a regression that hits every target exactly, gives one - as
    asking for automatic binning: it buffers what is filled and gives the axis
    the range of the values, as ``THLimitsFinder::FindGoodLimits`` rounds it.
    """
    if low < high:
        return nbins, low, high
    ends = (float(np.min(values)), float(np.max(values))) if len(values) else (low, high)
    found = find_good_limits(nbins, *ends)
    return found.nbins, found.low, found.high


def book(name: str, title: str, nbins: int, low: float, high: float, kind: str = "F") -> Histogram:
    """``TH1F(name, title, nbins, low, high)``, or its ``TH1D`` for ``kind="D"``."""
    return Histogram.book(name, (int(nbins), float(low), float(high)), title=title, kind=kind)


def book_empty(name: str, title: str, nbins: int, low: int, high: int) -> Histogram:
    """``TH1F`` as :func:`book` makes it, but for no bins ROOT's one bin with no width."""
    if nbins > 0:
        return book(name, title, nbins, low, high)
    made = book(name, title, 1, low, low + 1)
    made._core["fXaxis"]["fXmax"] = float(high)
    return made


def book_edges(name: str, title: str, edges: Any, kind: str = "F") -> Histogram:
    """A histogram of variable bins, from every edge."""
    return Histogram.book(name, [float(edge) for edge in edges], title=title, kind=kind)


def filled(
    name: str,
    title: str,
    spec: tuple[int, float, float],
    values: Any,
    weights: Any = None,
    kind: str = "F",
) -> Histogram:
    """A histogram booked and filled, entry by entry as ``Fill(x, w)`` would fill it."""
    made = book(name, title, *auto_axis(*spec, values), kind=kind)
    if len(values):
        made.fill(np.asarray(values, dtype=np.float64), weight=weights)
    return made


def renamed(histogram: Histogram, name: str, title: str | None = None) -> Histogram:
    """The histogram called ``name``, and titled ``title`` - its name, unless said."""
    named = histogram._core["TNamed"]
    named["fName"] = name
    named["fTitle"] = name if title is None else title
    return histogram


def bins(histogram: Histogram) -> Any:
    """Every bin's content, the flow bins at the ends, as doubles."""
    return np.asarray(histogram.values(flow=True), dtype=np.float64)


def centers(histogram: Histogram) -> Any:
    """``GetBinCenter`` of every bin, the flow bins included."""
    return histogram.axes[0].root_centers()


def find_bin(histogram: Histogram, x: Any) -> Any:
    """``FindBin``: ROOT's bin number of each ``x``."""
    return histogram.axes[0].find_bin(x)


def set_bins(
    histogram: Histogram, contents: Any, errors2: Any = None, entries: float | None = None
) -> Histogram:
    """The bins set - flow bins included - as a loop of ``SetBinContent`` sets them.

    The running sums are zeroed, as ``SetBinContent`` zeroes them, so that
    whoever reads the histogram works its statistics out from the bins.
    """
    cells = histogram._cells()
    cells[:] = np.asarray(contents, dtype=np.float64)
    core = histogram._core
    if errors2 is not None:
        core["fSumw2"] = np.asarray(errors2, dtype=np.float64).copy()
    core["fEntries"] = float(len(cells) - 2 if entries is None else entries)
    core["fTsumw"] = 0.0
    return histogram
