"""The reference densities of ``Likelihood`` in its standalone class."""

from __future__ import annotations

from typing import Any

from .stream import Stream

__all__ = ["header", "specific"]

#: ``fEpsilon``: the least a density is let be.
EPSILON = 1.0e3 * 2.2250738585072014e-308

MEMBERS = """\
   double       fEpsilon;
   static float fRefS[][@most@]; // signal reference vector [nvars][max_nbins]
   static float fRefB[][@most@]; // backgr reference vector [nvars][max_nbins]

// if a variable has its PDF encoded as a spline0 --> treat it like an Integer valued one
   bool    fHasDiscretPDF[@nvar@];@space@
   int    fNbin[@nvar@]; // number of bins (discrete variables may have less bins)
   double    fHistMin[@nvar@];@space@
   double    fHistMax[@nvar@];@space@
   double TransformLikelihoodOutput( double, double ) const;
};

inline void @cls@::Initialize()@space@
{
   fEpsilon = @epsilon@;
"""

RESPONSE = """\
}

inline double @cls@::GetMvaValue__( const std::vector<double>& inputValues ) const
{
   double ps(1), pb(1);
   std::vector<double> inputValuesSig = inputValues;
   std::vector<double> inputValuesBgd = inputValues;
@transform@   for (size_t ivar = 0; ivar < GetNvar(); ivar++) {

      // dummy at present... will be used for variable transforms
      double x[2] = { inputValuesSig[ivar], inputValuesBgd[ivar] };

      for (int itype=0; itype < 2; itype++) {

         // interpolate linearly between adjacent bins
         // this is not useful for discrete variables (or forced Spline0)
         int bin = int((x[itype] - fHistMin[ivar])/(fHistMax[ivar] - fHistMin[ivar])*fNbin[ivar]) + 0;

         // since the test data sample is in general different from the training sample
         // it can happen that the min/max of the training sample are trespassed --> correct this
         if      (bin < 0) {
            bin = 0;
            x[itype] = fHistMin[ivar];
         }
         else if (bin >= fNbin[ivar]) {
            bin = fNbin[ivar]-1;
            x[itype] = fHistMax[ivar];
         }

         // find corresponding histogram from cached indices
         float ref = (itype == 0) ? fRefS[ivar][bin] : fRefB[ivar][bin];

         // sanity check
         if (ref < 0) {
            std::cout << "Fatal error in @cls@: bin entry < 0 ==> abort" << std::endl;
            std::exit(1);
         }

         double p = ref;

         if (GetType(ivar) != 'I' && !fHasDiscretPDF[ivar]) {
            float bincenter = (bin + 0.5)/fNbin[ivar]*(fHistMax[ivar] - fHistMin[ivar]) + fHistMin[ivar];
            int nextbin = bin;
            if ((x[itype] > bincenter && bin != fNbin[ivar]-1) || bin == 0)@space@
               nextbin++;
            else
               nextbin--;  @nothing@

            double refnext      = (itype == 0) ? fRefS[ivar][nextbin] : fRefB[ivar][nextbin];
            float nextbincenter = (nextbin + 0.5)/fNbin[ivar]*(fHistMax[ivar] - fHistMin[ivar]) + fHistMin[ivar];

            double dx = bincenter - nextbincenter;
            double dy = ref - refnext;
            p += (x[itype] - bincenter) * dy/dx;
         }

         if (p < fEpsilon) p = fEpsilon; // avoid zero response

         if (itype == 0) ps *= p;
         else            pb *= p;
      }            @nothing@
   }     @nothing@

   // the likelihood ratio (transform it ?)
   return TransformLikelihoodOutput( ps, pb );   @nothing@
}

inline double @cls@::TransformLikelihoodOutput( double ps, double pb ) const
{
   // returns transformed or non-transformed output
   if (ps < fEpsilon) ps = fEpsilon;
   if (pb < fEpsilon) pb = fEpsilon;
   double r = ps/(ps + pb);
   if (r >= 1.0) r = 1. - 1.e-15;

   if (@fermi@) {
      // inverse Fermi function

      // sanity check
      if      (r <= 0.0) r = fEpsilon;
      else if (r >= 1.0) r = 1. - 1.e-15;

      double tau = 15.0;
      r = - log(1.0/r - 1.0)/tau;
   }

   return r;
}

// Clean up
inline void @cls@::Clear()@space@
{
   // nothing to clear
}

"""  # noqa: E501 - the lines of the file TMVA writes


def header(out: Stream, method: Any) -> None:
    """``MakeClassSpecificHeader``."""
    out.put("#include <cmath>\n#include <cstdlib>\n")


def _map(
    out: Stream, words: dict[str, Any], title: str, name: str, pdfs: list[Any], digits: int
) -> None:
    """One class's densities, a row of bins for each variable."""
    out.put(f"// {title} map\nfloat @cls@::{name}[][@most@] =@space@\n{{@space@\n", **words)
    for pdf in pdfs:
        values = [out.number(value, digits) for value in pdf.contents]
        row = values + ["-1"] * (words["most"] - len(values))
        out.put("   { " + ", ".join(row) + "   }, \n")
    out.put("};@space@\n\n", **words)


def _binnings(out: Stream, signal: list[Any]) -> None:
    """Each variable's bins, and whether its density is read as a histogram's steps."""
    for index, pdf in enumerate(signal):
        axis = pdf.fine.axes[0]
        out.put(f"   fNbin[{index}] = {len(pdf.contents)};\n")
        out.put(f"   fHistMin[{index}] = {out.number(axis.low)};\n")
        out.put(f"   fHistMax[{index}] = {out.number(axis.high)};\n")
    for index, pdf in enumerate(signal):
        said = "true;  " if pdf.spec.interpolation == "Spline0" else "false; "
        out.put(f"   fHasDiscretPDF[{index}] = {said}\n")


def specific(out: Stream, method: Any) -> None:
    """``MethodLikelihood::MakeClassSpecific``."""
    signal = [pair[0] for pair in method.pdfs]
    words = {
        "cls": f"Read{method.name}",
        "nvar": len(signal),
        "most": max(len(pdf.contents) for pdf in signal),
        "epsilon": out.number(EPSILON),
        "transform": "",
        "fermi": "true" if method.opt("TransformOutput") else "false",
        "space": " ",
        "nothing": "",
    }
    if method.handler.transforms:
        words["transform"] = (
            "   Transform(inputValuesSig,0);\n   Transform(inputValuesBgd,1);\n"
        )
    out.put(MEMBERS, **words)
    _binnings(out, signal)
    out.put(RESPONSE, **words)
    before = out.precision
    _map(out, words, "signal", "fRefS", signal, before)
    _map(out, words, "background", "fRefB", [pair[1] for pair in method.pdfs], 8)
    out.precision = before
