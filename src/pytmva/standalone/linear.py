"""The coefficients of ``Fisher`` and ``LD`` in their standalone classes."""

from __future__ import annotations

from typing import Any

from .stream import Stream

__all__ = ["fisher", "linear_discriminant"]

FISHER = """\
   double              fFisher0;
   std::vector<double> fFisherCoefficients;
};

inline void Read@name@::Initialize()@space@
{
   fFisher0 = @offset@;
@pushed@
   // sanity check
   if (fFisherCoefficients.size() != fNvars) {
      std::cout << "Problem in class \\"" << fClassName << "\\"::Initialize: mismatch in number of input values"
                << fFisherCoefficients.size() << " != " << fNvars << std::endl;
      fStatusIsClean = false;
   }         @nothing@
}

inline double Read@name@::GetMvaValue__( const std::vector<double>& inputValues ) const
{
   double retval = fFisher0;
   for (size_t ivar = 0; ivar < fNvars; ivar++) {
      retval += fFisherCoefficients[ivar]*inputValues[ivar];
   }

   return retval;
}

// Clean up
inline void Read@name@::Clear()@space@
{
   // clear coefficients
   fFisherCoefficients.clear();@space@
}
"""  # noqa: E501 - the lines of the file TMVA writes

LINEAR = """\
   std::vector<double> fLDCoefficients;
};

inline void Read@name@::Initialize()@space@
{
@pushed@
   // sanity check
   if (fLDCoefficients.size() != fNvars+1) {
      std::cout << "Problem in class \\"" << fClassName << "\\"::Initialize: mismatch in number of input values"
                << fLDCoefficients.size() << " != " << fNvars+1 << std::endl;
      fStatusIsClean = false;
   }         @nothing@
}

inline double Read@name@::GetMvaValue__( const std::vector<double>& inputValues ) const
{
   double retval = fLDCoefficients[0];
   for (size_t ivar = 1; ivar < fNvars+1; ivar++) {
      retval += fLDCoefficients[ivar]*inputValues[ivar-1];
   }

   return retval;
}

// Clean up
inline void Read@name@::Clear()@space@
{
   // clear coefficients
   fLDCoefficients.clear();@space@
}
"""  # noqa: E501 - the lines of the file TMVA writes


def _put(out: Stream, template: str, vector: str, method: Any, values: Any, **words: Any) -> None:
    """``template`` with every coefficient pushed onto ``vector``, at twelve digits."""
    before = out.precision
    pushed = [f"   {vector}.push_back( {out.number(value, 12)} );\n" for value in values]
    out.precision = before
    out.put(
        template, name=method.name, pushed="".join(pushed), space=" ", nothing="", **words
    )


def fisher(out: Stream, method: Any) -> None:
    """``MethodFisher::MakeClassSpecific``."""
    before = out.precision
    offset = out.number(method.offset, 12)
    out.precision = before
    _put(out, FISHER, "fFisherCoefficients", method, method.coefficients, offset=offset)


def linear_discriminant(out: Stream, method: Any) -> None:
    """``MethodLD::MakeClassSpecific``: the first output's coefficients, its offset first."""
    _put(out, LINEAR, "fLDCoefficients", method, method.coefficients[0])
