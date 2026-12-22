"""The standalone classes of ``FDA``, ``SVM`` and ``RuleFit``, and of those that have none."""

from __future__ import annotations

from typing import Any

from .stream import Stream

__all__ = ["discriminating_function", "not_implemented", "rules", "support_vectors"]


def not_implemented(out: Stream, method: Any) -> None:
    """What TMVA leaves of the class of a method it cannot write one for."""
    out.put(f'   // not implemented for class: "Read{method.name}"\n}};\n')


FUNCTION = """\
   double              fParameter[@npar@];
};

inline void @cls@::Initialize()@space@
{
@set@}

inline double @cls@::GetMvaValue__( const std::vector<double>& inputValues ) const
{
   // interpret the formula
   double retval = @formula@;

   return retval;@space@
}

// Clean up
inline void @cls@::Clear()@space@
{
   // nothing to clear
}
"""


def discriminating_function(out: Stream, method: Any) -> None:
    """``MethodFDA::MakeClassSpecific``: the formula, over its fitted parameters."""
    best, formula = method.parameters[: method.npars], method.tformula
    for index in range(len(best)):
        formula = formula.replace(f"[{index}]", f"fParameter[{index}]")
    for index in range(method.dsi.GetNVariables()):
        formula = formula.replace(f"[{index + len(best)}]", f"inputValues[{index}]")
    lines = [f"   fParameter[{i}] = {out.number(value)};\n" for i, value in enumerate(best)]
    words = {"cls": f"Read{method.name}", "npar": len(best), "space": " "}
    out.put(FUNCTION, set="".join(lines), formula=formula, **words)


VECTORS = """\
   // not implemented for class: "@cls@"
   float        fBparameter;
   int          fNOfSuppVec;
   static float fAllSuppVectors[][@nvec@];
   static float fAlphaTypeCoef[@nvec@];

   // Kernel parameter(s)@space@
   float fGamma;
};

inline void @cls@::Initialize()@space@
{
   fBparameter = @bias@;
   fNOfSuppVec = @nvec@;
   fGamma = @gamma@;
}

inline double @cls@::GetMvaValue__(const std::vector<double>& inputValues ) const
{
   double mvaval = 0;@space@
   double temp = 0;@space@

   for (int ievt = 0; ievt < fNOfSuppVec; ievt++ ){
      temp = 0;
      for ( unsigned int ivar = 0; ivar < GetNvar(); ivar++ ) {
         temp += (fAllSuppVectors[ivar][ievt] - inputValues[ivar])  @nothing@
               * (fAllSuppVectors[ivar][ievt] - inputValues[ivar]);@space@
      }
      mvaval += fAlphaTypeCoef[ievt] * exp( -fGamma * temp );@space@
   }
   mvaval -= fBparameter;
   return 1./(1. + exp(mvaval));
}
// Clean up
inline void @cls@::Clear()@space@
{
   // nothing to clear@space@
}

float @cls@::fAlphaTypeCoef[] =
{ @coefficients@ };

float @cls@::fAllSuppVectors[][@nvec@] =
{"""


def support_vectors(out: Stream, method: Any) -> None:
    """``MethodSVM::MakeClassSpecific``: the support vectors, a row for each variable."""
    gamma = out.number(method.gamma)
    coefficients = ", ".join(out.number(value) for value in method.coefficients)
    words = {"cls": f"Read{method.name}", "nvec": len(method.vectors), "space": " ", "nothing": ""}
    out.put(VECTORS, bias=out.number(method.bias), gamma=gamma, coefficients=coefficients, **words)
    rows = []
    for column in method.vectors.T:
        rows.append("\n   { " + ", ".join(out.number(value) for value in column) + " }")
    out.put(", \n".join(rows) + "\n};\n\n")


RULES_START = """\
   // not implemented for class: "@cls@"
};
void   @cls@::Initialize(){}
void   @cls@::Clear(){}
double @cls@::GetMvaValue__( const std::vector<double>& inputValues ) const {
   double rval=@offset@;
"""

RULES_TITLE = """\
   //
   // here follows all @what@
   // at the end of each line, the relative importance of the @each@ is given
   //
"""


def rules(out: Stream, method: Any) -> None:
    """``MethodRuleFit::MakeClassSpecific``: the rules by importance, then the linear terms."""
    before = out.precision
    out.put(RULES_START, cls=f"Read{method.name}", offset=out.number(method.offset, 10))
    _rules(out, method)
    _linear_terms(out, method)
    out.put("   return rval;\n}\n")
    out.precision = before


def _interval(out: Stream, variable: int, low: float | None, high: float | None) -> str:
    """A rule's cut on one variable: from below, from above, or both."""
    value = f"inputValues[{variable}]"
    sides = [] if low is None else [f"({out.number(low)}<{value})"]
    return "&&".join(sides if high is None else [*sides, f"({value}<{out.number(high)})"])


def _rules(out: Stream, method: Any) -> None:
    if not method.use_rules:
        out.put("   //\n   // ==> MODEL CONTAINS NO RULES <==\n   //\n")
        return
    out.put(RULES_TITLE, what="rules ordered in importance (most important first)", each="rule")
    ordered = sorted(
        ((rule.importance / method.reference, index) for index, rule in enumerate(method.rules)),
        reverse=True,
    )
    for importance, index in ordered:
        rule = method.rules[index]
        cuts = "&&".join(_interval(out, at, *rule.cuts[at]) for at in sorted(rule.cuts))
        out.put(f"   if ({cuts}) rval+={out.number(rule.coefficient)};")
        out.put(f"   // importance = {importance:3.3f}\n")


def _linear_terms(out: Stream, method: Any) -> None:
    if not method.use_linear:
        out.put("   //\n   // ==> MODEL CONTAINS NO LINEAR TERMS <==\n   //\n")
        return
    out.put(RULES_TITLE, what="linear terms", each="term")
    for index, coefficient in enumerate(method.lin_coef):
        if not method.lin_ok[index]:
            continue
        slope = out.number(coefficient * method.lin_norm[index])
        high, low = out.number(method.lin_dp[index]), out.number(method.lin_dm[index])
        out.put(f"   rval+={slope}*std::min( double({high}), ")
        out.put(f"std::max( double(inputValues[{index}]), double({low})));")
        out.put(f"   // importance = {method.lin_importance[index] / method.reference:3.3f}\n")
