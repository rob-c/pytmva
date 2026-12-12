"""The variable transformations of a method, in its standalone class.

Each is a pair of members numbered in the order they are applied: ``InitTransform_1``, which
sets the parameters found for every class and for all of them, and ``Transform_1``, which
applies those of one class.
"""

from __future__ import annotations

from typing import Any

from .stream import Stream

__all__ = ["declare", "define"]

RULE = "\n//" + "_" * 71 + "\n"

INDICES = """\

   // define the indices of the variables which are transformed by this transformation
   static std::vector<int> indicesGet;
   static std::vector<int> indicesPut;

   if ( indicesGet.empty() ) {
      indicesGet.reserve(fNvars);
@get@   }
   if ( indicesPut.empty() ) {
      indicesPut.reserve(fNvars);
@put@   }

"""

ALL = """\
inline void @cls@::InitTransform()
{
@init@}
@rule@inline void @cls@::Transform( std::vector<double>& iv, int sigOrBgd ) const
{
@apply@}
"""


def _indices(out: Stream, nvar: int) -> None:
    """Which variables are read and written: every one, in order."""
    get, put = (
        "".join(f"      indices{what}.push_back( {index});\n" for index in range(nvar))
        for what in ("Get", "Put")
    )
    out.put(INDICES, get=get, put=put)


# -- N ---------------------------------------------------------------------------------------

NORMALIZE = """\
inline void @cls@::Transform_@n@( std::vector<double>& iv, int cls) const
{
   // Normalization transformation
   if (cls < 0 || cls > @classes@) {
   if (@classes@ > 1 ) cls = @classes@;
      else cls = @last@;
   }
   const int nVar = @nvar@;

   // get indices of used variables
"""

NORMALIZE_APPLY = """\
   static std::vector<double> dv;
   dv.resize(nVar);
   for (int ivar=0; ivar<nVar; ivar++) dv[ivar] = iv[indicesGet.at(ivar)];
   for (int ivar=0;ivar<@nvar@;ivar++) {
      double offset = fOff_@n@[cls][ivar];
      double scale  = fScal_@n@[cls][ivar];
      iv[indicesPut.at(ivar)] = scale*dv[ivar]-offset;
   }
}
"""


def _declare_normalize(out: Stream, transform: Any, words: dict[str, Any]) -> None:
    out.put(
        "\n   double fOff_@n@[@samples@][@nvar@];\n   double fScal_@n@[@samples@][@nvar@];\n",
        **words,
    )


def _define_normalize(out: Stream, transform: Any, words: dict[str, Any]) -> None:
    out.put(RULE + "inline void @cls@::InitTransform_@n@()\n{\n", **words)
    out.put("   double fMin_@n@[@samples@][@nvar@];\n", **words)
    out.put("   double fMax_@n@[@samples@][@nvar@];\n", **words)
    out.put("   // Normalization transformation, initialisation\n")
    n = words["n"]
    for variable in range(words["nvar"]):
        for sample, (low, high) in enumerate(transform.params):
            at = f"_{n}[{sample}][{variable}]"
            out.put(f"   fMin{at} = {out.number(low[variable], 12)};\n")
            out.put(f"   fMax{at} = {out.number(high[variable], 12)};\n")
            out.put(f"   fScal{at} = 2.0/(fMax{at}-fMin{at});\n")
            out.put(f"   fOff{at} = fMin{at}*fScal{at}+1.;\n")
    out.put("}\n" + RULE + NORMALIZE, **words)
    _indices(out, words["nvar"])
    out.put(NORMALIZE_APPLY, **words)


# -- D ---------------------------------------------------------------------------------------

DECORRELATE = """\
inline void @cls@::Transform_@n@( std::vector<double>& iv, int cls) const
{
   // Decorrelation transformation
   if (cls < 0 || cls > @classes@) {
       if (@classes@ > 1 ) cls = @classes@;
       else cls = @last@;
   }
"""

DECORRELATE_APPLY = """\
   std::vector<double> tv;
   for (int i=0; i<@nvar@;i++) {
      double v = 0;
      for (int j=0; j<@nvar@; j++)
         v += iv[indicesGet.at(j)] * fDecTF_@n@[cls][i][j];
      tv.push_back(v);
   }
   for (int i=0; i<@nvar@;i++) iv[indicesPut.at(i)] = tv[i];
}
"""


def _declare_decorrelate(out: Stream, transform: Any, words: dict[str, Any]) -> None:
    out.put("\n   double fDecTF_@n@[@samples@][@nvar@][@nvar@];\n", **words)


def _cells(out: Stream, name: str, matrices: list[Any]) -> None:
    """``name[sample][i][j] = value;`` for every cell of every sample's matrix."""
    for sample, matrix in enumerate(matrices):
        for (i, j), value in _items(matrix):
            out.put(f"   {name}[{sample}][{i}][{j}] = {out.number(value, 12)};\n")


def _items(matrix: Any) -> Any:
    rows, columns = matrix.shape
    return (((i, j), matrix[i, j]) for i in range(rows) for j in range(columns))


def _define_decorrelate(out: Stream, transform: Any, words: dict[str, Any]) -> None:
    before = out.precision
    out.put(RULE + "inline void @cls@::InitTransform_@n@()\n{\n", **words)
    out.put("   // Decorrelation transformation, initialisation\n")
    _cells(out, f"fDecTF_{words['n']}", transform.params)
    out.put("}\n" + RULE + DECORRELATE, **words)
    _indices(out, words["nvar"])
    out.put(DECORRELATE_APPLY, **words)
    out.precision = before


# -- P ---------------------------------------------------------------------------------------

PROJECT = """\
inline void @cls@::X2P_@n@( const double* x, double* p, int index ) const
{
   // Calculate the principal components from the original data vector
   // x, and return it in p (function extracted from TPrincipal::X2P)
   // It's the users responsibility to make sure that both x and p are
   // of the right size (i.e., memory must be allocated for p).
   const int nVar = @nvar@;

   for (int i = 0; i < nVar; i++) {
      p[i] = 0;
      for (int j = 0; j < nVar; j++) p[i] += (x[j] - fMeanValues_@n@[index][j]) * fEigenVectors_@n@[index][j][i];
   }
}
@rule@inline void @cls@::InitTransform_@n@()
{
   // PCA transformation, initialisation
   // initialise vector of mean values
"""  # noqa: E501 - the lines of the file TMVA writes

COMPONENTS = """\
inline void @cls@::Transform_@n@( std::vector<double>& iv, int cls ) const
{
   // PCA transformation
   const int nVar = @nvar@;
   double *dv = new double[nVar];
   double *rv = new double[nVar];
   if (cls < 0 || cls > @classes@) {
       if (@classes@ > 1 ) cls = @classes@;
       else cls = @last@;
   }
"""

COMPONENTS_APPLY = """\
   for (int ivar=0; ivar<nVar; ivar++) dv[ivar] = iv[indicesGet.at(ivar)];

   // Perform PCA and put it into PCAed events tree
   this->X2P_@n@( dv, rv, cls );
   for (int ivar=0; ivar<nVar; ivar++) iv[indicesPut.at(ivar)] = rv[ivar];

   delete [] dv;
   delete [] rv;
}
"""


def _declare_components(out: Stream, transform: Any, words: dict[str, Any]) -> None:
    out.put("\n   void X2P_@n@( const double*, double*, int ) const;\n", **words)
    out.put("   double fMeanValues_@n@[@samples@][@nvar@];\n", **words)
    out.put("   double fEigenVectors_@n@[@samples@][@nvar@][@nvar@];\n\n", **words)


def _define_components(out: Stream, transform: Any, words: dict[str, Any]) -> None:
    before, n = out.precision, words["n"]
    out.put(RULE + PROJECT, rule=RULE, **words)
    for sample, (means, _) in enumerate(transform.params):
        for variable, mean in enumerate(means):
            out.put(f"   fMeanValues_{n}[{sample}][{variable}] = {out.number(mean, 12)};\n")
    out.put("\n   // initialise matrix of eigenvectors\n")
    _cells(out, f"fEigenVectors_{n}", [vectors for _, vectors in transform.params])
    out.precision = before
    out.put("}\n" + RULE + COMPONENTS, **words)
    _indices(out, words["nvar"])
    out.put(COMPONENTS_APPLY, **words)


# -- G and U ---------------------------------------------------------------------------------

GAUSS = """\
inline void @cls@::Transform_@n@( std::vector<double>& iv, int clsIn) const
{
   // Gauss/Uniform transformation
   int cls=clsIn;
   if (cls < 0 || cls > @classes@) {
       if (@classes@ > 1 ) cls = @classes@;
       else cls = @last@;
   }
   // copy the variables which are going to be transformed                                @nothing@
"""

#: TMVA pads the lines of this one to the column of its own source.
GAUSS_APPLY = """\
   static std::vector<double> dv;
   dv.resize(nvar);
   for (int ivar=0; ivar<nvar; ivar++) dv[ivar] = iv[indicesGet.at(ivar)];

   bool FlatNotGauss = @flat@;
   double cumulant;
   //const int nvar = @nvar@;
   for (int ivar=0; ivar<nvar; ivar++) {
      int nbin  = nbins[ivar][cls];
      int ibin=0;
      while (dv[ivar] > X[ivar][cls][ibin]) ibin++;

      if (ibin<0) { ibin=0;}
      if (ibin>=nbin) { ibin=nbin-1;}
      int nextbin = ibin;
      if ((dv[ivar] > X[ivar][cls][ibin] && ibin !=nbin-1) || ibin==0)
         nextbin++;
      else
         nextbin--;

      double dx = X[ivar][cls][ibin]- X[ivar][cls][nextbin];
      double dy = cumulativeDist[ivar][cls][ibin] - cumulativeDist[ivar][cls][nextbin];
      cumulant = cumulativeDist[ivar][cls][ibin] + (dv[ivar] - X[ivar][cls][ibin])* dy/dx;


      if (cumulant>1.-10e-10) cumulant = 1.-10e-10;
      if (cumulant<10e-10)    cumulant = 10e-10;
      if (FlatNotGauss) dv[ivar] = cumulant;
      else {
         double maxErfInvArgRange = 0.99999999;
         double arg = 2.0*cumulant - 1.0;
         if (arg >  maxErfInvArgRange) arg= maxErfInvArgRange;
         if (arg < -maxErfInvArgRange) arg=-maxErfInvArgRange;
         double inverf=0., stp=1. ;
         while (stp >1.e-10){;
            if (erf(inverf)>arg) inverf -=stp ;
            else if (erf(inverf)<=arg && erf(inverf+stp)>=arg) stp=stp/5. ;
            else inverf += stp;
         } ;
         //dv[ivar] = 1.414213562*TMath::ErfInverse(arg);
         dv[ivar] = 1.414213562* inverf;
      }
   }
   // copy the transformed variables back
   for (int ivar=0; ivar<nvar; ivar++) iv[indicesPut.at(ivar)] = dv[ivar];
}
"""


def _points(transform: Any) -> list[list[tuple[Any, Any]]]:
    """Each sample's cumulative distributions: where each variable's bins are, and how high."""
    return [[pdf.points() for pdf in pdfs] for pdfs in transform.params]


def _declare_gauss(out: Stream, transform: Any, words: dict[str, Any]) -> None:
    most = max(len(x) for sample in _points(transform) for x, _ in sample)
    out.put("\n   int nvar;\n\n")
    for name in ("double  cumulativeDist", "double  X"):
        out.put(f"   {name}[@nvar@][@samples@][{most + 1}];\n", **words)
    for name in ("double xMin", "double xMax", "int    nbins"):
        out.put(f"   {name}[@nvar@][@samples@];\n", **words)


def _define_gauss(out: Stream, transform: Any, words: dict[str, Any]) -> None:
    points = _points(transform)
    out.put('\n#include "math.h"\n' + RULE)
    out.put("inline void @cls@::InitTransform_@n@()\n{\n", **words)
    out.put("   // Gauss/Uniform transformation, initialisation\n   nvar=@nvar@;\n", **words)
    for sample, variables in enumerate(points):
        for index, (x, _) in enumerate(variables):
            out.put(f"   nbins[{index}][{sample}]={len(x)};\n")
    for sample, variables in enumerate(points):
        for index, (x, heights) in enumerate(variables):
            at = f"[{index}][{sample}]"
            out.put(f"    xMin{at}={x[0]:.8e};\n    xMax{at}={x[-1]:.8e};\n")
            for place, (centre, height) in enumerate(zip(x, heights, strict=True)):
                out.put(f"  cumulativeDist{at}[{place}]={height:.8e};\n")
                out.put(f"  X{at}[{place}]={centre:.8e};\n")
    out.put("}\n" + RULE + GAUSS, nothing="", **words)
    _indices(out, words["nvar"])
    out.put(GAUSS_APPLY, flat="true" if transform.flat else "false", **words)


# -- every transformation ---------------------------------------------------------------------

#: How each kind of transformation is declared in the class and defined below it.
KINDS = {
    "N": (_declare_normalize, _define_normalize),
    "D": (_declare_decorrelate, _define_decorrelate),
    "P": (_declare_components, _define_components),
    "G": (_declare_gauss, _define_gauss),
    "U": (_declare_gauss, _define_gauss),
}


def _numbered(method: Any) -> list[tuple[Any, dict[str, Any]]]:
    """Each transformation with the words its text is filled with."""
    found = []
    for number, transform in enumerate(method.handler.transforms, start=1):
        words = {
            "cls": f"Read{method.name}",
            "n": number,
            "nvar": method.dsi.GetNVariables(),
            "classes": method.dsi.GetNClasses(),
            "samples": len(transform.params),
            "last": 0 if len(transform.params) == 1 else 2,
        }
        found.append((transform, words))
    return found


def declare(out: Stream, method: Any) -> None:
    """The members of the class that hold and apply its transformations."""
    out.put("   // input variable transformation\n")
    numbered = _numbered(method)
    for transform, words in numbered:
        if transform.letter in KINDS:  # what TMVA has no text for, an identity say, has no body
            KINDS[transform.letter][0](out, transform, words)
    for number in range(1, len(numbered) + 1):
        out.put(f"   void InitTransform_{number}();\n")
        out.put(f"   void Transform_{number}( std::vector<double> & iv, int sigOrBgd ) const;\n")
    out.put("   void InitTransform();\n")
    out.put("   void Transform( std::vector<double> & iv, int sigOrBgd ) const;\n\n")


def define(out: Stream, method: Any) -> None:
    """The functions below the class that set and apply its transformations, one after another."""
    numbered = _numbered(method)
    for transform, words in numbered:
        if transform.letter in KINDS:  # what TMVA has no text for, an identity say, has no body
            KINDS[transform.letter][1](out, transform, words)
    init = "".join(f"   InitTransform_{words['n']}();\n" for _, words in numbered)
    apply = "".join(f"   Transform_{words['n']}( iv, sigOrBgd );\n" for _, words in numbered)
    out.put(RULE + ALL, cls=f"Read{method.name}", init=init, apply=apply, rule=RULE)
