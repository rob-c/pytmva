"""The forest of a ``BDT`` in its standalone class: a node class, and every tree's nodes."""

from __future__ import annotations

from typing import Any

from ..method import MULTICLASS, Method
from .stream import Stream

__all__ = ["header", "specific"]

HEADER = """\
#include <algorithm>
#include <limits>

#define NN new @node@

#ifndef @node@__def
#define @node@__def

class @node@ {

public:

   // constructor of an essentially "empty" node floating in space
   @node@ ( @node@* left,@node@* right,
                          int selector, double cutValue, bool cutType,@space@
                          int nodeType, double purity, double response ) :
   fLeft         ( left         ),
   fRight        ( right        ),
   fSelector     ( selector     ),
   fCutValue     ( cutValue     ),
   fCutType      ( cutType      ),
   fNodeType     ( nodeType     ),
   fPurity       ( purity       ),
   fResponse     ( response     ){
   }

   virtual ~@node@();

   // test event if it descends the tree at this node to the right
   virtual bool GoesRight( const std::vector<double>& inputValues ) const;
   @node@* GetRight( void )  {return fRight; };

   // test event if it descends the tree at this node to the left@space@
   virtual bool GoesLeft ( const std::vector<double>& inputValues ) const;
   @node@* GetLeft( void ) { return fLeft; };   @nothing@

   // return  S/(S+B) (purity) at this node (from  training)

   double GetPurity( void ) const { return fPurity; }@space@
   // return the node type
   int    GetNodeType( void ) const { return fNodeType; }
   double GetResponse(void) const {return fResponse;}

private:

   @node@*   fLeft;     // pointer to the left daughter node
   @node@*   fRight;    // pointer to the right daughter node
   int                     fSelector; // index of variable used in node selection (decision tree)   @nothing@
   double                  fCutValue; // cut value applied on this node to discriminate bkg against sig
   bool                    fCutType;  // true: if event variable > cutValue ==> signal , false otherwise
   int                     fNodeType; // Type of node: -1 == Bkg-leaf, 1 == Signal-leaf, 0 = internal@space@
   double                  fPurity;   // Purity of node from training
   double                  fResponse; // Regression response value of node
};@space@

//_______________________________________________________________________
   @node@::~@node@()
{
   if (fLeft  != NULL) delete fLeft;
   if (fRight != NULL) delete fRight;
};@space@

//_______________________________________________________________________
bool @node@::GoesRight( const std::vector<double>& inputValues ) const
{
   // test event if it descends the tree at this node to the right
   bool result;
     result = (inputValues[fSelector] >= fCutValue );
   if (fCutType == true) return result; //the cuts are selecting Signal ;
   else return !result;
}

//_______________________________________________________________________
bool @node@::GoesLeft( const std::vector<double>& inputValues ) const
{
   // test event if it descends the tree at this node to the left
   if (!this->GoesRight(inputValues)) return true;
   else return false;
}

#endif

"""  # noqa: E501 - the lines of the file TMVA writes

MEMBERS = """\
   std::vector<@node@*> fForest;       // i.e. root nodes of decision trees
   std::vector<double>                fBoostWeights; // the weights applied in the individual boosts
};

"""

#: TMVA writes the names of ``BDTG`` here, whatever the method is called.
MULTICLASS_RESPONSE = """\
std::vector<double> ReadBDTG::GetMulticlassValues__( const std::vector<double>& inputValues ) const
{
   uint nClasses = @classes@;
   std::vector<double> fMulticlassReturnVal;
   fMulticlassReturnVal.reserve(nClasses);

   std::vector<double> temp(nClasses);
   auto forestSize = fForest.size();
   // trees 0, nClasses, 2*nClasses, ... belong to class 0
   // trees 1, nClasses+1, 2*nClasses+1, ... belong to class 1 and so forth
   uint classOfTree = 0;
   for (uint itree = 0; itree < forestSize; ++itree) {
      BDTGNode *current = fForest[itree];
      while (current->GetNodeType() == 0) { //intermediate node
         if (current->GoesRight(inputValues)) current=(BDTGNode*)current->GetRight();
         else current=(BDTGNode*)current->GetLeft();
      }
      temp[classOfTree] += current->GetResponse();
      if (++classOfTree == nClasses) classOfTree = 0; // cheap modulo
   }

   // we want to calculate sum of exp(temp[j] - temp[i]) for all i,j (i!=j)
   // first calculate exp(), then replace minus with division.
   std::transform(temp.begin(), temp.end(), temp.begin(), [](double d){return exp(d);});

   for(uint iClass=0; iClass<nClasses; iClass++){
      double norm = 0.0;
      for(uint j=0;j<nClasses;j++){
         if(iClass!=j)
            norm += temp[j] / temp[iClass];
      }
      fMulticlassReturnVal.push_back(1.0/(1.0+norm));
   }

   return fMulticlassReturnVal;
}
"""

RESPONSE = """\
double Read@name@::GetMvaValue__( const std::vector<double>& inputValues ) const
{
   double myMVA = 0;
@norm@   for (unsigned int itree=0; itree<fForest.size(); itree++){
      @node@ *current = fForest[itree];
      while (current->GetNodeType() == 0) { //intermediate node
         if (current->GoesRight(inputValues)) current=(@node@*)current->GetRight();
         else current=(@node@*)current->GetLeft();
      }
@add@   }
   return @result@;
}

"""

INITIALIZE = """\
void Read@name@::Initialize()
{
  double inf = std::numeric_limits<double>::infinity();
  double nan = std::numeric_limits<double>::quiet_NaN();
"""

CLEAR = """\
   return;
};

// Clean up
inline void Read@name@::Clear()@space@
{
   for (unsigned int itree=0; itree<fForest.size(); itree++) {@space@
      delete fForest[itree];@space@
   }
}

"""


def _words(method: Method) -> dict[str, Any]:
    return {
        "name": method.name,
        "node": f"{method.name.replace('Read', '')}Node",
        "space": " ",
        "nothing": "",
    }


def header(out: Stream, method: Method) -> None:
    """``MakeClassSpecificHeader``: the class of a tree's node."""
    out.put(HEADER, **_words(method))


def _response(out: Stream, method: Any) -> None:
    """The sum over the trees, in the way the trees were boosted."""
    if method.analysis == MULTICLASS:
        out.put(MULTICLASS_RESPONSE, classes=method.dsi.GetNClasses())
        return
    if method.boost == "Grad":
        norm, add = "", "      myMVA += current->GetResponse();\n"
        result = "2.0/(1.0+exp(-2.0*myMVA))-1.0"
    else:
        of_leaf = "GetNodeType" if method.yes_no else "GetPurity"
        norm, result = "   double norm  = 0;\n", "myMVA /= norm"
        add = f"      myMVA += fBoostWeights[itree] *  current->{of_leaf}();\n"
        add += "      norm  += fBoostWeights[itree];\n"
    out.put(RESPONSE, norm=norm, add=add, result=result, **_words(method))


def _node(out: Stream, tree: Any, node: int) -> None:
    """``MakeClassInstantiateNode``: a node's constructor, its daughters' inside it."""
    out.put("NN(\n")
    for daughter in (int(tree.left[node]), int(tree.right[node])):
        if daughter >= 0:
            _node(out, tree, daughter)
        else:
            out.put("0")
        out.put(", \n")
    cut, purity, response = (
        out.number(column[node], 6) for column in (tree.cut, tree.purity, tree.response)
    )
    kinds = f"{tree.var[node]}, {cut}, {tree.ctype[node]}, {tree.ntype[node]}"
    out.put(f"{kinds}, {purity},{response}) ")


def specific(out: Stream, method: Any) -> None:
    """``MakeClassSpecific``: the response, and the forest built node by node."""
    words = _words(method)
    out.put(MEMBERS, **words)
    _response(out, method)
    out.put(INITIALIZE, **words)
    forest = method.forest
    for index, (tree, weight) in enumerate(zip(forest.trees, forest.weights, strict=True)):
        out.put(f"  // itree = {index}\n  fBoostWeights.push_back({out.number(weight)});\n")
        out.put("  fForest.push_back( \n")
        _node(out, tree, 0)
        out.put("   );\n")
    out.put(CLEAR, **words)
