"""The network of ``MLP`` in its standalone class: its weights, and the passes through it."""

from __future__ import annotations

from typing import Any

from .stream import Stream

__all__ = ["specific"]

#: Each neuron's activation function, as ``TActivation::MakeFunction`` writes it.
ACTIVATIONS = {
    "sigmoid": "   // sigmoid\n   return 1.0/(1.0+exp(-x));\n",
    "tanh": "   // hyperbolic tan\n   return tanh(x);\n",
    "relu": "   // rectified linear unit\n   return x>0 ? x : 0; \n",
    "radial": "   // radial\n   return exp(-x*x/2.0);\n",
    "linear": "   // identity\n   return x;\n",
}

RESPONSE = """\
}

inline double @cls@::GetMvaValue__( const std::vector<double>& inputValues ) const
{
   if (inputValues.size() != (unsigned int)@inputs@) {
      std::cout << "Input vector needs to be of size " << @inputs@ << std::endl;
      return 0;
   }

"""

#: The bias is the last of a layer's nodes, and of the first layer it is no input.
FIRST_LAYER = """\
      for (int i = 0; i<@wide@ - 1; i++) {
         buffer[i] = fWeightMatrix0to1[o][i] * inputValues[i];
      } // loop over i
      buffer.back() = fWeightMatrix0to1[o][@last@];
"""

LATER_LAYER = """\
      for (int i=0; i<@wide@; i++) {
         buffer[i] = fWeightMatrix@from@to@to@[o][i] * fWeights@from@[i];
      } // loop over i
"""

LAYER = """\
   // layer @from@ to @to@
   for (int o=0; o<@nodes@; o++) {
      std::array<double, @wide@> buffer; // no need to initialise
@products@      for (int i=0; i<@wide@; i++) {
         fWeights@to@[o] += @term@;
      } // loop over i
    } // loop over o
   for (int o=0; o<@nodes@; o++) {
      fWeights@to@[o] = @function@(fWeights@to@[o]);
   } // loop over o
"""

#: ``NeuronInputType``: how a neuron adds up what comes into it.
TERMS = {"sum": "buffer[i]", "sqsum": "buffer[i]*buffer[i]", "abssum": "fabs(buffer[i])"}

CLEAR = """\

// Clean up
inline void @cls@::Clear()
{
}
"""


def _matrices(network: Any) -> list[Any]:
    """Each layer's weights, a row for each node it feeds and the bias' column the last."""
    import numpy as np

    return [np.column_stack(pair) for pair in network.layers]


def _weights(out: Stream, cls: str, matrices: list[Any]) -> None:
    """The members that hold the weights, and ``Initialize``, which sets them."""
    out.put("\n   double ActivationFnc(double x) const;\n")
    out.put("   double OutputActivationFnc(double x) const;\n\n")
    for index, matrix in enumerate(matrices):
        rows, columns = matrix.shape
        # Every layer but the last has a bias node, which nothing feeds.
        rows += index + 1 < len(matrices)
        out.put(f"   double fWeightMatrix{index}to{index + 1}[{rows}][{columns}];")
        out.put(f"   // weight matrix from layer {index} to {index + 1}\n")
    out.put(f"\n}};\n\ninline void {cls}::Initialize()\n{{\n   // build network structure\n")
    for index, matrix in enumerate(matrices):
        out.put(f"   // weight matrix from layer {index} to {index + 1}\n")
        for source in range(matrix.shape[1]):
            for target in range(matrix.shape[0]):
                name = f"fWeightMatrix{index}to{index + 1}[{target}][{source}]"
                out.put(f"   {name} = {out.number(matrix[target, source])};\n")


def _layer(out: Stream, matrix: Any, index: int, last: bool, term: str) -> None:
    """One pass: every node's products summed, and its activation function applied."""
    nodes, wide = matrix.shape
    words = {"from": index, "to": index + 1, "nodes": nodes, "wide": wide, "last": wide - 1}
    products = FIRST_LAYER if index == 0 else LATER_LAYER
    function = "OutputActivationFnc" if last else "ActivationFnc"
    out.put(LAYER, products=products, term=term, function=function, **words)


def specific(out: Stream, method: Any) -> None:
    """``MethodANNBase::MakeClassSpecific``."""
    cls = f"Read{method.name}"
    matrices = _matrices(method.network)
    _weights(out, cls, matrices)
    out.put(RESPONSE, cls=cls, inputs=matrices[0].shape[1] - 1)
    for index, matrix in enumerate(matrices, start=1):
        size = matrix.shape[0] + (index < len(matrices))
        out.put(f"   std::array<double, {size}> fWeights{index} {{{{}}}};\n")
    for index in range(1, len(matrices)):
        out.put(f"   fWeights{index}.back() = 1.;\n")
    out.put("\n")
    term = TERMS.get(str(method.opt("NeuronInputType")).lower(), TERMS["abssum"])
    for index, matrix in enumerate(matrices):
        _layer(out, matrix, index, index + 1 == len(matrices), term)
    out.put(f"\n   return fWeights{len(matrices)}[0];\n}}\n\n")
    # A multiclass or regression network is linear at its end, and so is written.
    output = "sigmoid" if method.network.output == "sigmoid" else "linear"
    for name, function in (("Activation", method.hidden), ("OutputActivation", output)):
        out.put(f"double {cls}::{name}Fnc(double x) const {{\n{ACTIVATIONS[function]}}}\n")
    out.put(CLEAR, cls=cls)
