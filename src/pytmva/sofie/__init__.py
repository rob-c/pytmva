"""SOFIE: a trained network written as C++ that needs nothing but a BLAS library.

:mod:`~pytmva.sofie.onnx`, :mod:`~pytmva.sofie.keras` and :mod:`~pytmva.sofie.pytorch` read a
network from a file into a :class:`~pytmva.sofie.model.Model`, which works out the shapes of its
tensors and writes a header and a file of weights, letter for letter as ROOT does.
:mod:`~pytmva.sofie.running` has what the header calls, for whoever runs it in Python.
"""
