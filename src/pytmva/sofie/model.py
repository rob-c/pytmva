"""``SOFIE::RModel``: a trained network as a list of operators on named tensors.

A parser fills one in - the inputs, the weights, an operator a layer - and SOFIE then writes the
C++ that evaluates it, with nothing left to look up while it runs. What is kept here is what the
operators ask of the model and tell it; the text is written by :mod:`pytmva.sofie.generating`
and the file of weights by :mod:`pytmva.sofie.weights`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from enum import IntFlag
from typing import TYPE_CHECKING, Any

import numpy as np

from pytmva.hooks import unsupported
from pytmva.sofie.memory import MemoryPool
from pytmva.sofie.shapes import (
    Dim,
    TensorType,
    as_dims,
    as_integers,
    clean_name,
    described,
    type_name,
)
from pytmva.sofie.tensors import Initialized, TensorInfo, numbers_of
from pytmva.sofie.unordered import UnorderedMap

if TYPE_CHECKING:
    from pytmva.sofie.operators import Operator

__all__ = ["Header", "Model", "Options"]

#: The standard headers the generated code may ask for; SOFIE leaves any other out.
_ALLOWED = ("vector", "algorithm", "cmath", "memory", "span")
#: The names a batch size goes by in a model's input shapes.
_BATCH = ("input_size", "batch_size", "bs")


class Options(IntFlag):
    """``SOFIE::Options``: what the generated code is to look like."""

    DEFAULT = 0x0
    NO_SESSION = 0x1
    NO_WEIGHT_FILE = 0x2
    ROOT_BINARY_WEIGHT_FILE = 0x4
    GNN = 0x8
    GNN_COMPONENT = 0x10


class Header:
    """``SOFIE::RModel_Base``: code in a header of its own, and what it has to include."""

    def __init__(self, file_name: str = "", parsed: str = "") -> None:
        self.file_name = file_name
        self.parsed = parsed
        self.name = clean_name(file_name.rpartition(".")[0] or file_name)
        self.code = ""
        self.headers: UnorderedMap[bool] = UnorderedMap()
        self.custom_headers: UnorderedMap[bool] = UnorderedMap()
        self.routines: UnorderedMap[bool] = UnorderedMap()
        self.headers["vector"] = True
        #: Where the weights are kept: ``"text"``, ``"root"`` or nowhere.
        self.weight_file = "text"
        self.use_weight_file = True

    def need_header(self, name: str) -> None:
        """``AddNeededStdLib``: a standard header the code includes."""
        if name in _ALLOWED:
            self.headers[name] = True

    def need_routines(self, names: Iterable[str]) -> None:
        """``AddBlasRoutines``: the BLAS functions the code declares."""
        for name in names:
            self.routines[name] = True


class Model(Header):
    """A network to be written as code: its tensors, and the operators that work on them."""

    def __init__(self, file_name: str = "", parsed: str = "") -> None:
        super().__init__(file_name, parsed)
        #: Where its weights begin in the file, for a part of a graph network that shares one.
        self.place: int | None = None
        self.use_session = True
        self.verbose = False
        self.batch_size = -1
        self.ready = False
        self.waiting: UnorderedMap[TensorInfo] = UnorderedMap()
        self.inputs: UnorderedMap[TensorInfo] = UnorderedMap()
        self.initialized: UnorderedMap[Initialized] = UnorderedMap()
        self.intermediate: UnorderedMap[TensorInfo] = UnorderedMap()
        self.dynamic: UnorderedMap[TensorInfo] = UnorderedMap()
        #: The sizes the running model is told, with the largest each may be.
        self.parameters: dict[str, int] = {}
        self.input_names: list[str] = []
        self.output_names: list[str] = []
        self.operators: list[Operator] = []
        #: Which operator reads each tensor last, which is when its memory is free again.
        self.last_use: dict[str, int] = {}
        self.pool = MemoryPool()

    # what a parser tells the model

    def _new(self, name: str, what: str) -> str:
        """A tensor's name in C++, which no other tensor of the model may have."""
        name = clean_name(name)
        if self.has(name):
            raise RuntimeError(f"TMVA-SOFIE: {what} tensor with name {name} already exists \n")
        return name

    def add_input(self, name: str, kind: int, shape: Sequence[Any]) -> None:
        """``AddInputTensorInfo``: a tensor the model is given, of a shape known or named."""
        name = self._new(name, "input")
        info = TensorInfo(TensorType(kind), tuple(as_dims(shape)))
        (self.waiting if as_integers(info.shape) is None else self.inputs)[name] = info

    def add_input_name(self, name: str) -> None:
        """``AddInputTensorName``: the next of the inputs, in the order they are passed."""
        self.input_names.append(clean_name(name))

    def add_initialized(
        self, name: str, kind: int, shape: Sequence[int], values: Any, *, constant: bool = False
    ) -> None:
        """``AddInitializedTensor``, or ``AddConstantTensor``: a tensor whose values are known."""
        name = self._new(name, "constant" if constant else "initialized")
        sizes = tuple(int(one) for one in shape)
        self.initialized[name] = Initialized(
            TensorType(kind), sizes, numbers_of(kind, values), constant
        )

    def set_outputs(self, names: Iterable[str]) -> None:
        """``AddOutputTensorNameList``: the tensors the model answers with."""
        self.output_names = [clean_name(name) for name in names]

    def add_operator(self, operator: Operator, at: int = -1) -> None:
        """``AddOperator``: the next thing the model does, or the one to be done at a place.

        Only the inputs up to the first that the model is given or has the values of are
        remembered as read here, which is ROOT's own loop.
        """
        self.need_routines(operator.routines)
        for header in operator.headers:
            self.need_header(header)
        if at >= 0:
            self.operators.insert(at, operator)
        else:
            self.operators.append(operator)
            at = len(self.operators) - 1
        for name in operator.inputs:
            if name in self.initialized or name in self.input_names:
                break
            self.last_use[name] = at

    # what the operators ask

    def has(self, name: str) -> bool:
        """``CheckIfTensorAlreadyExist``: whether a tensor is known by a name."""
        return any(
            name in held
            for held in (
                self.inputs,
                self.waiting,
                self.initialized,
                self.intermediate,
                self.dynamic,
            )
        )

    def _info(self, name: str, what: str) -> TensorInfo | Initialized:
        for held in (self.inputs, self.initialized, self.waiting, self.intermediate, self.dynamic):
            if name in held:
                return held[name]
        raise RuntimeError(
            f"TMVA SOFIE tensor [{name}] for which the {what} is requested is not found"
        )

    def kind(self, name: str) -> TensorType:
        """``GetTensorType``."""
        return self._info(name, "type").kind

    def dims(self, name: str) -> list[Dim]:
        """``GetDimTensorShape``: a tensor's shape, with names where it is not known yet."""
        return as_dims(self._info(name, "shape").shape)

    def shape(self, name: str) -> list[int]:
        """``GetTensorShape``: a tensor's shape in numbers, refused where it has names."""
        if name in self.waiting:
            raise RuntimeError(
                f"TMVA SOFIE tensor [{name}] is an input tensor with unspecified dimension "
                "parameter"
            )
        if name in self.dynamic:
            raise RuntimeError(
                f"TMVA SOFIE tensor [{name}] is a dynamic tensor. Use GetDynamicTensorShape "
                "instead of GetTensorShape"
            )
        return [one.dim for one in self.dims(name)]

    def is_dynamic(self, name: str) -> bool:
        """``IsDynamicTensor``: whether a tensor's shape waits for the running model."""
        return name in self.dynamic or name in self.waiting

    def add_intermediate(self, name: str, kind: int, shape: Sequence[Dim]) -> None:
        """``AddIntermediateTensor``: what an operator hands on."""
        name = self._new(name, "intermediate")
        info = TensorInfo(TensorType(kind), tuple(shape))
        if as_integers(info.shape) is not None:
            self.intermediate[name] = info
            return
        self.dynamic[name] = info
        for dim in shape:
            if dim.param and dim.dim >= 0:
                self.parameters.setdefault(dim.param, dim.dim)

    def use_up(self, name: str) -> np.ndarray[Any, Any]:
        """A tensor's values, to be written into the code, so that it needs no place in a file."""
        held = self.initialized[name]
        held.used_up = True
        return held.data

    # making it ready

    def _fix(self, name: str, info: TensorInfo, sizes: dict[str, int]) -> None:
        """Put the batch size where an input's shape names it; keep the names that are left."""
        shape = []
        for dim in info.shape:
            asked = "input_size" if dim.param == f"{name}_size" else dim.param
            shape.append(Dim(sizes[asked]) if asked in sizes else dim)
        if as_integers(shape) is not None:
            del self.waiting[name]
            self.inputs[name] = TensorInfo(info.kind, tuple(shape))
            return
        for dim in shape:
            if dim.param:
                self.parameters.setdefault(dim.param, dim.dim)

    def initialize(self, batch_size: int = -1, verbose: bool = False) -> None:
        """``Initialize``: work out every tensor's shape, operator by operator."""
        self.verbose = verbose
        if self.ready:
            self.say("Model is already initialized  - skip initialization ")
            return
        sizes = dict.fromkeys(_BATCH, batch_size) if batch_size > 0 else {}
        for name, info in self.waiting.copied().items():
            self._fix(name, info, sizes)
        read: set[str] = set()
        for at, operator in enumerate(self.operators):
            self.say(f"Initializing operator {at}  {operator.mangled}")
            operator.initialize(self)
            self._handed_on(at, operator)
            read.update(name for name in operator.inputs if not operator.constant)
        self._settle_weights(read)
        self.ready = True

    def _handed_on(self, at: int, operator: Operator) -> None:
        """A tensor nobody reads is free again once the operator that made it is done."""
        for name in operator.outputs:
            if name not in self.output_names and name not in self.initialized:
                self.last_use.setdefault(name, at)

    def _settle_weights(self, read: set[str]) -> None:
        """Only single-precision numbers go into a file: the others are written as constants."""
        for name, held in self.initialized.items():
            held.used_up = held.used_up and name not in read
            held.constant = held.constant or held.kind != TensorType.FLOAT
        if not any(held.weight for held in self.initialized.values()):
            self.use_weight_file = False

    def say(self, text: str) -> None:
        """Print a line when the model is verbose."""
        if self.verbose:
            print(text)

    def choose(self, options: int) -> None:
        """Take the options ``Generate`` is given."""
        if options & Options.NO_SESSION:
            self.use_session, self.weight_file = False, ""
        if options & Options.NO_WEIGHT_FILE:
            self.use_weight_file, self.weight_file = False, ""
        if options & Options.ROOT_BINARY_WEIGHT_FILE:
            self.use_weight_file, self.weight_file = True, "root"
        if options & (Options.GNN | Options.GNN_COMPONENT):
            raise unsupported(
                "SOFIE's graph networks are not written by pytmva: a model is generated as one "
                "Session, so leave Options::kGNN and kGNNComponent out"
            )
        if self.use_weight_file and not self.use_session:
            raise RuntimeError(
                "TMVA-SOFIE: RModel::Generate: cannot use a separate weight file without "
                "generating a Session class"
            )

    def generate(
        self,
        options: int = Options.DEFAULT,
        batch_size: int = -1,
        verbose: bool = False,
        write: Callable[[Model], str] | None = None,
    ) -> None:
        """``Generate``: make the model ready and write its code."""
        from pytmva.sofie.generating import generated

        self.batch_size = batch_size
        self.choose(options)
        self.initialize(batch_size, verbose)
        self.use_session = self.use_session or bool(self.dynamic)
        self.code = (write or generated)(self)

    # what it prints

    def describe_inputs(self) -> str:
        """``PrintRequiredInputTensors``."""
        lines = ["Model requires following inputs:"]
        for held, what in ((self.waiting, "Parametrised"), (self.inputs, "Fully Specified")):
            lines += [f"{what} Tensor name: {name}\t{_shown(held[name])}" for name in held]
        return "\n".join(lines) + "\n\n"

    def describe_initialized(self) -> str:
        """``PrintInitializedTensors``."""
        return self._described("Model initialized the following tensors:", self.initialized)

    def describe_intermediate(self) -> str:
        """``PrintIntermediateTensors``."""
        return self._described(
            "Model specify the following intermediate tensors:", self.intermediate
        )

    def describe_dynamic(self) -> str:
        """``PrintDynamicTensors``."""
        return self._described("Model specify the following dynamic tensors:", self.dynamic)

    @staticmethod
    def _described(title: str, held: UnorderedMap[Any]) -> str:
        lines = [title]
        lines += [f'Tensor name: "{name}"\t{_shown(info)}' for name, info in held.items()]
        return "\n".join(lines) + "\n\n"

    def describe_outputs(self) -> str:
        """``PrintOutputTensors``."""
        lines = ["Model specify the following output tensors:"]
        for name in self.output_names:
            shape = f"with shape: {described(self.dims(name))}" if self.has(name) else ""
            lines.append(f'Tensor name: "{name}"\t{shape or "with shape not yet defined"}')
        return "\n".join(lines) + "\n\n"

    def describe_summary(self) -> str:
        """``PrintSummary``: each operator, what it reads and what it hands on."""
        lines = [f"Summary of model {self.name}"]
        for at, operator in enumerate(self.operators):
            kind = operator.mangled.partition("ROperator_")[2]
            read = "".join(f"{name}  " for name in operator.inputs)
            made = "".join(f"{name}  " for name in operator.outputs)
            lines.append(f"{at}  {kind}  :  {read} ----> {made}")
        return "\n".join(lines) + "\n"

    def head(self, name: str, most: int = 50) -> str:
        """``HeadInitializedTensors``: the first of a tensor's values."""
        if name not in self.initialized:
            return f"Tensor {name} not found in model's initialized tensor list\n"
        held = self.initialized[name]
        shown: Any = held.data[:most] if held.kind == TensorType.FLOAT else []
        values = " ,".join(f"{float(one):g}" for one in shown)
        rest = ", ..." if most <= held.data.size else ""
        info = TensorInfo(held.kind, tuple(as_dims(held.shape)))
        return f"Tensor name: {name}\t{_shown(info)}\ndata: [\n{values}{rest}]\n"


def _shown(info: TensorInfo | Initialized) -> str:
    """A tensor's type and shape as the lists of tensors print them."""
    shape = ",".join(one.text for one in as_dims(info.shape))
    marks = ""
    if isinstance(info, Initialized):
        marks = " (Constant)" * info.constant + " (Not Writable)" * info.used_up
    return f"type: {type_name(info.kind)}\tshape: [{shape}]{marks}"
