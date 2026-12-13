"""The C++ a model becomes: ``RModel::Generate``.

One header with a namespace of its own, in it a ``Session`` that owns the weights, the memory of
the intermediate tensors and an ``infer``, and a free ``doInfer`` that does the work. The order
of everything in it is ROOT's, which for tensors is the order of its hash tables.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from pytmva.sofie.operators import SP
from pytmva.sofie.shapes import (
    Dim,
    TensorType,
    float_text,
    length,
    length_text,
    type_name,
    type_size,
    values_text,
)
from pytmva.sofie.weights import reading

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pytmva.sofie.model import Header, Model
    from pytmva.sofie.tensors import Initialized

__all__ = ["component", "generated", "heading"]

#: How each BLAS function a model may need is declared.
_DECLARED = {
    "Gemm": (
        '\textern "C" void sgemm_(const char * transa, const char * transb, const int * m, '
        "const int * n, const int * k,\n"
        "\t                       const float * alpha, const float * A, const int * lda, "
        "const float * B, const int * ldb,\n"
        "\t                       const float * beta, float * C, const int * ldc);\n"
    ),
    "Gemv": (
        '\textern "C" void sgemv_(const char * trans, const int * m, const int * n, '
        "const float * alpha, const float * A,\n"
        "\t                       const int * lda, const float * X, const int * incx, "
        "const float * beta, const float * Y, const int * incy);\n"
    ),
    "Axpy": (
        '\textern "C" void saxpy_(const int * n, const float * alpha, const float * x,\n'
        "\t                         const int * incx, float * y, const int * incy);\n"
    ),
    "Copy": (
        '\textern "C" void scopy_(const int *n, const float* x, const int *incx, float* y, '
        "const int* incy);\n"
    ),
}


def generated(model: Model) -> str:
    """The whole header of a model that is ready."""
    ending = f"}} //TMVA_SOFIE_{model.name}\n\n#endif  // ROOT_TMVA_SOFIE_{model.name.upper()}\n"
    return f"{heading(model)}{_session(model)}{ending}"


def heading(model: Header) -> str:
    """A header's first lines: what it includes, its namespace and the BLAS functions in it."""
    guard = f"ROOT_TMVA_SOFIE_{model.name.upper()}"
    parts = [
        f"//Code generated automatically by TMVA for Inference of Model file "
        f"[{model.file_name}] at [{model.parsed[:-1]}] \n",
        f"\n#ifndef {guard}\n#define {guard}\n\n",
        *(f"#include <{name}>\n" for name in model.headers),
        *(f'#include "{name}"\n' for name in model.custom_headers),
        '#include "TMVA/SOFIE_common.hxx"\n',
        "#include <fstream>\n" if model.use_weight_file else "",
        '#include "TFile.h"\n' if model.weight_file == "root" else "",
        f"\nnamespace TMVA_SOFIE_{model.name}{{\n",
        _blas(model),
    ]
    return "".join(parts)


def _blas(model: Header) -> str:
    if not model.routines:
        return ""
    declared = "".join(_DECLARED.get(name, "") for name in model.routines)
    return f"namespace BLAS{{\n{declared}}}//BLAS\n"


# the signatures


def _names(model: Model, shape: list[Dim]) -> list[str]:
    """The names in a shape the running model finds out, not those an input's shape has."""
    given = {one.param for name in model.input_names for one in model.dims(name)}
    return [one.param for one in shape if one.param.isidentifier() and one.param not in given]


def _given(model: Model, declared: bool) -> list[str]:
    """What ``infer`` is passed: each input after the sizes its shape names."""
    words: list[str] = []
    for name in model.input_names:
        dims = model.dims(name) if name in model.waiting else []
        sizes = [f"size_t {dim.param}" if declared else dim.param for dim in dims if dim.param]
        words += [word for word in dict.fromkeys(sizes) if word not in words]
        kind = f"{type_name(model.kind(name))} const* " if declared else ""
        words.append(f"{kind}tensor_{name}")
    return words


def _signature(model: Model) -> str:
    """``doInfer``'s, which is told where its answers go."""
    words = ["Session const &session, "] if model.use_session else []
    given = ",".join(_given(model, True))
    words.append(f"{given}, " if given else "")
    made = []
    for name in model.output_names:
        made.append(f"{type_name(model.kind(name))} *tensor_{name},")
        if name in model.dynamic:
            made += [f" size_t &{one}_output," for one in _names(model, model.dims(name))]
    return f"inline void doInfer({''.join(words)}{''.join(made)[:-1]} )"


# the session


def _session(model: Model) -> str:
    """The session, and the function that does the work."""
    if not model.output_names:
        raise RuntimeError("TMVA-SOFIE: output size=0 are not supported")
    head = "struct Session;\n" if model.use_session else ""
    start = "struct Session {\n" if model.use_session else ""
    end = f"}};   // end of Session\n\n{_input_dims(model)}" if model.use_session else ""
    return f"{head}{_signature(model)};\n{start}{_members(model)}{end}{_inference(model)}"


def component(model: Model) -> str:
    """The inside of a session that is a part of a graph network's, ``doInfer`` and all."""
    return f"{_members(model)}{_inference(model)}"


def _inference(model: Model) -> str:
    return f"{_signature(model)} {{\n\n{_work(model)}\n}}\n"


def _members(model: Model) -> str:
    """The tensors a session has, what makes it and the ``infer`` a program calls."""
    placed = _placed(model)
    parts = [
        _initialized(model),
        _pool(model),
        placed,
        _intermediate(model),
        _sizes(model),
        _constructor(model) if model.use_session else "",
        _infer(model),
    ]
    return "".join(parts)


def _initialized(model: Model) -> str:
    if not model.initialized:
        return ""
    lines = ["// initialized (weights and constant) tensors\n"]
    for name, held in model.initialized.items():
        if held.used_up:
            continue
        if not model.use_weight_file or not held.weight:
            lines.append(_constant(name, held))
        else:
            size = length(held.shape)
            lines.append(
                f"std::vector<float> fTensor_{name} = std::vector<float>({size});\n"
                f"float * tensor_{name} = fTensor_{name}.data();\n"
            )
    return "".join(lines)


def _constant(name: str, held: Initialized) -> str:
    """A tensor written into the code: an array if it is short, and a vector if not."""
    kind, size = type_name(held.kind), held.data.size
    values = values_text(held.data)
    if size <= 100 and not held.weight:
        return (
            f"{kind} fTensor_{name}[{size}] = {values};\n{kind} * tensor_{name} = fTensor_{name};\n"
        )
    if size > 1 and (held.data == held.data[0]).all():
        one = held.data[0]
        shown = float_text(one) if held.data.dtype.kind == "f" else str(int(one))
        values = f"std::vector<{kind}>({size}, {shown})"
    return (
        f"std::vector<{kind}> fTensor_{name} = {values};\n"
        f"{kind} * tensor_{name} = fTensor_{name}.data();\n"
    )


def _pool(model: Model) -> str:
    if not model.pool.chunks:
        return ""
    return (
        "\n//--- Allocating session memory pool to be used for allocating intermediate tensors\n"
        "std::vector<char> fIntermediateMemoryPool = "
        f"std::vector<char>({model.pool.size});\n\n"
    )


def _placed(model: Model) -> str:
    """Each intermediate tensor's place in the pool, the largest an operator makes first."""
    lines = ["\n// --- Positioning intermediate tensor memory --"]
    for at, operator in enumerate(model.operators):
        made = [(_bytes(model, name), name) for name in operator.outputs if _pooled(model, name)]
        for size, name in sorted(made, key=lambda one: -one[0]):
            kind = type_name(model.kind(name))
            place = model.pool.place(name, size)
            lines.append(
                f"\n // Allocating memory for intermediate tensor {name} with size {size} bytes\n"
                f"{kind}* tensor_{name} = reinterpret_cast<{kind}*>"
                f"(fIntermediateMemoryPool.data() + {place});\n"
            )
        for name in operator.inputs:
            if model.last_use.setdefault(name, 0) == at:
                model.pool.release(name)
    return "".join(lines)


def _pooled(model: Model, name: str) -> bool:
    return name in model.intermediate and model.kind(name) != TensorType.BOOL


def _bytes(model: Model, name: str) -> int:
    return type_size(model.kind(name)) * length(model.shape(name))


def _intermediate(model: Model) -> str:
    """The tensors that are not in the pool: the Boolean ones, and those still without a size."""
    lines = []
    for name in model.intermediate:
        if model.kind(name) == TensorType.BOOL:
            size = length(model.shape(name))
            kind = "std::vector<std::uint8_t>"
            lines.append(
                f"{kind} fTensor_{name} = {kind}({size});\n"
                f"std::uint8_t * tensor_{name} = fTensor_{name}.data();\n"
            )
    if lines:
        lines.insert(0, "\n//--- declare and allocate the intermediate tensors\n")
    if model.dynamic:
        lines.append("//--- declare the dynamic tensors\n")
        lines += [
            f"{type_name(info.kind)} * tensor_{name} = nullptr;\n"
            for name, info in model.dynamic.items()
        ]
        lines.append("//--- dynamic tensors pool\nstd::vector<char> fDynamicMemoryPool;\n")
    return "".join(lines)


def _member(name: str) -> str:
    """The member that keeps a size's largest value: ``fBs`` for ``bs``."""
    return f"f{name[:1].upper()}{name[1:]}"


def _sizes(model: Model) -> str:
    if not model.parameters:
        return ""
    return "\n\n" + "".join(f"size_t {_member(one)};\n" for one in sorted(model.parameters))


def _constructor(model: Model) -> str:
    file = f"{model.name}.{'dat' if model.weight_file == 'text' else 'root'}"
    given = f'(std::string filename ="{file}"' if model.use_weight_file else '(std::string = ""'
    names = sorted(model.parameters)
    sizes = "".join(f",\n        size_t {one} = {model.parameters[one]}" for one in names)
    lines = [f"\n\nSession{given}{sizes}) {{\n"]
    if names:
        lines += ["\n\n", *(f"   {_member(one)} = {one};\n" for one in names)]
    if model.use_weight_file:
        lines.append(f"\n//--- reading weights from file\n{reading(model)}\n")
    lines.append(_dynamic(model))
    return "".join([*lines, "}\n\n"])


def _dynamic(model: Model) -> str:
    """The running model's own sharing of memory, for tensors whose size it has to be told."""
    if not model.dynamic:
        return ""
    lives = []
    made = []
    for at, operator in enumerate(model.operators):
        for name in operator.outputs:
            if name in model.dynamic and name not in model.output_names:
                end = model.last_use.get(name, len(model.operators) - 1) + 1
                size = f"{type_size(model.kind(name))}* ({length_text(model.dims(name))})"
                lives.append(
                    f"{SP}dynamicTensorInfos.push_back( {{{at}, {end}, {size} }});"
                    f" // tensor_{name}\n"
                )
                made.append(name)
    placed = [
        f"{SP}tensor_{name} = reinterpret_cast<{type_name(model.kind(name))} *>"
        "(fDynamicMemoryPool.data() + memory_result.offsets[idx++]);\n"
        for name in made
    ]
    return "".join(
        [
            "//  dynamic tensor memory management\n",
            f"{SP}std::vector<TMVA::Experimental::SOFIE::TensorLifeInfo> dynamicTensorInfos;\n",
            f"{SP}dynamicTensorInfos.reserve({len(model.dynamic)});\n",
            *lives,
            f"\n{SP}auto memory_result = OrganizeMemory(dynamicTensorInfos);\n\n",
            "//  allocating now the memory\n",
            f"{SP}fDynamicMemoryPool = std::vector<char>(memory_result.total_bytes);\n",
            f"{SP}int idx = 0;\n",
            *placed,
        ]
    )


# inference


def _answer(model: Model) -> str:
    """What ``infer`` returns: a vector, a vector of them, or a tuple where their types differ."""
    kinds = [f"std::vector<{type_name(model.kind(name))}>" for name in model.output_names]
    if len(kinds) == 1:
        return kinds[0]
    return f"std::vector<{kinds[0]}>" if len(set(kinds)) == 1 else f"std::tuple<{','.join(kinds)}>"


def _size_of(model: Model, name: str) -> str:
    """How many numbers an answer needs room for."""
    shape = model.dims(name)
    size = length_text(shape)
    return _member(size) if _names(model, shape) else size


def _infer(model: Model) -> str:
    """The ``infer`` that makes the vectors it answers with."""
    made = []
    given = _given(model, False)
    words = [",".join(given) + "," if given else ""]
    for name in model.output_names:
        kind = type_name(model.kind(name))
        made.append(f"{SP}std::vector<{kind} > output_tensor_{name}({_size_of(model, name)});\n")
        words.append(f" output_tensor_{name}.data(),")
        if name in model.dynamic:
            for one in _names(model, model.dims(name)):
                made.append(f"{SP}size_t {one} = 0;\n")
                words.append(f" {one},")
    session = "*this, " if model.use_session else ""
    answers = ",".join(f"output_tensor_{name}" for name in model.output_names)
    return "".join(
        [
            f"\n\n{_answer(model)} infer({','.join(_given(model, True))}){{\n",
            *made,
            *_checked(model),
            f"{SP}doInfer({session}{''.join(words)[:-1]} );\n",
            *(
                f"{SP}output_tensor_{name}.resize({length_text(model.dims(name))});\n"
                for name in model.output_names
                if name in model.dynamic
            ),
            f"{SP}return {{{answers}}};\n}}\n",
        ]
    )


def _checked(model: Model) -> Iterator[str]:
    """No size may be larger than the session was made for."""
    names = [
        dim.param
        for name in model.input_names
        if name in model.waiting
        for dim in model.dims(name)
        if dim.param
    ]
    for one in dict.fromkeys(names):
        yield (
            f"{SP}if ({one} > {_member(one)}) {{\n"
            f'{SP}{SP}throw std::runtime_error("TMVA-SOFIE: dynamic input tensor shape parameter '
            f'{one} exceeds the initialized maximum allowed shape.");\n{SP}}}\n'
        )


def _quoted(one: Dim) -> str:
    """A dimension as the code's own list of them has it: a name is a string there."""
    return f'"{one.text}"' if one.param else one.text


def _input_dims(model: Model) -> str:
    """The shapes of the inputs, for a program that wants to check what it passes."""
    using = "".join(
        f"using TMVA::Experimental::SOFIE::{one};\n"
        for one in ("SingleDim", "TensorDims", "makeDims")
    )
    lines = []
    for name in model.input_names:
        shape = model.dims(name)
        dims = ", ".join(f"SingleDim{{{_quoted(one)}}}" for one in shape)
        lines.append(f"constexpr std::array<SingleDim, {len(shape)}> dim_{name}{{{dims}}};\n")
    made = "".join(f"{SP}makeDims(dim_{name}),\n" for name in model.input_names)
    waiting = any(name in model.waiting for name in model.input_names)
    return (
        f"\n// Input tensor dimensions\n{using}\n{''.join(lines)}"
        f"\nconstexpr std::array<TensorDims, {len(model.input_names)}> inputTensorDims{{\n"
        f"{made[:-2]}\n}};\n"
        f"\nconstexpr bool hasDynamicInputTensors{{{'true' if waiting else 'false'}}};\n\n"
    )


def _aliases(model: Model, code: str) -> list[str]:
    """The names ``doInfer`` gives the session's tensors, unless it is in the session itself."""
    if not model.use_session or model.place is not None:
        return []
    passed = {f"tensor_{name}" for name in (*model.input_names, *model.output_names)}
    used = set(re.findall(r"(?<!\w)tensor_\w*", code, re.ASCII)) - passed
    return [*(f"    auto &{name} = session.{name};\n" for name in sorted(used)), "\n"]


def _work(model: Model) -> str:
    """What ``doInfer`` does: the session's tensors by their names, and then each operator."""
    code = "".join(one.code(str(at)) for at, one in enumerate(model.operators))
    code = code.replace("this->", "session.")
    lines = [*_aliases(model, code), code]
    for name in model.output_names:
        if name in model.dynamic:
            lines += [f"   {one}_output = {one};\n" for one in _names(model, model.dims(name))]
        if name in model.initialized and model.initialized[name].constant:
            held = f"session.tensor_{name}"
            size = model.initialized[name].data.size
            lines.append(f"    std::copy({held}, {held} + {size}, tensor_{name});\n")
    return "".join(lines)
