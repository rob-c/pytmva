"""The recurrent layers of a deep network: plain, long short-term memory, and gated units.

Each takes an event as ``(time, input)`` and gives its state after every step, or after the
last. The gates are sigmoids and the candidates hyperbolic tangents, as TMVA books them.
TMVA holds a layer's weights with every gate's input matrix first and every gate's state
matrix after them, yet names them gate by gate in its weight files: an LSTM's ``ForgetWeights``
hold the candidate's input matrix. They are written, and read, as it does.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import Any, ClassVar

import numpy as np

from ..networks import activate
from .layers import Layer, Shape, f32, read_matrix

__all__ = ["Gru", "Lstm", "Recurrent", "Rnn"]


def _sigmoid(x: Any) -> Any:
    return activate("sigmoid", x).astype(f32)


class Recurrent(Layer):
    """What the recurrent layers share: their gates' weights, and the walk through time."""

    #: How many gates it has, the candidate counted, and what its ``Print`` calls it.
    gates: ClassVar[int] = 1
    title: ClassVar[str] = "RECURRENT"

    def __init__(
        self, given: Shape, state: int, steps: int, remember: bool = False, every: bool = False
    ) -> None:
        super().__init__(given, (1, steps if every else 1, state))
        self.steps, self.size, self.state = steps, given[2], state
        self.remember, self.every = remember, every
        count, small = self.gates, (state, self.size)
        self.weights = [np.zeros(small, f32) for _ in range(count)]
        self.weights += [np.zeros((state, state), f32) for _ in range(count)]
        self.biases = [np.zeros((state, 1), f32) for _ in range(count)]
        #: The state the last event left, for a layer told to remember it.
        self.left: list[Any] = []

    def _gate(self, index: int, x: Any, h: Any) -> Any:
        """A gate's sum: its inputs and the state through its weights, and its bias."""
        count = self.gates
        return (
            x @ self.weights[index].T + h @ self.weights[count + index].T + self.biases[index][:, 0]
        )

    def _learn(self, index: int, passed: Any, x: Any, h: Any) -> Any:
        """One step's share of a gate's gradients; the gradient along the inputs."""
        count = self.gates
        self.grads[index] += passed.T @ x
        self.grads[count + index] += passed.T @ h
        self.grads[2 * count + index] += passed.sum(axis=0)[:, None]
        return passed @ self.weights[index]

    def _start(self, events: int) -> list[Any]:
        """The state before the first step: nothing, or what the last events left."""
        if self.remember and self.left and len(self.left[0]) == events:
            return self.left
        return [np.zeros((events, self.state), f32) for _ in range(self.carried)]

    #: How many matrices are carried from one step to the next.
    carried: ClassVar[int] = 1

    def forward(self, x: Any, training: bool = False) -> Any:
        sequence = x.reshape(len(x), self.steps, self.size)
        carried, self.seen = self._start(len(x)), []
        states = np.empty((len(x), self.steps, self.state), f32)
        for step in range(self.steps):
            carried = self._step(sequence[:, step], carried)
            states[:, step] = carried[0]
        self.left = carried
        return states.reshape(len(x), -1) if self.every else states[:, -1]

    @abstractmethod
    def _step(self, x: Any, carried: list[Any]) -> list[Any]:
        """One step, what its backward pass needs put on :attr:`seen`."""

    def backward(self, gradient: Any) -> Any:
        self.grads = [np.zeros_like(value) for value in self.learnt]
        events = len(gradient)
        back = np.empty((events, self.steps, self.size), f32)
        carried = [np.zeros((events, self.state), f32) for _ in range(self.carried)]
        each = gradient.reshape(events, -1, self.state)
        for step in reversed(range(self.steps)):
            if self.every or step == self.steps - 1:
                carried[0] = carried[0] + each[:, step if self.every else 0]
            seen = self.seen[step] if step else self._unled(self.seen[0])
            carried, back[:, step] = self._unstep(seen, carried)
        return back.reshape(events, -1)

    def _unled(self, seen: Any) -> Any:
        """The first step as TMVA goes back over it: from no state, even when one was kept."""
        before = [np.zeros_like(value) for value in seen[1 : 1 + self.carried]]
        return (seen[0], *before, *seen[1 + self.carried :])

    @abstractmethod
    def _unstep(self, seen: Any, carried: list[Any]) -> tuple[list[Any], Any]:
        """What a step hands the one before it, and the gradient along its inputs."""

    def tensor(self, batch: int) -> Shape:
        return batch, self.shape[1], self.state

    def describe(self, batch: int) -> str:
        made = " , ".join(map(str, self.tensor(batch)))
        return (
            f" {self.title} Layer: \t  (NInput = {self.size}, NState = {self.state}, "
            f"NTime  = {self.steps} )\tOutput = ( {made} )"
        )

    def attributes(self) -> dict[str, Any]:
        return {
            "StateSize": self.state,
            "InputSize": self.size,
            "TimeSteps": self.steps,
            "RememberState": int(self.remember),
            "ReturnSequence": int(self.every),
        }

    def _stored(self) -> list[Any]:
        """The weights and biases in the order the weight file names them: gate by gate."""
        count = self.gates
        return [
            part
            for gate in range(count)
            for part in (*self.weights[2 * gate : 2 * gate + 2], self.biases[gate])
        ]

    def read(self, node: Any) -> None:
        found = [read_matrix(node, name) for name in self.names]
        self.biases = found[2::3]
        self.weights = [matrix for at, matrix in enumerate(found) if at % 3 != 2]


class Rnn(Recurrent):
    """``TBasicRNNLayer``: the state is the tangent of the inputs and the state before."""

    element = "RNNLayer"
    names = ("InputWeights", "StateWeights", "Biases")

    def _step(self, x: Any, carried: list[Any]) -> list[Any]:
        made = np.tanh(self._gate(0, x, carried[0]))
        self.seen.append((x, carried[0], made))
        return [made]

    def _unstep(self, seen: Any, carried: list[Any]) -> tuple[list[Any], Any]:
        x, before, made = seen
        passed = carried[0] * (1 - made * made)
        return [passed @ self.weights[1]], self._learn(0, passed, x, before)


class Lstm(Recurrent):
    """``TBasicLSTMLayer``: a cell, and gates for what enters it, is forgotten and comes out."""

    element = "LSTMLayer"
    title = "LSTM"
    gates = 4
    carried = 2
    names = (
        "InputWeights", "InputStateWeights", "InputBiases",
        "ForgetWeights", "ForgetStateWeights", "ForgetBiases",
        "CandidateWeights", "CandidateStateWeights", "CandidateBiases",
        "OuputWeights", "OutputStateWeights", "OutputBiases",
    )  # fmt: skip

    def _step(self, x: Any, carried: list[Any]) -> list[Any]:
        state, cell = carried
        enter, forget, out = (_sigmoid(self._gate(gate, x, state)) for gate in (0, 1, 3))
        candidate = np.tanh(self._gate(2, x, state))
        made = forget * cell + enter * candidate
        shown = np.tanh(made)
        self.seen.append((x, state, cell, (enter, forget, candidate, out), shown))
        return [shown * out, made]

    def _unstep(self, seen: Any, carried: list[Any]) -> tuple[list[Any], Any]:
        x, state, cell, (enter, forget, candidate, out), shown = seen
        along = carried[1] + carried[0] * out * (1 - shown * shown)
        passed = (
            along * candidate * enter * (1 - enter),
            along * cell * forget * (1 - forget),
            along * enter * (1 - candidate * candidate),
            carried[0] * shown * out * (1 - out),
        )
        back = sum(self._learn(gate, part, x, state) for gate, part in enumerate(passed))
        before = sum(part @ self.weights[4 + gate] for gate, part in enumerate(passed))
        return [before, along * forget], back

    def attributes(self) -> dict[str, Any]:
        rest = super().attributes()
        return {"StateSize": rest.pop("StateSize"), "CellSize": self.state, **rest}


class Gru(Recurrent):
    """``TBasicGRULayer``: gates for what is reset and what is kept, and no cell.

    ``after`` applies the reset to what the state's weights give, as cuDNN does, and not to
    the state they are given.
    """

    element = "GRULayer"
    title = "GRU"
    gates = 3
    names = (
        "ResetWeights", "ResetStateWeights", "ResetBiases",
        "UpdateWeights", "UpdateStateWeights", "UpdateBiases",
        "CandidateWeights", "CandidateStateWeights", "CandidateBiases",
    )  # fmt: skip

    def __init__(self, *shape: Any, after: bool = False, **options: Any) -> None:
        super().__init__(*shape, **options)
        self.after = after

    def _step(self, x: Any, carried: list[Any]) -> list[Any]:
        state = carried[0]
        reset, keep = (_sigmoid(self._gate(gate, x, state)) for gate in (0, 1))
        inner = reset * (state @ self.weights[5].T) if self.after else None
        if inner is None:
            inner = (reset * state) @ self.weights[5].T
        candidate = np.tanh(x @ self.weights[2].T + inner + self.biases[2][:, 0])
        self.seen.append((x, state, reset, keep, candidate))
        return [keep * state + (1 - keep) * candidate]

    def _unstep(self, seen: Any, carried: list[Any]) -> tuple[list[Any], Any]:
        x, state, reset, keep, candidate = seen
        along, matrix = carried[0], self.weights[5]
        new = along * (1 - keep) * (1 - candidate * candidate)
        through = (reset * new) @ matrix if self.after else (new @ matrix) * reset
        turned = state @ matrix.T if self.after else new @ matrix
        reset_by = (new * turned if self.after else turned * state) * reset * (1 - reset)
        kept = along * (state - candidate) * keep * (1 - keep)
        back = self._learn(0, reset_by, x, state) + self._learn(1, kept, x, state)
        back = back + self._candidate(new, x, state, reset)
        before = along * keep + through + reset_by @ self.weights[3] + kept @ self.weights[4]
        return [before], back

    def _candidate(self, new: Any, x: Any, state: Any, reset: Any) -> Any:
        """The candidate's gradients, its state's weights having seen the state as reset."""
        if not self.after:
            return self._learn(2, new, x, reset * state)
        self.grads[5] += (reset * new).T @ state
        self.grads[2] += new.T @ x
        self.grads[8] += new.sum(axis=0)[:, None]
        return new @ self.weights[2]

    def attributes(self) -> dict[str, Any]:
        return {**super().attributes(), "ResetGateAfter": int(self.after)}
