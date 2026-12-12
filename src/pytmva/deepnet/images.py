"""The layers of a deep network that look at images: convolutions and pooling."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..networks import DL_ACTIVATIONS
from .layers import Active, Layer, Shape, f32

__all__ = ["Conv", "MaxPool", "Window"]


class Window:
    """A filter stepped over images: its size, its steps, and the zeros put about them."""

    def __init__(self, size: tuple[int, int], step: tuple[int, int], pad: tuple[int, int]) -> None:
        self.size, self.step, self.pad = size, step, pad

    def places(self, height: int, width: int) -> tuple[int, int]:
        """How many places it has down and across an image, refused if they do not come out."""
        found = []
        for image, size, step, pad in zip(
            (height, width), self.size, self.step, self.pad, strict=True
        ):
            left = image - size + 2 * pad
            if left < 0 or step <= 0 or left % step:
                raise ValueError(
                    "Not compatible hyper parameters for layer - (imageDim, filterDim, padding, "
                    f"stride) {image} , {size} , {pad} , {step}"
                )
            found.append(left // step + 1)
        return found[0], found[1]

    def views(self, images: Any) -> Any:
        """Each place's values: ``(event, depth, down, across, height, width)``."""
        (down, across), (above, beside) = self.step, self.pad
        if above or beside:
            images = np.pad(images, ((0, 0), (0, 0), (above, above), (beside, beside)))
        seen = np.lib.stride_tricks.sliding_window_view(images, self.size, axis=(2, 3))
        return seen[:, :, ::down, ::across]

    def spread(self, views: Any, height: int, width: int) -> Any:
        """The places' values added back where each came from: what :meth:`views` undoes."""
        (down, across), (above, beside) = self.step, self.pad
        events, depth, rows, columns, _, _ = views.shape
        made = np.zeros((events, depth, height + 2 * above, width + 2 * beside), f32)
        for i in range(self.size[0]):
            for j in range(self.size[1]):
                made[:, :, i : i + rows * down : down, j : j + columns * across : across] += views[
                    ..., i, j
                ]
        return made[:, :, above : above + height, beside : beside + width]


def _filtered(window: Window, name: str) -> str:
    return f"\t Filter ( W = {window.size[1]} ,  H = {window.size[0]} ) {name}"


def _sized(shape: Shape, batch: int) -> tuple[str, str]:
    """The layer's shape, and its output's, as ``Print`` puts them."""
    depth, height, width = shape
    sizes = f"( W = {width} ,  H = {height} ,  D = {depth} ) "
    return sizes, f"\tOutput = ( {batch} , {depth} , {depth} , {height * width} ) "


class Conv(Active):
    """``TConvLayer``: filters over every channel, one channel out for each."""

    element = "ConvLayer"
    names = ("Weights", "Biases")

    def __init__(self, given: Shape, depth: int, window: Window, function: str) -> None:
        super().__init__(given, (depth, *window.places(given[1], given[2])))
        self.window, self.function = window, function
        self.weights = [np.zeros((depth, given[0] * window.size[0] * window.size[1]), f32)]
        self.biases = [np.zeros((depth, 1), f32)]

    def forward(self, x: Any, training: bool = False) -> Any:
        views = self.window.views(x.reshape(len(x), *self.given))
        self.seen = np.moveaxis(views, 1, 3).reshape(-1, self.weights[0].shape[1])
        made = self.seen @ self.weights[0].T + self.biases[0][:, 0]
        depth = self.shape[0]
        return self._activate(np.moveaxis(made.reshape(len(x), -1, depth), 2, 1)).reshape(
            len(x), -1
        )

    def backward(self, gradient: Any) -> Any:
        events, (depth, down, across) = len(gradient), self.shape
        passed = self._through(gradient.reshape(events, depth, -1))
        passed = np.moveaxis(passed, 1, 2).reshape(-1, depth)
        self.grads = [passed.T @ self.seen, passed.sum(axis=0)[:, None]]
        views = (passed @ self.weights[0]).reshape(
            events, down, across, self.given[0], *self.window.size
        )
        back = self.window.spread(np.moveaxis(views, 3, 1), *self.given[1:])
        return back.reshape(events, -1)

    def describe(self, batch: int) -> str:
        sizes, output = _sized(self.shape, batch)
        return f" CONV LAYER: \t{sizes}{_filtered(self.window, output)}{self._function()}"

    def attributes(self) -> dict[str, Any]:
        window = self.window
        return {
            "Depth": self.shape[0],
            "FilterHeight": window.size[0],
            "FilterWidth": window.size[1],
            "StrideRows": window.step[0],
            "StrideCols": window.step[1],
            "PaddingHeight": window.pad[0],
            "PaddingWidth": window.pad[1],
            "ActivationFunction": DL_ACTIVATIONS.index(self.function),
        }


class MaxPool(Layer):
    """``TMaxPoolLayer``: the largest value of each place of the filter, channel by channel."""

    element = "MaxPoolLayer"

    def __init__(self, given: Shape, window: Window) -> None:
        super().__init__(given, (given[0], *window.places(given[1], given[2])))
        self.window = window

    def forward(self, x: Any, training: bool = False) -> Any:
        views = self.window.views(x.reshape(len(x), *self.given))
        flat = views.reshape(*views.shape[:4], -1)
        self.best = np.argmax(flat, axis=-1)[..., None]
        return np.take_along_axis(flat, self.best, -1).reshape(len(x), -1)

    def backward(self, gradient: Any) -> Any:
        events, size = len(gradient), self.window.size
        views = np.zeros((events, *self.shape, size[0] * size[1]), f32)
        np.put_along_axis(views, self.best, gradient.reshape(events, *self.shape, 1), -1)
        back = self.window.spread(views.reshape(events, *self.shape, *size), *self.given[1:])
        return back.reshape(events, -1)

    def describe(self, batch: int) -> str:
        sizes, output = _sized(self.shape, batch)
        return f" POOL Layer: \t{sizes}{_filtered(self.window, output)}"

    def attributes(self) -> dict[str, Any]:
        (height, width), (down, across) = self.window.size, self.window.step
        return {
            "FilterHeight": height,
            "FilterWidth": width,
            "StrideRows": down,
            "StrideCols": across,
        }
