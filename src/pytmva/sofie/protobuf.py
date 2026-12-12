"""Protocol buffers as they are on disk: numbered fields, each a number or a run of bytes.

An ONNX file is one, and reading it needs none of the ``onnx`` package: a message is read into
its fields by number, and whoever knows what a number stands for asks for it by its type.
"""

from __future__ import annotations

import struct
from collections.abc import Iterator

import numpy as np

__all__ = ["Message", "WireError"]


class WireError(ValueError):
    """Bytes that are no protocol buffer."""


def _varint(data: bytes, at: int) -> tuple[int, int]:
    """A number of as many bytes as it needs, seven bits in each, and where the next begins."""
    value = 0
    for shift in range(0, 70, 7):
        if at >= len(data):
            break
        byte = data[at]
        at += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, at
    raise WireError("a protocol buffer ends inside a number")


def _signed(value: int) -> int:
    """A number as ``int64``: a negative one is written as the 64 bits it has."""
    value &= (1 << 64) - 1
    return value - (1 << 64) if value >> 63 else value


def _fields(data: bytes) -> Iterator[tuple[int, int | bytes]]:
    """Each field's number and what it holds."""
    at = 0
    while at < len(data):
        key, at = _varint(data, at)
        number, wire = key >> 3, key & 7
        if wire == 0:
            value, at = _varint(data, at)
            yield number, _signed(value)
            continue
        if wire == 2:
            size, at = _varint(data, at)
        elif wire in (1, 5):
            size = 8 if wire == 1 else 4
        else:
            raise WireError(f"a protocol buffer has no field of kind {wire}")
        if at + size > len(data):
            raise WireError("a protocol buffer ends inside a field")
        yield number, data[at : at + size]
        at += size


class Message:
    """One message: its fields by number, each as often as it is there."""

    def __init__(self, data: bytes = b"") -> None:
        self.fields: dict[int, list[int | bytes]] = {}
        for number, value in _fields(data):
            self.fields.setdefault(number, []).append(value)

    def has(self, number: int) -> bool:
        """Whether a field is there at all."""
        return number in self.fields

    def _bytes(self, number: int) -> list[bytes]:
        return [one for one in self.fields.get(number, []) if isinstance(one, bytes)]

    def integer(self, number: int, missing: int = 0) -> int:
        """A field that is one whole number: the last one written, as protocol buffers have it."""
        found = [one for one in self.fields.get(number, []) if isinstance(one, int)]
        return found[-1] if found else missing

    def single(self, number: int) -> float:
        """A field that is one ``float``."""
        found = self._bytes(number)
        return float(struct.unpack("<f", found[-1])[0]) if found else 0.0

    def blob(self, number: int) -> bytes:
        """A field that is a run of bytes."""
        return (self._bytes(number) or [b""])[-1]

    def text(self, number: int) -> str:
        """A field that is a string."""
        return self.blob(number).decode()

    def texts(self, number: int) -> list[str]:
        """A field that is a list of strings."""
        return [one.decode() for one in self._bytes(number)]

    def message(self, number: int) -> Message:
        """A field that is another message, empty where there is none."""
        return Message(self.blob(number))

    def messages(self, number: int) -> list[Message]:
        """A field that is a list of messages."""
        return [Message(one) for one in self._bytes(number)]

    def integers(self, number: int) -> list[int]:
        """A field that is a list of whole numbers, packed into one run of bytes or not."""
        found: list[int] = []
        for one in self.fields.get(number, []):
            if isinstance(one, int):
                found.append(one)
                continue
            at = 0
            while at < len(one):
                value, at = _varint(one, at)
                found.append(_signed(value))
        return found

    def numbers(self, number: int, kind: str) -> np.ndarray[tuple[int], np.dtype[np.generic]]:
        """A field that is a list of ``<f4`` or ``<f8`` numbers, packed or not."""
        return np.frombuffer(b"".join(self._bytes(number)), dtype=kind)
