"""The one block of memory a model's intermediate tensors share.

SOFIE gives every tensor the operators hand on a place in a single block, and gives a place away
again once its tensor was read for the last time, so that a deep network needs no more memory
than its widest pair of layers. The generated code names the places, so they have to be ROOT's.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = ["MemoryPool"]

#: What ROOT calls a chunk nothing lives in any more.
_FREE = "free"


@dataclass
class _Chunk:
    """A run of bytes, and the tensor that has it."""

    name: str
    size: int


@dataclass
class MemoryPool:
    """The chunks of the block by where they begin, and how much of each is free."""

    chunks: dict[int, _Chunk] = field(default_factory=dict)
    free: dict[int, int] = field(default_factory=dict)

    @property
    def size(self) -> int:
        """How many bytes the whole block takes."""
        if not self.chunks:
            return 0
        last = max(self.chunks)
        return last + self.chunks[last].size

    def _split(self, at: int, name: str, size: int) -> int:
        """Give a tensor the end of a free chunk that is large enough."""
        self.chunks[at].size -= size
        self.free[at] -= size
        place = at + self.free[at]
        self.chunks[place] = _Chunk(name, size)
        if not self.free[at]:
            del self.free[at]
        return place

    def place(self, name: str, size: int) -> int:
        """Where a tensor of so many bytes goes.

        That is the first free chunk that can hold it; else the last one grown to hold it, if
        the block ends there; else the end of the block.
        """
        for at in sorted(self.free):
            if self.free[at] >= size:
                return self._split(at, name, size)
            if at == max(self.free) == max(self.chunks):
                self.chunks[at] = _Chunk(name, size)
                del self.free[at]
                return at
        end = self.size
        self.chunks[end] = _Chunk(name, size)
        return end

    def release(self, name: str) -> None:
        """Free the first chunk a tensor has, and join it to the free ones it touches."""
        at = next((at for at in sorted(self.chunks) if self.chunks[at].name == name), None)
        if at is None:
            return
        self.chunks[at].name = _FREE
        places = sorted(self.free)
        here = bisect_right(places, at)
        before = places[here - 1] if here else None
        after = places[here] if here < len(places) else None
        self.free[at] = self.chunks[at].size
        for left, right in self._touching(before, at, after):
            self.free[left] += self.free.pop(right)
            self.chunks[left].size += self.chunks.pop(right).size

    def _touching(
        self, before: int | None, at: int, after: int | None
    ) -> Iterable[tuple[int, int]]:
        """The pairs of chunks to be joined: with what is behind this one, then what is ahead."""
        start = at
        if before is not None and before + self.free[before] == at:
            start = before
            yield before, at
        if after is not None and start + self.free[start] == after:
            yield start, after
