"""The nearest training events of a query, in the order ``ModulekNN``'s k-d tree meets them.

Distances are ``Float_t`` sums, and single precision makes events tie that a double would tell
apart - as do variables that count things. Of events equally far away TMVA's tree keeps those
its search came to first, and which those are depends on where the query lies: a node comes
before its children, and of those the one on the query's side first. So the distances are
compared all at once in NumPy, and the tree is planted only when a tie has to be settled,
which needs no more of it than the way from its root to each of the tied events.
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["Neighbourhood"]

f32 = np.float32
#: How many query events are compared with the training events at once.
CHUNK = 512


class _Node:
    """One node: where it splits its variable, how deep it is, and which child of what it is."""

    __slots__ = ("children", "deep", "parent", "split", "taken")

    def __init__(self, split: float, parent: _Node | None = None, taken: int = 0) -> None:
        self.split, self.parent, self.taken = split, parent, taken
        self.deep: int = 0 if parent is None else parent.deep + 1
        self.children: list[_Node | None] = [None, None]

    def side(self, value: float) -> int:
        return 0 if value < self.split else 1

    def grow(self, side: int, split: float) -> _Node:
        """A new child on ``side``."""
        child = _Node(split, self, side)
        self.children[side] = child
        return child


def _balanced(ordered: Any, depth: int) -> _Node:
    """``Optimize``: the first levels of the tree, which hold no event and split near the medians.

    ``ordered`` is each variable's values sorted, and level ``n`` splits variable ``n``, the
    variables taken in turn.
    """
    size, dimensions = ordered.shape
    root = _Node(float(ordered[size // 2, 0]))
    level = [root]
    for deep in range(1, depth):
        values = ordered[:, deep % dimensions]
        at = [size * child // (2 * len(level) + 1) for child in range(1, 2 * len(level) + 1)]
        level = [
            parent.grow(side, float(values[at[2 * place + side]]))
            for place, parent in enumerate(level)
            for side in (0, 1)
        ]
    return root


def _planted(rows: Any, depth: int) -> list[_Node]:
    """The node of each of ``rows``, added one after another as ``Node::Add`` adds them."""
    dimensions = rows.shape[1]
    root = _balanced(np.sort(rows, axis=0), depth)
    nodes = []
    for row in rows.tolist():
        node: _Node | None = root
        while node is not None:
            parent, side = node, node.side(row[node.deep % dimensions])
            node = parent.children[side]
        nodes.append(parent.grow(side, row[(parent.deep + 1) % dimensions]))
    return nodes


def _turn(node: _Node, query: list[float]) -> tuple[int, ...]:
    """When a search for ``query`` comes to ``node``: the lesser of two turns is the earlier.

    It is a digit for each step of the way, 0 to the query's side and 1 to the other; a
    node's is the start of those of all below it, and so it is less than any of them.
    """
    turns = []
    while (parent := node.parent) is not None:
        turns.append(int(node.taken != parent.side(query[parent.deep % len(query)])))
        node = parent
    return tuple(reversed(turns))


class Neighbourhood:
    """The training events a query is compared with: those of a positive weight, and no other."""

    def __init__(self, scaled: Any, weights: Any, depth: int) -> None:
        self.rows = np.asarray(scaled, dtype=f32)
        self.kept = np.flatnonzero(np.asarray(weights) > 0)
        self.depth = depth
        self._nodes: list[_Node] = []

    def _first(self, query: Any, far: Any, count: int) -> Any:
        """The ``count`` nearest to one query, of those equally near the first met."""
        if not self._nodes:
            self._nodes = _planted(self.rows, self.depth)
        values = query.tolist()
        near = np.flatnonzero(far <= np.partition(far, count - 1)[count - 1])
        turns = [(far[i], _turn(self._nodes[self.kept[i]], values)) for i in near]
        ordered = sorted(range(len(near)), key=turns.__getitem__)
        return near[ordered[:count]]

    def _distances(self, block: Any) -> Any:
        """``Event::GetDist``: the squares of ``Float_t`` differences, summed in turn."""
        rows = self.rows[self.kept]
        total = np.zeros((len(block), len(rows)), dtype=f32)
        for i in range(rows.shape[1]):
            total += (block[:, i, None] - rows[None, :, i]) ** 2
        return total

    def _nearest(self, block: Any, count: int) -> tuple[Any, Any]:
        """``find`` for as many queries as are compared at once."""
        far = self._distances(block)
        looked = min(count + 1, far.shape[1])
        index = np.argpartition(far, looked - 1, axis=1)[:, :looked]
        near = np.take_along_axis(far, index, axis=1)
        order = np.argsort(near, axis=1, kind="stable")
        index, near = (np.take_along_axis(found, order, axis=1) for found in (index, near))
        tied = np.flatnonzero((near[:, 1:] == near[:, :-1]).any(axis=1))
        index = index[:, :count]
        for row in tied:
            index[row] = self._first(block[row], far[row], count)
        return self.kept[index], np.take_along_axis(far, index, axis=1)

    def find(self, queries: Any, count: int) -> tuple[Any, Any]:
        """Each query's ``count`` nearest events, the nearest first, and how far away they are."""
        queries = np.asarray(queries, dtype=f32)
        count = min(count, len(self.kept))
        found = [
            self._nearest(queries[start : start + CHUNK], count)
            for start in range(0, len(queries), CHUNK)
        ]
        index, far = zip(*found, strict=True)
        return np.concatenate(index), np.concatenate(far)
