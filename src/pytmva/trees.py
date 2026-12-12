"""TMVA's decision trees as arrays: walked by events, written and read as TMVA's XML.

A BDT's forest is written as TMVA writes it - a ``<BinaryTree>`` of nested
``<Node>`` elements, each with the variable it cuts on (``IVar``), the cut,
which side of it is signal (``cType``), its purity, its response and, for a
leaf, whether it is signal or background (``nType``) - so the weight files
here read like TMVA's, and TMVA's read here. A tree is evaluated by walking
every event down it at once: an event goes right when ``(x >= cut)`` is
``cType``, as ``DecisionTreeNode::GoesRight`` has it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .xmlfile import Node, number

__all__ = ["Packed", "Tree", "forest_responses", "read_tree"]


@dataclass
class Tree:
    """One tree, a node per row: the arrays of ``DecisionTreeNode``'s members."""

    var: Any
    cut: Any
    ctype: Any
    left: Any
    right: Any
    response: Any
    purity: Any
    ntype: Any
    depth: Any
    rms: Any = None
    #: For a node cutting on a Fisher discriminant, its coefficients - the offset last.
    fisher: dict[int, Any] = field(default_factory=dict)

    def cleaned(self, limit: float) -> Tree:
        """``CleanTree``: without the cuts whose two sides end in leaves of one type.

        A node made a leaf so keeps its cut, and only its variable is taken from it; the
        nodes that are left are numbered again in the order they were in.
        """
        var, ntype = self.var.copy(), self.ntype.copy()
        left, right = self.left.copy(), self.right.copy()
        kept = np.ones(len(var), dtype=bool)
        for node in range(len(var) - 1, -1, -1):  # every node is numbered before its daughters
            sides = left[node], right[node]
            if sides[0] >= 0 and ntype[sides[0]] * ntype[sides[1]] > 0:
                var[node] = left[node] = right[node] = -1
                ntype[node] = 1 if self.purity[node] > limit else -1
                kept[list(sides)] = False
        number = np.append(np.cumsum(kept) - 1, -1)
        return Tree(
            var[kept], self.cut[kept], self.ctype[kept], number[left[kept]], number[right[kept]],
            self.response[kept], self.purity[kept], ntype[kept], self.depth[kept], self.rms[kept],
        )  # fmt: skip

    def leaves(self, values: Any) -> Any:
        """The node each event ends in."""
        node = np.zeros(len(values), dtype=np.int64)
        rows = np.arange(len(values))
        while True:
            inner = self.left[node] >= 0
            if not inner.any():
                return node
            current = node[inner]
            x = self._projection(values[rows[inner]], current)
            right = (x >= self.cut[current]) == (self.ctype[current] == 1)
            node[inner] = np.where(right, self.right[current], self.left[current])

    def _projection(self, values: Any, nodes: Any) -> Any:
        """Each event's value of the variable its node cuts on, or of its Fisher discriminant."""
        x = values[np.arange(len(nodes)), np.maximum(self.var[nodes], 0)].astype(np.float64)
        for index, coefficients in self.fisher.items():
            at = nodes == index
            if at.any():
                x[at] = values[at] @ coefficients[:-1] + coefficients[-1]
        return x

    def respond(self, values: Any, yes_no: bool, what: str = "auto") -> Any:
        """``CheckEvent``: each event's leaf type (``yes_no``), response or purity."""
        leaf = self.leaves(values)
        if yes_no:
            return self.ntype[leaf].astype(np.float64)
        if what == "purity":
            return self.purity[leaf].astype(np.float64)
        return self.response[leaf].astype(np.float64)

    def add_xml(self, parent: Node, boost_weight: float, index: int, extra: dict[str, Any]) -> None:
        """``DecisionTree::AddXMLTo``: the tree, its nodes nested as TMVA nests them."""
        tree = parent.add("BinaryTree", type="DecisionTree", **extra)
        tree.set("boostWeight", number(boost_weight)).set("itree", index)
        self._add_node(tree, 0, "s")

    def _add_node(self, parent: Node, node: int, pos: str) -> None:
        made = parent.add("Node", pos=pos, depth=int(self.depth[node]))
        coefficients = self.fisher.get(node)
        made.set("NCoef", 0 if coefficients is None else len(coefficients))
        for i, value in enumerate(coefficients if coefficients is not None else ()):
            made.set(f"fC{i}", number(value))
        made.set("IVar", int(self.var[node])).set("Cut", number(self.cut[node]))
        made.set("cType", int(self.ctype[node])).set("res", number(self.response[node]))
        made.set("rms", number(0.0 if self.rms is None else self.rms[node]))
        made.set("purity", number(self.purity[node])).set("nType", int(self.ntype[node]))
        if self.left[node] >= 0:
            self._add_node(made, int(self.left[node]), "l")
            self._add_node(made, int(self.right[node]), "r")


def _node_rows(element: Any, rows: list[dict[str, Any]], depth: int = 0) -> int:
    """The rows of ``element`` and every node below it, parents before children; its own row."""
    index = len(rows)
    row = {key: element.get(key) for key in element.keys()}
    row["left"] = row["right"] = -1
    rows.append(row)
    for child in element:
        if child.tag != "Node":
            continue
        side = "left" if child.get("pos") == "l" else "right"
        rows[index][side] = _node_rows(child, rows, depth + 1)
    return index


def _column(rows: list[dict[str, Any]], key: str, default: Any, kind: Any) -> Any:
    """One attribute of every node, as ``kind``; ``default`` where a node has it not, or empty."""
    return np.array([kind(row.get(key, default) or default) for row in rows])


def _fisher(rows: list[dict[str, Any]]) -> dict[int, Any]:
    """The coefficients ``fC0``, ``fC1``... of every node that has ``NCoef`` of them."""
    found = {}
    for index, row in enumerate(rows):
        count = int(row.get("NCoef", 0) or 0)
        if count:
            found[index] = np.array([float(row[f"fC{i}"]) for i in range(count)])
    return found


def _purity(rows: list[dict[str, Any]]) -> Any:
    """Each node's purity - or, in TMVA's older files, which have none, ``nS / (nS + nB)``."""
    if "purity" not in rows[0] and "nS" in rows[0]:
        signal, background = _column(rows, "nS", 0, float), _column(rows, "nB", 0, float)
        return signal / (signal + background)
    return _column(rows, "purity", "nan", float)


def _single(values: Any) -> Any:
    """Values as the single-precision numbers TMVA's nodes keep them in, widened back."""
    return np.float32(values).astype(np.float64)


def read_tree(element: Any) -> Tree:
    """``DecisionTree::CreateFromXML``: a tree from its ``<BinaryTree>``."""
    rows: list[dict[str, Any]] = []
    _node_rows(next(child for child in element if child.tag == "Node"), rows)
    return Tree(
        _column(rows, "IVar", -1, int),
        _single(_column(rows, "Cut", 0.0, float)),
        _column(rows, "cType", 1, int),
        np.array([row["left"] for row in rows]),
        np.array([row["right"] for row in rows]),
        _single(_column(rows, "res", -99.0, float)),
        _single(_purity(rows)),
        _column(rows, "nType", 0, int),
        _column(rows, "depth", 0, int),
        _single(_column(rows, "rms", 0.0, float)),
        _fisher(rows),
    )


#: How many events a whole forest is walked with at once.
CHUNK = 2048


@dataclass
class Packed:
    """A forest's trees laid end to end as one array of nodes, to be walked all at once."""

    trees: list[Tree]
    offsets: Any = None

    def __post_init__(self) -> None:
        trees = self.trees
        self.fallback = any(tree.fisher for tree in trees)
        self.offsets = np.cumsum([0] + [len(tree.var) for tree in trees[:-1]])
        self.var = _joined(trees, "var")
        self.cut = _joined(trees, "cut")
        self.goes_right = _joined(trees, "ctype") == 1
        self.left = _shifted(trees, self.offsets, "left")
        self.right = _shifted(trees, self.offsets, "right")
        self.values = {
            what: _joined(trees, what).astype(np.float64)
            for what in ("response", "purity", "ntype")
        }

    def responses(self, values: Any, what: str = "response") -> Any:
        """Every tree's leaf value - ``response``, ``purity`` or ``ntype`` - for every event.

        All the trees are walked at once, a level at a time, so that a forest of
        hundreds of trees costs a few NumPy passes rather than a pass per tree; a
        forest with Fisher-discriminant cuts is walked a tree at a time.
        """
        if self.fallback:
            return np.array([t.respond(values, what == "ntype", what) for t in self.trees])
        found = []
        for start in range(0, len(values), CHUNK):
            block = np.asarray(values[start : start + CHUNK])
            node = np.repeat(self.offsets[:, None], len(block), axis=1)
            column = np.broadcast_to(np.arange(len(block)), node.shape)
            while True:
                inner = self.left[node] >= 0
                if not inner.any():
                    break
                here = node[inner]
                x = block[column[inner], np.maximum(self.var[here], 0)].astype(np.float64)
                right = (x >= self.cut[here]) == self.goes_right[here]
                node[inner] = np.where(right, self.right[here], self.left[here])
            found.append(self.values[what][node])
        return np.concatenate(found, axis=1) if found else np.zeros((len(self.trees), 0))


def _joined(trees: list[Tree], member: str) -> Any:
    """One member of every tree, laid end to end."""
    return np.concatenate([getattr(tree, member) for tree in trees])


def _shifted(trees: list[Tree], offsets: Any, side: str) -> Any:
    """Every tree's children on one side, as rows of the packed forest; ``-1`` for a leaf's."""
    return np.concatenate(
        [
            np.where(getattr(t, side) >= 0, getattr(t, side) + s, -1)
            for t, s in zip(trees, offsets, strict=False)
        ]
    )


def forest_responses(trees: list[Tree], values: Any, what: str = "response") -> Any:
    """:meth:`Packed.responses` of ``trees``, packed for the one call."""
    if not trees:
        return np.zeros((0, len(values)))
    return Packed(trees).responses(values, what)
