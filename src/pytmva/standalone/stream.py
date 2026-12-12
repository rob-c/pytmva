"""The ``std::ostream`` a standalone class is written to: text, and numbers at its precision."""

from __future__ import annotations

from typing import Any

__all__ = ["Stream"]


class Stream:
    """What ``MakeClass`` writes, with the precision its numbers are printed at.

    The precision stays as it was last set, as a C++ stream's does: how many digits a number
    has in the file depends on what was written before it.
    """

    def __init__(self) -> None:
        self.precision = 6
        self._parts: list[str] = []

    def number(self, value: Any, precision: int | None = None) -> str:
        """``value`` as the stream prints it, the precision set first when one is given."""
        if precision is not None:
            self.precision = precision
        return format(float(value), f".{self.precision}g")

    def put(self, text: str, **values: Any) -> None:
        """``text``, with each ``@name@`` in it replaced by that value."""
        for name, value in values.items():
            text = text.replace(f"@{name}@", str(value))
        self._parts.append(text)

    def text(self) -> str:
        return "".join(self._parts)
