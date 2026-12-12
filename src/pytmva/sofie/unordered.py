"""``std::unordered_map<std::string, T>`` in the order libc++ walks one.

SOFIE keeps its tensors in unordered maps and writes its code, its weight file and its lists by
walking them, so the order of a model's tensors is the order of LLVM's hash table: a 64-bit
CityHash of each name, buckets that grow to the next prime, and each bucket's newest name first.
ROOT's macOS builds are the ones reproduced; GNU's library walks its own in another order.
"""

from __future__ import annotations

import struct
from collections.abc import Iterator, MutableMapping
from typing import TypeVar

__all__ = ["UnorderedMap", "city_hash", "next_prime"]

T = TypeVar("T")

_MASK = (1 << 64) - 1
#: CityHash's multipliers: primes between 2**63 and 2**64, and its 128-to-64 bit mixer's.
_K0, _K1, _K2, _K3 = (
    0xC3A5C85C97CB3127,
    0xB492B66FBE98F273,
    0x9AE16A3B2F90404F,
    0xC949D7C7509E6557,
)
_MIX = 0x9DDFEA08EB382D69


def _word(data: bytes, at: int) -> int:
    return int(struct.unpack_from("<Q", data, at)[0])


def _rotated(value: int, shift: int) -> int:
    value &= _MASK
    return (value >> shift | value << (64 - shift)) & _MASK


def _shifted(value: int) -> int:
    value &= _MASK
    return value ^ value >> 47


def _mixed(u: int, v: int) -> int:
    """CityHash's ``HashLen16``: two words made one."""
    a = _shifted(((u ^ v) & _MASK) * _MIX)
    return _shifted(((v ^ a) & _MASK) * _MIX) * _MIX & _MASK


def _short(data: bytes) -> int:
    """A name of up to sixteen bytes."""
    size = len(data)
    if size > 8:
        a, b = _word(data, 0), _word(data, size - 8)
        return _mixed(a, _rotated(b + size, size)) ^ b
    if size >= 4:
        a, b = (int(struct.unpack_from("<I", data, at)[0]) for at in (0, size - 4))
        return _mixed(size + (a << 3 & 0xFFFFFFFF), b)
    if size == 0:
        return _K2
    y = data[0] + (data[size >> 1] << 8)
    z = size + (data[size - 1] << 2)
    return _shifted(y * _K2 & _MASK ^ z * _K3 & _MASK) * _K2 & _MASK


def _middling(data: bytes) -> int:
    """A name of seventeen to thirty-two bytes."""
    size = len(data)
    a, b = _word(data, 0) * _K1, _word(data, 8)
    c, d = _word(data, size - 8) * _K2, _word(data, size - 16) * _K0
    return _mixed(
        _rotated(a - b, 43) + _rotated(c, 30) + d & _MASK,
        a + _rotated(b ^ _K3, 20) - c + size & _MASK,
    )


def _half(a: int, z: int, one: int, two: int, last: int) -> tuple[int, int]:
    """One of the two passes a name of thirty-three to sixty-four bytes is given."""
    b, c = _rotated(a + z, 52), _rotated(a, 37)
    a += one
    c += _rotated(a, 7)
    a += two
    return a + z + last, b + _rotated(a, 31) + c


def _longer(data: bytes) -> int:
    """A name of thirty-three to sixty-four bytes."""
    size = len(data)
    a = _word(data, 0) + (size + _word(data, size - 16)) * _K0
    z = _word(data, 24)
    vf, vs = _half(a, z, _word(data, 8), _word(data, 16), 0)
    a = _word(data, 16) + _word(data, size - 32)
    z += _word(data, size - 8)
    wf, ws = _half(a, z, _word(data, size - 24), _word(data, size - 16), 0)
    r = _shifted((vf + ws) * _K2 + (wf + vs) * _K0)
    return _shifted(r * _K0 + vs) * _K2 & _MASK


def _seeded(data: bytes, at: int, a: int, b: int) -> tuple[int, int]:
    """CityHash's ``WeakHashLen32WithSeeds``: thirty-two bytes into two running words."""
    w, x, y, z = struct.unpack_from("<4Q", data, at)
    a += w
    b = _rotated(b + a + z, 21)
    c = a
    a += x + y
    b += _rotated(a, 44)
    return a + z & _MASK, b + c & _MASK


def _block(
    data: bytes, at: int, held: tuple[int, int, int], v: tuple[int, int], w: tuple[int, int]
) -> tuple[int, int, int, tuple[int, int], tuple[int, int]]:
    """What sixty-four more bytes make of the three words and the two pairs that are held."""
    x, y, z = held
    x = _rotated(x + y + v[0] + _word(data, at + 8), 37) * _K1 & _MASK
    y = _rotated(y + v[1] + _word(data, at + 48), 42) * _K1 & _MASK
    x ^= w[1]
    y = y + v[0] + _word(data, at + 40) & _MASK
    z = _rotated(z + w[0], 33) * _K1 & _MASK
    v = _seeded(data, at, v[1] * _K1, x + w[0])
    w = _seeded(data, at + 32, z + w[1], y + _word(data, at + 16))
    return z, y, x, v, w


def _longest(data: bytes) -> int:
    """A name of more than sixty-four bytes: its end first, then in blocks of sixty-four."""
    size = len(data)
    x = _word(data, size - 40)
    y = _word(data, size - 16) + _word(data, size - 56) & _MASK
    z = _mixed(_word(data, size - 48) + size & _MASK, _word(data, size - 24))
    v = _seeded(data, size - 64, size, z)
    w = _seeded(data, size - 32, y + _K1, x)
    x = x * _K1 + _word(data, 0) & _MASK
    for at in range(0, size - 1 & ~63, 64):
        x, y, z, v, w = _block(data, at, (x, y, z), v, w)
    return _mixed(
        _mixed(v[0], w[0]) + _shifted(y) * _K1 + z & _MASK, _mixed(v[1], w[1]) + x & _MASK
    )


def city_hash(name: str) -> int:
    """``std::hash<std::string>`` as libc++ has it on a 64-bit machine."""
    data = name.encode()
    for most, hashed in ((16, _short), (32, _middling), (64, _longer)):
        if len(data) <= most:
            return hashed(data)
    return _longest(data)


def next_prime(least: int) -> int:
    """The smallest prime that is not below ``least``: how many buckets a table grows to."""
    found = max(least, 2)
    while any(found % by == 0 for by in range(2, int(found**0.5) + 1)):
        found += 1
    return found


class UnorderedMap(MutableMapping[str, T]):
    """A ``dict`` of names that is walked as libc++ walks an ``unordered_map`` of them."""

    def __init__(self) -> None:
        self._held: dict[str, T] = {}
        self._order: list[str] = []
        self._hashes: dict[str, int] = {}
        self._buckets = 0

    def _bucket(self, name: str) -> int:
        return self._hashes[name] % self._buckets

    def _first_in(self, order: list[str], bucket: int) -> int | None:
        """Where a bucket's run of names begins, if it has any."""
        runs = (at for at, name in enumerate(order) if self._bucket(name) == bucket)
        return next(runs, None)

    def _grown(self) -> None:
        """Grow to the next prime past twice the buckets, and gather the names again.

        They are walked in the order they were in: a name joins the last one placed if it has
        its bucket, goes before the others of its bucket if there are any, and is last if not.
        """
        self._buckets = next_prime(max(2 * self._buckets + 1, len(self._order) + 1))
        found: list[str] = []
        for name in self._order:
            bucket = self._bucket(name)
            first = self._first_in(found, bucket)
            if first is None or self._bucket(found[-1]) == bucket:
                first = len(found)
            found.insert(first, name)
        self._order = found

    def __setitem__(self, name: str, value: T) -> None:
        if name not in self._held:
            self._hashes[name] = city_hash(name)
            if len(self._held) + 1 > self._buckets:
                self._grown()
            self._order.insert(self._first_in(self._order, self._bucket(name)) or 0, name)
        self._held[name] = value

    def __getitem__(self, name: str) -> T:
        return self._held[name]

    def __delitem__(self, name: str) -> None:
        del self._held[name], self._hashes[name]
        self._order.remove(name)

    def __iter__(self) -> Iterator[str]:
        return iter(list(self._order))

    def __len__(self) -> int:
        return len(self._held)

    def copied(self) -> UnorderedMap[T]:
        """A C++ copy: as many buckets, filled in the order this is walked, so walked in another."""
        found: UnorderedMap[T] = UnorderedMap()
        found._buckets = self._buckets
        for name in self:
            found[name] = self[name]
        return found
