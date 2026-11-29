"""Count-Min Sketch: frequency estimation in sub-linear memory.

A ``depth x width`` table of counters. Each item is hashed into one cell per row and
those cells are incremented; the estimate for an item is the *minimum* of its cells,
because every collision can only push a counter up. Hence the sketch **never
underestimates** a true frequency.

Guarantee (Cormode & Muthukrishnan, 2005): with ``width = ceil(e / eps)`` and
``depth = ceil(ln(1 / delta))`` the estimate overshoots the true count by at most
``eps * N`` (N = sum of all counts) with probability at least ``1 - delta``.
"""

from __future__ import annotations

import math

from .hashing import hash64, to_bytes


class CountMinSketch:
    """A Count-Min Sketch with ``depth`` rows of ``width`` counters each."""

    def __init__(self, width: int, depth: int, seed: int = 0) -> None:
        if width < 1 or depth < 1:
            raise ValueError("width and depth must be >= 1")
        self.width = int(width)
        self.depth = int(depth)
        self.seed = int(seed)
        self.table: list[list[int]] = [[0] * self.width for _ in range(self.depth)]
        self.total = 0  # N: the sum of every count added

    def _cells(self, data: bytes):
        for row in range(self.depth):
            yield row, hash64(data, self.seed * 1_000_003 + row) % self.width

    def add(self, key: object, count: int = 1) -> None:
        """Add ``count`` occurrences of ``key`` (count may be any positive integer)."""
        if count < 0:
            raise ValueError("Count-Min Sketch counts must be non-negative")
        data = to_bytes(key)
        for row, col in self._cells(data):
            self.table[row][col] += count
        self.total += count

    def estimate(self, key: object) -> int:
        """Estimated frequency of ``key``: the minimum counter across rows (never below the truth)."""
        data = to_bytes(key)
        return min(self.table[row][col] for row, col in self._cells(data))

    def memory_bytes(self) -> int:
        """Table size assuming 64-bit counters - the metric we trade against accuracy."""
        return self.width * self.depth * 8

    @property
    def eps(self) -> float:
        """The additive error term ``eps`` implied by this width (error bound is ``eps * N``)."""
        return math.e / self.width

    @property
    def delta(self) -> float:
        """The failure probability ``delta`` implied by this depth."""
        return math.exp(-self.depth)


def dimensions_for(eps: float, delta: float) -> tuple[int, int]:
    """Width and depth that guarantee error <= eps*N with probability >= 1-delta."""
    if not (0 < eps < 1) or not (0 < delta < 1):
        raise ValueError("eps and delta must lie in (0, 1)")
    width = math.ceil(math.e / eps)
    depth = math.ceil(math.log(1.0 / delta))
    return width, depth
