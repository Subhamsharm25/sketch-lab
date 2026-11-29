"""Exact baselines: the ground truth the sketches are measured against.

These store every distinct key, so they are always correct but their memory grows
linearly with the number of distinct keys - exactly the cost the sketches avoid.
The ``memory_bytes`` estimates here are deliberately conservative (a lower bound on a
real hash table), so the sketch-vs-exact comparison never flatters the sketches.
"""

from __future__ import annotations

from collections import Counter


class ExactCounter:
    """Exact frequency table (the baseline for Count-Min Sketch)."""

    def __init__(self) -> None:
        self._c: Counter = Counter()

    def add(self, key: object, count: int = 1) -> None:
        self._c[key] += count

    def estimate(self, key: object) -> int:
        return self._c[key]

    def total(self) -> int:
        return sum(self._c.values())

    def distinct(self) -> int:
        return len(self._c)

    def top_k(self, k: int) -> list[tuple[object, int]]:
        return self._c.most_common(k)

    def items(self):
        return self._c.items()

    def memory_bytes(self) -> int:
        """Lower bound: one 8-byte key slot + one 8-byte count per distinct key."""
        return len(self._c) * 16


class ExactDistinct:
    """Exact distinct-count (the baseline for HyperLogLog)."""

    def __init__(self) -> None:
        self._s: set = set()

    def add(self, key: object) -> None:
        self._s.add(key)

    def count(self) -> int:
        return len(self._s)

    def memory_bytes(self) -> int:
        """Lower bound: 8 bytes per stored key (a real set uses several times this)."""
        return len(self._s) * 8
