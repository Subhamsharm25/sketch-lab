"""HyperLogLog: distinct-count (cardinality) estimation in tiny, fixed memory.

Each item is hashed to 64 bits. The top ``p`` bits choose one of ``m = 2**p``
registers; the register keeps the largest "rank" seen for it, where the rank is the
position of the left-most 1 in the remaining bits. Long runs of leading zeros are
rare, so the registers encode an order-of-magnitude estimate of how many *distinct*
items were seen - independent of how many times each appeared.

Standard error is ~= ``1.04 / sqrt(m)`` (Flajolet et al., 2007). Memory is ``m`` bytes,
constant no matter how large the true cardinality grows.
"""

from __future__ import annotations

import math

from .hashing import MASK64, hash64, to_bytes

# Bias-correction constant alpha_m for the raw estimator.
_ALPHA = {16: 0.673, 32: 0.697, 64: 0.709}


def _alpha(m: int) -> float:
    return _ALPHA.get(m, 0.7213 / (1.0 + 1.079 / m))


class HyperLogLog:
    """A HyperLogLog estimator with ``2**precision`` one-byte registers."""

    def __init__(self, precision: int = 14, seed: int = 0) -> None:
        if not (4 <= precision <= 18):
            raise ValueError("precision must be between 4 and 18")
        self.p = int(precision)
        self.m = 1 << self.p
        self.seed = int(seed)
        self.registers = bytearray(self.m)
        self._suffix_bits = 64 - self.p

    def add(self, key: object) -> None:
        x = hash64(to_bytes(key), self.seed) & MASK64
        idx = x >> self._suffix_bits
        suffix = x & ((1 << self._suffix_bits) - 1)
        # rank = (leading zeros in the suffix field) + 1.
        rank = self._suffix_bits - suffix.bit_length() + 1
        if rank > self.registers[idx]:
            self.registers[idx] = rank

    def count(self) -> float:
        """Estimated number of distinct items added."""
        m = self.m
        z = 0.0
        zeros = 0
        for r in self.registers:
            z += 2.0 ** (-r)
            if r == 0:
                zeros += 1
        estimate = _alpha(m) * m * m / z
        # Small-range correction (linear counting) when many registers are still empty.
        if estimate <= 2.5 * m and zeros > 0:
            estimate = m * math.log(m / zeros)
        return estimate

    def memory_bytes(self) -> int:
        """One byte per register - the fixed cost we trade against accuracy."""
        return self.m

    @property
    def standard_error(self) -> float:
        """The theoretical relative standard error ``1.04 / sqrt(m)``."""
        return 1.04 / math.sqrt(self.m)
