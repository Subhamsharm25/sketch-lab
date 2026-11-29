"""Deterministic 64-bit hashing used by every sketch.

``blake2b`` gives a stable, well-distributed digest that does not depend on the
interpreter's ``PYTHONHASHSEED`` the way the built-in ``hash`` does, so every run
- and every CI machine - produces identical sketches and therefore identical results.
"""

from __future__ import annotations

from hashlib import blake2b

MASK64 = (1 << 64) - 1


def to_bytes(key: object) -> bytes:
    """Encode an arbitrary hashable key as bytes (ints and strings are the common cases)."""
    if isinstance(key, bytes):
        return key
    if isinstance(key, str):
        return key.encode("utf-8")
    if isinstance(key, int):
        # Signed, variable length - enough to round-trip any Python int uniquely.
        return key.to_bytes((key.bit_length() + 8) // 8, "little", signed=True)
    return str(key).encode("utf-8")


def hash64(data: bytes, seed: int) -> int:
    """A 64-bit digest of ``data`` salted by ``seed`` (an independent hash per seed)."""
    h = blake2b(data, digest_size=8, salt=(seed & MASK64).to_bytes(8, "little"))
    return int.from_bytes(h.digest(), "little")
