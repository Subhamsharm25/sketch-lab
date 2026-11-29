"""sketch-lab: a reproducible accuracy-vs-memory study of streaming sketches.

Two classic probabilistic data structures, each with a known theoretical guarantee
that this package validates empirically against exact baselines:

* ``CountMinSketch`` - frequency / heavy-hitter estimation. Never underestimates;
  error <= eps * N with probability >= 1 - delta, using O(1/eps * ln 1/delta) counters.
* ``HyperLogLog`` - distinct-count (cardinality) estimation with standard error
  ~= 1.04 / sqrt(m) using m one-byte registers.
"""

from .cms import CountMinSketch, dimensions_for
from .exact import ExactCounter, ExactDistinct
from .hll import HyperLogLog

__all__ = [
    "CountMinSketch",
    "dimensions_for",
    "HyperLogLog",
    "ExactCounter",
    "ExactDistinct",
]
