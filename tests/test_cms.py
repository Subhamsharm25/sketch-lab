"""Count-Min Sketch: correctness and the no-underestimate / error-bound guarantees."""

from __future__ import annotations

import math
from collections import Counter

from hypothesis import given, settings
from hypothesis import strategies as st

from sketchlab import CountMinSketch, dimensions_for


def test_exact_when_no_collisions_possible():
    # One row, a width far larger than the key space: estimates are exact.
    cms = CountMinSketch(width=10_000, depth=1, seed=1)
    for key in (1, 1, 1, 2, 2, 3):
        cms.add(key)
    assert cms.estimate(1) == 3
    assert cms.estimate(2) == 2
    assert cms.estimate(3) == 1
    assert cms.estimate(999) == 0  # unseen key


def test_total_tracks_sum_of_counts():
    cms = CountMinSketch(width=64, depth=3)
    cms.add("a", 5)
    cms.add("b", 2)
    assert cms.total == 7


def test_add_with_weight_equals_repeated_add():
    a = CountMinSketch(width=128, depth=4, seed=7)
    b = CountMinSketch(width=128, depth=4, seed=7)
    a.add(42, 9)
    for _ in range(9):
        b.add(42)
    assert a.table == b.table
    assert a.estimate(42) == b.estimate(42) == 9


@given(
    keys=st.lists(st.integers(min_value=0, max_value=500), min_size=1, max_size=2000),
    width=st.integers(min_value=8, max_value=256),
    depth=st.integers(min_value=1, max_value=6),
)
@settings(max_examples=150, deadline=None)
def test_never_underestimates(keys, width, depth):
    """The defining property: the estimate is always >= the true frequency."""
    cms = CountMinSketch(width=width, depth=depth, seed=3)
    truth = Counter()
    for k in keys:
        cms.add(k)
        truth[k] += 1
    for key, count in truth.items():
        assert cms.estimate(key) >= count


@given(
    keys=st.lists(st.integers(min_value=0, max_value=2000), min_size=200, max_size=4000),
)
@settings(max_examples=40, deadline=None)
def test_error_bound_holds_for_most_items(keys):
    """With dimensions for (eps, delta), at most a delta fraction may exceed eps*N."""
    eps, delta = 0.05, 0.05
    width, depth = dimensions_for(eps, delta)
    cms = CountMinSketch(width=width, depth=depth, seed=11)
    truth = Counter()
    for k in keys:
        cms.add(k)
        truth[k] += 1
    n = sum(truth.values())
    violations = sum(1 for key, c in truth.items() if cms.estimate(key) - c > eps * n)
    assert violations <= math.ceil(delta * len(truth))


def test_dimensions_for_matches_formulas():
    width, depth = dimensions_for(0.001, 0.01)
    assert width == math.ceil(math.e / 0.001)
    assert depth == math.ceil(math.log(1 / 0.01))


def test_memory_bytes_scales_with_table():
    assert CountMinSketch(width=100, depth=5).memory_bytes() == 100 * 5 * 8
