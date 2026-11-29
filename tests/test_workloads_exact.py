"""Workload generators and the exact baselines."""

from __future__ import annotations

from collections import Counter

from sketchlab.exact import ExactCounter, ExactDistinct
from sketchlab.workloads import uniform_stream, zipf_stream


def test_streams_are_deterministic_per_seed():
    assert zipf_stream(5000, 500, 1.1, seed=4) == zipf_stream(5000, 500, 1.1, seed=4)
    assert uniform_stream(5000, 500, seed=4) == uniform_stream(5000, 500, seed=4)
    assert zipf_stream(5000, 500, 1.1, seed=4) != zipf_stream(5000, 500, 1.1, seed=5)


def test_stream_shape_and_range():
    s = zipf_stream(3000, 200, 1.2, seed=1)
    assert len(s) == 3000
    assert all(1 <= k <= 200 for k in s)


def test_zipf_is_skewed_more_than_uniform():
    z = Counter(zipf_stream(40_000, 1000, 1.3, seed=2))
    u = Counter(uniform_stream(40_000, 1000, seed=2))
    # The hottest Zipf key takes a far larger share than the hottest uniform key.
    assert z.most_common(1)[0][1] > 5 * u.most_common(1)[0][1]


def test_exact_counter():
    c = ExactCounter()
    for k in [1, 1, 2, 1, 3, 3]:
        c.add(k)
    assert c.estimate(1) == 3
    assert c.total() == 6
    assert c.distinct() == 3
    assert c.top_k(1) == [(1, 3)]
    assert c.memory_bytes() == 3 * 16


def test_exact_distinct():
    d = ExactDistinct()
    for k in [1, 1, 2, 3, 3, 3]:
        d.add(k)
    assert d.count() == 3
    assert d.memory_bytes() == 3 * 8
