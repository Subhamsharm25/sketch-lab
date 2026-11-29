"""HyperLogLog: register mechanics and cardinality accuracy."""

from __future__ import annotations

import statistics

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from sketchlab import HyperLogLog


def test_empty_counts_zero():
    assert HyperLogLog(precision=12).count() == 0.0


def test_precision_bounds_are_enforced():
    with pytest.raises(ValueError):
        HyperLogLog(precision=3)
    with pytest.raises(ValueError):
        HyperLogLog(precision=19)


def test_registers_and_memory():
    hll = HyperLogLog(precision=10)
    assert hll.m == 1024
    assert len(hll.registers) == 1024
    assert hll.memory_bytes() == 1024


def test_idempotent_on_repeats():
    """Cardinality counts distinct items, so re-adding the same keys changes nothing."""
    a = HyperLogLog(precision=12, seed=0)
    b = HyperLogLog(precision=12, seed=0)
    for k in range(5000):
        a.add(k)
    for k in range(5000):
        for _ in range(4):
            b.add(k)
    assert a.registers == b.registers
    assert a.count() == b.count()


def test_small_cardinality_is_close():
    hll = HyperLogLog(precision=14, seed=1)
    for k in range(1000):
        hll.add(f"item-{k}")
    assert abs(hll.count() - 1000) / 1000 < 0.05


@given(p=st.integers(min_value=8, max_value=14), n=st.integers(min_value=2000, max_value=20000))
@settings(max_examples=25, deadline=None)
def test_relative_error_within_a_few_standard_errors(p, n):
    """A single estimate should land within a generous multiple of 1.04/sqrt(m)."""
    hll = HyperLogLog(precision=p, seed=5)
    for k in range(n):
        hll.add(k)
    rel_err = abs(hll.count() - n) / n
    # Allow 6x the standard error: single-trial, so this must be very unlikely to flake.
    assert rel_err <= 6 * hll.standard_error + 0.01


def test_accuracy_improves_with_precision():
    """More registers -> smaller error, averaged over independent trials."""

    def mean_error(p: int) -> float:
        errs = []
        for seed in range(12):
            hll = HyperLogLog(precision=p, seed=seed)
            for k in range(20_000):
                hll.add(k)
            errs.append(abs(hll.count() - 20_000) / 20_000)
        return statistics.fmean(errs)

    assert mean_error(14) < mean_error(6)
