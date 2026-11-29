"""Synthetic, fully reproducible key streams.

Everything here is driven by an explicit ``seed`` so a given configuration always
produces the same stream on any machine. Real traffic is messier than these models -
see the "Threats to validity" section of the README.
"""

from __future__ import annotations

from random import Random


def zipf_weights(n_keys: int, s: float) -> list[float]:
    """Unnormalised Zipf weights 1 / rank**s for ranks 1..n_keys (rank 1 is hottest)."""
    return [1.0 / (rank**s) for rank in range(1, n_keys + 1)]


def zipf_stream(n_events: int, n_keys: int, s: float, seed: int) -> list[int]:
    """A length-``n_events`` stream of integer keys in [1, n_keys] drawn from a Zipf(s) law.

    Skewed like real popularity distributions: a few hot keys dominate, a long tail is rare.
    """
    rng = Random(seed)
    keys = list(range(1, n_keys + 1))
    return rng.choices(keys, weights=zipf_weights(n_keys, s), k=n_events)


def uniform_stream(n_events: int, n_keys: int, seed: int) -> list[int]:
    """A length-``n_events`` stream of integer keys drawn uniformly from [1, n_keys]."""
    rng = Random(seed)
    return [rng.randint(1, n_keys) for _ in range(n_events)]
