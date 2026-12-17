"""95% confidence intervals that respect crashes: drivers in one crash are not independent."""

from collections.abc import Callable

import numpy as np

REPEATS = 1000


def crash_mean(values: np.ndarray, crashes: np.ndarray, repeats: int = REPEATS) -> dict[str, float]:
    """The mean over drivers. Same idea as `crash_bootstrap`, but only needs totals per crash."""
    rng = np.random.default_rng(0)
    _, crash = np.unique(crashes, return_inverse=True)
    size = np.bincount(crash)
    total = np.bincount(crash, weights=values)
    draws = []
    for _ in range(repeats):
        picked = rng.integers(0, len(size), len(size))
        draws.append(total[picked].sum() / size[picked].sum())
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"estimate": float(values.mean()), "low": float(low), "high": float(high)}


def crash_bootstrap(
    statistic: Callable[[np.ndarray], float], crashes: np.ndarray, repeats: int = REPEATS
) -> dict[str, float]:
    """Estimate a statistic of driver positions, with an interval from resampling whole crashes."""
    rng = np.random.default_rng(0)
    _, crash = np.unique(crashes, return_inverse=True)
    by_crash = np.argsort(crash, kind="stable")
    size = np.bincount(crash)
    start = np.cumsum(size) - size
    draws = []
    for _ in range(repeats):
        picked = rng.integers(0, len(size), len(size))
        count = size[picked]
        offset = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
        value = statistic(by_crash[np.repeat(start[picked], count) + offset])
        draws.append(value)
    low, high = np.nanpercentile(draws, [2.5, 97.5])
    return {
        "estimate": float(statistic(np.arange(len(crashes)))),
        "low": float(low),
        "high": float(high),
    }
