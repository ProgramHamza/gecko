"""Small, dependency-free statistics for comparing conditions over paired replicates.

Intervals are percentile bootstrap intervals over replicates. The paired test is a sign-flip permutation test
on the replicate differences (exact when there are at most EXACT_MAX_N of them, otherwise Monte Carlo).
Every random draw comes from a generator seeded with a fixed value, so the same data always give the same output.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Mapping, Sequence

BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261220
CONFIDENCE = 0.95
EXACT_MAX_N = 16
TOLERANCE = 1e-12


@dataclass(frozen=True)
class Estimate:
    """A mean over replicates with a bootstrap interval (None when fewer than two replicates)."""
    n: int
    mean: float | None
    lo: float | None
    hi: float | None


@dataclass(frozen=True)
class PairedSummary:
    """Mean paired difference with its bootstrap interval and sign-flip p-value."""
    n: int
    mean: float | None
    lo: float | None
    hi: float | None
    p: float | None


def mean(values: Sequence[float]) -> float:
    return math.fsum(values) / len(values)


def percentile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile of an already sorted sequence, q in [0, 1]."""
    position = q * (len(sorted_values) - 1)
    below = math.floor(position)
    above = math.ceil(position)
    if below == above:
        return sorted_values[below]
    weight = position - below
    return sorted_values[below] * (1 - weight) + sorted_values[above] * weight


def bootstrap_ci(values: Sequence[float], resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED,
                 level: float = CONFIDENCE) -> tuple[float, float]:
    """Percentile bootstrap interval of the mean."""
    rng = random.Random(seed)
    n = len(values)
    means = sorted(math.fsum(rng.choices(values, k=n)) / n for _ in range(resamples))
    tail = (1 - level) / 2
    return percentile(means, tail), percentile(means, 1 - tail)


def estimate(values: Sequence[float], resamples: int = BOOTSTRAP_RESAMPLES,
             seed: int = BOOTSTRAP_SEED) -> Estimate:
    values = [float(v) for v in values]
    if not values:
        return Estimate(0, None, None, None)
    centre = mean(values)
    if len(values) < 2:
        return Estimate(1, centre, None, None)
    lo, hi = bootstrap_ci(values, resamples, seed)
    return Estimate(len(values), centre, min(lo, centre), max(hi, centre))


def paired_differences(first: Mapping[int, float], second: Mapping[int, float]) -> dict[int, float]:
    """first - second for the replicates present in both."""
    return {k: first[k] - second[k] for k in sorted(set(first) & set(second))}


def _all_sign_sums(diffs: Sequence[float]) -> list[float]:
    sums = [0.0]
    for d in diffs:
        sums = [s + d for s in sums] + [s - d for s in sums]
    return sums


def sign_flip_p(diffs: Sequence[float], resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED) -> float:
    """Two-sided p-value for 'the mean difference is zero' by randomly flipping the sign of each difference."""
    if not diffs:
        return math.nan
    observed = abs(math.fsum(diffs))
    if len(diffs) <= EXACT_MAX_N:
        sums = _all_sign_sums(diffs)
        return sum(1 for s in sums if abs(s) >= observed - TOLERANCE) / len(sums)
    rng = random.Random(seed)
    hits = sum(1 for _ in range(resamples)
               if abs(math.fsum(d if rng.random() < 0.5 else -d for d in diffs)) >= observed - TOLERANCE)
    return (hits + 1) / (resamples + 1)


def paired_summary(first: Mapping[int, float], second: Mapping[int, float],
                   resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED) -> PairedSummary:
    diffs = list(paired_differences(first, second).values())
    if not diffs:
        return PairedSummary(0, None, None, None, None)
    est = estimate(diffs, resamples, seed)
    return PairedSummary(est.n, est.mean, est.lo, est.hi, sign_flip_p(diffs, resamples, seed))
