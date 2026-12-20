import math

import pytest

from experiments import stats


def test_mean_estimate_reports_n_and_interval():
    est = stats.estimate([0.2, 0.4, 0.6, 0.8])
    assert est.n == 4
    assert est.mean == pytest.approx(0.5)
    assert est.lo <= est.mean <= est.hi
    assert 0.2 <= est.lo and est.hi <= 0.8


def test_bootstrap_is_reproducible_with_the_fixed_seed():
    values = [0.1, 0.5, 0.3, 0.9, 0.2, 0.4, 0.8, 0.6]
    assert stats.estimate(values) == stats.estimate(values)
    assert stats.bootstrap_ci(values, seed=1) == stats.bootstrap_ci(values, seed=1)
    assert stats.bootstrap_ci(values, resamples=50, seed=1) != stats.bootstrap_ci(values, resamples=50, seed=2)


def test_interval_needs_two_values():
    single = stats.estimate([0.7])
    assert (single.n, single.mean, single.lo, single.hi) == (1, 0.7, None, None)
    empty = stats.estimate([])
    assert empty.n == 0 and empty.mean is None


def test_constant_values_give_a_degenerate_interval():
    est = stats.estimate([0.5] * 6)
    assert (est.lo, est.hi) == (0.5, 0.5)


def test_percentile_interpolates():
    assert stats.percentile([1.0, 2.0, 3.0, 4.0], 0.5) == pytest.approx(2.5)
    assert stats.percentile([1.0, 2.0, 3.0, 4.0], 0.0) == 1.0
    assert stats.percentile([1.0, 2.0, 3.0, 4.0], 1.0) == 4.0


def test_paired_differences_use_only_shared_replicates():
    first = {0: 0.5, 1: 0.7, 2: 0.9}
    second = {1: 0.4, 2: 0.9, 3: 0.1}
    assert stats.paired_differences(first, second) == {1: pytest.approx(0.3), 2: 0.0}


def test_sign_flip_exact_p_for_all_positive_differences():
    p = stats.sign_flip_p([0.1] * 8)
    assert p == pytest.approx(2 / 256)


def test_sign_flip_p_is_one_when_nothing_differs():
    assert stats.sign_flip_p([0.0, 0.0, 0.0]) == 1.0


def test_sign_flip_p_is_large_for_balanced_differences():
    assert stats.sign_flip_p([0.1, -0.1, 0.2, -0.2]) == 1.0


def test_sign_flip_monte_carlo_matches_exact_roughly_and_is_seeded():
    diffs = [0.05 * (i + 1) for i in range(20)]
    first = stats.sign_flip_p(diffs, seed=3)
    assert first == stats.sign_flip_p(diffs, seed=3)
    assert 0.0 < first < 0.001


def test_sign_flip_p_empty_is_nan():
    assert math.isnan(stats.sign_flip_p([]))


def test_paired_summary_of_identical_conditions_contains_zero():
    same = {k: 0.1 * k for k in range(8)}
    summary = stats.paired_summary(same, dict(same))
    assert summary.n == 8
    assert summary.mean == 0.0
    assert summary.lo <= 0.0 <= summary.hi
    assert summary.p == 1.0


def test_paired_summary_detects_a_constant_shift():
    base = {k: 0.1 * k for k in range(8)}
    shifted = {k: v + 0.2 for k, v in base.items()}
    summary = stats.paired_summary(shifted, base)
    assert summary.mean == pytest.approx(0.2)
    assert summary.lo > 0.0
    assert summary.p == pytest.approx(2 / 256)


def test_paired_summary_with_no_overlap():
    summary = stats.paired_summary({0: 1.0}, {1: 2.0})
    assert summary.n == 0 and summary.mean is None and summary.p is None
