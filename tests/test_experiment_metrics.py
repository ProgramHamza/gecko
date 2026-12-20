import pytest

from experiments import run_metrics as rmx
from fake_runs import metrics_record


def records(days=10, **kwargs):
    return [metrics_record(d, **kwargs) for d in range(days + 1)]


def test_window_days_are_the_last_n_days():
    assert rmx.window_days(30, 7) == (24, 30)
    assert rmx.window_days(2, 1) == (2, 2)


def test_window_longer_than_the_run_falls_back_to_all_days_after_day_zero():
    assert rmx.window_days(2, 7) == (1, 2)


def test_flatten_gives_simple_numbers_and_derived_values():
    flat = rmx.flatten_day(metrics_record(5, level=0.75, control=0.25, introduced=4))
    assert flat["fact_accuracy"] == 0.75
    assert flat["facts_known_share"] == pytest.approx(0.75)
    assert flat["fact_minus_control"] == pytest.approx(0.5)
    assert flat["milestone_false_belief"] == 0.25
    assert flat["milestone_conservation"] == 0.0
    assert flat["modules_active"] == 0


def test_flatten_keeps_none_as_none_and_skips_derived_values_it_cannot_make():
    record = metrics_record(1, metacog=None)
    record["control_accuracy"] = None
    record["facts_introduced"] = 0
    flat = rmx.flatten_day(record)
    assert flat["metacog_weights"] is None and flat["when_accuracy"] is None
    assert flat["fact_minus_control"] is None and flat["facts_known_share"] is None


def test_window_mean_uses_only_defined_days_and_counts_them():
    recs = [metrics_record(d, metacog=(0.5 if d % 2 else None)) for d in range(11)]
    row = rmx.run_row(recs, days=10, window=4)          # days 7..10 -> metacog defined on 7 and 9
    assert row["metacog_weights"] == pytest.approx(0.5)
    assert row["metacog_weights_days_defined"] == 2
    assert row["metacog_weights_days_defined_run"] == 5


def test_a_metric_that_is_never_defined_is_none():
    row = rmx.run_row(records(8, metacog=None), days=8, window=3)
    assert row["metacog_weights"] is None
    assert row["metacog_weights_days_defined"] == 0


def test_window_mean_value():
    recs = [metrics_record(d, level=d / 10) for d in range(11)]
    row = rmx.run_row(recs, days=10, window=3)         # days 8, 9, 10
    assert row["fact_accuracy"] == pytest.approx(0.9)
    assert row["fact_accuracy_cloze"] == pytest.approx(1.0)
    assert row["fact_accuracy_qa"] == pytest.approx(0.8)


def test_run_level_summaries():
    recs = [metrics_record(d, modules=(0 if d < 4 else 2), grew=(d in (4, 6))) for d in range(11)]
    row = rmx.run_row(recs, days=10, window=3)
    assert row["growth_active_days"] == 7
    assert row["growth_events"] == 2
    assert row["modules_final"] == 2
    assert row["sleep_loss_before_mean"] == 4.0 and row["sleep_loss_after_mean"] == 2.0   # day 0 has none


def test_milestone_columns_follow_the_data():
    row = rmx.run_row(records(5, milestone=0.5), days=5, window=2)
    assert row["milestone_false_belief"] == 0.5 and row["milestone_conservation"] == 0.0


def test_run_row_needs_the_last_day():
    with pytest.raises(ValueError):
        rmx.run_row(records(5), days=9, window=3)


def test_daily_rows_have_one_row_per_day_with_flat_metrics():
    rows = rmx.daily_rows(records(3), run="r", condition="neutral", replicate=2)
    assert [r["day"] for r in rows] == [0, 1, 2, 3]
    assert rows[1]["run"] == "r" and rows[1]["condition"] == "neutral" and rows[1]["replicate"] == 2
    assert "fact_accuracy" in rows[1] and "sleep_loss_after" in rows[1]
