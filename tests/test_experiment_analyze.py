import csv
import json

import pytest

from experiments import analyze, stats
from fake_runs import write_run

CONDS = ("developmental", "neutral", "none")


def build_experiment(runs_dir, exp="e", days=10, replicates=4, levels=None, **kwargs):
    levels = levels or {"developmental": 0.8, "neutral": 0.5, "none": 0.4}
    for k in range(replicates):
        for cond in CONDS:
            write_run(runs_dir, f"{exp}-{cond}-s{k}", days, level=levels[cond] + 0.01 * k, **kwargs)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


# ---- discovery ------------------------------------------------------------------------------------

def test_unfinished_and_foreign_runs_are_skipped_with_reasons(tmp_path):
    runs = tmp_path / "runs"
    build_experiment(runs, replicates=2)
    write_run(runs, "e-neutral-s2", 10).joinpath("state.json").write_text(json.dumps({"day": 6}))
    (runs / "e-none-s3").mkdir()
    write_run(runs, "other-neutral-s0", 10)
    write_run(runs, "e2-neutral-s0", 10)
    write_run(runs, "e-neutral-s9-copy", 10)
    found = analyze.discover_runs(runs, "e", 10)
    assert len(found.used) == 6
    skipped = dict(found.skipped)
    assert "reached day 6 of 10" in skipped["e-neutral-s2"]
    assert "not started" in skipped["e-none-s3"]
    assert set(skipped) == {"e-neutral-s2", "e-none-s3"}


def test_a_run_whose_state_is_ahead_of_its_metrics_is_skipped(tmp_path):
    runs = tmp_path / "runs"
    write_run(runs, "e-none-s0", 5).joinpath("state.json").write_text(json.dumps({"day": 10}))
    found = analyze.discover_runs(runs, "e", 10)
    assert found.used == [] and "no record for day 10" in found.skipped[0][1]


def test_corrupt_state_is_skipped_not_fatal(tmp_path):
    runs = tmp_path / "runs"
    write_run(runs, "e-none-s0", 10).joinpath("state.json").write_text("{oops")
    assert "unreadable state" in analyze.discover_runs(runs, "e", 10).skipped[0][1]


def test_missing_runs_folder_gives_empty_discovery(tmp_path):
    found = analyze.discover_runs(tmp_path / "nothing", "e", 10)
    assert found.used == [] and found.skipped == []


def test_runs_are_ordered_by_replicate_then_condition(tmp_path):
    runs = tmp_path / "runs"
    build_experiment(runs, replicates=2)
    names = [r.name for r in analyze.discover_runs(runs, "e", 10).used]
    assert names[:3] == ["e-developmental-s0", "e-neutral-s0", "e-none-s0"]


# ---- statistics over runs -------------------------------------------------------------------------

def test_condition_means_and_paired_differences(tmp_path):
    runs = tmp_path / "runs"
    build_experiment(runs, replicates=4)
    result = analyze.analyse("e", runs, 10, 3, resamples=500)
    dev = result.estimates["fact_accuracy"]["developmental"]
    assert dev.n == 4 and dev.mean == pytest.approx(0.815)
    diff = result.paired[("developmental", "neutral")]["fact_accuracy"]
    assert diff.n == 4 and diff.mean == pytest.approx(0.3)
    assert diff.lo == pytest.approx(0.3) and diff.hi == pytest.approx(0.3)      # constant paired difference
    assert diff.p == pytest.approx(2 / 16)
    none_diff = result.paired[("developmental", "none")]["fact_accuracy"]
    assert none_diff.mean == pytest.approx(0.4)


def test_identical_conditions_give_an_interval_containing_zero(tmp_path):
    runs = tmp_path / "runs"
    for k in range(6):
        for cond in CONDS:
            write_run(runs, f"e-{cond}-s{k}", 10, level=0.4 + 0.05 * k)
    result = analyze.analyse("e", runs, 10, 3, resamples=500)
    for pair in analyze.PAIRS:
        for metric, summary in result.paired[pair].items():
            assert summary.lo <= 0.0 <= summary.hi, metric
            assert summary.mean == pytest.approx(0.0, abs=1e-12)
            assert summary.p == 1.0


def test_pairing_uses_only_replicates_present_in_both_conditions(tmp_path):
    runs = tmp_path / "runs"
    build_experiment(runs, replicates=4)
    write_run(runs, "e-neutral-s3", 10).joinpath("state.json").write_text(json.dumps({"day": 4}))
    result = analyze.analyse("e", runs, 10, 3, resamples=200)
    assert result.estimates["fact_accuracy"]["neutral"].n == 3
    assert result.paired[("developmental", "neutral")]["fact_accuracy"].n == 3
    assert result.paired[("developmental", "none")]["fact_accuracy"].n == 4
    assert result.skipped[0][0] == "e-neutral-s3"


def test_undefined_metric_days_are_not_counted_as_zero(tmp_path):
    runs = tmp_path / "runs"
    build_experiment(runs, replicates=3, metacog=lambda d: 0.9 if d % 2 == 0 else None)
    result = analyze.analyse("e", runs, 10, 4, resamples=200)       # days 7-10: defined on 8 and 10
    assert result.estimates["metacog_weights"]["neutral"].mean == pytest.approx(0.9)
    assert result.rows[0]["metacog_weights_days_defined"] == 2


def test_results_are_reproducible(tmp_path):
    runs = tmp_path / "runs"
    build_experiment(runs, replicates=5)
    first = analyze.render_summary(analyze.analyse("e", runs, 10, 3, resamples=300))
    second = analyze.render_summary(analyze.analyse("e", runs, 10, 3, resamples=300))
    assert first == second


def test_curves_average_replicates_per_day(tmp_path):
    runs = tmp_path / "runs"
    build_experiment(runs, replicates=2, levels={"developmental": 0.6, "neutral": 0.4, "none": 0.2})
    curves = analyze.analyse("e", runs, 10, 3, resamples=100).curves
    point = next(c for c in curves if c["condition"] == "neutral" and c["day"] == 4 and c["metric"] == "fact_accuracy")
    assert point["n"] == 2 and point["mean"] == pytest.approx(0.405)
    assert any(c["metric"] == "milestone_false_belief" for c in curves)


# ---- outputs --------------------------------------------------------------------------------------

def test_main_writes_the_result_files(tmp_path, capsys):
    runs = tmp_path / "runs"
    build_experiment(runs, replicates=3)
    write_run(runs, "e-none-s5", 10).joinpath("state.json").write_text(json.dumps({"day": 3}))
    code = analyze.main(["e", "--root", str(tmp_path), "--days", "10", "--window", "3", "--resamples", "200"])
    assert code == 0
    out = tmp_path / "experiments" / "results" / "e"
    for name in ("per_run.csv", "daily.csv", "curves.csv", "summary.md", "analysis_params.json"):
        assert (out / name).exists(), name
    printed = capsys.readouterr().out
    assert "9 finished run(s) analysed, 1 skipped" in printed and "e-none-s5" in printed
    per_run = read_csv(out / "per_run.csv")
    assert len(per_run) == 9
    assert {"run", "condition", "replicate", "fact_accuracy", "control_accuracy", "facts_known",
            "milestone_false_belief", "metacog_weights", "metacog_weights_days_defined", "growth_active_days",
            "sleep_loss_after_mean"} <= set(per_run[0])
    assert len(read_csv(out / "daily.csv")) == 9 * 11
    params = json.loads((out / "analysis_params.json").read_text())
    assert params["bootstrap_seed"] == stats.BOOTSTRAP_SEED and params["runs_skipped"][0]["run"] == "e-none-s5"


def test_summary_text_has_tables_caution_and_no_markup_boxes(tmp_path):
    runs = tmp_path / "runs"
    build_experiment(runs, replicates=3)
    text = analyze.render_summary(analyze.analyse("e", runs, 10, 3, resamples=200))
    assert "not evidence that a result holds in general" in text
    assert "not corrected for the many metrics" in text
    assert "3 replicate(s)" in text
    assert "### developmental minus neutral" in text and "### developmental minus none" in text
    assert "days 8 to 10 of 10" in text
    assert "<div" not in text and ":::" not in text and "> [!" not in text


def test_summary_notes_a_window_longer_than_the_run(tmp_path):
    runs = tmp_path / "runs"
    for cond in CONDS[:2]:
        write_run(runs, f"x-{cond}-s0", 2)
    result = analyze.analyse("x", runs, 2, 7, resamples=100)
    text = analyze.render_summary(result)
    assert "does not fit a run of 2 days" in text
    assert result.rows[0]["window_first"] == 1


def test_one_replicate_has_no_interval_and_says_so(tmp_path):
    runs = tmp_path / "runs"
    for cond in CONDS[:2]:
        write_run(runs, f"x-{cond}-s0", 2)
    text = analyze.render_summary(analyze.analyse("x", runs, 2, 1, resamples=100))
    assert "[n/a] (n=1)" in text


def test_csv_leaves_undefined_values_empty(tmp_path):
    runs = tmp_path / "runs"
    build_experiment(runs, replicates=2, metacog=None)
    analyze.main(["e", "--root", str(tmp_path), "--days", "10", "--window", "3", "--resamples", "50"])
    per_run = read_csv(tmp_path / "experiments" / "results" / "e" / "per_run.csv")
    assert per_run[0]["metacog_weights"] == ""
    assert per_run[0]["metacog_weights_days_defined"] == "0"


def test_main_without_finished_runs_returns_one(tmp_path, capsys):
    (tmp_path / "runs").mkdir()
    assert analyze.main(["e", "--root", str(tmp_path)]) == 1
    assert "0 finished" in capsys.readouterr().out
    assert "none" in (tmp_path / "experiments" / "results" / "e" / "summary.md").read_text()


def test_main_reads_days_and_runs_dir_from_the_matrix_record(tmp_path):
    runs = tmp_path / "elsewhere"
    build_experiment(runs, replicates=2, days=4)
    record_dir = tmp_path / "experiments" / "results" / "e"
    record_dir.mkdir(parents=True)
    (record_dir / "matrix.json").write_text(json.dumps({"days": 4, "runs_dir": str(runs)}))
    assert analyze.main(["e", "--root", str(tmp_path), "--window", "2", "--resamples", "50"]) == 0
    assert len(read_csv(record_dir / "per_run.csv")) == 6


def test_main_rejects_a_bad_window(tmp_path, capsys):
    assert analyze.main(["e", "--root", str(tmp_path), "--window", "0"]) == 2
