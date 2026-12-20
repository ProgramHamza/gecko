"""Analyse a finished comparison: per-run numbers, curves, intervals and paired differences.

    python -m experiments.analyze exp1                 # reads runs/exp1-<condition>-s<k>/, writes experiments/results/exp1/
    python -m experiments.analyze exp1 --window 7 --days 30

Only runs that reached the last day are used; the others are listed as skipped. Per condition the mean over
replicates comes with a 95 % percentile bootstrap interval; the paired differences (developmental minus neutral,
developmental minus none) use the replicates present in both conditions, with the same kind of interval and a
sign-flip permutation p-value.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from devlm.run_files import read_json, read_jsonl
from experiments import run_metrics, stats
from experiments.run_matrix import CONDITIONS

PAIRS = (("developmental", "neutral"), ("developmental", "none"))
CURVE_METRICS = ("fact_accuracy", "fact_accuracy_cloze", "fact_accuracy_qa", "control_accuracy", "facts_known",
                 "facts_known_share", "fact_minus_control", "controls_known", "metacog_weights", "metacog_log",
                 "when_accuracy", "modules_active", "sleep_loss_before", "sleep_loss_after", "mean_surprise")
DEFAULT_DAYS = 30
DEFAULT_WINDOW = 7
GROUP_ORDER = ("Facts and controls", "Milestones", "Metacognition", "Growth and sleep (whole run)")
CAUTION = (
    "{n} replicate(s) of one small world family are not evidence that a result holds in general. The p-values "
    "are not corrected for the many metrics shown, so a few small p-values are expected by chance alone. "
    "The control accuracy (creatures that never arrive) is the chance-level reference for the fact accuracies."
)


@dataclass(frozen=True)
class RunData:
    name: str
    condition: str
    replicate: int
    records: list[dict]


@dataclass(frozen=True)
class Discovery:
    used: list[RunData]
    skipped: list[tuple[str, str]]


@dataclass(frozen=True)
class Analysis:
    exp: str
    days: int
    window: int
    rows: list[dict]
    daily: list[dict]
    curves: list[dict]
    estimates: dict[str, dict[str, stats.Estimate]]
    paired: dict[tuple[str, str], dict[str, stats.PairedSummary]]
    skipped: list[tuple[str, str]]
    resamples: int


# ---- reading runs ---------------------------------------------------------------------------------

def _run_pattern(exp: str, conditions: Sequence[str]) -> re.Pattern:
    return re.compile(rf"^{re.escape(exp)}-({'|'.join(map(re.escape, conditions))})-s(\d+)$")


def _check_finished(run_dir: Path, days: int) -> tuple[list[dict] | None, str]:
    try:
        reached = int(read_json(run_dir / "state.json")["day"])
    except FileNotFoundError:
        return None, "not started (no state file)"
    except (ValueError, KeyError, TypeError) as exc:
        return None, f"unreadable state file: {exc}"
    if reached < days:
        return None, f"unfinished: reached day {reached} of {days}"
    try:
        records = read_jsonl(run_dir / "metrics.jsonl")
    except ValueError as exc:
        return None, f"unreadable metrics: {exc}"
    if not any(int(r.get("day", -1)) == days for r in records):
        return None, f"metrics.jsonl has no record for day {days}"
    return records, ""


def discover_runs(runs_dir: Path, exp: str, days: int, conditions: Sequence[str] = CONDITIONS) -> Discovery:
    pattern = _run_pattern(exp, conditions)
    used, skipped = [], []
    entries = sorted((p for p in Path(runs_dir).iterdir() if p.is_dir()), key=lambda p: p.name) \
        if Path(runs_dir).exists() else []
    for entry in entries:
        match = pattern.match(entry.name)
        if not match:
            continue
        records, reason = _check_finished(entry, days)
        if records is None:
            skipped.append((entry.name, reason))
        else:
            used.append(RunData(entry.name, match.group(1), int(match.group(2)), records))
    order = {c: i for i, c in enumerate(conditions)}
    used.sort(key=lambda r: (r.replicate, order[r.condition]))
    return Discovery(used, skipped)


# ---- numbers --------------------------------------------------------------------------------------

def _by_condition(rows: Sequence[Mapping[str, Any]], metric: str) -> dict[str, dict[int, float]]:
    found: dict[str, dict[int, float]] = {}
    for row in rows:
        if row.get(metric) is not None:
            found.setdefault(row["condition"], {})[int(row["replicate"])] = float(row[metric])
    return found


def build_curves(daily: Sequence[Mapping[str, Any]]) -> list[dict]:
    """Mean over replicates per condition, day and metric (only replicates with a defined value count)."""
    names = [m for m in CURVE_METRICS] + sorted({k for r in daily for k in r if k.startswith("milestone_")})
    groups: dict[tuple[str, int, str], list[float]] = {}
    for row in daily:
        for name in names:
            if row.get(name) is not None:
                groups.setdefault((row["condition"], row["day"], name), []).append(float(row[name]))
    return [{"condition": c, "day": d, "metric": m, "n": len(v), "mean": stats.mean(v)}
            for (c, d, m), v in sorted(groups.items(), key=lambda kv: (kv[0][2], kv[0][0], kv[0][1]))]


def analyse(exp: str, runs_dir: Path, days: int, window: int,
            resamples: int = stats.BOOTSTRAP_RESAMPLES) -> Analysis:
    found = discover_runs(runs_dir, exp, days)
    rows, daily = [], []
    for run in found.used:
        rows.append({"run": run.name, "condition": run.condition, "replicate": run.replicate,
                     **run_metrics.run_row(run.records, days, window)})
        daily += run_metrics.daily_rows(run.records, run.name, run.condition, run.replicate)
    metrics = run_metrics.comparison_metrics(rows[0]) if rows else []
    estimates: dict[str, dict[str, stats.Estimate]] = {}
    paired: dict[tuple[str, str], dict[str, stats.PairedSummary]] = {pair: {} for pair in PAIRS}
    for metric in metrics:
        values = _by_condition(rows, metric)
        estimates[metric] = {c: stats.estimate(list(v.values()), resamples) for c, v in values.items()}
        for first, second in PAIRS:
            if first in values and second in values:
                paired[(first, second)][metric] = stats.paired_summary(values[first], values[second], resamples)
    return Analysis(exp, days, window, rows, daily, build_curves(daily), estimates, paired, found.skipped, resamples)


# ---- writing --------------------------------------------------------------------------------------

def _cell(value: Any) -> Any:
    if value is None:
        return ""
    return round(value, 6) if isinstance(value, float) else value


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], leading: Sequence[str] = ()) -> None:
    columns = list(leading)
    for row in rows:
        columns += [k for k in row if k not in columns]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for row in rows:
            writer.writerow([_cell(row.get(c)) for c in columns])


def _num(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _estimate_text(est: stats.Estimate | None) -> str:
    if est is None or est.n == 0:
        return "n/a"
    interval = "[n/a]" if est.lo is None else f"[{_num(est.lo)}, {_num(est.hi)}]"
    return f"{_num(est.mean)} {interval} (n={est.n})"


def _paired_row(metric: str, summary: stats.PairedSummary) -> str:
    interval = "n/a" if summary.lo is None else f"[{_num(summary.lo)}, {_num(summary.hi)}]"
    p = "n/a" if summary.p is None else _num(summary.p, 4)
    return f"| {metric} | {summary.n} | {_num(summary.mean)} | {interval} | {p} |"


def _grouped(metrics: Sequence[str]) -> list[tuple[str, list[str]]]:
    groups = {g: [m for m in metrics if run_metrics.metric_group(m) == g] for g in GROUP_ORDER}
    return [(g, names) for g, names in groups.items() if names]


def render_summary(analysis: Analysis) -> str:
    first, last = ((analysis.rows[0]["window_first"], analysis.rows[0]["window_last"]) if analysis.rows
                   else run_metrics.window_days(analysis.days, analysis.window))
    conditions = [c for c in CONDITIONS if any(r["condition"] == c for r in analysis.rows)]
    lines = [f"# Experiment {analysis.exp}: summary", "",
             f"Runs used: {len(analysis.rows)} finished runs ("
             + ", ".join(f"{c}: {sum(1 for r in analysis.rows if r['condition'] == c)}" for c in conditions) + ").",
             f"Averaging window: days {first} to {last} of {analysis.days}."]
    if analysis.window > analysis.days:
        lines.append(f"Note: the requested window of {analysis.window} days does not fit a run of {analysis.days} "
                     f"days; days {first} to {last} were used.")
    lines += ["", "Runs skipped (did not reach the last day): " + (str(len(analysis.skipped)) if analysis.skipped else "none")]
    lines += [f"- {name}: {reason}" for name, reason in analysis.skipped]
    lines += ["", CAUTION.format(n=max((len(_reps(analysis, c)) for c in conditions), default=0)), ""]
    lines += _condition_tables(analysis, conditions) + _paired_tables(analysis)
    lines += ["## Definitions", ""] + _definitions(analysis)
    return "\n".join(lines) + "\n"


def _reps(analysis: Analysis, condition: str) -> list[int]:
    return [r["replicate"] for r in analysis.rows if r["condition"] == condition]


def _condition_tables(analysis: Analysis, conditions: Sequence[str]) -> list[str]:
    lines = ["## Mean per condition", "",
             f"Mean over replicates with a 95 % percentile bootstrap interval ({analysis.resamples} resamples, "
             f"fixed seed {stats.BOOTSTRAP_SEED}); n is the number of replicates with the metric defined.", ""]
    for group, names in _grouped(list(analysis.estimates)):
        lines += [f"### {group}", "", "| metric | " + " | ".join(conditions) + " |",
                  "|---|" + "---|" * len(conditions)]
        lines += [f"| {m} | " + " | ".join(_estimate_text(analysis.estimates[m].get(c)) for c in conditions) + " |"
                  for m in names]
        lines.append("")
    return lines


def _paired_tables(analysis: Analysis) -> list[str]:
    lines = ["## Paired differences", "",
             "First condition minus second, replicate by replicate (same world and seed). The interval is a 95 % "
             "percentile bootstrap over the replicate differences; p is a two-sided sign-flip permutation test "
             "(exact up to 16 replicates).", ""]
    for (first, second), summaries in analysis.paired.items():
        if not summaries:
            continue
        lines += [f"### {first} minus {second}", "", "| metric | replicates | mean difference | 95 % interval | p |",
                  "|---|---|---|---|---|"]
        for _group, names in _grouped(list(summaries)):
            lines += [_paired_row(m, summaries[m]) for m in names]
        lines.append("")
    return lines


def _definitions(analysis: Analysis) -> list[str]:
    return [
        "- fact_accuracy: calibrated share of correct fact probes (cloze and question phrasings) for creatures "
        "that have arrived; fact_accuracy_cloze and fact_accuracy_qa are the two phrasings separately.",
        "- facts_known: facts answered correctly in both phrasings; facts_known_share divides by the facts "
        "introduced so far (the both-correct accuracy).",
        "- control_accuracy: the same probes for creatures that never arrive; this is the chance-level reference. "
        "fact_minus_control is fact_accuracy minus control_accuracy.",
        "- milestone_<name>: share of matched question sets answered fully correctly.",
        "- metacog_* and when_*: self-knowledge scores; they are undefined on days with too little to judge, "
        "so they average only the defined days. `*_days_defined` (window) and `*_days_defined_run` (days 1 to "
        f"{analysis.days}) are in per_run.csv.",
        "- growth_active_days: days (0 to last) with at least one growth module active; growth_events: nights "
        "in which a module was added; sleep_loss_*_mean: mean sleep loss before and after consolidation over the "
        "days that had one (whole run).",
    ]


def write_outputs(out_dir: Path, analysis: Analysis) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {name: out_dir / name for name in ("per_run.csv", "daily.csv", "curves.csv", "summary.md",
                                               "analysis_params.json")}
    write_csv(paths["per_run.csv"], analysis.rows, leading=("run", "condition", "replicate"))
    write_csv(paths["daily.csv"], analysis.daily, leading=("run", "condition", "replicate", "day"))
    write_csv(paths["curves.csv"], analysis.curves, leading=("condition", "day", "metric", "n", "mean"))
    paths["summary.md"].write_text(render_summary(analysis), encoding="utf-8")
    params = {"exp": analysis.exp, "days": analysis.days, "window": analysis.window,
              "bootstrap_resamples": analysis.resamples, "bootstrap_seed": stats.BOOTSTRAP_SEED,
              "confidence": stats.CONFIDENCE, "runs_used": [r["run"] for r in analysis.rows],
              "runs_skipped": [{"run": n, "reason": why} for n, why in analysis.skipped]}
    paths["analysis_params.json"].write_text(json.dumps(params, indent=2), encoding="utf-8")
    return paths


# ---- command line ---------------------------------------------------------------------------------

def _matrix_defaults(root: Path, exp: str) -> dict:
    try:
        return json.loads((root / "experiments" / "results" / exp / "matrix.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="analyze", description="Analyse a paired multi-seed comparison.")
    parser.add_argument("exp")
    parser.add_argument("--root", default=".", help="project folder (default: current folder)")
    parser.add_argument("--runs-dir", default=None, help="folder with the runs (default: from matrix.json, else runs)")
    parser.add_argument("--days", type=int, default=None, help="last day a run must reach (default: matrix.json, else 30)")
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW, help="days averaged at the end of a run")
    parser.add_argument("--out", default=None, help="output folder (default: experiments/results/<exp>)")
    parser.add_argument("--resamples", type=int, default=stats.BOOTSTRAP_RESAMPLES)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = Path(args.root).resolve()
    known = _matrix_defaults(root, args.exp)
    days = args.days or known.get("days") or DEFAULT_DAYS
    runs_dir = Path(args.runs_dir or known.get("runs_dir") or "runs")
    runs_dir = runs_dir if runs_dir.is_absolute() else root / runs_dir
    if args.window < 1 or days < 1:
        print("error: --window and --days must be >= 1", file=sys.stderr)
        return 2
    analysis = analyse(args.exp, runs_dir, days, args.window, args.resamples)
    out_dir = Path(args.out) if args.out else root / "experiments" / "results" / args.exp
    write_outputs(out_dir, analysis)
    print(f"{len(analysis.rows)} finished run(s) analysed, {len(analysis.skipped)} skipped. Output: {out_dir}")
    for name, reason in analysis.skipped:
        print(f"  skipped {name}: {reason}")
    return 0 if analysis.rows else 1


if __name__ == "__main__":
    sys.exit(main())
