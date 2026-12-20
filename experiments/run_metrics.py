"""Turn one run's `metrics.jsonl` records into the numbers the comparison uses.

Each day record is flattened into plain numbers (or None when the run could not define them that day). A run is
then summarised by the mean over the last `window` days of every metric, using only the days where the metric is
defined; metrics that are often undefined (the metacognition ones) also report how many days were defined.
"""

from __future__ import annotations

from math import fsum
from typing import Any, Mapping, Sequence

ACCURACY_FIELDS = ("fact_accuracy", "fact_accuracy_cloze", "fact_accuracy_qa", "control_accuracy", "control_chance",
                   "facts_known", "facts_known_cloze", "facts_known_qa", "controls_known", "prearrival_accuracy")
METACOG_FIELDS = ("metacog_weights", "metacog_log", "metacog_weights_yes_share", "metacog_log_yes_share",
                  "when_accuracy", "when_chance")
DAILY_ONLY_FIELDS = ("modules_active", "sleep_loss_before", "sleep_loss_after", "grew", "mean_surprise")
DERIVED_FIELDS = ("facts_known_share", "fact_minus_control")
META_COLUMNS = ("run", "condition", "replicate", "last_day", "window_first", "window_last")
RUN_LEVEL_FIELDS = ("growth_active_days", "growth_events", "modules_final", "sleep_loss_before_mean",
                    "sleep_loss_after_mean", "teacher_fallbacks_total")
DEFINED_SUFFIXES = ("_days_defined", "_days_defined_run")


def window_days(days: int, window: int) -> tuple[int, int]:
    """First and last day of the averaging window; a window longer than the run starts at day 1."""
    return max(1, days - window + 1), days


def _number(value: Any) -> float | None:
    return None if value is None else float(value)


def flatten_day(record: Mapping[str, Any]) -> dict[str, float | None]:
    """One day's metrics as plain numbers. `milestone_<name>` columns come from the milestones mapping."""
    flat = {name: _number(record.get(name)) for name in (*ACCURACY_FIELDS, *METACOG_FIELDS, *DAILY_ONLY_FIELDS)}
    flat["grew"] = float(bool(record.get("grew")))
    for name, score in sorted((record.get("milestones") or {}).items()):
        flat[f"milestone_{name}"] = _number(score)
    introduced = record.get("facts_introduced") or 0
    known = record.get("facts_known")
    flat["facts_known_share"] = known / introduced if introduced and known is not None else None
    accuracy, control = flat["fact_accuracy"], flat["control_accuracy"]
    flat["fact_minus_control"] = accuracy - control if accuracy is not None and control is not None else None
    return flat


def _mean_defined(values: Sequence[float | None]) -> float | None:
    defined = [v for v in values if v is not None]
    return fsum(defined) / len(defined) if defined else None


def _window_metric_names(flat_days: Sequence[Mapping[str, float | None]]) -> list[str]:
    names = {name for flat in flat_days for name in flat}
    milestones = sorted(n for n in names if n.startswith("milestone_"))
    return [*ACCURACY_FIELDS, *DERIVED_FIELDS, *milestones, *METACOG_FIELDS]


def run_row(records: Sequence[Mapping[str, Any]], days: int, window: int) -> dict[str, float | int | None]:
    """The one-line summary of a run that reached `days`."""
    by_day = {int(r["day"]): r for r in records}
    if days not in by_day:
        raise ValueError(f"the run has no record for day {days}")
    first, last = window_days(days, window)
    flat = {d: flatten_day(r) for d, r in by_day.items()}
    inside = [flat[d] for d in range(first, last + 1) if d in flat]
    after_start = [flat[d] for d in sorted(flat) if d >= 1]
    row: dict[str, float | int | None] = {"last_day": days, "window_first": first, "window_last": last}
    for name in _window_metric_names(list(flat.values())):
        row[name] = _mean_defined([f.get(name) for f in inside])
        if name in METACOG_FIELDS:
            row[f"{name}_days_defined"] = sum(1 for f in inside if f.get(name) is not None)
            row[f"{name}_days_defined_run"] = sum(1 for f in after_start if f.get(name) is not None)
    row.update(_run_level(by_day, flat))
    return row


def _run_level(by_day: Mapping[int, Mapping[str, Any]], flat: Mapping[int, Mapping[str, float | None]]) -> dict:
    ordered = [by_day[d] for d in sorted(by_day)]
    return {
        "growth_active_days": sum(1 for r in ordered if (r.get("modules_active") or 0) > 0),
        "growth_events": sum(1 for r in ordered if r.get("grew")),
        "modules_final": ordered[-1].get("modules_active"),
        "sleep_loss_before_mean": _mean_defined([flat[d]["sleep_loss_before"] for d in sorted(flat)]),
        "sleep_loss_after_mean": _mean_defined([flat[d]["sleep_loss_after"] for d in sorted(flat)]),
        "teacher_fallbacks_total": sum(r.get("teacher_fallbacks") or 0 for r in ordered),
    }


def daily_rows(records: Sequence[Mapping[str, Any]], run: str, condition: str, replicate: int) -> list[dict]:
    return [{"run": run, "condition": condition, "replicate": replicate, "day": int(r["day"]), **flatten_day(r)}
            for r in sorted(records, key=lambda r: int(r["day"]))]


def comparison_metrics(row: Mapping[str, Any]) -> list[str]:
    """The numeric columns of a run row that are compared between conditions, in display order."""
    return [name for name in row if name not in META_COLUMNS and not name.endswith(DEFINED_SUFFIXES)]


def metric_group(name: str) -> str:
    if name.startswith("milestone_"):
        return "Milestones"
    if name in METACOG_FIELDS:
        return "Metacognition"
    if name in RUN_LEVEL_FIELDS:
        return "Growth and sleep (whole run)"
    return "Facts and controls"
