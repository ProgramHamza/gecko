"""Builds small fake run folders with the real log field names, for the analysis tests."""

from __future__ import annotations

import json
from pathlib import Path


def metrics_record(day: int, level: float = 0.5, control: float = 0.3, introduced: int = 4,
                   metacog: float | None = 0.6, modules: int = 0, grew: bool = False, milestone: float = 0.25) -> dict:
    known = round(level * introduced)
    return {
        "day": day, "facts_introduced": introduced, "facts_known": known, "facts_known_cloze": known,
        "facts_known_qa": known, "fact_accuracy": level, "fact_accuracy_cloze": level + 0.1,
        "fact_accuracy_qa": level - 0.1, "control_accuracy": control, "control_chance": 0.3,
        "controls_known": 1, "controls_total": 6, "prearrival_accuracy": 0.3,
        "milestones": {"false_belief": milestone, "conservation": 0.0},
        "mean_surprise": 3.0, "sleep_loss_before": None if day == 0 else 4.0,
        "sleep_loss_after": None if day == 0 else 2.0, "grew": grew, "modules_active": modules,
        "teacher_fallbacks": 0, "newly_known": [], "forgotten": [],
        "metacog_weights": metacog, "metacog_log": metacog, "metacog_weights_yes_share": 0.5,
        "metacog_log_yes_share": 0.5, "when_accuracy": metacog, "when_chance": 0.2,
    }


def write_run(runs_dir: Path, name: str, last_day: int, **record_kwargs) -> Path:
    """A run folder whose state and metrics reach `last_day`. `level` may be a function of the day."""
    run = runs_dir / name
    run.mkdir(parents=True, exist_ok=True)
    level = record_kwargs.pop("level", 0.5)
    lines = []
    for day in range(last_day + 1):
        value = level(day) if callable(level) else level
        record = metrics_record(day, level=value, **{k: (v(day) if callable(v) else v)
                                                      for k, v in record_kwargs.items()})
        lines.append(json.dumps(record))
    (run / "metrics.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (run / "state.json").write_text(json.dumps({"day": last_day}), encoding="utf-8")
    return run
