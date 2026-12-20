"""Static HTML report for a run: growth charts, a knowledge map, and the diary."""

from __future__ import annotations

import html
from collections import defaultdict
from statistics import fmean
from typing import Mapping, Sequence

from devlm import metacog
from devlm.run_files import RunPaths, read_json, read_jsonl
from devlm.world import World

W, H, PAD = 640, 220, 36
COLORS = ("var(--c1)", "var(--c2)", "var(--c3)", "var(--c4)", "var(--c5)")
DIARY_DAYS = 14

CSS = """
:root { --bg:#fbfaf7; --fg:#1f2328; --muted:#6b7280; --grid:#e5e2da; --card:#ffffff;
  --known:#2f9e6b; --unknown:#e9e5dc; --absent:transparent;
  --c1:#3b6fd8; --c2:#d9822b; --c3:#2f9e6b; --c4:#a855c7; --c5:#c2410c; }
@media (prefers-color-scheme: dark) { :root { --bg:#16181c; --fg:#e7e7e4; --muted:#9aa0a6; --grid:#2c3036;
  --card:#1d2025; --known:#3fbf85; --unknown:#2c3036; } }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--fg); font:15px/1.5 system-ui, sans-serif; }
main { max-width: 980px; margin: 0 auto; padding: 24px 16px 64px; }
h1 { font-size: 26px; margin: 0 0 4px; } h2 { font-size: 18px; margin: 32px 0 8px; }
.muted { color: var(--muted); }
.card { background: var(--card); border: 1px solid var(--grid); border-radius: 10px; padding: 14px; overflow-x: auto; }
.stats { display:grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; }
.stat b { display:block; font-size: 22px; }
svg { width: 100%; height: auto; max-width: 640px; }
svg text { fill: var(--muted); font-size: 11px; }
.legend span { display:inline-block; margin-right: 14px; font-size: 13px; }
.legend i { display:inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 5px; }
table.map { border-collapse: collapse; font-size: 12px; }
table.map td { padding: 0; } table.map td.label { padding-right: 10px; white-space: nowrap; }
table.map td.cell { width: 10px; height: 14px; border: 1px solid var(--bg); }
.k1 { background: var(--known); } .k0 { background: var(--unknown); } .kx { background: var(--absent); }
table.plain { border-collapse: collapse; } table.plain td, table.plain th { padding: 4px 12px 4px 0; text-align: left; }
details { margin: 6px 0; } pre { white-space: pre-wrap; font-size: 13px; }
"""


def _series_points(metrics: Sequence[Mapping], key: str) -> list[tuple[int, float]]:
    return [(int(m["day"]), float(m[key])) for m in metrics if m.get(key) is not None]


def line_chart(series: Mapping[str, Sequence[tuple[int, float]]], y_max: float = 1.0) -> str:
    all_days = [d for pts in series.values() for d, _ in pts]
    if not all_days:
        return "<p class='muted'>No data yet.</p>"
    x_max = max(max(all_days), 1)
    sx = lambda d: PAD + (W - 2 * PAD) * d / x_max          # noqa: E731
    sy = lambda v: H - PAD - (H - 2 * PAD) * min(v, y_max) / y_max  # noqa: E731
    grid = "".join(
        f"<line x1='{PAD}' x2='{W - PAD}' y1='{sy(t * y_max):.1f}' y2='{sy(t * y_max):.1f}' stroke='var(--grid)'/>"
        f"<text x='4' y='{sy(t * y_max) + 4:.1f}'>{t * y_max:g}</text>" for t in (0, 0.5, 1))
    lines, legend = [], []
    for (name, pts), color in zip(series.items(), COLORS):
        if pts:
            path = " ".join(f"{sx(d):.1f},{sy(v):.1f}" for d, v in pts)
            lines.append(f"<polyline fill='none' stroke='{color}' stroke-width='2' points='{path}'/>")
        legend.append(f"<span><i style='background:{color}'></i>{html.escape(name)}</span>")
    axis = f"<text x='{W - PAD}' y='{H - 10}' text-anchor='end'>day {x_max}</text><text x='{PAD}' y='{H - 10}'>day 0</text>"
    return (f"<svg viewBox='0 0 {W} {H}' role='img'>{grid}{''.join(lines)}{axis}</svg>"
            f"<div class='legend'>{''.join(legend)}</div>")


def knowledge_map(world: World, table: metacog.KnowledgeTable, last_day: int) -> str:
    rows = []
    for fact in world.facts:
        cells = []
        for day in range(last_day + 1):
            if day < fact.introduced_day:
                cls = "kx"
            else:
                cls = "k1" if table.get(fact.id, {}).get(day) else "k0"
            cells.append(f"<td class='cell {cls}' title='day {day}'></td>")
        rows.append(f"<tr><td class='label'>{html.escape(fact.statement())}</td>{''.join(cells)}</tr>")
    return f"<table class='map'>{''.join(rows)}</table>"


SUSTAIN_DAYS = 3                      # a fact is "learned" once it is known on this many days in a row
EXPLANATION_KINDS = ("teacher", "lesson")


def _sustained_start(days: Mapping[int, bool], first: int, last: int, sustain: int) -> int | None:
    """First day d in [first, last - sustain + 1] on which the fact is known on d .. d + sustain - 1."""
    for d in range(first, last - sustain + 2):
        if all(days.get(d + i, False) for i in range(sustain)):
            return d
    return None


def _explanations(episodes: Sequence[Mapping], fact_ids: set[str], first: int, last: int) -> int:
    return sum(1 for e in episodes if e.get("kind") in EXPLANATION_KINDS and e.get("fact_id") in fact_ids
               and first <= int(e["day"]) <= last)


def learning_speed(world: World, table: metacog.KnowledgeTable, last_day: int,
                   episodes: Sequence[Mapping] = (), horizon: int | None = None,
                   sustain: int = SUSTAIN_DAYS) -> list[dict]:
    """Days from a creature's arrival until each of its facts is sustainably known, over one shared window.

    Every creature is judged over the same `horizon` days after its arrival (default: the longest window that
    every creature that has arrived can have), so a late arrival is not helped by having less time to fail.
    "Learned" needs `sustain` known days in a row. A fact never learned inside the window is censored: it counts
    as max_delay + 1 in `mean_days` (it is never dropped), and `mean_days_learned_only` shows the learners alone.
    `explanations_per_fact` counts teacher answers and lessons received in the window, because different
    exposure alone can make one cohort faster."""
    arrived = [c for c in world.creatures if c.introduced_day <= last_day]
    window = horizon if horizon is not None else min((last_day - c.introduced_day for c in arrived), default=None)
    rows = []
    for creature in world.creatures:
        facts = world.facts_for(creature.name)
        row = {"name": creature.name, "arrived": creature.introduced_day, "total": len(facts), "learned": 0,
               "censored": len(facts), "horizon": None, "max_delay": None, "mean_days": None,
               "mean_days_learned_only": None, "explanations_per_fact": None}
        if creature in arrived and window is not None:
            start, end = creature.introduced_day, min(creature.introduced_day + window, last_day)
            max_delay = window - sustain + 1
            starts = [_sustained_start(table.get(f.id, {}), start, end, sustain) for f in facts]
            delays = [d - start for d in starts if d is not None]
            row.update(horizon=window, max_delay=max_delay, learned=len(delays), censored=len(facts) - len(delays),
                       mean_days_learned_only=round(fmean(delays), 1) if delays else None,
                       explanations_per_fact=round(_explanations(episodes, {f.id for f in facts}, start, end)
                                                   / max(1, len(facts)), 2))
            if max_delay >= 0:
                row["mean_days"] = round(fmean(delays + [max_delay + 1] * row["censored"]), 1)
        rows.append(row)
    return rows


def _cell(value: object) -> str:
    return "-" if value is None else html.escape(str(value))


def _speed_table(rows: Sequence[Mapping]) -> str:
    body = "".join(
        f"<tr><td>{html.escape(r['name'])}</td><td>{r['arrived']}</td><td>{_cell(r['horizon'])}</td>"
        f"<td>{r['learned']}/{r['total']}</td><td>{r['censored']}</td><td>{_cell(r['mean_days'])}</td>"
        f"<td>{_cell(r['mean_days_learned_only'])}</td><td>{_cell(r['explanations_per_fact'])}</td></tr>"
        for r in rows)
    return ("<table class='plain'><tr><th>Creature</th><th>Arrived</th><th>Window (days)</th>"
            f"<th>Learned</th><th>Not learned (censored)</th><th>Mean days to learn</th>"
            f"<th>Learners only</th><th>Explanations per fact</th></tr>{body}</table>")


SPEED_NOTE = (
    "Every creature is judged over the same window after its arrival. A fact is learned when it is known on "
    f"{SUSTAIN_DAYS} days in a row. Facts that are not learned inside the window are not dropped: they count as the "
    "whole window in the mean, so slow cohorts are not hidden. Read this as descriptive, not as evidence of "
    "learning to learn: the teacher explains a new creature's facts at once, so later arrivals compete with "
    "fewer untaught facts for the daily lesson (see explanations per fact); the first creatures also learn the "
    "question format at the same time; and one world with one seed gives no statistical test."
)


def _milestone_series(metrics: Sequence[Mapping]) -> dict[str, list[tuple[int, float]]]:
    series: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for m in metrics:
        for name, value in (m.get("milestones") or {}).items():
            series[name].append((int(m["day"]), float(value)))
    return dict(series)


def _stats(metrics: Sequence[Mapping]) -> str:
    last = metrics[-1]
    items = [("Day", last["day"]), ("Facts known", f"{last['facts_known']}/{last['facts_introduced']}"),
             ("Growth modules", last["modules_active"]),
             ("Teacher fallbacks", sum(m.get("teacher_fallbacks", 0) for m in metrics))]
    return "<div class='stats'>" + "".join(
        f"<div class='card stat'><span class='muted'>{k}</span><b>{html.escape(str(v))}</b></div>"
        for k, v in items) + "</div>"


def _diary(paths: RunPaths, last_day: int) -> str:
    blocks = []
    for day in range(last_day, max(-1, last_day - DIARY_DAYS), -1):
        page = paths.diary(day)
        if page.exists():
            text = html.escape(page.read_text(encoding="utf-8"))
            blocks.append(f"<details{' open' if day == last_day else ''}><summary>Day {day}</summary><pre>{text}</pre></details>")
    return "".join(blocks) or "<p class='muted'>No diary yet.</p>"


def build_report(paths: RunPaths) -> str:
    metrics = read_jsonl(paths.metrics)
    if not metrics:
        raise ValueError(f"No metrics in {paths.root}; run `init` first")
    world = World.from_dict(read_json(paths.world))
    table = metacog.knowledge_table(read_jsonl(paths.probes))
    last_day = int(metrics[-1]["day"])
    growth = [f"day {r['day']} (now {r['modules_active']} active)" for r in read_jsonl(paths.sleep) if r.get("grew")]
    sections = [
        f"<h1>{html.escape(paths.root.name)}</h1><p class='muted'>Developmental LM run report</p>",
        _stats(metrics),
        "<h2>Learning curve</h2><div class='card'>" + line_chart({
            "introduced facts, both probes": _series_points(metrics, "fact_accuracy"),
            "introduced facts, fill-in only": _series_points(metrics, "fact_accuracy_cloze"),
            "introduced facts, question only": _series_points(metrics, "fact_accuracy_qa"),
            "control: creatures that never arrive (chance level)": _series_points(metrics, "control_accuracy"),
            "creatures not arrived yet": _series_points(metrics, "prearrival_accuracy"),
        }) + "</div>",
        "<h2>Knowledge map</h2><p class='muted'>Green = known that day (both probes right), "
        "grey = not known, blank = creature had not arrived yet.</p>"
        f"<div class='card'>{knowledge_map(world, table, last_day)}</div>",
        f"<h2>Learning to learn</h2><p class='muted'>{html.escape(SPEED_NOTE)}</p>"
        "<div class='card'>"
        f"{_speed_table(learning_speed(world, table, last_day, read_jsonl(paths.memory)))}</div>",
        "<h2>Developmental milestones</h2><div class='card'>" + line_chart(_milestone_series(metrics)) + "</div>",
        "<h2>Self-knowledge</h2><p class='muted'>Balanced accuracy at \"did I know this N days ago?\" "
        "(0.5 = guessing; a day with only one right answer has no balanced accuracy and is left blank, because "
        "answering \"No\" every time would otherwise score 1.0), and accuracy at \"when did I learn this?\" "
        "(chance 0.25). The share of \"Yes\" answers and the confusion counts are in metacog.jsonl.</p>"
        "<div class='card'>" + line_chart({
            "from weights only": _series_points(metrics, "metacog_weights"),
            "from the memory log": _series_points(metrics, "metacog_log"),
            "when did I learn it": _series_points(metrics, "when_accuracy"),
        }) + "</div>",
        "<h2>Growth</h2><div class='card'>" + (", ".join(growth) or "No modules grown yet.") + "</div>",
        f"<h2>Diary</h2>{_diary(paths, last_day)}",
    ]
    return ("<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width, initial-scale=1'>"
            f"<title>Run {html.escape(paths.root.name)}</title><style>{CSS}</style></head>"
            f"<body><main>{''.join(sections)}</main></body></html>")


def write_report(paths: RunPaths) -> None:
    paths.report.write_text(build_report(paths), encoding="utf-8")
