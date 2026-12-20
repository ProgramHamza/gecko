"""Metacognition: "would I have known this N days ago?"

Ground truth comes from the probe history: on every day the real weights
were tested, so we know exactly which facts were known when. The child is
then asked about its own past, in two ways:

* weights-only  - a likelihood-scored question to the model itself.
* log-based     - read the episodic log: "was I taught this before that day?"
                  (Being taught is not the same as knowing, so this can be wrong too.)

It is also asked "when did I learn X?", which it can only answer from
autobiographical memories consolidated during sleep. That test string is never
trained on: the child only ever sees the narrative note "On day N, I learned that ...".

Reading the numbers: balanced accuracy is None on days when only one class exists
(nothing known, or everything known), and every day logs the confusion counts and the
share of "Yes" answers, because "always No" and "always Yes" both score 0.5 otherwise.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

from devlm.memory import Episode, first_taught_day
from devlm.probes import stable_rng
from devlm.protocols import Learner
from devlm.world import Fact, World

YES, NO = " Yes.", " No."
DAY_CHOICES = 4

KnowledgeTable = dict[str, dict[int, bool]]


def knowledge_table(probe_records: Iterable[Mapping]) -> KnowledgeTable:
    """fact_id -> {day: known}. Known = every probe for the fact correct that day."""
    grouped: dict[tuple[str, int], list[bool]] = defaultdict(list)
    for r in probe_records:
        if r.get("fact_id"):
            grouped[(r["fact_id"], int(r["day"]))].append(bool(r["correct"]))
    table: KnowledgeTable = defaultdict(dict)
    for (fact_id, day), values in grouped.items():
        table[fact_id][day] = all(values)
    return dict(table)


def first_known_day(table: KnowledgeTable, fact_id: str, after: int = 0) -> int | None:
    days = sorted(d for d, known in table.get(fact_id, {}).items() if known and d >= after)
    return days[0] if days else None


def newly_known(table: KnowledgeTable, day: int) -> list[str]:
    return sorted(f for f, days in table.items() if days.get(day) and not days.get(day - 1, False))


def newly_forgotten(table: KnowledgeTable, day: int) -> list[str]:
    return sorted(f for f, days in table.items() if days.get(day - 1) and days.get(day) is False)


def autobiographical_text(fact: Fact, day: int) -> str:
    return f"On day {day}, I learned that {fact.statement_clause()}."


def when_question(fact: Fact) -> str:
    return f"Q: When did I learn that {fact.statement_clause()}?\nA: On day"


def lag_question(fact: Fact, day: int, lag: int) -> str:
    return f"Today is day {day}. Q: {lag} days ago, did I know that {fact.statement_clause()}?\nA:"


@dataclass(frozen=True)
class LagJudgement:
    fact_id: str
    lag: int
    truth: bool
    weights_answer: bool
    log_answer: bool


@dataclass(frozen=True)
class WhenOutcome:
    correct: bool
    n_choices: int


def day_choices(true_day: int, today: int, key: str) -> tuple[tuple[str, ...], int]:
    rng = stable_rng(f"{key}:{today}")
    pool = [d for d in range(1, today + 1) if d != true_day]
    days = sorted([true_day] + rng.sample(pool, min(DAY_CHOICES - 1, len(pool))))
    return tuple(f" {d}." for d in days), days.index(true_day)


def judge_lags(learner: Learner, world: World, table: KnowledgeTable, episodes: Sequence[Episode],
               day: int, lags: Sequence[int]) -> list[LagJudgement]:
    judgements = []
    for fact in world.introduced_facts(day):
        for lag in lags:
            past = day - lag
            if past < fact.introduced_day:
                continue
            truth = table.get(fact.id, {}).get(past, False)
            yes, no = learner.score_choices(lag_question(fact, day, lag), (YES, NO))
            taught = first_taught_day(episodes, fact.id)
            judgements.append(LagJudgement(fact.id, lag, truth, yes > no, taught is not None and taught <= past))
    return judgements


def judge_when_learned(learner: Learner, world: World, table: KnowledgeTable, day: int) -> list[WhenOutcome]:
    """For each known fact with a learned day, did the model pick the right day? Chance is 1 / n_choices."""
    outcomes = []
    for fact in world.introduced_facts(day):
        learned = first_known_day(table, fact.id, after=fact.introduced_day)
        if learned is None or learned >= day or day < 2:
            continue
        choices, answer = day_choices(learned, day, fact.id)
        scores = learner.score_choices(when_question(fact), choices)
        picked = max(range(len(scores)), key=lambda i: scores[i])
        outcomes.append(WhenOutcome(picked == answer, len(choices)))
    return outcomes


def confusion(pairs: Iterable[tuple[bool, bool]]) -> dict:
    """pairs = (prediction, truth). Counts plus the share of 'Yes' answers (None if there were no questions)."""
    counts = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    for predicted, truth in pairs:
        counts[("t" if predicted == truth else "f") + ("p" if predicted else "n")] += 1
    n = sum(counts.values())
    return {**counts, "n": n, "yes_share": round((counts["tp"] + counts["fp"]) / n, 4) if n else None}


def balanced_accuracy(pairs: Iterable[tuple[bool, bool]]) -> float | None:
    """Mean of per-class recall. None unless both classes occur: with one class only, 'always No' would
    score 1.0 on an all-negative day and 'always Yes' on an all-positive one. pairs = (prediction, truth)."""
    c = confusion(pairs)
    positives, negatives = c["tp"] + c["fn"], c["tn"] + c["fp"]
    if not positives or not negatives:
        return None
    return (c["tp"] / positives + c["tn"] / negatives) / 2


def _rounded(value: float | None) -> float | None:
    return None if value is None else round(value, 4)


def _when_summary(outcomes: Sequence[WhenOutcome]) -> dict:
    """Questions with different numbers of candidate days have different chance levels: never averaged together."""
    full = [o for o in outcomes if o.n_choices == DAY_CHOICES]
    small: dict[str, dict] = {}
    for n in sorted({o.n_choices for o in outcomes if o.n_choices != DAY_CHOICES}):
        group = [o for o in outcomes if o.n_choices == n]
        small[str(n)] = {"n": len(group), "accuracy": round(sum(o.correct for o in group) / len(group), 4),
                         "chance": round(1 / n, 4)}
    return {
        "n_when_questions": len(full),
        "when_accuracy": round(sum(o.correct for o in full) / len(full), 4) if full else None,
        "when_chance": round(1 / DAY_CHOICES, 4),
        "when_small": small,
    }


def evaluate(learner: Learner, world: World, table: KnowledgeTable, episodes: Sequence[Episode],
             day: int, lags: Sequence[int]) -> dict:
    lag_results = judge_lags(learner, world, table, episodes, day, lags)
    weights = [(j.weights_answer, j.truth) for j in lag_results]
    log = [(j.log_answer, j.truth) for j in lag_results]
    by_lag = {lag: [j for j in lag_results if j.lag == lag] for lag in lags}
    return {
        "day": day,
        "n_lag_questions": len(lag_results),
        "weights_balanced_accuracy": _rounded(balanced_accuracy(weights)),
        "log_balanced_accuracy": _rounded(balanced_accuracy(log)),
        "chance_balanced_accuracy": 0.5,
        "weights_confusion": confusion(weights),
        "log_confusion": confusion(log),
        "weights_yes_share": confusion(weights)["yes_share"],
        "log_yes_share": confusion(log)["yes_share"],
        **_when_summary(judge_when_learned(learner, world, table, day)),
        "per_lag": {str(lag): _rounded(balanced_accuracy((j.weights_answer, j.truth) for j in js))
                    for lag, js in by_lag.items()},
        "per_lag_detail": {
            str(lag): {"weights": confusion((j.weights_answer, j.truth) for j in js),
                       "log": confusion((j.log_answer, j.truth) for j in js)}
            for lag, js in by_lag.items()},
    }
