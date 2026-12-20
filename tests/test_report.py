"""Learning-to-learn numbers: same window for every cohort, sustained mastery, unlearned facts kept as censored."""

import pytest

from devlm.config import WorldConfig
from devlm.report import SUSTAIN_DAYS, learning_speed
from devlm.world import build_world

WORLD = build_world(WorldConfig(seed=11, starting_creatures=1, arrival_days=(10,), rules_per_creature=2))
EARLY, LATE = WORLD.creatures
EARLY_FACTS, LATE_FACTS = WORLD.facts_for(EARLY.name), WORLD.facts_for(LATE.name)


def known_on(*days, until=None):
    span = range(days[0], until + 1) if until else days
    return {d: True for d in span}


def row(rows, name):
    return next(r for r in rows if r["name"] == name)


def test_unlearned_facts_are_counted_not_dropped_and_the_window_is_shared():
    table = {EARLY_FACTS[0].id: known_on(3, until=18),            # sustained from day 3: delay 2
             EARLY_FACTS[1].id: known_on(5, 6),                   # only two days in a row: never "learned"
             LATE_FACTS[0].id: known_on(10, until=18),            # delay 0
             LATE_FACTS[1].id: known_on(12, 13, 15)}              # never three in a row
    rows = learning_speed(WORLD, table, last_day=18)
    early, late = row(rows, EARLY.name), row(rows, LATE.name)
    assert early["horizon"] == late["horizon"] == 8                # both are judged over 8 days after arrival
    assert early["max_delay"] == 8 - SUSTAIN_DAYS + 1 == 6
    assert (early["learned"], early["censored"], early["total"]) == (1, 1, 2)
    assert early["mean_days"] == pytest.approx((2 + 7) / 2)        # the unlearned fact counts as the whole window
    assert late["mean_days"] == pytest.approx((0 + 7) / 2)
    assert early["mean_days_learned_only"] == 2 and late["mean_days_learned_only"] == 0


def test_cohorts_that_learn_nothing_look_the_same_whatever_their_arrival_day():
    rows = learning_speed(WORLD, {}, last_day=29)
    assert row(rows, EARLY.name)["mean_days"] == row(rows, LATE.name)["mean_days"] == 18
    assert row(rows, EARLY.name)["learned"] == row(rows, LATE.name)["learned"] == 0


def test_learning_after_the_shared_window_counts_as_not_learned():
    table = {EARLY_FACTS[0].id: known_on(12, until=18)}            # early cohort needed 11 days; window allows 6
    rows = learning_speed(WORLD, table, last_day=18)
    assert row(rows, EARLY.name)["learned"] == 0


def test_mastery_must_be_sustained_for_three_consecutive_days():
    table = {EARLY_FACTS[0].id: {2: True, 3: False, 4: True, 5: True, 6: True}}
    rows = learning_speed(WORLD, table, last_day=18)
    assert row(rows, EARLY.name)["mean_days_learned_only"] == 3     # starts on day 4, not day 2


def test_window_can_be_set_explicitly_and_too_short_windows_are_reported_as_such():
    table = {EARLY_FACTS[0].id: known_on(2, until=18)}
    assert row(learning_speed(WORLD, table, last_day=18, horizon=4), EARLY.name)["horizon"] == 4
    short = row(learning_speed(WORLD, table, last_day=11), LATE.name)
    assert short["horizon"] == 1 and short["mean_days"] is None and short["learned"] == 0


def test_creatures_that_have_not_arrived_yet_have_no_numbers():
    rows = learning_speed(WORLD, {}, last_day=5)
    assert row(rows, LATE.name)["horizon"] is None and row(rows, LATE.name)["mean_days"] is None
    assert row(rows, EARLY.name)["horizon"] == 4


def test_explanations_received_inside_the_window_are_counted_per_fact():
    episodes = [{"kind": "teacher", "fact_id": EARLY_FACTS[0].id, "day": 2},
                {"kind": "lesson", "fact_id": EARLY_FACTS[1].id, "day": 3},
                {"kind": "lesson", "fact_id": EARLY_FACTS[1].id, "day": 4},
                {"kind": "teacher", "fact_id": EARLY_FACTS[1].id, "day": 17},      # outside the 8-day window
                {"kind": "observation", "fact_id": EARLY_FACTS[0].id, "day": 2},   # not an explanation
                {"kind": "lesson", "fact_id": LATE_FACTS[0].id, "day": 10}]
    rows = learning_speed(WORLD, {}, last_day=18, episodes=episodes)
    assert row(rows, EARLY.name)["explanations_per_fact"] == 1.5
    assert row(rows, LATE.name)["explanations_per_fact"] == 0.5
