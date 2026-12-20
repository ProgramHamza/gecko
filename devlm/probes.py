"""Probe battery: multiple-choice tests scored by likelihood, so even a model
that cannot follow instructions can be tested. Run on every day's weights.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

from devlm.protocols import Learner
from devlm.rngs import stable_rng  # noqa: F401  (also importable from here)
from devlm.world import EFFECTS, Fact, World

DISTRACTORS = 3

# Each milestone is a set of matched questions whose correct answers differ, as in
# controlled child-development studies (e.g. Sally-Anne plus a "where is it really?"
# reality check). A set counts as passed only if every question in it is right, so
# a model that simply prefers one answer string cannot pass.
# Placeholders: {a} {b} creatures, {c1} {c2} containers, {n} {n_more} {n_less} numbers,
# {w1} {w2} weathers, {v1} {v2} actions.
Question = tuple[str, tuple[str, ...], int]   # (prompt, choices, index of the correct choice)

MILESTONES: dict[str, tuple[Question, ...]] = {
    "object_permanence": (
        ("The {a} put a shiny stone in the {c1} and closed the lid. The {b} sat nearby. Later, the stone was",
         (" in the {c1}.", " gone forever.", " with the {b}."), 0),
        ("The {a} put a shiny stone in the {c1} and closed the lid. Then the {b} opened the {c1} "
         "and took the stone. Now the stone was",
         (" in the {c1}.", " gone forever.", " with the {b}."), 2),
    ),
    "false_belief": (
        ("The {a} put a berry in the {c1} and went away. Then the {b} moved the berry to the {c2}. "
         "When the {a} came back, the {a} looked for the berry in the",
         (" {c1}.", " {c2}."), 0),
        ("The {a} put a berry in the {c1} and went away. Then the {b} moved the berry to the {c2}. "
         "The berry was really in the",
         (" {c1}.", " {c2}."), 1),
        ("The {a} put a berry in the {c1} and stayed to watch. The {b} moved the berry to the {c2}. "
         "The {a} looked for the berry in the",
         (" {c1}.", " {c2}."), 1),
    ),
    "conservation": (
        ("There were {n} pebbles in a row. The {a} spread them far apart. Now there were",
         (" {n} pebbles.", " {n_more} pebbles.", " {n_less} pebbles."), 0),
        ("There were {n} pebbles in a row. The {a} took one pebble away. Now there were",
         (" {n} pebbles.", " {n_more} pebbles.", " {n_less} pebbles."), 2),
        ("There were {n} pebbles in a row. The {a} added one more pebble. Now there were",
         (" {n} pebbles.", " {n_more} pebbles.", " {n_less} pebbles."), 1),
    ),
    "causal_induction": (
        ("Every time it was {w1}, the {a} {v1}. Every time it was {w2}, the {a} {v2}. "
         "Today it was {w1}, so the {a}",
         (" {v1}.", " {v2}.", " cried."), 0),
        ("Every time it was {w1}, the {a} {v1}. Every time it was {w2}, the {a} {v2}. "
         "Today it was {w2}, so the {a}",
         (" {v1}.", " {v2}.", " cried."), 1),
    ),
}

_CONTAINERS = (("basket", "cup"), ("box", "bag"), ("nest", "jar"), ("bowl", "shoe"))
_NUMBERS = (("three", "four", "two"), ("four", "five", "three"), ("five", "six", "four"))
_WEATHERS = (("windy", "sunny"), ("rainy", "snowy"), ("sunny", "rainy"))
_ACTIONS = (("jumped", "slept"), ("sang", "hid"), ("danced", "sat down"))


def _slots(names: Sequence[str], v: int) -> dict[str, str]:
    c1, c2 = _CONTAINERS[v % len(_CONTAINERS)]
    if v % 2:                                   # swap roles so no container is always "right"
        c1, c2 = c2, c1
    n, n_more, n_less = _NUMBERS[v % len(_NUMBERS)]
    w1, w2 = _WEATHERS[v % len(_WEATHERS)]
    v1, v2 = _ACTIONS[v % len(_ACTIONS)]
    return {"a": names[v % len(names)], "b": names[(v + 1) % len(names)], "c1": c1, "c2": c2,
            "n": n, "n_more": n_more, "n_less": n_less, "w1": w1, "w2": w2, "v1": v1, "v2": v2}


@dataclass(frozen=True)
class ProbeItem:
    id: str
    category: str              # fact | milestone:<name>
    prompt: str
    choices: tuple[str, ...]
    answer: int
    fact_id: str | None = None
    neutral_prompt: str | None = None     # same continuation scored without creature and condition

    @property
    def chance(self) -> float:
        return 1.0 / len(self.choices)


@dataclass(frozen=True)
class ProbeResult:
    item_id: str
    category: str
    fact_id: str | None
    correct: bool                          # calibrated score (the one every metric uses)
    margin: float
    chosen: int
    raw_correct: bool | None = None        # uncalibrated mean log-probability, kept as a secondary field
    raw_margin: float | None = None
    chance: float | None = None

    def to_record(self, day: int) -> dict:
        record = {"day": day, "item_id": self.item_id, "category": self.category, "fact_id": self.fact_id,
                  "correct": self.correct, "margin": round(self.margin, 4), "chosen": self.chosen}
        if self.raw_correct is not None:
            record.update(raw_correct=self.raw_correct, raw_margin=round(self.raw_margin or 0.0, 4))
        if self.chance is not None:
            record["chance"] = self.chance
        return record


NEUTRAL_CLOZE = "Sometimes, the creature"
NEUTRAL_QA = "Q: What does the creature do?\nA: The creature"


def _fact_options(world: World, fact: Fact):
    """The right effect, the creature's own other rules (so a condition-blind answer fails), then random fillers."""
    rng = stable_rng(fact.id)
    own = [f.effect for f in world.facts_for(fact.subject) if f.id != fact.id]
    taken = {e.base for e in own} | {fact.effect_base}
    fillers = rng.sample([e for e in EFFECTS if e.base not in taken], max(0, DISTRACTORS - len(own)))
    options = [fact.effect, *own, *fillers]
    rng.shuffle(options)
    return options


def fact_probes(world: World) -> tuple[ProbeItem, ...]:
    """Two phrasings per fact (real and control creatures); a fact counts as known only if both are right."""
    items = []
    for fact in world.all_facts:
        options = _fact_options(world, fact)
        choices = tuple(f" {e.present}." for e in options)
        answer = options.index(fact.effect)
        items.append(ProbeItem(f"{fact.id}/qa", "fact", f"Q: {fact.question()}\nA: The {fact.subject}", choices,
                               answer, fact.id, NEUTRAL_QA))
        items.append(ProbeItem(f"{fact.id}/cloze", "fact", fact.cloze_prompt(), choices, answer, fact.id,
                               NEUTRAL_CLOZE))
    return tuple(items)


def milestone_probes(world: World, variants: int) -> tuple[ProbeItem, ...]:
    """Item ids are <milestone>/<variant>/<question>; one variant is one matched set."""
    names = world.names()
    items = []
    for name, questions in MILESTONES.items():
        for v in range(variants):
            slots = _slots(names, v)
            for k, (template, choices, answer) in enumerate(questions):
                items.append(ProbeItem(f"{name}/{v}/{k}", f"milestone:{name}", template.format(**slots),
                                       tuple(c.format(**slots) for c in choices), answer))
    return tuple(items)


def _calibrate(raw: float, neutral: float) -> float:
    return raw - neutral if math.isfinite(raw) and math.isfinite(neutral) else float("-inf")


def _decide(scores: Sequence[float], answer: int) -> tuple[int, float]:
    chosen = max(range(len(scores)), key=lambda i: scores[i])
    rival = max(s for i, s in enumerate(scores) if i != answer)
    return chosen, scores[answer] - rival


def score_item(learner: Learner, item: ProbeItem) -> ProbeResult:
    """Fact probes are scored as log P(choice | prompt) - log P(choice | neutral prompt), both length-normalised,
    so a continuation that is simply likely (short, common words) gets no credit. The raw score is kept too."""
    raw = learner.score_choices(item.prompt, item.choices)
    raw_chosen, raw_margin = _decide(raw, item.answer)
    if item.neutral_prompt is None:
        return ProbeResult(item.id, item.category, item.fact_id, raw_chosen == item.answer, raw_margin,
                           raw_chosen, raw_chosen == item.answer, raw_margin, item.chance)
    base = learner.score_choices(item.neutral_prompt, item.choices)
    chosen, margin = _decide([_calibrate(r, b) for r, b in zip(raw, base)], item.answer)
    return ProbeResult(item.id, item.category, item.fact_id, chosen == item.answer, margin, chosen,
                       raw_chosen == item.answer, raw_margin, item.chance)


def run_probes(learner: Learner, items: Sequence[ProbeItem]) -> list[ProbeResult]:
    return [score_item(learner, item) for item in items]


def known_facts(results: Iterable[ProbeResult | Mapping]) -> dict[str, bool]:
    """fact_id -> True if every probe for that fact was answered correctly."""
    grouped: dict[str, list[bool]] = defaultdict(list)
    for r in results:
        fact_id = r.fact_id if isinstance(r, ProbeResult) else r.get("fact_id")
        correct = r.correct if isinstance(r, ProbeResult) else bool(r.get("correct"))
        if fact_id:
            grouped[fact_id].append(correct)
    return {f: all(v) for f, v in grouped.items()}


def milestone_scores(results: Iterable[ProbeResult]) -> dict[str, float]:
    """Share of matched sets in which every question was answered correctly."""
    sets: dict[str, dict[str, bool]] = defaultdict(dict)
    for r in results:
        if r.category.startswith("milestone:"):
            name = r.category.split(":", 1)[1]
            set_id = r.item_id.rsplit("/", 1)[0]
            sets[name][set_id] = sets[name].get(set_id, True) and r.correct
    return {name: sum(passed.values()) / len(passed) for name, passed in sets.items()}
