"""Probe battery: multiple-choice tests scored by likelihood, so even a model
that cannot follow instructions can be tested. Run on every day's weights.
"""

from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

from devlm.protocols import Learner
from devlm.world import EFFECTS, World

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
        ("The {a} put a shiny stone in the {c1} and closed the lid. Later, the stone was",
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


@dataclass(frozen=True)
class ProbeResult:
    item_id: str
    category: str
    fact_id: str | None
    correct: bool
    margin: float
    chosen: int

    def to_record(self, day: int) -> dict:
        return {"day": day, "item_id": self.item_id, "category": self.category, "fact_id": self.fact_id,
                "correct": self.correct, "margin": round(self.margin, 4), "chosen": self.chosen}


def stable_rng(key: str) -> random.Random:
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return random.Random(int(digest[:16], 16))


def fact_probes(world: World) -> tuple[ProbeItem, ...]:
    """Two phrasings per fact; a fact counts as known only if both are answered correctly."""
    items = []
    for fact in world.facts:
        rng = stable_rng(fact.id)
        others = [e for e in EFFECTS if e.base != fact.effect_base]
        options = [fact.effect] + rng.sample(others, DISTRACTORS)
        rng.shuffle(options)
        choices = tuple(f" {e.present}." for e in options)
        answer = options.index(fact.effect)
        items.append(ProbeItem(f"{fact.id}/qa", "fact", f"Q: {fact.question()}\nA: It", choices, answer, fact.id))
        items.append(ProbeItem(f"{fact.id}/cloze", "fact", fact.cloze_prompt(), choices, answer, fact.id))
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


def score_item(learner: Learner, item: ProbeItem) -> ProbeResult:
    scores = learner.score_choices(item.prompt, item.choices)
    chosen = max(range(len(scores)), key=lambda i: scores[i])
    rival = max(s for i, s in enumerate(scores) if i != item.answer)
    return ProbeResult(item.id, item.category, item.fact_id, chosen == item.answer,
                       scores[item.answer] - rival, chosen)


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
