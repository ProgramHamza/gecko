"""Everyday scenes: tiny stories in which objects hide, move, get counted and
follow patterns. They give the child experience of the abilities that the
developmental milestone tests check (object permanence, false belief,
conservation, cause and effect).

The scenes deliberately use different objects, containers, numbers and
actions than the tests in probes.py, so passing a test means the child
carried the idea over to new things, not that it memorised a sentence.
"""

from __future__ import annotations

import random
from typing import Callable

SCENE_KINDS = ("permanence", "false_belief", "conservation", "causal")

OBJECTS = (("acorn", "acorns"), ("leaf", "leaves"), ("shell", "shells"),
           ("feather", "feathers"), ("seed", "seeds"), ("button", "buttons"))
HIDING_PLACES = (("hat", "pot"), ("log", "sack"), ("tin", "pocket"), ("drawer", "tub"))
NUMBER_WORDS = ("six", "seven", "eight", "nine", "ten")
WEATHERS = (("windy", "sunny"), ("rainy", "snowy"), ("sunny", "rainy"), ("snowy", "windy"))
ACTIONS = (("clapped", "spun"), ("waved", "rolled"), ("hopped", "bowed"), ("giggled", "hummed"))


def _a(noun: str) -> str:
    return ("an " if noun[0] in "aeiou" else "a ") + noun


def _permanence(rng: random.Random, a: str, b: str) -> str:
    noun, _ = rng.choice(OBJECTS)
    place, _ = rng.choice(HIDING_PLACES)
    start = f"The {a} hid {_a(noun)} under the {place} and walked away."
    if rng.random() < 0.5:
        return f"{start} Later, the {noun} was still under the {place}."
    return (f"{start} Then the {b} lifted the {place} and took the {noun}. "
            f"Now the {noun} was with the {b}.")


def _false_belief(rng: random.Random, a: str, b: str) -> str:
    noun, _ = rng.choice(OBJECTS)
    first, second = rng.choice(HIDING_PLACES)
    if rng.random() < 0.5:
        first, second = second, first
    start = f"The {a} put {_a(noun)} in the {first} and went to sleep. The {b} moved the {noun} to the {second}."
    if rng.random() < 0.5:
        return f"{start} When the {a} woke up, the {a} looked in the {first}, but the {noun} was in the {second}."
    return (f"{start} The {a} did not see it. The {a} looked in the {first}. "
            f"The {noun} was really in the {second}.")


def _conservation(rng: random.Random, a: str, b: str) -> str:
    _, plural = rng.choice(OBJECTS)
    i = rng.randrange(1, len(NUMBER_WORDS) - 1)
    n, fewer, more = NUMBER_WORDS[i], NUMBER_WORDS[i - 1], NUMBER_WORDS[i + 1]
    start = f"The {a} put {n} {plural} in a row."
    variant = rng.randrange(3)
    if variant == 0:
        return f"{start} The {a} spread them far apart. There were still {n} {plural}."
    if variant == 1:
        return f"{start} The {a} took one away. Now there were {fewer} {plural}."
    return f"{start} The {b} added one more. Now there were {more} {plural}."


def _causal(rng: random.Random, a: str, b: str) -> str:
    w1, w2 = rng.choice(WEATHERS)
    v1, v2 = rng.choice(ACTIONS)
    if rng.random() < 0.5:
        w1, w2, v1, v2 = w2, w1, v2, v1
    today, action = (w1, v1) if rng.random() < 0.5 else (w2, v2)
    return (f"Every time it was {w1}, the {a} {v1}. Every time it was {w2}, the {a} {v2}. "
            f"Today it was {today}, so the {a} {action}.")


_BUILDERS: dict[str, Callable[[random.Random, str, str], str]] = {
    "permanence": _permanence,
    "false_belief": _false_belief,
    "conservation": _conservation,
    "causal": _causal,
}


def make_scene(kind: str, rng: random.Random, a: str, b: str) -> str:
    """One scene about creature `a`; `b` is a second creature (or "wind" if there is only one)."""
    if kind not in _BUILDERS:
        raise ValueError(f"Unknown scene kind: {kind}")
    return _BUILDERS[kind](rng, a, b)
