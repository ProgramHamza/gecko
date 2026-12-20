"""Everyday scenes: tiny stories in which objects hide, move, get counted and
follow patterns. They give the child experience of the abilities that the
developmental milestone tests check (object permanence, false belief,
conservation, cause and effect).

The scenes deliberately share no weather word, number word, object, container,
action verb or sentence stem with the tests in probes.py (creature names come
from the world, so they may overlap). Passing a test therefore means the idea
carried over to new words and new sentence frames, not that a sentence was
memorised. tests/test_scenes.py checks this disjointness mechanically.

`make_neutral_scene` writes plain meadow vignettes of about the same length, for
the control condition (`world.scene_mode: neutral`): the same amount of text is
trained, replayed and rehearsed, but it contains nothing developmental.
"""

from __future__ import annotations

import random
from typing import Callable

TRIES = 40
SCENE_KINDS = ("permanence", "false_belief", "conservation", "causal")

OBJECTS = (("acorn", "acorns"), ("leaf", "leaves"), ("shell", "shells"),
           ("feather", "feathers"), ("seed", "seeds"), ("button", "buttons"))
HIDING_PLACES = (("hat", "pot"), ("log", "sack"), ("tin", "pocket"), ("drawer", "tub"))
NUMBER_WORDS = ("seven", "eight", "nine", "ten", "eleven", "twelve")
WEATHERS = (("foggy", "cloudy"), ("stormy", "frosty"), ("misty", "dewy"), ("cloudy", "stormy"))
ACTIONS = (("clapped", "twirled"), ("waved", "rolled"), ("hopped", "bowed"), ("giggled", "whistled"))


def _a(noun: str) -> str:
    return ("an " if noun[0] in "aeiou" else "a ") + noun


def _permanence(rng: random.Random, a: str, b: str) -> str:
    noun, _ = rng.choice(OBJECTS)
    place, _ = rng.choice(HIDING_PLACES)
    start = f"The {a} tucked {_a(noun)} beneath the {place} and strolled off."
    if rng.random() < 0.5:
        return f"{start} After a long while, the {noun} was still beneath the {place}."
    return (f"{start} Meanwhile the {b} lifted the {place} and carried off the {noun}. "
            f"At dusk the {noun} was in the paws of the {b}.")


def _false_belief(rng: random.Random, a: str, b: str) -> str:
    """True-belief and false-belief stories in equal measure: the owner either saw the move or did not."""
    noun, _ = rng.choice(OBJECTS)
    first, second = rng.choice(HIDING_PLACES)
    if rng.random() < 0.5:
        first, second = second, first
    tuck = f"The {a} tucked {_a(noun)} into the {first}"
    if rng.random() < 0.5:                                           # true belief: the owner saw it all
        return (f"{tuck} and waited close by. The {b} slid the {noun} into the {second} while the {a} saw it all. "
                f"The {a} checked the {second}, and the {noun} rested in the {second}.")
    start = f"{tuck} and dozed off. The {b} slid the {noun} into the {second}."
    if rng.random() < 0.5:
        return f"{start} On waking, the {a} checked the {first}, but the {noun} was in the {second}."
    return (f"{start} The {a} knew nothing of it, and checked the {first}. "
            f"The {noun} rested in the {second}.")


def _conservation(rng: random.Random, a: str, b: str) -> str:
    noun, plural = rng.choice(OBJECTS)
    i = rng.randrange(1, len(NUMBER_WORDS) - 1)
    n, fewer, more = NUMBER_WORDS[i], NUMBER_WORDS[i - 1], NUMBER_WORDS[i + 1]
    start = f"The {a} lined up {n} {plural}."
    variant = rng.randrange(3)
    if variant == 0:
        return f"{start} The {a} pushed the line wide, and still {n} {plural} lay in the line."
    if variant == 1:
        return f"{start} The {a} removed {_a(noun)}, and {fewer} {plural} remained."
    return f"{start} The {b} set another {noun} beside the line, and {more} {plural} lay in the line."


def _causal(rng: random.Random, a: str, b: str) -> str:
    w1, w2 = rng.choice(WEATHERS)
    v1, v2 = rng.choice(ACTIONS)
    if rng.random() < 0.5:
        w1, w2, v1, v2 = w2, w1, v2, v1
    weather, action = (w1, v1) if rng.random() < 0.5 else (w2, v2)
    return (f"Whenever the weather became {w1}, the {a} {v1}. Whenever the weather became {w2}, the {a} {v2}. "
            f"Next morning the weather became {weather}, and the {a} {action}.")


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


# ---- neutral control vignettes ------------------------------------------------------

_NEUTRAL = (
    "The {a} watched the clouds drift over the hill.",
    "A soft breeze brushed the long grass by the pond.",
    "The {a} sniffed a bright yellow flower near the fence.",
    "Little bees buzzed around the clover all afternoon.",
    "The {b} nibbled a juicy blade of grass by the path.",
    "The {a} and the {b} wandered along the river bank.",
    "A tiny snail crept across a wide green leaf.",
    "Birds chirped from the old oak tree.",
    "The {b} yawned and gazed at the pretty stars.",
    "The {a} gathered soft moss to build a cozy corner.",
    "Warm light filled the quiet meadow.",
    "The meadow was calm.",
    "Soft clover covered the ground.",
    "The {a} liked the smell of fresh grass.",
    "A butterfly drifted past the tall reeds.",
    "The {b} trotted along the winding path.",
    "Dew sparkled on each blade of grass.",
    "The {a} listened to the frogs by the stream and smiled.",
    "Somewhere distant, a gentle bell rang in the village.",
    "The {a} and the {b} shared a quiet moment under the big tree.",
)


def _greedy_fill(pool: list[str], first: str, target_words: int) -> tuple[list[str], int]:
    chosen, length = [first], len(first.split())
    for sentence in pool:
        size = len(sentence.split())
        if sentence is not first and abs(length + size - target_words) < abs(length - target_words):
            chosen.append(sentence)
            length += size
    return chosen, length


def make_neutral_scene(rng: random.Random, a: str, b: str, target_words: int) -> str:
    """A meadow vignette of about `target_words` words that hides, moves, counts and patterns nothing.

    Sentences are added in random order while that brings the length closer to the target; the closest of
    several orders wins, so the length is usually within a word or two of the developmental scene it replaces."""
    pool = [s.format(a=a, b=b) for s in _NEUTRAL]
    best: tuple[int, list[str]] | None = None
    for _ in range(TRIES):
        rng.shuffle(pool)
        first = next((s for s in pool if f"The {a}" in s), pool[0])
        chosen, length = _greedy_fill(pool, first, target_words)
        if best is None or abs(length - target_words) < best[0]:
            best = (abs(length - target_words), chosen)
        if best[0] == 0:
            break
    return " ".join(best[1])
