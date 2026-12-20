"""Keyed random streams: every component draws from its own stream, so changing one
(for example the curiosity strategy) never shifts the random choices of another.
"""

from __future__ import annotations

import hashlib
import random


def _digest(key: str) -> int:
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:16], 16)


def stable_rng(key: str) -> random.Random:
    """A generator that depends only on `key` (not on Python's hash seed or on other streams)."""
    return random.Random(_digest(key))


def derive_seed(*parts: object) -> int:
    """A 31-bit integer seed derived from the parts, e.g. derive_seed(seed, day, "training")."""
    return _digest(":".join(str(p) for p in parts)) % (2 ** 31)


def component_rng(seed: int, day: int, component: str) -> random.Random:
    """The stream for one component on one day (curiosity, lessons, replay, rehearsal, ...)."""
    return stable_rng(f"{seed}:{day}:{component}")
