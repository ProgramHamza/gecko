"""Curiosity: the child picks what to ask about, from its own prediction error.

The child does not need to "reason" to be curious. Every observation gets a
surprise score (how badly the model predicted that sentence). The strategies:

* surprise          - ask about the most surprising things today.
* learning_progress - rank topics by how much their surprise has changed between
                      two windows of days: dropping fast (it is learning this) or
                      rising (it is forgetting this) both score high, standing still
                      scores zero, and a topic never seen before gets a fixed
                      exploration bonus (`exploration_bonus`) instead of absolute
                      priority. This is the "learning progress" idea from
                      intrinsic-motivation research and avoids getting stuck on noise.
* random            - control condition.

A topic is a hidden rule (its fact id) or, for events without a rule, a (creature, context)
pair, so there are few topics. Questions are deduplicated by their rendered text.
"""

from __future__ import annotations

import random
from collections import defaultdict
from statistics import fmean
from typing import Iterable, Mapping, Sequence

from devlm.config import CuriosityConfig
from devlm.memory import Episode
from devlm.world import CONDITION_BY_KEY, STILL


def topic_key(episode: Episode) -> str:
    if episode.fact_id:
        return episode.fact_id
    return f"event:{episode.meta.get('subject')}:{episode.meta.get('context')}"


def surprise_history(episodes: Iterable[Episode]) -> dict[str, list[tuple[int, float]]]:
    history: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for e in episodes:
        if e.kind == "observation" and e.surprise is not None:
            history[topic_key(e)].append((e.day, float(e.surprise)))
    return dict(history)


def learning_progress(points: Sequence[tuple[int, float]], day: int, window: int) -> float | None:
    """Drop in mean surprise between the previous window and the latest window (positive = improving)."""
    recent = [s for d, s in points if day - window < d <= day]
    older = [s for d, s in points if day - 2 * window < d <= day - window]
    if not recent or not older:
        return None
    return fmean(older) - fmean(recent)


def _priority(e: Episode, history: Mapping[str, Sequence[tuple[int, float]]], day: int,
              cfg: CuriosityConfig) -> float:
    """Unseen topics: the exploration bonus. Seen topics: how much their surprise moved (either way)."""
    key = topic_key(e)
    if key not in history:
        return cfg.exploration_bonus
    value = learning_progress(list(history[key]) + [(day, float(e.surprise))], day, cfg.window)
    return abs(value) if value is not None else 0.0


def _first_distinct(ranked: Iterable[Episode], k: int) -> list[Episode]:
    """The first k episodes whose question text has not been picked yet."""
    picked, seen = [], set()
    for e in ranked:
        question = why_question(e)
        if question in seen:
            continue
        seen.add(question)
        picked.append(e)
        if len(picked) == k:
            break
    return picked


def select_observations(today: Sequence[Episode], past: Iterable[Episode], day: int,
                        cfg: CuriosityConfig, rng: random.Random) -> list[Episode]:
    """Choose up to cfg.questions_per_day of today's observations to ask the teacher about."""
    candidates: dict[str, Episode] = {}
    for e in today:
        if e.kind != "observation" or e.surprise is None:
            continue
        key = topic_key(e)
        if key not in candidates or e.surprise > candidates[key].surprise:
            candidates[key] = e
    pool = list(candidates.values())
    k = min(cfg.questions_per_day, len(pool))
    if k == 0:
        return []
    if cfg.strategy == "random":
        return _first_distinct(rng.sample(pool, len(pool)), k)
    if cfg.strategy == "surprise":
        return _first_distinct(sorted(pool, key=lambda e: (-e.surprise, e.id)), k)
    history = surprise_history(past)
    ranked = sorted(pool, key=lambda e: (-_priority(e, history, day, cfg), -e.surprise, e.id))
    return _first_distinct(ranked, k)


def why_question(episode: Episode) -> str:
    subject, effect = episode.meta.get("subject"), episode.meta.get("effect")
    context = CONDITION_BY_KEY.get(str(episode.meta.get("context")))
    if effect == STILL.base and context is not None:
        return f"Why did the {subject} {effect} {context.when}?"      # otherwise every context asks the same thing
    return f"Why did the {subject} {effect}?"
