"""Sleep: copy selected memories into the weights.

Each night the child replays:
* new salient memories (teacher answers, lessons, autobiographical notes,
  and the more surprising observations) that are not consolidated yet,
* a sample of older consolidated memories (replay, against forgetting),
* stories its own day-0 self wrote (pseudo-rehearsal, to keep its language).

A fifth of the new salient memories is held out: it is not trained on that night (it is tomorrow's new
material). After training, if those held-out memories are still badly predicted, the child has met something
its weights did not generalise to, and it may recruit a new growth module. Judging growth on memories it
has just rehearsed would only measure memorisation.
"""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass
from statistics import fmean
from typing import Iterable, Sequence

from devlm.config import GrowthConfig, SleepConfig
from devlm.memory import Episode
from devlm.protocols import Learner, TrainSpec
from devlm.rngs import derive_seed

SALIENT_KINDS = ("teacher", "lesson", "autobio", "introduction", "scene")
HOLDOUT_MIN_NEW = 5          # with fewer new texts nothing is held out: the sleep step needs them all


@dataclass(frozen=True)
class SleepPlan:
    new_texts: tuple[str, ...]
    replay_texts: tuple[str, ...]
    rehearsal_texts: tuple[str, ...]
    episode_ids: tuple[str, ...]
    holdout_texts: tuple[str, ...] = ()      # not trained on tonight; measured to decide growth

    @property
    def all_texts(self) -> tuple[str, ...]:
        return self.new_texts + self.replay_texts + self.rehearsal_texts


def training_texts(e: Episode) -> list[str]:
    """How one memory is rehearsed. Q/A pairs teach the format the probes use."""
    if e.kind == "teacher":
        question = e.meta.get("question")
        return [f"Q: {question}\nA: {e.text}"] if question else [e.text]
    if e.kind in ("autobio", "lesson", "introduction", "observation", "scene"):    # autobio: narrative note only
        return [e.text]
    return []


def quantile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return float("inf")
    index = min(len(ordered) - 1, max(0, math.floor(q * (len(ordered) - 1) + 0.5)))
    return ordered[index]


def plan_sleep(episodes: Sequence[Episode], consolidated: Iterable[str], cfg: SleepConfig,
               rehearsal_pool: Sequence[str], rng: random.Random, day: int | None = None,
               rehearsal_rng: random.Random | None = None) -> SleepPlan:
    """If `day` is given, only that day's observations are candidates (old unpicked ones are not revisited).

    `rng` draws the replay sample and `rehearsal_rng` (default: the same stream) the rehearsal sample, so
    changing the rehearsal settings never changes which old memories are replayed."""
    done = set(consolidated)
    fresh = [e for e in episodes if e.id not in done]
    salient = [e for e in fresh if e.kind in SALIENT_KINDS]
    observations = [e for e in fresh if e.kind == "observation" and e.surprise is not None
                    and (day is None or e.day == day)]
    threshold = quantile([e.surprise for e in observations], cfg.surprise_quantile)
    chosen = salient + [e for e in observations if e.surprise >= threshold]

    pairs = [(e.id, t) for e in chosen for t in training_texts(e)][: cfg.max_items]
    held_ids = _holdout_ids(pairs, {e.id for e in chosen if e.kind in SALIENT_KINDS and (day is None or e.day == day)}, cfg.holdout_fraction, day)
    holdout_texts = tuple(t for i, t in pairs if i in held_ids)
    pairs = [(i, t) for i, t in pairs if i not in held_ids]
    new_texts = tuple(t for _, t in pairs)
    ids = tuple(dict.fromkeys(i for i, _ in pairs))

    budget = cfg.max_items - len(new_texts)
    old = [t for e in episodes if e.id in done and e.kind in SALIENT_KINDS for t in training_texts(e)]
    replay = _sample(old, min(budget, round(len(new_texts) * cfg.replay_ratio)), rng)
    budget -= len(replay)
    rehearsal = _sample(list(rehearsal_pool), min(budget, round(len(new_texts) * cfg.rehearsal_ratio)),
                        rehearsal_rng or rng)
    return SleepPlan(new_texts, tuple(replay), tuple(rehearsal), ids, holdout_texts)


def _holdout_ids(pairs: Sequence[tuple[str, str]], eligible: set[str], fraction: float,
                 day: int | None) -> set[str]:
    """Episodes to hold out tonight: about `fraction` of the new texts, chosen by a hash of (day, id).

    Only memories made today (when `day` is given) can be held out, so a memory is held back at most one night
    before it is trained on. The choice does not use a random stream, so it never shifts replay or rehearsal draws."""
    if fraction <= 0 or len(pairs) < HOLDOUT_MIN_NEW:
        return set()
    wanted = math.floor(fraction * len(pairs))
    per_episode: dict[str, int] = {}
    for i, _ in pairs:
        if i in eligible:
            per_episode[i] = per_episode.get(i, 0) + 1
    order = sorted(per_episode, key=lambda i: hashlib.sha256(f"holdout:{day}:{i}".encode()).hexdigest())
    held, count = set(), 0
    for i in order:
        if count >= wanted:
            break
        held.add(i)
        count += per_episode[i]
    return held


def _sample(items: list[str], k: int, rng: random.Random) -> list[str]:
    k = max(0, min(k, len(items)))
    return rng.sample(items, k)


def should_grow(loss_after: float | None, cfg: GrowthConfig, day: int, last_growth_day: int | None) -> bool:
    """`loss_after` is the loss on held-out memories; with nothing held out (None) there is no trigger."""
    if not cfg.enabled or loss_after is None or loss_after <= cfg.grow_loss_threshold:
        return False
    return last_growth_day is None or day - last_growth_day >= cfg.min_days_between_growth


def _mean_surprise(learner: Learner, texts: Sequence[str]) -> float | None:
    return fmean(learner.surprise(texts)) if texts else None


def _rounded(value: float | None) -> float | None:
    return None if value is None else round(value, 4)


def run_sleep(learner: Learner, plan: SleepPlan, sleep_cfg: SleepConfig, growth_cfg: GrowthConfig,
              day: int, last_growth_day: int | None, seed: int) -> dict:
    record = {"day": day, "n_new": len(plan.new_texts), "n_replay": len(plan.replay_texts),
              "n_rehearsal": len(plan.rehearsal_texts), "episode_ids": list(plan.episode_ids),
              "heldout_n": len(plan.holdout_texts), "grew": False, "steps": 0, "steps_main": 0,
              "steps_growth": 0, "loss_before": None, "loss_after": None, "heldout_loss_before": None,
              "heldout_loss_after": None}
    if not plan.new_texts:
        return {**record, "modules_active": learner.active_modules(), "skipped": True}

    spec = TrainSpec.from_sleep(sleep_cfg)
    grew = False
    if spec.mode == "growth_only" and learner.active_modules() == 0:
        grew = learner.grow()
        last_growth_day = day
    loss_before = _mean_surprise(learner, plan.new_texts)
    held_before = _mean_surprise(learner, plan.holdout_texts)
    main = learner.train(plan.all_texts, spec, seed=seed)
    loss_after = _mean_surprise(learner, plan.new_texts)
    held_after = _mean_surprise(learner, plan.holdout_texts)
    growth_steps = 0
    if should_grow(held_after, growth_cfg, day, last_growth_day) and learner.grow():
        grew = True
        # The growth pass sees exactly what the main pass saw (same texts, same epochs), so any extra
        # improvement comes from the new module and not from extra steps or less rehearsal.
        extra = learner.train(plan.all_texts, TrainSpec.from_sleep(sleep_cfg, mode="growth_only"),
                              seed=derive_seed(seed, "growth-pass"))
        growth_steps = extra.steps
        loss_after = _mean_surprise(learner, plan.new_texts)
    return {**record, "grew": grew, "steps": main.steps + growth_steps, "steps_main": main.steps,
            "steps_growth": growth_steps, "loss_before": _rounded(loss_before), "loss_after": _rounded(loss_after),
            "heldout_loss_before": _rounded(held_before), "heldout_loss_after": _rounded(held_after),
            "modules_active": learner.active_modules(), "skipped": False}
