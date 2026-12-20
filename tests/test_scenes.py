"""Scenes must teach the milestone abilities with different words, and the control must be matched."""

import random
import re

import pytest

from devlm.config import ConfigError, WorldConfig, config_from_dict
from devlm.probes import MILESTONES, _ACTIONS, _CONTAINERS, _NUMBERS, _WEATHERS
from devlm.scenes import SCENE_KINDS, make_neutral_scene, make_scene
from devlm.world import World, build_world

NAMES = ("mena", "tase")
FUNCTION_WORDS = {"the", "a", "an", "and", "in", "to", "of", "it", "was", "were", "at", "on", "by", "as",
                  "up", "is", "did", "not"}


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower())) - set(NAMES)


def probe_vocabulary() -> set[str]:
    vocab = set()
    for questions in MILESTONES.values():
        for prompt, choices, _ in questions:
            vocab |= words(re.sub(r"\{[a-z0-9_]+\}", " ", prompt))
            for choice in choices:
                vocab |= words(re.sub(r"\{[a-z0-9_]+\}", " ", choice))
    for table in (_CONTAINERS, _NUMBERS, _WEATHERS, _ACTIONS):
        for row in table:
            for value in row:
                vocab |= words(value)
    return vocab - FUNCTION_WORDS


def scene_texts(kind: str, count: int = 300) -> list[str]:
    return [make_scene(kind, random.Random(seed), *NAMES) for seed in range(count)]


@pytest.mark.parametrize("kind", SCENE_KINDS)
def test_scene_vocabulary_shares_no_word_or_stem_with_the_milestone_probes(kind):
    scene_words = set().union(*(words(t) for t in scene_texts(kind))) - FUNCTION_WORDS
    assert not scene_words & probe_vocabulary(), scene_words & probe_vocabulary()


def test_neutral_vignettes_share_no_probe_word_either():
    texts = [make_neutral_scene(random.Random(s), *NAMES, target_words=25) for s in range(100)]
    assert not set().union(*(words(t) for t in texts)) & probe_vocabulary()


@pytest.mark.parametrize("kind", SCENE_KINDS)
def test_scenes_are_complete_sentences(kind):
    for text in scene_texts(kind, 60):
        assert "{" not in text and text.endswith(".") and NAMES[0] in text


def test_belief_scenes_are_balanced_between_true_and_false_belief():
    texts = scene_texts("false_belief", 400)
    true_belief = [t for t in texts if "saw it all" in t]
    assert 0.4 < len(true_belief) / len(texts) < 0.6
    for t in texts:
        first, second = re.search(r"into the (\w+)", t).group(1), re.search(r"slid the \w+ into the (\w+)", t).group(1)
        checked = re.search(r"checked the (\w+)", t).group(1)
        assert checked == (second if "saw it all" in t else first)
        assert first != second


def test_permanence_scenes_cover_staying_and_being_taken():
    texts = scene_texts("permanence", 100)
    assert any("still beneath" in t for t in texts) and any("carried off" in t for t in texts)


def test_conservation_numbers_are_consistent():
    order = ["seven", "eight", "nine", "ten", "eleven", "twelve"]
    for t in scene_texts("conservation", 100):
        start = next(w for w in order if f"lined up {w} " in t)
        if "removed" in t:
            assert order[order.index(start) - 1] in t.split("removed")[1]
        elif "set another" in t:
            assert order[order.index(start) + 1] in t.split("set another")[1]
        else:
            assert t.count(start) == 2


def test_unknown_scene_kind_is_rejected():
    with pytest.raises(ValueError):
        make_scene("dancing", random.Random(0), *NAMES)


# ---- scene_mode: developmental / neutral / none ------------------------------------

def make(**kw):
    return build_world(WorldConfig(**kw))


def scenes_of(world, days=range(1, 13)):
    return [ev for day in days for ev in world.day_events(day).events if ev.kind == "scene"]


def test_scene_mode_defaults_to_developmental_and_is_validated():
    assert WorldConfig().scene_mode == "developmental"
    with pytest.raises(ConfigError, match="scene_mode"):
        config_from_dict({"world": {"scene_mode": "weird"}})
    assert make().scene_mode == "developmental"


def test_none_mode_has_no_scenes_and_keeps_the_observations():
    none, dev = make(scene_mode="none"), make(scene_mode="developmental")
    assert not scenes_of(none) and scenes_of(dev)
    for day in range(1, 8):
        assert tuple(e for e in dev.day_events(day).events if e.kind != "scene") == none.day_events(day).events


def test_neutral_mode_matches_count_creatures_and_length():
    dev, neutral = make(scene_mode="developmental"), make(scene_mode="neutral")
    for day in range(1, 13):
        d, n = ([e for e in w.day_events(day).events if e.kind == "scene"] for w in (dev, neutral))
        assert len(d) == len(n) == 3
        assert [e.subject for e in d] == [e.subject for e in n]
        for dev_scene, neutral_scene in zip(d, n):
            assert abs(len(dev_scene.text.split()) - len(neutral_scene.text.split())) <= 2
    total_dev = sum(len(e.text.split()) for e in scenes_of(dev))
    total_neutral = sum(len(e.text.split()) for e in scenes_of(neutral))
    assert abs(total_dev - total_neutral) / total_dev < 0.05


def test_neutral_scenes_contain_nothing_developmental_and_no_world_rules():
    banned = ("hid", "tucked", "moved", "slid", "lined", "removed", "another", "whenever", "weather", "checked",
              "glow", "hum", "hums", "hummed", "blue", "float", "rock", "spin", "asleep", "bigger", "sing", "jump",
              "touch", "fed", "feed")
    for ev in scenes_of(make(scene_mode="neutral")):
        assert not words(ev.text) & set(banned), ev.text
        assert ev.fact_id is None and ev.effect_base is None


def test_scene_mode_does_not_change_the_observations_and_round_trips():
    for mode in ("developmental", "neutral", "none"):
        world = make(scene_mode=mode)
        assert World.from_dict(world.to_dict()) == world
        for day in range(1, 5):
            assert ([e for e in world.day_events(day).events if e.kind != "scene"]
                    == [e for e in make(scene_mode="none").day_events(day).events])


def test_scenes_are_reproducible_in_every_mode():
    for mode in ("developmental", "neutral"):
        world = make(scene_mode=mode)
        assert scenes_of(world) == scenes_of(make(scene_mode=mode))


def test_zero_scenes_per_day_still_means_no_scenes():
    assert not scenes_of(make(scenes_per_day=0, scene_mode="neutral"))
