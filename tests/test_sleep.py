import random

from devlm.config import GrowthConfig, SleepConfig
from devlm.memory import EpisodeFactory
from devlm.sleep import plan_sleep, quantile, run_sleep, should_grow, training_texts

from conftest import FakeLearner


def test_training_text_formats():
    f = EpisodeFactory(1)
    teacher = f.make("teacher", "When it is rainy, the zib hums.", "scripted", "zib-rainy",
                     meta={"question": "Why did the zib hum?"})
    assert training_texts(teacher) == ["Q: Why did the zib hum?\nA: When it is rainy, the zib hums."]
    autobio = f.make("autobio", "On day 1, I learned that x.", "self", "zib-rainy", meta={"day_learned": 1})
    assert training_texts(autobio) == ["On day 1, I learned that x."]     # the test question is never trained
    assert training_texts(f.make("attempt", "dunno", "child")) == []


def test_quantile():
    assert quantile([1, 2, 3, 4, 5], 0.5) == 3
    assert quantile([], 0.5) == float("inf")


def test_plan_takes_unconsolidated_salient_and_surprising_only():
    old, new = EpisodeFactory(1), EpisodeFactory(2)
    consolidated = old.make("lesson", "old lesson", "scripted")
    episodes = [
        consolidated,
        new.make("teacher", "answer", "scripted", meta={"question": "q?"}),
        new.make("observation", "boring", "world", surprise=1.0),
        new.make("observation", "wow", "world", surprise=9.0),
        new.make("attempt", "guess", "child"),
    ]
    cfg = SleepConfig(replay_ratio=1.0, rehearsal_ratio=1.0, surprise_quantile=0.5)
    plan = plan_sleep(episodes, [consolidated.id], cfg, ["story one", "story two"], random.Random(0))
    assert "Q: q?\nA: answer" in plan.new_texts and "wow" in plan.new_texts
    assert "boring" not in plan.new_texts and "guess" not in plan.new_texts
    assert plan.replay_texts == ("old lesson",)
    assert len(plan.rehearsal_texts) == 2
    assert consolidated.id not in plan.episode_ids


def test_plan_respects_max_items():
    f = EpisodeFactory(1)
    episodes = [f.make("lesson", f"lesson {i}", "scripted") for i in range(30)]
    plan = plan_sleep(episodes, [], SleepConfig(max_items=10, holdout_fraction=0.0), ["s"] * 50, random.Random(0))
    assert len(plan.all_texts) <= 10
    assert len(plan.episode_ids) == 10


def test_should_grow():
    cfg = GrowthConfig(grow_loss_threshold=2.0, min_days_between_growth=3)
    assert should_grow(3.0, cfg, day=5, last_growth_day=None)
    assert not should_grow(1.0, cfg, day=5, last_growth_day=None)
    assert not should_grow(3.0, cfg, day=5, last_growth_day=4)
    assert not should_grow(3.0, GrowthConfig(enabled=False), day=5, last_growth_day=None)


def _plan(n=10, **cfg):
    f = EpisodeFactory(1)
    episodes = [f.make("lesson", f"new thing {i}", "scripted") for i in range(n)]
    return plan_sleep(episodes, [], SleepConfig(**cfg), ["story a", "story b", "story c"], random.Random(0))


def test_run_sleep_trains_and_grows_when_still_surprised_on_held_out_memories():
    learner = FakeLearner()
    record = run_sleep(learner, _plan(), SleepConfig(), GrowthConfig(grow_loss_threshold=0.1), 1, None, seed=0)
    assert record["grew"] and record["modules_active"] == 1
    assert record["loss_after"] < record["loss_before"]            # the trained memories are learned...
    assert record["heldout_loss_after"] >= 5.0 - 1e-9              # ...the held-out ones, never trained on, are not
    assert [mode for _, mode in learner.train_calls] == ["full", "growth_only"]


def test_run_sleep_skips_when_nothing_new():
    plan = plan_sleep([], [], SleepConfig(), [], random.Random(0))
    record = run_sleep(FakeLearner(), plan, SleepConfig(), GrowthConfig(), 1, None, seed=0)
    assert record["skipped"] and record["steps"] == 0


def test_growth_only_mode_grows_first_module_automatically():
    learner = FakeLearner()
    record = run_sleep(learner, _plan(), SleepConfig(train_mode="growth_only"),
                       GrowthConfig(grow_loss_threshold=100.0), 1, None, seed=0)
    assert learner.modules == 1 and record["grew"] and record["steps"] > 0


def test_plan_with_day_ignores_old_unpicked_observations():
    old, new = EpisodeFactory(1), EpisodeFactory(2)
    episodes = [old.make("observation", "stale", "world", surprise=9.0),
                new.make("observation", "today", "world", surprise=5.0)]
    plan = plan_sleep(episodes, [], SleepConfig(surprise_quantile=0.0), [], random.Random(0), day=2)
    assert plan.new_texts == ("today",)


def test_scenes_are_rehearsed_as_new_and_old_memories():
    from devlm.memory import Episode
    scene = Episode("d001-0001", 1, "scene", "The mena hid an acorn under the hat.", "world")
    assert training_texts(scene) == [scene.text]
    plan = plan_sleep([scene], [], SleepConfig(), [], random.Random(0))
    assert plan.new_texts == (scene.text,)
    fresh = [Episode(f"d002-000{n}", 2, "scene", f"The tase hid a leaf under the log {n}.", "world") for n in range(4)]
    later = plan_sleep([scene, *fresh], ["d001-0001"], SleepConfig(replay_ratio=1.0), [], random.Random(0))
    assert later.replay_texts == (scene.text,)


# ---- held-out memories and the growth trigger (F11, G11) -------------------------------

def test_a_fifth_of_the_new_memories_is_held_out_and_not_consolidated():
    plan = _plan(n=10)
    assert len(plan.holdout_texts) == 2 and len(plan.new_texts) == 8
    assert not set(plan.holdout_texts) & set(plan.new_texts + plan.replay_texts + plan.rehearsal_texts)
    assert len(plan.episode_ids) == 8                                # held-out episodes stay unconsolidated
    factory = EpisodeFactory(1)
    again = plan_sleep([factory.make("lesson", f"new thing {i}", "scripted") for i in range(10)],
                       plan.episode_ids, SleepConfig(), [], random.Random(0))
    assert set(plan.holdout_texts) <= set(again.new_texts + again.holdout_texts)     # they are tomorrow's new ones


def test_holdout_is_deterministic_for_the_same_stream():
    assert _plan().holdout_texts == _plan().holdout_texts


def test_no_holdout_when_there_are_too_few_memories_or_it_is_switched_off():
    assert _plan(n=4).holdout_texts == () and len(_plan(n=4).new_texts) == 4
    assert _plan(holdout_fraction=0.0).holdout_texts == ()


class Scripted(FakeLearner):
    """Training texts and held-out texts get fixed, chosen surprise values after sleep."""

    def __init__(self, trained: float, held: float):
        super().__init__()
        self.trained_value, self.held_value = trained, held

    def surprise(self, texts):
        return [self.held_value if "held" in t else self.trained_value for t in texts]


def held_plan():
    f = EpisodeFactory(1)
    plan = plan_sleep([f.make("lesson", f"thing {i}", "scripted") for i in range(10)], [], SleepConfig(), [],
                      random.Random(0))
    from dataclasses import replace
    return replace(plan, new_texts=tuple(f"thing {i}" for i in range(8)),
                   holdout_texts=("held 0", "held 1"))


def test_growth_follows_the_held_out_loss_not_the_training_loss():
    memorised = run_sleep(Scripted(trained=0.1, held=3.0), held_plan(), SleepConfig(),
                          GrowthConfig(grow_loss_threshold=2.0), 1, None, seed=0)
    assert memorised["grew"]                                      # training texts memorised, held-out still novel
    generalised = run_sleep(Scripted(trained=3.0, held=0.5), held_plan(), SleepConfig(),
                            GrowthConfig(grow_loss_threshold=2.0), 1, None, seed=0)
    assert not generalised["grew"]                                # training loss high, but held-out loss is low


def test_nothing_held_out_means_no_growth_trigger():
    record = run_sleep(FakeLearner(), _plan(n=3), SleepConfig(), GrowthConfig(grow_loss_threshold=0.0), 1, None,
                       seed=0)
    assert not record["grew"] and record["heldout_n"] == 0 and record["heldout_loss_after"] is None


def test_growth_pass_is_matched_in_steps_and_includes_rehearsal():
    learner = FakeLearner()
    plan = _plan()
    assert plan.rehearsal_texts
    record = run_sleep(learner, plan, SleepConfig(), GrowthConfig(grow_loss_threshold=0.1), 1, None, seed=0)
    assert record["grew"] and record["steps_growth"] == record["steps_main"] > 0
    assert record["steps"] == record["steps_main"] + record["steps_growth"]
    assert learner.train_calls[0][0] == learner.train_calls[1][0] == len(plan.all_texts)


def test_growth_pass_uses_its_own_seed():
    learner = FakeLearner()
    run_sleep(learner, _plan(), SleepConfig(), GrowthConfig(grow_loss_threshold=0.1), 1, None, seed=41)
    assert learner.train_seeds[0] == 41 and learner.train_seeds[1] not in (41, 42)


def test_heldout_fraction_is_validated():
    import pytest
    from devlm.config import ConfigError, config_from_dict
    with pytest.raises(ConfigError, match="holdout_fraction"):
        config_from_dict({"sleep": {"holdout_fraction": 0.9}})
