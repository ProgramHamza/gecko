"""Keyed random streams, per-day seeding and the provenance file."""

import dataclasses
import hashlib
import json
import random

from devlm.config import Config, CuriosityConfig, SleepConfig, config_from_dict, config_to_dict
from devlm.memory import EpisodeFactory
from devlm.provenance import config_hash
from devlm.rngs import component_rng, derive_seed, stable_rng
from devlm.run_files import read_json, read_jsonl, run_paths
from devlm.simulation import Simulation, initialise_run
from devlm.sleep import plan_sleep
from devlm.teacher import ScriptedTeacher

from conftest import FakeLearner


def start(cfg, learner=None):
    paths = run_paths(cfg.runs_dir, cfg.run_name)
    learner = learner or FakeLearner()
    initialise_run(cfg, paths, learner)
    return paths, learner, Simulation.open(cfg, paths, learner, ScriptedTeacher())


def test_keyed_streams_depend_only_on_their_key():
    assert stable_rng("a:1:x").random() == stable_rng("a:1:x").random()
    assert component_rng(3, 4, "lessons").random() == component_rng(3, 4, "lessons").random()
    draws = {component_rng(3, d, c).random() for d in (1, 2) for c in ("curiosity", "lessons", "replay")}
    assert len(draws) == 6
    assert derive_seed(1, 2, "training") == derive_seed(1, 2, "training") != derive_seed(1, 3, "training")
    assert 0 <= derive_seed("x") < 2 ** 31


def test_replay_sample_does_not_depend_on_the_rehearsal_settings():
    old, new = EpisodeFactory(1), EpisodeFactory(2)
    old_eps = [old.make("lesson", f"old {i}", "scripted") for i in range(30)]
    fresh = [new.make("lesson", f"new {i}", "scripted") for i in range(10)]
    done = [e.id for e in old_eps]
    plans = []
    for ratio in (0.0, 0.3, 1.0):
        cfg = SleepConfig(replay_ratio=0.5, rehearsal_ratio=ratio)
        plans.append(plan_sleep(old_eps + fresh, done, cfg, [f"story {i}" for i in range(40)],
                                stable_rng("replay"), rehearsal_rng=stable_rng("rehearsal")))
    assert plans[0].replay_texts == plans[1].replay_texts == plans[2].replay_texts
    assert len(plans[0].rehearsal_texts) < len(plans[2].rehearsal_texts)


def test_torch_is_reseeded_every_day_and_children_are_generated_with_keyed_seeds(small_config):
    paths, learner, sim = start(small_config)
    sim.run(3)
    assert learner.reseeds == [derive_seed(small_config.seed, d, "torch") for d in (0, 1, 2, 3)]   # 0 = init
    assert None not in learner.generate_seeds and len(learner.generate_seeds) == len(set(learner.generate_seeds))


def test_no_training_seed_is_ever_reused(small_config):
    """run_sleep used seed + 1 for the growth pass, which equals the next day's training seed."""
    paths, learner, sim = start(small_config)
    sim.run(6)
    assert any(mode == "growth_only" for _, mode in learner.train_calls)        # the growth pass did run
    assert len(learner.train_seeds) == len(set(learner.train_seeds))


def test_resumed_run_matches_a_continuous_run(small_config, tmp_path):
    other = dataclasses.replace(small_config, run_name="continuous")
    continuous = start(other)[2]
    continuous.run(4)
    paths, learner, sim = start(small_config)
    sim.run(2)
    Simulation.open(small_config, paths, FakeLearner(), ScriptedTeacher()).run(2)
    for name in ("memory", "metrics", "sleep", "probes", "metacog"):
        a = read_jsonl(run_paths(other.runs_dir, "continuous").log(name))
        b = read_jsonl(paths.log(name))
        assert a == b, name


def test_two_identical_runs_are_identical(small_config):
    other = dataclasses.replace(small_config, run_name="twin")
    a, b = start(small_config)[0], start(other)[0]
    Simulation.open(small_config, a, FakeLearner(), ScriptedTeacher()).run(3)
    Simulation.open(other, b, FakeLearner(), ScriptedTeacher()).run(3)
    assert read_jsonl(a.memory) == read_jsonl(b.memory)
    assert read_jsonl(a.sleep) == read_jsonl(b.sleep)


def test_run_info_records_versions_config_hash_and_learner_provenance(small_config):
    paths, _, _ = start(small_config)
    info = read_json(paths.run_info)
    canonical = json.dumps(config_to_dict(small_config), sort_keys=True, separators=(",", ":"))
    assert info["config_sha256"] == hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    assert info["learner"] == {"learner": "fake"}
    assert info["python"] and "libraries" in info and "pyyaml" in info["libraries"]
    assert info["child"]["model_revision"] == small_config.child.model_revision
    assert info["teacher"]["seed"] == small_config.teacher.seed
    assert config_hash(dataclasses.replace(small_config, seed=small_config.seed + 1)) != info["config_sha256"]


def test_model_and_tokenizer_revisions_are_pinned_in_the_defaults():
    child = Config().child
    for revision in (child.model_revision, child.tokenizer_revision):
        assert len(revision) == 40 and set(revision) <= set("0123456789abcdef")
    assert config_from_dict({"child": {"model_revision": ""}}).child.model_revision == ""


def test_ollama_default_sampling_is_seeded():
    assert isinstance(Config().teacher.seed, int)


def test_random_module_state_is_not_used_for_choices(small_config):
    random.seed(1)
    a = start(dataclasses.replace(small_config, run_name="r1"))[2]
    a.run(2)
    random.seed(999)
    b = start(dataclasses.replace(small_config, run_name="r2"))[2]
    b.run(2)
    assert read_jsonl(a.paths.memory) == read_jsonl(b.paths.memory)
