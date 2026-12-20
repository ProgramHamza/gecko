import dataclasses

import pytest

from devlm.config import SnapshotConfig
from devlm import metacog
from devlm.memory import MemoryStore
from devlm.report import build_report, learning_speed, write_report
from devlm.run_files import append_jsonl, read_json, read_jsonl, run_paths
from devlm.simulation import RunExistsError, Simulation, initialise_run
from devlm.teacher import ScriptedTeacher

from conftest import FakeLearner


def start(cfg, learner=None):
    paths = run_paths(cfg.runs_dir, cfg.run_name)
    learner = learner or FakeLearner()
    initialise_run(cfg, paths, learner)
    return paths, Simulation.open(cfg, paths, learner, ScriptedTeacher())


def test_init_writes_day_zero(small_config):
    paths, _ = start(small_config)
    assert read_json(paths.state) == {"day": 0}
    assert paths.snapshot(0).exists() and paths.world.exists() and paths.config.exists()
    assert len(read_json(paths.rehearsal)) == small_config.sleep.rehearsal_pool
    metrics = read_jsonl(paths.metrics)
    assert metrics[0]["day"] == 0 and metrics[0]["facts_known"] == 0
    with pytest.raises(RunExistsError):
        initialise_run(small_config, paths, FakeLearner())


def test_days_run_end_to_end_and_child_learns(small_config):
    paths, sim = start(small_config)
    assert sim.run(6) == 6
    assert read_json(paths.state) == {"day": 6}
    metrics = read_jsonl(paths.metrics)
    assert [m["day"] for m in metrics] == list(range(7))
    assert metrics[-1]["facts_known"] > 0
    assert metrics[-1]["facts_introduced"] == len(sim.world.facts)
    kinds = {e.kind for e in MemoryStore(paths.memory).episodes}
    assert {"observation", "question", "attempt", "teacher", "lesson", "autobio", "introduction"} <= kinds
    assert len(read_jsonl(paths.sleep)) == 6
    assert any(r["grew"] for r in read_jsonl(paths.sleep))
    assert read_jsonl(paths.metacog)[-1]["day"] == 6
    assert "## Sleep" in paths.diary(6).read_text(encoding="utf-8")


def test_autobiography_is_written_for_newly_known_facts(small_config):
    paths, sim = start(small_config)
    sim.run(4)
    autobio = [e for e in MemoryStore(paths.memory).episodes if e.kind == "autobio"]
    assert autobio
    assert all(e.text.startswith(f"On day {e.day}, I learned that") for e in autobio)


def test_resume_continues_from_saved_day(small_config):
    paths, sim = start(small_config)
    sim.run(2)
    again = Simulation.open(small_config, paths, FakeLearner(), ScriptedTeacher())
    assert again.run(1) == 3
    assert [m["day"] for m in read_jsonl(paths.metrics)] == [0, 1, 2, 3]


def test_unfinished_day_is_discarded_on_resume(small_config):
    paths, sim = start(small_config)
    sim.run(1)
    append_jsonl(paths.metrics, [{"day": 2, "facts_known": 99}])
    append_jsonl(paths.memory, [{"id": "d002-0001", "day": 2, "kind": "observation", "text": "x", "source": "w"}])
    again = Simulation.open(small_config, paths, FakeLearner(), ScriptedTeacher())
    again.run(1)
    assert [m["day"] for m in read_jsonl(paths.metrics)] == [0, 1, 2]
    assert all(m["facts_known"] != 99 for m in read_jsonl(paths.metrics))


def test_snapshots_are_pruned(small_config):
    cfg = dataclasses.replace(small_config, snapshots=SnapshotConfig(keep_every=2))
    paths, sim = start(cfg)
    sim.run(5)
    assert paths.snapshot_days() == [0, 2, 4, 5]


def test_report_has_every_section(small_config):
    paths, sim = start(small_config)
    sim.run(4)
    page = build_report(paths)
    for heading in ("Learning curve", "Knowledge map", "Learning to learn", "Developmental milestones",
                    "Self-knowledge", "Growth", "Diary"):
        assert heading in page
    write_report(paths)
    assert paths.report.exists()
    rows = learning_speed(sim.world, {}, last_day=4)
    assert len(rows) == len(sim.world.creatures)


def test_run_requires_teacher(small_config):
    paths = run_paths(small_config.runs_dir, small_config.run_name)
    initialise_run(small_config, paths, FakeLearner())
    with pytest.raises(RuntimeError, match="teacher"):
        Simulation.open(small_config, paths, FakeLearner(), None).run(1)


# ---- metric validity ---------------------------------------------------------------

def test_one_autobiography_per_fact_written_on_its_first_known_day(small_config):
    paths, sim = start(small_config)
    sim.run(8)
    autobio = [e for e in MemoryStore(paths.memory).episodes if e.kind == "autobio"]
    fact_ids = [e.fact_id for e in autobio]
    assert fact_ids and len(fact_ids) == len(set(fact_ids))
    table = metacog.knowledge_table(read_jsonl(paths.probes))
    for e in autobio:
        fact = sim.world.fact(e.fact_id)
        assert metacog.first_known_day(table, e.fact_id, after=fact.introduced_day) == e.day
        assert "when_question" not in e.meta


def test_oscillating_fact_gets_no_second_autobiography(small_config):
    paths, sim = start(small_config)
    fact = sim.world.facts[0]
    factory = metacog_factory(5)
    first = {fact.id: {1: False, 2: True, 3: False, 4: False, 5: True}}
    written = sim._autobiography(5, first, factory)
    assert written == []                                   # first known day was 2, not 5
    table = {fact.id: {1: False, 2: True}}
    again = sim._autobiography(2, table, metacog_factory(2))
    assert [e.fact_id for e in again] == [fact.id]


def metacog_factory(day):
    from devlm.memory import EpisodeFactory
    return EpisodeFactory(day)


def test_control_accuracy_is_computed_on_the_control_creatures_only(small_config):
    paths, sim = start(small_config)
    sim.run(3)
    control_ids = {f.id for f in sim.world.control_facts}
    assert len(control_ids) >= 6
    probes = read_jsonl(paths.probes)
    for m in read_jsonl(paths.metrics):
        mine = [r["correct"] for r in probes if r["day"] == m["day"] and r["fact_id"] in control_ids]
        assert m["control_accuracy"] == pytest.approx(sum(mine) / len(mine), abs=1e-4)
        assert m["controls_total"] == len(control_ids) and "control_chance" in m
    assert read_jsonl(paths.metrics)[-1]["control_chance"] == pytest.approx(0.25)


def test_metrics_report_cloze_and_qa_separately_next_to_both_correct(small_config):
    paths, sim = start(small_config)
    sim.run(6)
    last = read_jsonl(paths.metrics)[-1]
    for key in ("fact_accuracy", "fact_accuracy_cloze", "fact_accuracy_qa", "facts_known_cloze",
                "facts_known_qa", "prearrival_accuracy"):
        assert key in last
    assert last["facts_known"] <= min(last["facts_known_cloze"], last["facts_known_qa"])
    probes = [r for r in read_jsonl(paths.probes) if r["day"] == 6 and r["category"] == "fact"]
    assert all("raw_correct" in r and "raw_margin" in r and "chance" in r for r in probes)


def test_forgotten_never_lists_controls_or_unintroduced_facts(small_config):
    paths, sim = start(small_config)
    control = sim.world.control_facts[0]
    later = [f for f in sim.world.facts if f.introduced_day > 1][0]
    introduced = [f for f in sim.world.facts if f.introduced_day == 1][0]
    table = {control.id: {0: True, 1: False}, later.id: {0: True, 1: False}, introduced.id: {0: True, 1: False}}
    metrics = sim._metrics(1, [], table, None, None, [])
    assert metrics["forgotten"] == [introduced.id]


def test_neutral_scene_control_matches_training_volume_and_replay(small_config):
    """scene_mode neutral keeps the number and length of scenes, so every night trains the same amount."""
    from devlm.config import WorldConfig
    records = {}
    for mode in ("developmental", "neutral"):
        cfg = dataclasses.replace(small_config, run_name=mode,
                                  world=dataclasses.replace(small_config.world, scene_mode=mode))
        paths, sim = start(cfg)
        sim.run(5)
        records[mode] = read_jsonl(paths.sleep)
    keys = ("n_new", "n_replay", "n_rehearsal", "steps")
    for dev, neutral in zip(records["developmental"], records["neutral"]):
        assert [dev[k] for k in keys] == [neutral[k] for k in keys]
    scene_texts = {m: [e.text for e in MemoryStore(run_paths(small_config.runs_dir, m).memory).episodes
                       if e.kind == "scene"] for m in records}
    assert len(scene_texts["developmental"]) == len(scene_texts["neutral"]) > 0
    assert scene_texts["developmental"] != scene_texts["neutral"]


def test_held_out_memories_are_not_trained_on_that_night_but_are_consolidated_later(small_config):
    cfg = dataclasses.replace(small_config, sleep=dataclasses.replace(small_config.sleep, holdout_fraction=0.4))
    paths = run_paths(cfg.runs_dir, cfg.run_name)
    learner = FakeLearner()
    initialise_run(cfg, paths, learner)
    sim = Simulation.open(cfg, paths, learner, ScriptedTeacher())
    sim.run(3)
    sleeps = {r["day"]: r for r in read_jsonl(paths.sleep)}
    first = sleeps[1]
    assert first["heldout_n"] > 0
    salient = {e.id for e in MemoryStore(paths.memory).episodes
               if e.day == 1 and e.kind in ("lesson", "teacher", "scene", "introduction")}   # autobio notes are written after sleep
    held_back = salient - set(first["episode_ids"])
    assert len(held_back) == first["heldout_n"]                      # one text per episode here
    later = {i for day in (2, 3) for i in sleeps[day]["episode_ids"]}
    assert held_back <= later                                       # trained on a later night
    assert all(r["steps_growth"] in (0, r["steps_main"]) for r in sleeps.values())
