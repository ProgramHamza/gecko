"""Crashes and restarts: torn log tails, a crash at every step of the evening, a crashed init, partial snapshots, locks."""

import dataclasses
from pathlib import Path

import pytest

from devlm import simulation
from devlm.memory import MemoryStore
from devlm import memory as memory_module
from devlm.run_files import (JSONL_LOGS, RunLock, RunLockedError, read_json, read_jsonl, run_paths)
from devlm.simulation import Simulation, initialise_run
from devlm.teacher import ScriptedTeacher

from conftest import FakeLearner

COMPARED = ("memory", "metrics", "sleep", "probes", "metacog")


class Crash(RuntimeError):
    pass


def start(cfg, learner=None):
    paths = run_paths(cfg.runs_dir, cfg.run_name)
    learner = learner or FakeLearner()
    initialise_run(cfg, paths, learner)
    return paths, Simulation.open(cfg, paths, learner, ScriptedTeacher())


def logs(paths):
    return {name: read_jsonl(paths.log(name)) for name in COMPARED}


def clean_run(cfg, days, name="clean"):
    paths, sim = start(dataclasses.replace(cfg, run_name=name))
    sim.run(days)
    return logs(paths)


# ---- G1: a torn tail in any log does not stop `open` ------------------------------

@pytest.mark.parametrize("log_name", JSONL_LOGS)
def test_torn_tail_in_any_log_is_repaired_by_open(small_config, log_name):
    paths, sim = start(small_config)
    sim.run(2)
    with paths.log(log_name).open("a", encoding="utf-8") as handle:
        handle.write('{"day": 3, "id": "d003-0001", "kind": "obs')
    again = Simulation.open(small_config, paths, FakeLearner(), ScriptedTeacher())
    again.run(1)
    assert logs(paths) == clean_run(small_config, 3)


def test_torn_tail_after_a_complete_unfinished_day(small_config):
    paths, sim = start(small_config)
    sim.run(2)
    append = '{"day": 3, "id": "d003-0001", "kind": "observation", "text": "x", "source": "w"}\n{"day": 3, "te'
    with paths.memory.open("a", encoding="utf-8") as handle:
        handle.write(append)
    Simulation.open(small_config, paths, FakeLearner(), ScriptedTeacher()).run(1)
    assert logs(paths) == clean_run(small_config, 3)


# ---- crash injection at every step of the evening -----------------------------------

def arm_crash(monkeypatch, target: str):
    """Make the next write to `target` (a log file name, 'state.json', 'snapshot', 'diary') raise."""
    real_append, real_write = simulation.append_jsonl, simulation.write_json

    def boom_append(path, records):
        if Path(path).name == target:
            raise Crash(target)
        return real_append(path, records)

    def boom_write(path, obj):
        if Path(path).name == target:
            raise Crash(target)
        return real_write(path, obj)

    monkeypatch.setattr(simulation, "append_jsonl", boom_append)
    monkeypatch.setattr(memory_module, "append_jsonl", boom_append)
    monkeypatch.setattr(simulation, "write_json", boom_write)


@pytest.mark.parametrize("target", ["memory.jsonl", "sleep.jsonl", "probes.jsonl", "metacog.jsonl",
                                    "metrics.jsonl", "state.json"])
def test_crash_between_evening_steps_then_resume_equals_a_clean_run(small_config, monkeypatch, target):
    paths, sim = start(small_config)
    sim.run(2)
    with monkeypatch.context() as patch:
        arm_crash(patch, target)
        with pytest.raises(Crash):
            Simulation.open(small_config, paths, FakeLearner(), ScriptedTeacher()).run(1)
    resumed = Simulation.open(small_config, paths, FakeLearner(), ScriptedTeacher())
    resumed.run(3 - resumed.current_day())
    assert logs(paths) == clean_run(small_config, 3)
    assert paths.snapshot_days() == [0, 1, 2, 3]
    assert read_json(paths.state) == {"day": 3}


class CrashOnDaySnapshot(FakeLearner):
    """Dies half way through writing the day-3 snapshot, leaving a partial file behind."""

    def save(self, path):
        if path.name == "day_003.safetensors":
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('{"memory": {"half', encoding="utf-8")
            raise Crash("snapshot")
        super().save(path)


def test_crash_while_saving_the_snapshot_then_resume(small_config):
    paths, sim = start(small_config)
    sim.run(2)
    with pytest.raises(Crash):
        Simulation.open(small_config, paths, CrashOnDaySnapshot(), ScriptedTeacher()).run(1)
    assert 3 in paths.snapshot_days()                        # the partial file is there, as after a real crash
    Simulation.open(small_config, paths, FakeLearner(), ScriptedTeacher()).run(1)
    assert logs(paths) == clean_run(small_config, 3)
    assert paths.snapshot_days() == [0, 1, 2, 3]


def test_crash_while_writing_the_diary_then_resume(small_config, monkeypatch):
    paths, sim = start(small_config)
    sim.run(2)
    with monkeypatch.context() as patch:
        patch.setattr(simulation, "render_day", lambda *a, **k: (_ for _ in ()).throw(Crash("diary")))
        with pytest.raises(Crash):
            Simulation.open(small_config, paths, FakeLearner(), ScriptedTeacher()).run(1)
    Simulation.open(small_config, paths, FakeLearner(), ScriptedTeacher()).run(1)
    assert logs(paths) == clean_run(small_config, 3)
    assert paths.diary(3).exists()


def test_resume_removes_snapshots_and_diary_of_an_unfinished_day(small_config):
    paths, sim = start(small_config)
    sim.run(2)
    paths.snapshot(5).write_text("stale")
    (paths.snapshots / "day_004.safetensors.tmp").write_text("partial")
    paths.diary(4).write_text("stale")
    Simulation.open(small_config, paths, FakeLearner(), ScriptedTeacher())
    assert paths.snapshot_days() == [0, 1, 2]
    assert not (paths.snapshots / "day_004.safetensors.tmp").exists() and not paths.diary(4).exists()


# ---- G8: a crashed init can be retried without duplicate day-0 rows -------------------

def test_crashed_init_can_be_retried_without_duplicate_day_zero_rows(small_config, monkeypatch):
    paths = run_paths(small_config.runs_dir, small_config.run_name)
    with monkeypatch.context() as patch:
        arm_crash(patch, "state.json")
        with pytest.raises(Crash):
            initialise_run(small_config, paths, FakeLearner())
    assert not paths.state.exists() and read_jsonl(paths.metrics)           # the half-made run is there
    initialise_run(small_config, paths, FakeLearner())
    reference = run_paths(small_config.runs_dir, "reference")
    initialise_run(dataclasses.replace(small_config, run_name="reference"), reference, FakeLearner())
    for name in ("probes", "metrics", "memory", "sleep", "metacog"):
        assert read_jsonl(paths.log(name)) == read_jsonl(reference.log(name)), name
    assert read_json(paths.state) == {"day": 0}


def test_init_still_refuses_to_overwrite_a_finished_run(small_config):
    from devlm.simulation import RunExistsError
    paths, _ = start(small_config)
    with pytest.raises(RunExistsError):
        initialise_run(small_config, paths, FakeLearner())


# ---- G3: one process per run ---------------------------------------------------------

def test_a_second_process_cannot_run_or_init_the_same_run(small_config):
    paths, sim = start(small_config)
    with RunLock(paths.lock):
        with pytest.raises(RunLockedError):
            sim.run(1)
        with pytest.raises(RunLockedError):
            Simulation.open(small_config, paths, FakeLearner(), ScriptedTeacher())
        with pytest.raises(RunLockedError):
            initialise_run(dataclasses.replace(small_config), paths, FakeLearner())
    sim.run(1)                                                             # free again
    assert read_json(paths.state) == {"day": 1}


def test_lock_is_released_after_a_failed_run(small_config):
    paths, sim = start(small_config)

    class Broken(FakeLearner):
        def train(self, *a, **k):
            raise FloatingPointError("loss became nan")

    with pytest.raises(FloatingPointError):
        Simulation.open(small_config, paths, Broken(), ScriptedTeacher()).run(1)
    with RunLock(paths.lock):
        pass


def test_memory_store_ignores_a_torn_tail_but_open_repairs_it(small_config):
    paths, sim = start(small_config)
    sim.run(1)
    count = len(MemoryStore(paths.memory).episodes)
    with paths.memory.open("a", encoding="utf-8") as handle:
        handle.write('{"id": "d002-00')
    assert len(MemoryStore(paths.memory).episodes) == count
    Simulation.open(small_config, paths, FakeLearner(), ScriptedTeacher())
    assert paths.memory.read_text(encoding="utf-8").endswith("}\n")
