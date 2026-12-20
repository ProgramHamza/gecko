import logging

import pytest

from devlm.run_files import (RunLock, RunLockedError, RunPaths, append_jsonl, drop_records_after, read_json,
                             read_jsonl, repair_run, write_json)


def test_jsonl_round_trip_and_missing_file(tmp_path):
    path = tmp_path / "x.jsonl"
    assert read_jsonl(path) == []
    append_jsonl(path, [{"day": 1}, {"day": 2}])
    append_jsonl(path, [])
    assert read_jsonl(path) == [{"day": 1}, {"day": 2}]


def test_corrupt_middle_line_is_an_error(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text('{"day": 1}\n{broken\n{"day": 2}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=":2 is not valid JSON"):
        read_jsonl(path)


def test_half_written_last_line_is_skipped_by_readers_and_repaired_on_resume(tmp_path, caplog):
    path = tmp_path / "x.jsonl"
    path.write_text('{"day": 1}\n{"day": 2}\n{"day": 3, "te', encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        assert read_jsonl(path) == [{"day": 1}, {"day": 2}]
    assert "half-written" in caplog.text
    with pytest.raises(ValueError, match="half-written"):
        read_jsonl(path, tolerate_torn_tail=False)
    assert drop_records_after(path, 1) == 2
    assert read_jsonl(path) == [{"day": 1}]
    assert drop_records_after(path, 1) == 0


def test_json_helpers_and_paths(tmp_path):
    path = tmp_path / "s.json"
    write_json(path, {"day": 3})
    assert read_json(path) == {"day": 3}
    with pytest.raises(FileNotFoundError):
        read_json(tmp_path / "none.json")
    paths = RunPaths(tmp_path)
    assert paths.snapshot_days() == []
    paths.snapshots.mkdir()
    (paths.snapshots / "day_002.safetensors").write_text("x")
    (paths.snapshots / "notes.txt").write_text("x")
    assert paths.snapshot_days() == [2]
    with pytest.raises(ValueError):
        paths.log("nope")


def test_line_separators_inside_text_do_not_split_records(tmp_path):
    """str.splitlines() also splits on U+2028, U+2029 and U+0085; JSONL records end at "\\n" only."""
    path = tmp_path / "x.jsonl"
    records = [{"day": 1, "text": "a\u2028b\u2029c\u0085d\x0be\x0cf\x1cg"}, {"day": 2, "text": "plain"}]
    append_jsonl(path, records)
    assert read_jsonl(path) == records
    assert drop_records_after(path, 1) == 1 and read_jsonl(path) == records[:1]


def test_atomic_writes_leave_no_temporary_file_behind(tmp_path):
    write_json(tmp_path / "a.json", {"x": 1})
    path = tmp_path / "x.jsonl"
    append_jsonl(path, [{"day": 1}, {"day": 2}])
    drop_records_after(path, 1)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.json", "x.jsonl"]


def test_run_lock_is_exclusive_and_released_afterwards(tmp_path):
    lock = tmp_path / "run" / ".lock"
    with RunLock(lock):
        with pytest.raises(RunLockedError, match="another process"):
            RunLock(lock).acquire()
    with RunLock(lock):                       # free again after the first holder left
        pass


def test_run_lock_is_released_when_the_block_fails(tmp_path):
    lock = tmp_path / ".lock"
    with pytest.raises(KeyError):
        with RunLock(lock):
            raise KeyError("boom")
    with RunLock(lock):
        pass


def test_repair_run_drops_unfinished_day_and_leftovers(tmp_path):
    paths = RunPaths(tmp_path)
    for name in ("memory", "sleep", "probes", "metacog", "metrics"):
        append_jsonl(paths.log(name), [{"day": 1}, {"day": 2}])
    (paths.root / "memory.jsonl").open("a", encoding="utf-8").write('{"day": 2, "tex')
    paths.snapshots.mkdir()
    for name in ("day_001.safetensors", "day_002.safetensors", "day_003.safetensors", "day_003.safetensors.tmp",
                 "day_000.safetensors"):
        (paths.snapshots / name).write_text("x")
    paths.diary_dir.mkdir()
    for day in (1, 2):
        paths.diary(day).write_text("d")
    assert repair_run(paths, 1) >= 6
    assert [r["day"] for r in read_jsonl(paths.metrics)] == [1]
    assert paths.snapshot_days() == [0, 1]
    assert not (paths.snapshots / "day_003.safetensors.tmp").exists()
    assert not paths.diary(2).exists() and paths.diary(1).exists()
    assert repair_run(paths, 1) == 0
