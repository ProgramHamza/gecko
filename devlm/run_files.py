"""Where a run keeps its files, plus small JSON / JSONL helpers."""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

log = logging.getLogger(__name__)

JSONL_LOGS = ("memory", "sleep", "probes", "metacog", "metrics")
_SNAPSHOT_RE = re.compile(r"^day_(\d{3,})\.safetensors$")


@dataclass(frozen=True)
class RunPaths:
    root: Path

    @property
    def config(self) -> Path:
        return self.root / "config.yaml"

    @property
    def world(self) -> Path:
        return self.root / "world.json"

    @property
    def state(self) -> Path:
        return self.root / "state.json"

    @property
    def lock(self) -> Path:
        return self.root / ".lock"

    @property
    def run_info(self) -> Path:
        return self.root / "run_info.json"

    @property
    def rehearsal(self) -> Path:
        return self.root / "rehearsal.json"

    @property
    def memory(self) -> Path:
        return self.root / "memory.jsonl"

    @property
    def sleep(self) -> Path:
        return self.root / "sleep.jsonl"

    @property
    def probes(self) -> Path:
        return self.root / "probes.jsonl"

    @property
    def metacog(self) -> Path:
        return self.root / "metacog.jsonl"

    @property
    def metrics(self) -> Path:
        return self.root / "metrics.jsonl"

    @property
    def diary_dir(self) -> Path:
        return self.root / "diary"

    @property
    def snapshots(self) -> Path:
        return self.root / "snapshots"

    @property
    def report(self) -> Path:
        return self.root / "report.html"

    def diary(self, day: int) -> Path:
        return self.diary_dir / f"day_{day:03d}.md"

    def snapshot(self, day: int) -> Path:
        return self.snapshots / f"day_{day:03d}.safetensors"

    def log(self, name: str) -> Path:
        if name not in JSONL_LOGS:
            raise ValueError(f"Unknown log: {name}")
        return self.root / f"{name}.jsonl"

    def snapshot_days(self) -> list[int]:
        if not self.snapshots.exists():
            return []
        days = []
        for entry in self.snapshots.iterdir():
            match = _SNAPSHOT_RE.match(entry.name)
            if match:
                days.append(int(match.group(1)))
        return sorted(days)


def run_paths(runs_dir: str | Path, run_name: str) -> RunPaths:
    return RunPaths(Path(runs_dir) / run_name)


def _tmp_path(path: Path) -> Path:
    """A temporary name next to `path` that no other process shares."""
    return path.with_suffix(path.suffix + f".{os.getpid()}.tmp")


def append_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
    lines = [json.dumps(dict(r), ensure_ascii=False) for r in records]
    if not lines:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def _parse_jsonl(path: Path) -> tuple[list[dict[str, Any]], bool]:
    """Returns (records, torn_tail). A broken *last* line (crash mid-write) is reported, not raised.

    Records end at "\\n" only: str.splitlines() would also split on U+2028, U+2029 and U+0085, which
    json.dumps(ensure_ascii=False) leaves unescaped inside strings."""
    if not path.exists():
        return [], False
    lines = [(n, line) for n, line in enumerate(path.read_text(encoding="utf-8").split("\n"), start=1)
             if line.strip()]
    records = []
    for index, (number, line) in enumerate(lines):
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:
            if index == len(lines) - 1:
                return records, True
            raise ValueError(f"{path}:{number} is not valid JSON: {exc}") from exc
    return records, False


def read_jsonl(path: Path, tolerate_torn_tail: bool = True) -> list[dict[str, Any]]:
    """All records. A half-written last line is skipped with a warning (resuming the run repairs the file)."""
    records, torn = _parse_jsonl(path)
    if torn:
        if not tolerate_torn_tail:
            raise ValueError(f"{path} ends with a half-written line; resume the run to repair it")
        log.warning("%s ends with a half-written line; ignoring it (resume the run to repair the file)", path)
    return records


def drop_records_after(path: Path, day: int) -> int:
    """Remove records with record['day'] > day and any half-written last line (left by a crashed day)."""
    records, torn = _parse_jsonl(path)
    kept = [r for r in records if int(r.get("day", 0)) <= day]
    removed = len(records) - len(kept) + int(torn)
    if removed:
        tmp = _tmp_path(path)
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
        os.replace(tmp, path)
    return removed


def repair_run(paths: RunPaths, last_finished_day: int) -> int:
    """Undo what a crashed day left behind: its log records, a half-written line, snapshots and diary pages.

    Returns how many records and files were removed. Call with the run lock held."""
    removed = sum(drop_records_after(paths.log(name), last_finished_day) for name in JSONL_LOGS)
    for day in paths.snapshot_days():
        if day > last_finished_day:
            paths.snapshot(day).unlink(missing_ok=True)
            removed += 1
    if paths.snapshots.exists():
        for leftover in paths.snapshots.glob("*.tmp"):
            leftover.unlink(missing_ok=True)
            removed += 1
    if paths.diary_dir.exists():
        for page in paths.diary_dir.glob("day_*.md"):
            if int(page.stem.split("_")[1]) > last_finished_day:
                page.unlink(missing_ok=True)
                removed += 1
    return removed


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(path)
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Missing run file: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc


class RunLockedError(RuntimeError):
    """Another process is working on this run."""


def _lock_file(handle) -> None:
    if os.name == "nt":
        import msvcrt
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock_file(handle) -> None:
    if os.name == "nt":
        import msvcrt
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


class RunLock:
    """Exclusive, non-blocking lock on a run folder (`.lock`). The operating system drops it if the process dies,
    so a crash never leaves a stale lock behind."""

    def __init__(self, path: Path) -> None:
        self._path = Path(path)
        self._handle = None

    def acquire(self) -> "RunLock":
        self._path.parent.mkdir(parents=True, exist_ok=True)
        handle = self._path.open("a+b")
        try:
            _lock_file(handle)
        except OSError as exc:
            handle.close()
            raise RunLockedError(f"The run in {self._path.parent} is in use by another process (lock file "
                                 f"{self._path.name}). Wait for it to finish, or stop it first.") from exc
        self._handle = handle
        return self

    def release(self) -> None:
        if self._handle is not None:
            try:
                _unlock_file(self._handle)
            finally:
                self._handle.close()
                self._handle = None

    def __enter__(self) -> "RunLock":
        return self.acquire()

    def __exit__(self, *exc_info) -> None:
        self.release()
