"""Run a controlled comparison: the same worlds and seeds under different scene modes.

    python -m experiments.run_matrix plan   exp1            # print the matrix, config files and disk estimate
    python -m experiments.run_matrix launch exp1            # write configs, start the missing runs in tmux
    python -m experiments.run_matrix status exp1            # per run: not started / running / finished / failed
    python -m experiments.run_matrix stop   exp1            # kill this experiment's tmux sessions

Design. A replicate k uses world.seed = 100 + k and seed = 1000 + k for every condition, so conditions differ only
in world.scene_mode (developmental, neutral = the matched control, none). Every run uses the scripted teacher and
the CPU. Each run lives in its own detached tmux session `gecko_<exp>_<condition>_s<k>` and logs to
`logs/<exp>/<run>.log`; when the process ends, its exit code is written to `logs/<exp>/<run>.exit`.

Snapshots. `snapshots.keep_every` is set to KEEP_EVERY, larger than any run is long. The simulation then keeps only
day 0 and the newest day (a snapshot is about 276 MB), so a finished run holds two snapshots and a run in progress
at most three for a moment. Analysis needs the logs only, not the snapshots.

Stop and resume. The simulation writes its state file after each finished day and repairs a half-finished day when
it is opened again. `stop` therefore only kills the sessions; `launch` later resumes every unfinished run from its
last finished day with `start --days <days left>`. Finished runs are skipped, so `launch` can be repeated safely.

Run only what the machine can spare: each job uses `--threads` threads and `--parallel` jobs run at once.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from devlm.config import Config, ConfigError, load_config, save_config, validate
from devlm.run_files import read_json

CONDITIONS = ("developmental", "neutral", "none")
DEFAULT_REPLICATES = 8
DEFAULT_DAYS = 30
WORLD_SEED_BASE = 100
SEED_BASE = 1000
KEEP_EVERY = 10_000
SNAPSHOT_BYTES = 275_650_540          # size of one snapshot of the default child model (all days are equal)
LOG_BYTES_PER_RUN = 5_000_000         # jsonl logs, diary and report of a 30-day run, rounded up
NICE_LEVEL = 19
NAME_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")
MAX_NAME_LENGTH = 64
STOP_MARKER = "STOP"

NOT_STARTED, RUNNING, FINISHED, FAILED, INTERRUPTED = "not started", "running", "finished", "failed", "interrupted"
STARTABLE = (NOT_STARTED, INTERRUPTED, FAILED)

Runner = Callable[[Sequence[str]], tuple[int, str]]
Sleeper = Callable[[float], None]
Out = Callable[[str], None]


def run_process(argv: Sequence[str]) -> tuple[int, str]:
    """The only place that starts an external program (tmux). Tests replace it."""
    try:
        done = subprocess.run(list(argv), capture_output=True, text=True, check=False)
    except OSError as exc:
        return 127, f"{argv[0]}: {exc}"
    return done.returncode, (done.stdout + done.stderr).strip()


@dataclass(frozen=True)
class Settings:
    exp: str
    base_config: Path
    root: Path = field(default_factory=Path.cwd)
    conditions: tuple[str, ...] = CONDITIONS
    replicates: int = DEFAULT_REPLICATES
    days: int = DEFAULT_DAYS
    parallel: int = 3
    threads: int = 4
    python: str = sys.executable
    keep_every: int = KEEP_EVERY
    poll_seconds: float = 30.0

    def __post_init__(self) -> None:
        longest = f"{self.exp}-{max(CONDITIONS, key=len)}-s{max(self.replicates - 1, 0)}"
        problems = [
            (NAME_PATTERN.match(self.exp) is not None,
             "experiment name may only contain letters, digits, '-' and '_'"),
            (len(longest) <= MAX_NAME_LENGTH,
             f"experiment name too long: run names must stay within {MAX_NAME_LENGTH} characters"),
            (bool(self.conditions) and all(c in CONDITIONS for c in self.conditions),
             f"conditions must be chosen from {CONDITIONS}"),
            (self.replicates >= 1, "replicates must be >= 1"),
            (self.days >= 1, "days must be >= 1"),
            (self.parallel >= 1, "parallel must be >= 1"),
            (self.threads >= 1, "threads must be >= 1"),
            (self.keep_every >= 1, "keep-every must be >= 1"),
        ]
        errors = [text for ok, text in problems if not ok]
        if errors:
            raise ValueError("; ".join(errors))

    @property
    def results_dir(self) -> Path:
        return self.root / "experiments" / "results" / self.exp

    @property
    def config_dir(self) -> Path:
        return self.results_dir / "configs"

    @property
    def logs_dir(self) -> Path:
        return self.root / "logs" / self.exp


@dataclass(frozen=True)
class RunSpec:
    condition: str
    replicate: int
    name: str
    session: str
    world_seed: int
    seed: int
    config_path: Path
    log_path: Path
    exit_path: Path
    run_dir: Path


@dataclass(frozen=True)
class RunStatus:
    spec: RunSpec
    state: str
    day: int | None
    exit_code: int | None = None


@dataclass(frozen=True)
class DiskEstimate:
    per_run_final: float
    per_run_peak: float
    total_final: float
    peak_concurrent: float


# ---- the matrix -----------------------------------------------------------------------------------

def kept_snapshots(days: int, keep_every: int) -> int:
    """Snapshots left when a run is finished: day 0, the last day and every `keep_every`-th day."""
    return len({0, days, *range(0, days + 1, keep_every)})


def estimate_disk(settings: Settings) -> DiskEstimate:
    final = kept_snapshots(settings.days, settings.keep_every) * SNAPSHOT_BYTES + LOG_BYTES_PER_RUN
    peak = (kept_snapshots(settings.days, settings.keep_every) + 1) * SNAPSHOT_BYTES + LOG_BYTES_PER_RUN
    runs = len(settings.conditions) * settings.replicates
    return DiskEstimate(final, peak, final * runs, peak * min(settings.parallel, runs))


def base_runs_dir(settings: Settings) -> Path:
    return settings.root / load_config(settings.base_config).runs_dir


def plan_specs(settings: Settings) -> list[RunSpec]:
    runs_dir = base_runs_dir(settings)
    specs = []
    for k in range(settings.replicates):
        for condition in settings.conditions:
            name = f"{settings.exp}-{condition}-s{k}"
            specs.append(RunSpec(
                condition=condition, replicate=k, name=name, session=f"gecko_{settings.exp}_{condition}_s{k}",
                world_seed=WORLD_SEED_BASE + k, seed=SEED_BASE + k,
                config_path=settings.config_dir / f"{name}.yaml",
                log_path=settings.logs_dir / f"{name}.log", exit_path=settings.logs_dir / f"{name}.exit",
                run_dir=runs_dir / name))
    return specs


def build_config(base: Config, settings: Settings, spec: RunSpec) -> Config:
    """The base config with only the experiment's fields changed; conditions differ in world.scene_mode alone."""
    cfg = dataclasses.replace(
        base, run_name=spec.name, seed=spec.seed,
        world=dataclasses.replace(base.world, seed=spec.world_seed, scene_mode=spec.condition),
        teacher=dataclasses.replace(base.teacher, backend="scripted"),
        child=dataclasses.replace(base.child, device="cpu"),
        snapshots=dataclasses.replace(base.snapshots, keep_every=settings.keep_every))
    return validate(cfg)


def write_configs(settings: Settings, specs: Sequence[RunSpec]) -> None:
    base = load_config(settings.base_config)
    settings.config_dir.mkdir(parents=True, exist_ok=True)
    for spec in specs:
        save_config(build_config(base, settings, spec), spec.config_path)
    record = {"exp": settings.exp, "conditions": list(settings.conditions), "replicates": settings.replicates,
              "days": settings.days, "runs_dir": str(base_runs_dir(settings)),
              "world_seed_base": WORLD_SEED_BASE, "seed_base": SEED_BASE, "keep_every": settings.keep_every,
              "base_config": str(settings.base_config)}
    (settings.results_dir / "matrix.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


def _gb(num_bytes: float) -> str:
    return f"{num_bytes / 1e9:.1f} GB"


def print_plan(settings: Settings, specs: Sequence[RunSpec], out: Out, seconds_per_day: float | None = None) -> None:
    out(f"Experiment {settings.exp}: {len(specs)} runs = {len(settings.conditions)} conditions x "
        f"{settings.replicates} replicates, {settings.days} days each")
    out("Fixed: teacher.backend=scripted, child.device=cpu, "
        f"snapshots.keep_every={settings.keep_every}; conditions differ only in world.scene_mode")
    for spec in specs:
        out(f"  {spec.name:<28} scene_mode={spec.condition:<13} world.seed={spec.world_seed} seed={spec.seed}"
            f"  config: {spec.config_path}")
    disk = estimate_disk(settings)
    out(f"Estimated disk: {_gb(disk.per_run_final)} per finished run ({_gb(disk.total_final)} for all), "
        f"peak {_gb(disk.peak_concurrent)} while {min(settings.parallel, len(specs))} run(s) are in progress")
    out(f"Jobs: {settings.parallel} at once, {settings.threads} threads each, nice {NICE_LEVEL}")
    if seconds_per_day:
        hours = len(specs) * settings.days * seconds_per_day / settings.parallel / 3600
        out(f"Estimated wall-clock at {seconds_per_day:g} s per simulated day: {hours:.1f} h")


# ---- commands -------------------------------------------------------------------------------------

def shell_line(settings: Settings, spec: RunSpec, remaining: int) -> str:
    """What the tmux session runs: the simulation at low priority, then its exit code into a file."""
    q = shlex.quote
    env = (f"env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS={settings.threads} MKL_NUM_THREADS={settings.threads} "
           "PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false")
    run = (f"nice -n {NICE_LEVEL} {q(settings.python)} -m devlm --config {q(str(spec.config_path))} "
           f"start --days {remaining}")
    return f"{env} {run} >> {q(str(spec.log_path))} 2>&1; echo $? > {q(str(spec.exit_path))}"


def tmux_argv(settings: Settings, spec: RunSpec, remaining: int) -> list[str]:
    return ["tmux", "new-session", "-d", "-s", spec.session, "-c", str(settings.root),
            shell_line(settings, spec, remaining)]


def list_sessions(runner: Runner) -> set[str]:
    code, text = runner(["tmux", "list-sessions", "-F", "#{session_name}"])
    return {line.strip() for line in text.splitlines() if line.strip()} if code == 0 else set()


# ---- status ---------------------------------------------------------------------------------------

def _read_day(spec: RunSpec) -> int | None:
    try:
        return int(read_json(spec.run_dir / "state.json")["day"])
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        return None


def _read_exit_code(spec: RunSpec) -> int | None:
    try:
        return int(spec.exit_path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _classify(day: int | None, days: int, running: bool, exit_code: int | None) -> str:
    if day is not None and day >= days:
        return FINISHED
    if running:
        return RUNNING
    if exit_code not in (None, 0):
        return FAILED
    return INTERRUPTED if day is not None else NOT_STARTED


def collect_status(settings: Settings, specs: Sequence[RunSpec], sessions: set[str]) -> list[RunStatus]:
    found = []
    for spec in specs:
        day, code = _read_day(spec), _read_exit_code(spec)
        found.append(RunStatus(spec, _classify(day, settings.days, spec.session in sessions, code), day, code))
    return found


def remaining_days(settings: Settings, status: RunStatus) -> int:
    return max(0, settings.days - (status.day or 0))


def _describe(days: int, status: RunStatus) -> str:
    day = f"day {status.day} of {days}"
    if status.state == RUNNING:
        return f"running ({day})"
    if status.state == FAILED:
        return f"failed (exit {status.exit_code}, {day}; see {status.spec.log_path})"
    if status.state == INTERRUPTED:
        return f"interrupted ({day}; launch resumes it)"
    return status.state


def print_status(statuses: Sequence[RunStatus], days: int, out: Out) -> None:
    for st in statuses:
        out(f"  {st.spec.name:<28} {_describe(days, st)}")
    order = (FINISHED, RUNNING, INTERRUPTED, FAILED, NOT_STARTED)
    counts = {state: sum(1 for s in statuses if s.state == state) for state in order}
    out(", ".join(f"{n} {state}" for state, n in counts.items()))


# ---- launch and stop ------------------------------------------------------------------------------

def _start(settings: Settings, runner: Runner, status: RunStatus, out: Out) -> bool:
    spec = status.spec
    spec.exit_path.unlink(missing_ok=True)
    code, text = runner(tmux_argv(settings, spec, remaining_days(settings, status)))
    if code != 0:
        out(f"could not start {spec.session}: {text}")
        return False
    out(f"started {spec.session} ({remaining_days(settings, status)} days)")
    return True


def _dry_run(settings: Settings, pending: Sequence[RunStatus], free: int, out: Out) -> None:
    out(f"Dry run: {len(pending)} run(s) to start, {settings.parallel} at a time; nothing is executed or written "
        "(config files are written on a real launch). Commands:")
    for st in pending:
        out(shlex.join(tmux_argv(settings, st.spec, remaining_days(settings, st))))
    if len(pending) > free:
        out(f"Only {free} would start now; the others start as running ones finish.")


def launch(settings: Settings, runner: Runner, sleeper: Sleeper, dry_run: bool = False, once: bool = False,
           out: Out = print) -> int:
    specs = plan_specs(settings)
    stop_file = settings.logs_dir / STOP_MARKER
    if not dry_run:
        write_configs(settings, specs)
        settings.logs_dir.mkdir(parents=True, exist_ok=True)
        stop_file.unlink(missing_ok=True)
    while True:
        if stop_file.exists():
            out("A stop was requested; not starting more runs.")
            return 0
        sessions = list_sessions(runner)
        statuses = collect_status(settings, specs, sessions)
        pending = sorted((s for s in statuses if s.state in STARTABLE), key=lambda s: s.state != INTERRUPTED)
        free = max(0, settings.parallel - sum(1 for s in specs if s.session in sessions))
        if dry_run:
            _dry_run(settings, pending, free, out)
            return 0
        if not pending:
            out("Nothing left to start.")
            return 0
        if not all(_start(settings, runner, st, out) for st in pending[:free]):
            return 1
        if once or len(pending) <= free:
            return 0
        sleeper(settings.poll_seconds)


def stop(settings: Settings, runner: Runner, out: Out = print) -> int:
    """Kill the sessions of this experiment (exact names only) and tell a waiting `launch` to end."""
    sessions = list_sessions(runner)
    killed = 0
    for spec in plan_specs(settings):
        if spec.session in sessions:
            runner(["tmux", "kill-session", "-t", f"={spec.session}"])
            out(f"stopped {spec.session}")
            killed += 1
    settings.logs_dir.mkdir(parents=True, exist_ok=True)
    (settings.logs_dir / STOP_MARKER).write_text("stop\n", encoding="utf-8")
    out(f"{killed} session(s) stopped. `launch` resumes unfinished runs from their last finished day.")
    return 0


# ---- command line ---------------------------------------------------------------------------------

def _common_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("exp", help="experiment name, e.g. exp1")
    common.add_argument("--config", default="config.yaml", help="base config (default: config.yaml)")
    common.add_argument("--root", default=".", help="project folder (default: current folder)")
    common.add_argument("--conditions", default=",".join(CONDITIONS), help="comma-separated scene modes")
    common.add_argument("--replicates", type=int, default=DEFAULT_REPLICATES)
    common.add_argument("--days", type=int, default=DEFAULT_DAYS)
    common.add_argument("--parallel", type=int, default=3, help="runs at the same time")
    common.add_argument("--threads", type=int, default=4, help="threads per run")
    common.add_argument("--python", default=sys.executable,
                        help="interpreter that has torch and the project installed")
    common.add_argument("--keep-every", type=int, default=KEEP_EVERY)
    common.add_argument("--poll", type=float, default=30.0,
                        help="seconds between checks while waiting for a free slot")
    return common


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="run_matrix", description="Run a paired multi-seed comparison.")
    sub = parser.add_subparsers(dest="command", required=True)
    common = _common_parser()
    plan = sub.add_parser("plan", parents=[common], help="print the matrix, configs and disk estimate")
    plan.add_argument("--sec-per-day", type=float, default=None, help="measured seconds per simulated day")
    launch_cmd = sub.add_parser("launch", parents=[common], help="write configs and start the missing runs")
    launch_cmd.add_argument("--dry-run", action="store_true", help="print the commands, execute nothing")
    launch_cmd.add_argument("--once", action="store_true", help="fill the free slots and exit instead of waiting")
    sub.add_parser("status", parents=[common], help="where every run is")
    sub.add_parser("stop", parents=[common], help="kill this experiment's tmux sessions")
    return parser


def settings_from_args(args: argparse.Namespace) -> Settings:
    root = Path(args.root).resolve()
    config = Path(args.config)
    return Settings(exp=args.exp, base_config=config if config.is_absolute() else root / config, root=root,
                    conditions=tuple(c.strip() for c in args.conditions.split(",") if c.strip()),
                    replicates=args.replicates, days=args.days, parallel=args.parallel, threads=args.threads,
                    python=args.python, keep_every=args.keep_every, poll_seconds=args.poll)


def _dispatch(args: argparse.Namespace, settings: Settings) -> int:
    runner = run_process
    if args.command == "plan":
        print_plan(settings, plan_specs(settings), print, args.sec_per_day)
    elif args.command == "launch":
        return launch(settings, runner, time.sleep, dry_run=args.dry_run, once=args.once)
    elif args.command == "status":
        print_status(collect_status(settings, plan_specs(settings), list_sessions(runner)), settings.days, print)
    else:
        return stop(settings, runner)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return _dispatch(args, settings_from_args(args))
    except (ConfigError, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
