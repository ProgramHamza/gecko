import json
import shlex
from pathlib import Path

import pytest

from devlm.config import config_to_dict, load_config
from experiments import run_matrix as rm

REPO = Path(__file__).resolve().parent.parent


class FakeTmux:
    """Stands in for the one function that talks to tmux; records every call."""

    def __init__(self, sessions=(), fail_new=False):
        self.sessions = set(sessions)
        self.calls = []
        self.fail_new = fail_new

    def __call__(self, argv):
        argv = list(argv)
        self.calls.append(argv)
        if argv[:2] == ["tmux", "list-sessions"]:
            return (0, "\n".join(sorted(self.sessions))) if self.sessions else (1, "no server running")
        if argv[:2] == ["tmux", "new-session"]:
            if self.fail_new:
                return 1, "boom"
            self.sessions.add(argv[argv.index("-s") + 1])
            return 0, ""
        if argv[:2] == ["tmux", "kill-session"]:
            self.sessions.discard(argv[argv.index("-t") + 1].lstrip("="))
            return 0, ""
        raise AssertionError(argv)

    def started(self):
        return [c for c in self.calls if c[:2] == ["tmux", "new-session"]]

    def killed(self):
        return [c for c in self.calls if c[:2] == ["tmux", "kill-session"]]


@pytest.fixture
def settings(tmp_path):
    base = tmp_path / "base.yaml"
    base.write_text("run_name: base\nruns_dir: runs\nseed: 5\nteacher:\n  backend: ollama\n"
                    "child:\n  device: auto\n", encoding="utf-8")
    return rm.Settings(exp="expt", base_config=base, root=tmp_path, python="/venv/bin/python")


def write_run(settings, name, day=None, exit_code=None):
    run = settings.root / "runs" / name
    run.mkdir(parents=True, exist_ok=True)
    if day is not None:
        (run / "state.json").write_text(json.dumps({"day": day}), encoding="utf-8")
    if exit_code is not None:
        settings.logs_dir.mkdir(parents=True, exist_ok=True)
        (settings.logs_dir / f"{name}.exit").write_text(f"{exit_code}\n", encoding="utf-8")


# ---- names, seeds and configs -------------------------------------------------------------------

def test_matrix_has_every_condition_for_every_replicate(settings):
    specs = rm.plan_specs(settings)
    assert len(specs) == 3 * 8
    assert specs[0].name == "expt-developmental-s0"
    assert specs[0].session == "gecko_expt_developmental_s0"
    assert {s.name for s in specs} == {f"expt-{c}-s{k}" for c in rm.CONDITIONS for k in range(8)}


def test_replicate_seeds_are_paired_across_conditions(settings):
    specs = rm.plan_specs(settings)
    for k in range(8):
        group = [s for s in specs if s.replicate == k]
        assert {s.world_seed for s in group} == {100 + k}
        assert {s.seed for s in group} == {1000 + k}
    assert len({s.seed for s in specs}) == 8


def test_configs_differ_only_in_scene_mode_and_name(settings):
    cfgs = {s.condition: rm.build_config(load_config(settings.base_config), settings, s)
            for s in rm.plan_specs(settings) if s.replicate == 3}
    assert {c: cfg.world.scene_mode for c, cfg in cfgs.items()} == {c: c for c in rm.CONDITIONS}
    flat = {}
    for condition, cfg in cfgs.items():
        data = config_to_dict(cfg)
        data["world"].pop("scene_mode")
        data.pop("run_name")
        flat[condition] = data
    assert flat["developmental"] == flat["neutral"] == flat["none"]


def test_fixed_settings_are_applied(settings):
    spec = rm.plan_specs(settings)[5]
    cfg = rm.build_config(load_config(settings.base_config), settings, spec)
    assert cfg.teacher.backend == "scripted"
    assert cfg.child.device == "cpu"
    assert cfg.snapshots.keep_every == rm.KEEP_EVERY
    assert cfg.run_name == spec.name
    assert cfg.world.seed == spec.world_seed and cfg.seed == spec.seed


def test_the_real_config_file_produces_valid_run_configs(tmp_path):
    settings = rm.Settings(exp="exp1", base_config=REPO / "config.yaml", root=tmp_path, python="python")
    base = load_config(settings.base_config)
    for spec in rm.plan_specs(settings):
        rm.build_config(base, settings, spec)


def test_write_configs_creates_one_file_per_run_and_a_record(settings):
    specs = rm.plan_specs(settings)
    rm.write_configs(settings, specs)
    for spec in specs:
        assert load_config(spec.config_path).run_name == spec.name
    record = json.loads((settings.results_dir / "matrix.json").read_text(encoding="utf-8"))
    assert record["days"] == 30 and record["replicates"] == 8
    assert record["conditions"] == list(rm.CONDITIONS)


def test_bad_arguments_are_rejected(settings, tmp_path):
    with pytest.raises(ValueError):
        rm.Settings(exp="bad name!", base_config=settings.base_config, root=tmp_path)
    with pytest.raises(ValueError):
        rm.Settings(exp="e", base_config=settings.base_config, root=tmp_path, conditions=("nope",))
    with pytest.raises(ValueError):
        rm.Settings(exp="e", base_config=settings.base_config, root=tmp_path, replicates=0)
    with pytest.raises(ValueError):
        rm.Settings(exp="e" * 60, base_config=settings.base_config, root=tmp_path)


# ---- disk and plan --------------------------------------------------------------------------------

def test_kept_snapshots_follow_keep_every():
    assert rm.kept_snapshots(30, rm.KEEP_EVERY) == 2
    assert rm.kept_snapshots(30, 5) == 7
    assert rm.kept_snapshots(2, rm.KEEP_EVERY) == 2


def test_disk_estimate_is_under_a_gigabyte_per_run(settings):
    est = rm.estimate_disk(settings)
    assert est.per_run_final < 1e9
    assert est.per_run_peak < 1.2e9
    assert est.total_final == pytest.approx(est.per_run_final * 24)


def test_plan_lists_the_matrix_and_configs(settings):
    lines = []
    rm.print_plan(settings, rm.plan_specs(settings), lines.append)
    text = "\n".join(lines)
    assert "expt-neutral-s7" in text and "world.seed=107" in text
    assert "24 runs" in text and "Estimated disk" in text
    assert not settings.results_dir.exists()          # plan writes nothing


def test_plan_estimates_time_when_given_seconds_per_day(settings):
    lines = []
    rm.print_plan(settings, rm.plan_specs(settings), lines.append, seconds_per_day=100.0)
    text = "\n".join(lines)
    assert "wall-clock" in text
    # 24 runs x 30 days x 100 s / 3 jobs at once = 24000 s = 6.7 h
    assert "6.7 h" in text


# ---- command building -----------------------------------------------------------------------------

def test_shell_line_sets_threads_nice_and_logging(settings):
    spec = rm.plan_specs(settings)[0]
    line = rm.shell_line(settings, spec, remaining=30)
    parts = shlex.split(line.split(";")[0])
    assert parts[:2] == ["env", "CUDA_VISIBLE_DEVICES="]
    assert "OMP_NUM_THREADS=4" in parts and "MKL_NUM_THREADS=4" in parts
    assert parts[parts.index("nice") + 1:parts.index("nice") + 3] == ["-n", "19"]
    assert parts[parts.index("nice") + 3] == "/venv/bin/python"
    at = parts.index("start")
    assert parts[at:at + 3] == ["start", "--days", "30"]
    assert "--config" in parts and str(spec.config_path) in parts
    assert str(settings.logs_dir / "expt-developmental-s0.log") in line
    assert line.rstrip().endswith(f"> {shlex.quote(str(spec.exit_path))}")


def test_tmux_command_is_detached_and_named(settings):
    spec = rm.plan_specs(settings)[1]
    argv = rm.tmux_argv(settings, spec, remaining=12)
    assert argv[:4] == ["tmux", "new-session", "-d", "-s"]
    assert argv[4] == "gecko_expt_neutral_s0"
    assert argv[argv.index("-c") + 1] == str(settings.root)
    assert "--days 12" in argv[-1]


def test_threads_option_reaches_the_command(tmp_path, settings):
    custom = rm.Settings(exp="expt", base_config=settings.base_config, root=tmp_path, threads=2)
    line = rm.shell_line(custom, rm.plan_specs(custom)[0], remaining=2)
    assert "OMP_NUM_THREADS=2" in line and "MKL_NUM_THREADS=2" in line


# ---- status ---------------------------------------------------------------------------------------

def status_by_name(settings, sessions=()):
    return {s.spec.name: s for s in rm.collect_status(settings, rm.plan_specs(settings), set(sessions))}


def test_status_covers_every_state(settings):
    write_run(settings, "expt-developmental-s0", day=30)                    # finished
    write_run(settings, "expt-developmental-s1", day=12)                    # running
    write_run(settings, "expt-developmental-s2", day=7, exit_code=1)        # failed
    write_run(settings, "expt-developmental-s3", day=9)                     # stopped midway
    write_run(settings, "expt-developmental-s4")                            # folder without state
    found = status_by_name(settings, sessions={"gecko_expt_developmental_s1"})
    assert found["expt-developmental-s0"].state == rm.FINISHED
    assert (found["expt-developmental-s1"].state, found["expt-developmental-s1"].day) == (rm.RUNNING, 12)
    assert found["expt-developmental-s2"].state == rm.FAILED
    assert (found["expt-developmental-s3"].state, found["expt-developmental-s3"].day) == (rm.INTERRUPTED, 9)
    assert found["expt-developmental-s4"].state == rm.NOT_STARTED
    assert found["expt-neutral-s0"].state == rm.NOT_STARTED


def test_a_running_session_wins_over_an_old_failure_marker(settings):
    write_run(settings, "expt-none-s0", day=3, exit_code=1)
    found = status_by_name(settings, sessions={"gecko_expt_none_s0"})
    assert found["expt-none-s0"].state == rm.RUNNING


def test_finished_wins_over_a_failure_marker(settings):
    write_run(settings, "expt-none-s0", day=30, exit_code=1)
    assert status_by_name(settings)["expt-none-s0"].state == rm.FINISHED


def test_unreadable_state_counts_as_not_started(settings):
    run = settings.root / "runs" / "expt-none-s1"
    run.mkdir(parents=True)
    (run / "state.json").write_text("{not json", encoding="utf-8")
    assert status_by_name(settings)["expt-none-s1"].state == rm.NOT_STARTED


def test_print_status_summarises(settings):
    write_run(settings, "expt-none-s0", day=30)
    write_run(settings, "expt-none-s1", day=4)
    lines = []
    rm.print_status(rm.collect_status(settings, rm.plan_specs(settings), {"gecko_expt_none_s1"}), 30, lines.append)
    text = "\n".join(lines)
    assert "finished" in text and "running (day 4 of 30)" in text and "not started" in text
    assert "1 finished, 1 running" in text


# ---- launch ---------------------------------------------------------------------------------------

def sleeper_that_fails(_seconds):
    raise AssertionError("the scheduler waited although nothing could change")


def test_dry_run_prints_commands_and_runs_nothing(settings):
    tmux = FakeTmux()
    lines = []
    code = rm.launch(settings, tmux, sleeper_that_fails, dry_run=True, out=lines.append)
    assert code == 0
    assert tmux.started() == []
    assert sum(1 for ln in lines if ln.startswith("tmux new-session")) == 24
    assert not settings.results_dir.exists()          # dry run writes no configs either


def test_launch_starts_at_most_parallel_jobs_per_wave(settings):
    tmux = FakeTmux()
    rm.launch(settings, tmux, sleeper_that_fails, once=True, out=lambda _l: None)
    assert len(tmux.started()) == 3
    assert (settings.results_dir / "matrix.json").exists()
    assert (settings.results_dir / "configs" / "expt-developmental-s0.yaml").exists()


def test_launch_skips_finished_and_resumes_with_remaining_days(settings):
    write_run(settings, "expt-developmental-s0", day=30)
    write_run(settings, "expt-developmental-s1", day=12)
    tmux = FakeTmux()
    rm.launch(settings, tmux, sleeper_that_fails, once=True, out=lambda _l: None)
    names = [c[c.index("-s") + 1] for c in tmux.started()]
    assert "gecko_expt_developmental_s0" not in names
    assert names[0] == "gecko_expt_developmental_s1"
    assert "--days 18" in tmux.started()[0][-1]


def test_launch_counts_running_sessions_against_the_limit(settings):
    tmux = FakeTmux(sessions={"gecko_expt_none_s0", "gecko_expt_none_s1"})
    write_run(settings, "expt-none-s0", day=2)
    write_run(settings, "expt-none-s1", day=2)
    rm.launch(settings, tmux, sleeper_that_fails, once=True, out=lambda _l: None)
    assert len(tmux.started()) == 1


def test_launch_never_touches_sessions_it_did_not_name(settings):
    tmux = FakeTmux(sessions={"enma_training", "gecko_other_none_s0"})
    rm.launch(settings, tmux, sleeper_that_fails, once=True, out=lambda _l: None)
    assert tmux.killed() == []
    assert len(tmux.started()) == 3


def test_launch_is_idempotent_once_everything_is_finished(settings):
    for spec in rm.plan_specs(settings):
        write_run(settings, spec.name, day=30)
    tmux = FakeTmux()
    assert rm.launch(settings, tmux, sleeper_that_fails, out=lambda _l: None) == 0
    assert tmux.started() == []


def test_launch_waits_for_free_slots_then_finishes_the_queue(tmp_path, settings):
    small = rm.Settings(exp="expt", base_config=settings.base_config, root=tmp_path, conditions=("neutral",),
                        replicates=3, parallel=1, days=4)
    tmux = FakeTmux()
    waits = []

    def finish_running_runs(seconds):
        waits.append(seconds)
        for session in sorted(tmux.sessions):                 # the run in the slot ends and is complete
            k = session.rsplit("_s", 1)[1]
            write_run(small, f"expt-neutral-s{k}", day=4)
        tmux.sessions.clear()

    code = rm.launch(small, tmux, finish_running_runs, out=lambda _l: None)
    assert code == 0
    assert [c[c.index("-s") + 1] for c in tmux.started()] == [f"gecko_expt_neutral_s{k}" for k in range(3)]
    assert len(waits) == 2


def test_launch_reports_a_tmux_failure_and_stops(settings):
    tmux = FakeTmux(fail_new=True)
    lines = []
    assert rm.launch(settings, tmux, sleeper_that_fails, out=lines.append) == 1
    assert any("could not start" in ln for ln in lines)


def test_launch_clears_the_failure_marker_of_a_run_it_restarts(settings):
    write_run(settings, "expt-none-s0", day=5, exit_code=2)
    rm.launch(settings, FakeTmux(), sleeper_that_fails, once=True, out=lambda _l: None)
    assert not (settings.logs_dir / "expt-none-s0.exit").exists()


# ---- stop -----------------------------------------------------------------------------------------

def test_stop_kills_only_this_experiments_sessions_by_exact_name(settings):
    tmux = FakeTmux(sessions={"gecko_expt_none_s0", "gecko_expt_neutral_s1", "gecko_expt2_none_s0", "enma"})
    rm.stop(settings, tmux, out=lambda _l: None)
    assert sorted(c[c.index("-t") + 1] for c in tmux.killed()) == ["=gecko_expt_neutral_s1", "=gecko_expt_none_s0"]
    assert tmux.sessions == {"gecko_expt2_none_s0", "enma"}


def test_stop_leaves_a_marker_for_a_waiting_launch(settings):
    rm.stop(settings, FakeTmux(), out=lambda _l: None)
    assert (settings.logs_dir / "STOP").exists()


def test_launch_loop_ends_when_a_stop_marker_appears(tmp_path, settings):
    small = rm.Settings(exp="expt", base_config=settings.base_config, root=tmp_path, conditions=("neutral",),
                        replicates=3, parallel=1, days=4)
    tmux = FakeTmux()

    def user_stops(_seconds):
        rm.stop(small, tmux, out=lambda _l: None)

    assert rm.launch(small, tmux, user_stops, out=lambda _l: None) == 0
    assert len(tmux.started()) == 1                           # nothing was started after the stop


def test_a_stopped_run_is_resumable(settings):
    write_run(settings, "expt-none-s0", day=9)                # what a stopped run looks like on disk
    spec = next(s for s in rm.plan_specs(settings) if s.name == "expt-none-s0")
    state = rm.collect_status(settings, [spec], set())[0]
    assert state.state == rm.INTERRUPTED
    assert rm.remaining_days(settings, state) == 21


# ---- small helpers --------------------------------------------------------------------------------

def test_run_process_reports_a_missing_program():
    code, text = rm.run_process(["definitely-not-a-program-xyz"])
    assert code == 127 and "definitely-not-a-program-xyz" in text


def test_run_process_returns_output():
    import sys
    code, text = rm.run_process([sys.executable, "-c", "print('hi')"])
    assert code == 0 and text.strip() == "hi"


def test_main_plan_prints_and_returns_zero(settings, capsys):
    code = rm.main(["plan", "expt", "--config", str(settings.base_config), "--root", str(settings.root)])
    assert code == 0
    assert "24 runs" in capsys.readouterr().out


def test_main_status_and_dry_run(settings, capsys, monkeypatch):
    monkeypatch.setattr(rm, "run_process", FakeTmux())
    base = ["expt", "--config", str(settings.base_config), "--root", str(settings.root)]
    assert rm.main(["status", *base]) == 0
    assert "not started" in capsys.readouterr().out
    assert rm.main(["launch", *base, "--dry-run", "--replicates", "1"]) == 0
    assert capsys.readouterr().out.count("tmux new-session") == 3
    assert rm.main(["stop", *base]) == 0


def test_main_rejects_bad_input(settings, capsys):
    assert rm.main(["plan", "bad name", "--config", str(settings.base_config)]) == 2
    assert "error" in capsys.readouterr().err
    assert rm.main(["plan", "expt", "--config", str(settings.root / "missing.yaml")]) == 2
