"""The shell scripts are only syntax-checked here (they install software and need Ubuntu)."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ["setup.sh", "run.sh", "bench/run_all.sh"]


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not installed")
@pytest.mark.parametrize("script", SCRIPTS)
def test_script_has_valid_bash_syntax(script):
    done = subprocess.run(["bash", "-n", script], capture_output=True, text=True, cwd=ROOT)
    assert done.returncode == 0, done.stderr


def test_setup_does_not_pipe_a_download_into_a_shell():
    text = (ROOT / "setup.sh").read_text(encoding="utf-8")
    assert "| sh" not in text and "| bash" not in text
    assert "--upgrade pip" not in text


def test_benchmark_downloader_notices_a_dead_puller():
    text = (ROOT / "bench" / "run_all.sh").read_text(encoding="utf-8")
    assert "kill -0" in text and "wait_for_pull" in text
