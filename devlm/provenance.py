"""What a run was made with: library versions, model revisions, the config hash.

Written once into runs/<name>/run_info.json at `init`, so a result can be traced to the exact
software and weights it came from.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from devlm.config import Config, config_to_dict
from devlm.protocols import Learner

LIBRARIES = ("torch", "transformers", "tokenizers", "safetensors", "numpy", "pyyaml", "requests", "anthropic")


def config_hash(cfg: Config) -> str:
    canonical = json.dumps(config_to_dict(cfg), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def library_versions(names: tuple[str, ...] = LIBRARIES) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def code_commit(root: Path) -> str | None:
    """Best effort: the git commit of the code that produced the run (None outside a git checkout)."""
    try:
        done = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=5, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() or None if done.returncode == 0 else None


def collect(cfg: Config, learner: Learner) -> dict:
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "libraries": library_versions(),
        "code_commit": code_commit(Path(__file__).resolve().parent.parent),
        "config_sha256": config_hash(cfg),
        "seed": cfg.seed,
        "child": {"model_name": cfg.child.model_name, "model_revision": cfg.child.model_revision,
                  "tokenizer_name": cfg.child.tokenizer_name, "tokenizer_revision": cfg.child.tokenizer_revision},
        "teacher": {"backend": cfg.teacher.backend, "model": cfg.teacher.model, "seed": cfg.teacher.seed,
                    "anthropic_model": cfg.teacher.anthropic_model},
        "learner": learner.provenance(),
    }
