"""The code that produced a record."""
from __future__ import annotations

import os
import subprocess

from pipeline.io_paths import REPO_ROOT


def code_commit() -> str | None:
    """A release is not a checkout, so it names its commit in ``RUSH_CODE_COMMIT``."""
    if commit := os.environ.get("RUSH_CODE_COMMIT"):
        return commit
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT,
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None
