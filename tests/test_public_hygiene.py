"""The repository and the site are public.

Tracked files and API responses must not name a folder, user or service of
the machines RUSH runs on. Machine notes belong in ``local-notes/`` (or a
``*.local.md`` file), which git ignores. See AGENTS.md.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

# A home folder with a real-looking user name: /Users/<name>/ or /home/<name>/.
_HOME_PATH = re.compile(r"(?<![A-Za-z0-9_.-])/(?:Users|home)/([A-Za-z0-9_.-]+)/")
# Names that are placeholders, not people.
_PLACEHOLDER_USERS = {"someone", "user", "you", "me", "name", "username", "runner", "Shared"}
# Other things that only make sense on one machine.
_MACHINE_ONLY = re.compile(r"~/GitHub/|\$HOME/GitHub/|/private/tmp/|com\.[a-z]+\.rush-web")

_SKIP_SUFFIXES = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".pdf", ".zip", ".npz",
    ".gz", ".woff", ".woff2", ".ttf", ".mp3", ".mp4", ".ipynb",
}
_SKIP_PARTS = {"vendor"}


def _tracked_files() -> list[Path]:
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "ls-files", "-z"],
            check=True, capture_output=True, timeout=60,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        pytest.skip("not a git checkout")
    names = [name for name in out.decode("utf-8", "replace").split("\0") if name]
    if not names:
        pytest.skip("not a git checkout")
    return [REPO_ROOT / name for name in names]


def test_tracked_files_name_no_machine_folder_or_service() -> None:
    this_file = Path(__file__).resolve()
    problems: list[str] = []
    for path in _tracked_files():
        if path.suffix.lower() in _SKIP_SUFFIXES or _SKIP_PARTS & set(path.parts):
            continue
        if path.resolve() == this_file or not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        for number, line in enumerate(text.splitlines(), start=1):
            users = [u for u in _HOME_PATH.findall(line) if u not in _PLACEHOLDER_USERS]
            if users or _MACHINE_ONLY.search(line):
                problems.append(f"{rel}:{number}")
    assert not problems, (
        "machine folders, user names or service labels in tracked files "
        "(move them to local-notes/): " + ", ".join(problems[:20])
    )


def test_local_notes_are_ignored() -> None:
    ignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "local-notes/" in ignore
    assert "*.local.md" in ignore


def test_area_stats_manifest_is_repository_relative() -> None:
    from pipeline.web.handlers_experiment import _public_manifest_path, handle_area_stats

    for demo in ("mnist", "genai"):
        _status, stats = handle_area_stats({"demo": [demo]})
        manifest = stats["manifest"]
        assert not Path(manifest).is_absolute(), manifest
        assert manifest.startswith("data/images/"), manifest
        assert manifest.endswith(".jsonl"), manifest

    # A manifest outside the repository keeps only its file name.
    assert _public_manifest_path(Path("/srv/elsewhere/labels.jsonl"), REPO_ROOT) == "labels.jsonl"


class _FakeHandler:
    """Just enough of the request handler for send_json."""

    def __init__(self, repo_root: Path) -> None:
        self.headers: dict[str, str] = {}
        import io

        self.repo_root = repo_root
        self.wfile = io.BytesIO()
        self.status: int | None = None
        self.headers_sent: dict[str, str] = {}

    def send_response(self, status: int) -> None:
        self.status = status

    def send_header(self, key: str, value: str) -> None:
        self.headers_sent[key] = value

    def end_headers(self) -> None:
        pass


def test_json_responses_never_name_the_hosts_folders(tmp_path: Path) -> None:
    import json

    from pipeline.web.handlers_runs import send_json

    checkout = (tmp_path / "srv" / "RUSH").resolve()
    checkout.mkdir(parents=True)
    home = Path.home().resolve()
    handler = _FakeHandler(checkout)
    send_json(
        handler,
        200,
        {
            "log_tail": [
                f"wrote {checkout}/data/runs/r1/run_manifest.json",
                f"[env] loaded 3 keys from {REPO_ROOT}/.env",
                f"FileNotFoundError: {home}/Downloads/mnist_png/labels.csv",
            ],
            "error": {"message": f"cannot read {checkout / 'data' / 'x.jsonl'}"},
            "relative": "data/images/mnist-classification/manifests/combined_labels.jsonl",
        },
    )
    raw = handler.wfile.getvalue().decode("utf-8")
    body = json.loads(raw)

    assert handler.headers_sent["Content-Length"] == str(len(raw.encode("utf-8")))
    assert str(checkout) not in raw and str(REPO_ROOT) not in raw
    assert body["log_tail"][0] == "wrote <repo>/data/runs/r1/run_manifest.json"
    assert body["log_tail"][1] == "[env] loaded 3 keys from <repo>/.env"
    assert body["error"]["message"] == "cannot read <repo>/data/x.jsonl"
    assert body["relative"].startswith("data/images/")
    if len(home.parts) >= 3:  # a real home folder, not "/root" in a container
        assert body["log_tail"][2] == "FileNotFoundError: ~/Downloads/mnist_png/labels.csv"
