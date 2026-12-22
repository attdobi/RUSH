"""Fixed development studies. Only the schedule is a web input."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pipeline.experiment.split_plan import load_split_plan
from pipeline.io_paths import GENAI_PORTABLE_MANIFEST, REPO_ROOT
from pipeline.web.demo_area import DEFAULT_POLICY_AREA

# Historical report builders reproduce their original roles. The hosted
# presets use only the newer split checked against the role archive.
PLAN = REPO_ROOT / "data/split-plans/local/GenAI-development-80-200.json"
FINGERPRINT = "a018fbd7046646e8e1d03f32671b15afb44a5acfcbf715c697cf2c1bffcf90a9"
ACTIVE_PLAN = PLAN.with_name("GenAI-strict-80-200.json")
ACTIVE_FINGERPRINT = "90e44963b5f71024ed9ab88b3cd5a2fa1223fe8925c582ea50ff7d5968ffb899"
MANIFEST_HASH = "876e4a9c2cdea869b5066b3d9557f33184c736424e14a4ba53a85982d5352584"
COLD_SEED = Path(__file__).resolve().parents[2] / "policy-graph/Generative_AI/v0.0"
COLD_BATCH = 16
LEGACY_SCHEDULES = (20, 40)
SCHEDULES = (COLD_BATCH, *LEGACY_SCHEDULES)
LUNA = "openai/gpt-6-luna-low"
# Historical audits import GEMINI to replay the original panel.
GEMINI = "google/gemini-3.1-flash-lite"
GEMINI_35 = "google/gemini-3.5-flash-lite"
HAIKU = "anthropic/claude-haiku-5-5-low"
PANEL = (LUNA, GEMINI_35, HAIKU)


def _verified(area: str, path: Path, fingerprint: str) -> bool:
    if area != DEFAULT_POLICY_AREA:
        return False
    try:
        plan = load_split_plan(path)
        return (plan.get("development_only") is True
                and plan.get("fingerprint") == fingerprint
                and hashlib.sha256(GENAI_PORTABLE_MANIFEST.read_bytes()).hexdigest() == MANIFEST_HASH)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False


def available(area: str) -> bool:
    """Hide missing hosted studies. Never fall back to a historical draw."""
    return _verified(area, ACTIVE_PLAN, ACTIVE_FINGERPRINT)


def archived_available(area: str) -> bool:
    """Check the historical split independently for offline report rebuilds."""
    return _verified(area, PLAN, FINGERPRINT)


def schedules(area: str) -> tuple[int, ...]:
    """Check the same task-only seed as the worker, including at dispatch."""
    if area != DEFAULT_POLICY_AREA or not available(area):
        return ()
    from pipeline.experiment import start_empty

    try:
        if ({p.name for p in COLD_SEED.glob("*.md")} == {"GA.root.md"}
                and (COLD_SEED / "GA.root.md").read_text(encoding="utf-8") == start_empty.ROOT
                and json.loads((COLD_SEED / "edges.json").read_text(encoding="utf-8")) == []):
            return SCHEDULES
    except (OSError, ValueError):
        pass
    return LEGACY_SCHEDULES


def settings(area: str, n: int) -> dict:
    if type(n) is not int or n not in schedules(area):
        raise ValueError("Choose an available GenAI development study (16, 20 or 40 images per batch).")
    cold = n == COLD_BATCH
    return {
        "study_batch_n": n, "seed": 42, "policy_version": "v0.0" if cold else "v0.1",
        "models": list(PANEL),
        "drafter_model": "openai/gpt-6.3-astra-medium", "drafter_context": "text_and_images",
        "strategy": "majority_first", "judge_prompt": "kg-brief-v1" if cold else "kg-label-v1",
        "max_changes": 1, "max_anchors": 10,
        "max_aligned_anchors": 5, "label_cache": False, "compressed_models": [],
        "compliance_deweight": True, "corrupt_labels": 0, "concurrency": 4,
        "batch_n": n, "k_max": 80 // n, "test_n": 200, "test_mode": "fixed",
        "gate_mode": "metric_only", "gate_objective": "recall_fpr",
        "gate_recall_tol": 0.03, "gate_fpr_tol": 0.03, "epsilon": 0,
    }


def worker_options(n: int) -> dict:
    """Server-owned CLI options, also recorded in the job audit."""
    options = {"draft_attempts": 1, "batch_size": 10, "anthropic_prompt_cache": "on"}
    if n == COLD_BATCH:
        options.update(draft_attempts=2, draft_screen="on", drafter_feedback="on",
                       drafter_images="all", drafter_effort="medium", single_rule=True,
                       gate_reask=2, gate_reask_original_groups=True)
    return options


def arguments(n: int) -> list[str]:
    argv = ["--manifest", str(GENAI_PORTABLE_MANIFEST), "--split-plan", str(ACTIVE_PLAN)]
    for name, value in worker_options(n).items():
        argv.append("--" + name.replace("_", "-"))
        if value is not True:
            argv.append(str(value))
    return argv
