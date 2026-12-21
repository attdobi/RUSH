"""The two predeclared development schedules. Only the schedule is a web input."""
from __future__ import annotations

import hashlib

from pipeline.experiment.split_plan import load_split_plan
from pipeline.io_paths import GENAI_PORTABLE_MANIFEST, REPO_ROOT
from pipeline.web.demo_area import DEFAULT_POLICY_AREA

PLAN = REPO_ROOT / "data/split-plans/local/GenAI-development-80-200.json"
FINGERPRINT = "a018fbd7046646e8e1d03f32671b15afb44a5acfcbf715c697cf2c1bffcf90a9"
MANIFEST_HASH = "876e4a9c2cdea869b5066b3d9557f33184c736424e14a4ba53a85982d5352584"
SCHEDULES = (20, 40)
LUNA = "openai/gpt-6-luna-low"
GEMINI = "google/gemini-3.1-flash-lite"
HAIKU = "anthropic/claude-haiku-5-5-low"


def available(area: str) -> bool:
    """Hide a missing study. Never fall back to a fresh draw on launch."""
    if area != DEFAULT_POLICY_AREA:
        return False
    try:
        plan = load_split_plan(PLAN)
        return (plan.get("development_only") is True
                and plan.get("fingerprint") == FINGERPRINT
                and hashlib.sha256(GENAI_PORTABLE_MANIFEST.read_bytes()).hexdigest() == MANIFEST_HASH)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False


def settings(area: str, n: int) -> dict:
    if type(n) is not int or n not in SCHEDULES or not available(area):
        raise ValueError("Choose an available GenAI development schedule (20 or 40).")
    return {
        "study_batch_n": n, "seed": 42, "policy_version": "v0.1",
        "models": [LUNA, GEMINI, HAIKU],
        "drafter_model": "openai/gpt-6.3-astra-medium", "drafter_context": "text_and_images",
        "strategy": "impurity_focus", "max_changes": 1, "max_anchors": 10,
        "max_aligned_anchors": 5, "label_cache": False, "compressed_models": [],
        "compliance_deweight": True, "corrupt_labels": 0, "concurrency": 4,
        "batch_n": n, "k_max": 80 // n, "test_n": 200, "test_mode": "fixed",
        "gate_mode": "metric_only", "gate_objective": "recall_fpr",
        "gate_recall_tol": 0.03, "gate_fpr_tol": 0.03, "epsilon": 0,
    }


def arguments() -> list[str]:
    # Both schedules keep the same provider grouping. Haiku reads every
    # image individually, as in the pilot, including when the others agree.
    return ["--manifest", str(GENAI_PORTABLE_MANIFEST), "--split-plan", str(PLAN),
            "--draft-attempts", "1", "--batch-size", "10",
            "--batch-size-for", f"{GEMINI}=1,{HAIKU}=1"]
