"""Fixed development studies. Only the schedule is a web input."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pipeline.experiment.split_plan import load_split_plan
from pipeline.io_paths import GENAI_PORTABLE_MANIFEST, MNIST_SAMPLE_MANIFEST, REPO_ROOT
from pipeline.web.demo_area import DEFAULT_POLICY_AREA, MNIST_POLICY_AREA

# Historical report builders reproduce their original roles. The hosted
# presets use only the newer split checked against the role archive.
PLAN = REPO_ROOT / "data/split-plans/local/GenAI-development-80-200.json"
FINGERPRINT = "a018fbd7046646e8e1d03f32671b15afb44a5acfcbf715c697cf2c1bffcf90a9"
ACTIVE_PLAN = PLAN.with_name("GenAI-strict-80-200.json")
ACTIVE_FINGERPRINT = "90e44963b5f71024ed9ab88b3cd5a2fa1223fe8925c582ea50ff7d5968ffb899"
MANIFEST_HASH = "876e4a9c2cdea869b5066b3d9557f33184c736424e14a4ba53a85982d5352584"
COLD_SEED = Path(__file__).resolve().parents[2] / "policy-graph/Generative_AI/v0.0"
DIGIT_SEED = COLD_SEED.parents[1] / MNIST_POLICY_AREA / "v0.0"
DIGIT_PLAN = PLAN.with_name("MNIST-strict-200-200.json")
DIGIT_FINGERPRINT = "9b26f17b1f022024944c946827c5bf81d8657caf5e726b58631cd4d0979390eb"
DIGIT_MANIFEST_HASH = "32b849472020223ef238b74c773ccac738de29f8396349047e73eaf5a2261d07"
SCHEDULES = (16, 20, 40)
DIGIT_SCHEDULES = (40, 20)
LUNA = "openai/gpt-6-luna-low"
# Historical audits import GEMINI to replay the original panel.
GEMINI = "google/gemini-3.1-flash-lite"
GEMINI_35 = "google/gemini-3.5-flash-lite"
HAIKU = "anthropic/claude-haiku-5-5-low"
PANEL = (LUNA, GEMINI_35, HAIKU)


def _verified(area: str, path: Path, fingerprint: str) -> bool:
    if area not in (DEFAULT_POLICY_AREA, MNIST_POLICY_AREA):
        return False
    manifest, digest = ((MNIST_SAMPLE_MANIFEST, DIGIT_MANIFEST_HASH) if area == MNIST_POLICY_AREA
                        else (GENAI_PORTABLE_MANIFEST, MANIFEST_HASH))
    try:
        plan = load_split_plan(path)
        return (plan.get("area") == area and plan.get("seed") == 42 and plan.get("development_only") is True
                and plan.get("fingerprint") == fingerprint
                and hashlib.sha256(manifest.read_bytes()).hexdigest() == digest)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False


def available(area: str) -> bool:
    """Hide missing hosted studies. Never fall back to a historical draw."""
    if area == MNIST_POLICY_AREA:
        return _verified(area, DIGIT_PLAN, DIGIT_FINGERPRINT)
    return _verified(area, ACTIVE_PLAN, ACTIVE_FINGERPRINT)


def archived_available(area: str) -> bool:
    """Check the historical split independently for offline report rebuilds."""
    return _verified(area, PLAN, FINGERPRINT)


def schedules(area: str) -> tuple[int, ...]:
    """Check the same task-only seed as the worker, including at dispatch."""
    if area not in (DEFAULT_POLICY_AREA, MNIST_POLICY_AREA) or not available(area):
        return ()
    from pipeline.experiment import start_digits, start_empty

    digits = area == MNIST_POLICY_AREA
    seed = DIGIT_SEED if digits else COLD_SEED
    nodes = start_digits.SEED if digits else {"GA.root.md": start_empty.ROOT}
    edges = start_digits.EDGES if digits else []
    try:
        if ({p.name: p.read_text(encoding="utf-8") for p in seed.glob("*.md")} == nodes
                and json.loads((seed / "edges.json").read_text(encoding="utf-8")) == edges):
            return DIGIT_SCHEDULES if digits else SCHEDULES
    except (OSError, ValueError):
        pass
    return ()


def settings(area: str, n: int) -> dict:
    if type(n) is not int or n not in schedules(area):
        raise ValueError("Choose a verified simple-prompt study for this dataset.")
    training_n = 200 if area == MNIST_POLICY_AREA else 80
    return {
        "study_batch_n": n, "seed": 42, "policy_version": "v0.0",
        "models": list(PANEL),
        "drafter_model": "openai/gpt-6.3-astra-medium", "drafter_context": "text_and_images",
        "strategy": "majority_first", "judge_prompt": "kg-brief-v1",
        "max_changes": 1, "max_anchors": 10,
        "max_aligned_anchors": 5, "label_cache": False, "compressed_models": [],
        "compliance_deweight": True, "corrupt_labels": 0, "concurrency": 4,
        "batch_n": n, "k_max": training_n // n, "test_n": 200, "test_mode": "fixed",
        "gate_mode": "metric_only", "gate_objective": "recall_fpr",
        "gate_recall_tol": 0.03, "gate_fpr_tol": 0.03, "epsilon": 0,
    }


def worker_options(n: int) -> dict:
    """Server-owned CLI options, also recorded in the job audit."""
    if type(n) is not int or n not in SCHEDULES:
        raise ValueError("Unknown training batch size")
    return dict(draft_attempts=2, batch_size=10, anthropic_prompt_cache="on",
                draft_screen="on", drafter_feedback="on", drafter_images="all",
                drafter_effort="medium", single_rule=True, gate_reask=2,
                gate_reask_original_groups=True)


def arguments(n: int, *, area: str = DEFAULT_POLICY_AREA) -> list[str]:
    manifest, plan = ((MNIST_SAMPLE_MANIFEST, DIGIT_PLAN) if area == MNIST_POLICY_AREA
                      else (GENAI_PORTABLE_MANIFEST, ACTIVE_PLAN))
    argv = ["--manifest", str(manifest), "--split-plan", str(plan)]
    for name, value in worker_options(n).items():
        argv.append("--" + name.replace("_", "-"))
        if value is not True:
            argv.append(str(value))
    return argv
