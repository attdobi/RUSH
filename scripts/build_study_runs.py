"""List every published study run with its spending, and graph runs with their first reading.

python -m scripts.build_study_runs --records <data folder of the checkout that ran them>

Scores come from the published study files in web/. Spending comes from the run records, split by
pipeline.experiment.spend.
The output holds totals only: no image, prompt, answer or run folder path.
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pipeline.io_paths import REPO_ROOT

WEB = REPO_ROOT / "web"
OUT = WEB / "study-runs.json"
SCHEMA = "rush.study-runs/1"
TOKENS = ("calls", "input_tokens", "cached_input_tokens", "output_tokens")
STOPPED_EARLY = "exp-20261221T173128-8a8406"
STOPPED_READING = "20261221T173128-bcadefab"
DRAFT_CHECK = re.compile(r"^k(\d+) draft screen")
# Studies of the Decisions APIs. Each groups the runs that answer one question.
TREES = (
    ("Generative_AI", "Luna · Direct question, then a grown tree", "#treeStudy",
     ("texp-20261222T040215-21aa16", "texp-20261222T040239-109fee", "texp-20261222T040451-0c8ad9")),
    ("Generative_AI", "Luna · Growing from random or low-confidence examples", "#treeStudy",
     ("texp-20261222T040542-a38309", "texp-20261222T040742-fc73e0", "texp-20261222T040635-b00666",
      "texp-20261222T040757-f57396")),
    ("Generative_AI", "Gemini · Direct question, then a grown tree", "#treeStudy",
     ("texp-20261222T040215-e07720", "texp-20261222T040239-eeddc3", "texp-20261222T040451-d6692a")),
    ("Generative_AI", "Gemini · Growing from random or low-confidence examples", "#treeStudy",
     ("texp-20261222T040542-be52b6", "texp-20261222T040635-ee70c7")),
    ("Generative_AI", "Both routers · Growing without and with split guidance", "#apo-comparison",
     ("texp-20261221T150502-954cfa", "texp-20261221T152028-e25a84")),
    ("Generative_AI", "Both routers · Round one tree against the direct question", "#decisions-audit",
     ("texp-20261221T070352-9c08b2",)),
    ("MNIST_Digits", "Both routers · Round one tree against the direct question", "#decisions-audit",
     ("texp-20261221T070425-a45fac",)),
)
# Offline checks of the driver with simulated answers. They cost nothing and score nothing.
REHEARSALS = {"Generative_AI": [7, 9, 10], "MNIST_Digits": []}


def read(name: str) -> dict[str, Any]:
    return json.loads((WEB / f"{name}.json").read_text(encoding="utf-8"))


def graph_records() -> list[tuple[dict[str, Any], str, str]]:
    """Each published run with its starting policy and the page section that explains it."""
    schedules, focused, brief = read("kg-schedules"), read("focused-batches"), read("brief-study")
    return [
        *((run, "v0.1", "#kg-schedules") for run in schedules["runs"]),
        (read("kg-growth"), "v0.1", "#kg-growth"),
        *((arm, "v0.1", "#focused-batches") for arm in focused["arms"]),
        (brief["growth"], "v0.1", "#briefStudy"),
        (brief["labels_growth"], "v0.1", "#briefStudy"),
        (read("cold-start"), "v0.0", "#coldGraph"),
        (read("cold-wide"), "v0.0", "#coldGraph"),
        (read("cold-expanded"), "v0.0", "#findings"),
        (read("digit-start"), "v0.0", "#coldGraph"),
        (read("digit-expanded"), "v0.0", "#findings"),
    ]


def started(experiment_id: str) -> str:
    stamp = datetime.strptime(experiment_id.split("-")[1], "%Y%m%dT%H%M%S")
    return stamp.replace(tzinfo=timezone.utc).isoformat().replace("+00:00", "Z")


def panel(rows: list[dict[str, Any]], area: str) -> dict[str, Any]:
    row = next(r for r in rows if r["model"] == "panel")
    # GenAI validation holds 100 AI images and 100 photographs, so counts are also percentages.
    recall = row.get("recall", row["caught"] / 100 if area == "Generative_AI" else None)
    fpr = row.get("fpr", row["false_alarms"] / 100 if area == "Generative_AI" else None)
    return {"correct": row["correct"], "recall": recall, "fpr": fpr}


def compact(spend: dict[str, Any]) -> dict[str, Any]:
    """The run's spend block, added up over the passes within a step."""
    rows: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in spend["rows"]:
        if not row.get("cost_usd"):
            continue
        key = (row["step"], row["role"], row["model_id"])
        total = rows.setdefault(key, {"step": key[0], "role": key[1], "model_id": key[2],
                                      **dict.fromkeys(TOKENS, 0), "cost_usd": 0.0})
        for name in TOKENS:
            total[name] += row.get(name) or 0
        total["cost_usd"] += row["cost_usd"]
    out = [{**row, "cost_usd": round(row["cost_usd"], 6)} for _, row in sorted(rows.items())]
    return {"schema": 1, "total_usd": round(spend["total_usd"], 6),
            "unattributed_usd": round(spend.get("unattributed_usd") or 0, 6), "rows": out}


def build(spend_of) -> dict[str, Any]:
    """``spend_of(experiment_id)`` returns the agreed spend block of one run."""
    runs = []
    for record, start, section in graph_records():
        area = record.get("area") or "Generative_AI"
        identifier = record["experiment_id"]
        steps = record["steps"]
        spend = compact(spend_of(identifier))
        if abs(spend["total_usd"] - record["cost_usd"]) > 0.0001:
            raise SystemExit(f"{identifier}: spending differs from the published cost")
        runs.append({
            "area": area, "run_number": record["run_number"], "experiment_id": identifier,
            "started_at": started(identifier), "start": start, "validation_images": 200,
            "planned_steps": record.get("planned_steps") or len(steps), "steps": len(steps),
            "train_batch": record["train_batch"], "kept": sum(1 for s in steps if s["kept"]),
            "status": record.get("status") or "completed",
            "panel": panel(record["start"], area), "section": section, "spend": spend,
        })
    pilot = read("apo-comparison")["development"][0]
    runs.append({
        "area": pilot["area"], "run_number": pilot["run_number"], "experiment_id": pilot["experiment_id"],
        "started_at": started(pilot["experiment_id"]), "start": pilot["base_version"],
        "validation_images": pilot["gate_n"], "planned_steps": len(pilot["cycles"]),
        "steps": len(pilot["cycles"]), "train_batch": pilot["batch_n"],
        "kept": len(pilot["accepted_cycles"]), "status": "completed", "panel": None,
        "section": "#apo-comparison", "spend": compact(spend_of(pilot["experiment_id"])),
    })
    # Run 11 was stopped during its first reading, to align the judges' request sizes. The
    # interrupted reading was paid for, although the run's own total stayed at zero.
    runs.append({
        "area": "Generative_AI", "run_number": 11, "experiment_id": STOPPED_EARLY,
        "started_at": started(STOPPED_EARLY), "start": "v0.1", "validation_images": 200,
        "planned_steps": 4, "steps": 0, "train_batch": 20, "kept": 0, "status": "stopped",
        "panel": None, "section": None,
        "spend": compact(spend_of(STOPPED_EARLY)),
    })
    runs.sort(key=lambda r: r["started_at"], reverse=True)
    trees = [{"area": area, "label": label, "section": section, "started_at": started(ids[0]),
              "runs": [{"experiment_id": i, "spend": compact(spend_of(i))} for i in ids]}
             for area, label, section, ids in TREES]
    trees.sort(key=lambda r: r["started_at"], reverse=True)
    return {"schema": SCHEMA, "rehearsals": REHEARSALS, "runs": runs, "trees": trees}


def spend_reader(records: Path):
    from pipeline.experiment.spend import graph_spend, rebuild_spend

    runs_dir = records / "runs"

    def spend_of(identifier: str) -> dict[str, Any]:
        if identifier.startswith("texp-"):
            return rebuild_spend(records / "tree-experiments" / identifier, runs_dir)
        folder = records / "experiments" / identifier
        state = json.loads((folder / "experiment.json").read_text(encoding="utf-8"))
        # A draft check that a stopped run never used is named only in its request log.
        screens = [(DRAFT_CHECK.match(p["label"]), p["run_id"]) for p in state.get("judge_requests") or []]
        loose = [{"run_id": run_id, "step": int(found.group(1)), "stage": "draft_check"}
                 for found, run_id in screens if found]
        if identifier == STOPPED_EARLY:
            loose = [{"run_id": STOPPED_READING, "step": 0, "stage": "start"}]
        if loose:
            state["passes"] = [*(state.get("passes") or []), *loose]
        return graph_spend(folder, runs_dir, state)

    return spend_of


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    args = parser.parse_args()
    report = build(spend_reader(args.records))
    OUT.write_text(json.dumps(report, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
