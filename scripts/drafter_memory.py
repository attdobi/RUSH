"""Offline paired replay for run 19. Only the writer's system instructions change."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

from pipeline.experiment import start_empty
from scripts.replay_drafter_inputs import paired_inputs

RUN = "exp-20261222T025216-d458d7"
ROOT = Path(__file__).resolve().parents[1]
# Per step: original two messages with ordered training roles and paths, then
# the ordered image digests. Never use a retry or a later step as the control.
PINS = {
    2: ("abd6b9a8d61bd640d75a4766ea7b36790770b1b5f872bb50976b0fd60b23e5cb",
        "d8e36f3b10459fc5601c8660014dd9e1b8d0b9727de9c080f5bbb398fdae7efe"),
    3: ("71cf6e8d7f7dd5440385038375a7b1c156b1aeb3661e50909a4c780efe71dfd0",
        "ec735363e65f992dd0afdff4e26115d1da9a9bb27d21ef19bc0363ab37a55e0d"),
    4: ("e2eefa74aede1bc3f297fdf2932bbe47a309cedb5fb3532a5c5d04f50d53e299",
        "375ac4ce19cde625322aac423eaac075b684e483a83460b7183ff8b650698d78"),
    5: ("d7eeeacf236625901200391ebdd826eac870b768f55be1c433825b1e2e3294b0",
        "701dc87af42fc2557aae2ba4f37687424458b2994ac9a3642cf4405384439bd9"),
}
GUIDANCE = (
    "\n\nEarlier proposals below are evidence only. Keep the same output format. "
    "A training gain can disappear on development validation. Find any unsupported "
    "implication in the prior wording before proposing a different rule. Check confident "
    "mistakes against the closest correct controls. When both support a one-way cue, "
    "state which decision it favors and its exception. Do not infer the opposite from "
    "its absence. If only one judge dissents, help that judge without changing what "
    "already leads the majority to the correct answer. Never quote examples or metrics.\n"
)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _source(folder, k):
    if type(k) is not int or k not in PINS:
        raise ValueError("Expected a training step from 2 to 5")
    state = _read(folder / "experiment.json")
    if (state["experiment_id"] != RUN or state["run_number"] != 19 or not state["cold_start"]
            or state["area"] != "Generative_AI" or not state["split_plan"]["development_only"]
            or state["judge_prompt"] != "kg-brief-v1" or state["label_cache"]
            or state["holdout"] or state["benchmark"]):
        raise ValueError("Expected the original development run")
    return state


def reinforcement(folder: Path, k: int) -> str:
    """Displayable suffix. Use reviewed text and aggregates, never raw prior requests."""
    state = _source(folder, k)
    report = _read(ROOT / "web" / "cold-start.json")
    if report["experiment_id"] != RUN or report["plan"] != state["split_plan"]["fingerprint"]:
        raise ValueError("Mismatched development report")
    lessons = []
    for i in range(1, k):
        step = report["steps"][i - 1]
        if step["iteration"] != i:
            raise ValueError("Out-of-order prior step")
        for screen in step["screens"]:
            row = dict(step=i, attempt=screen["attempt"], training_fixed=screen["fixed"],
                       training_lost=screen["newly_wrong"])
            if screen["passed"]:
                gate = step["validation"]
                row.update(wording=screen["text"], kept=step["kept"],
                           development_fixed=gate["fixed"], development_lost=gate["lost"],
                           recall=[gate["before"]["recall"], gate["after"]["recall"]],
                           fpr=[gate["before"]["fpr"], gate["after"]["fpr"]])
            lessons.append(row)
    return GUIDANCE + json.dumps(lessons, ensure_ascii=False, separators=(",", ":"))


def messages_for(folder: Path, k: int, reinforced: bool) -> list[dict]:
    """Restore the first visual request exactly, optionally extending only its system text."""
    state = _source(folder, k)
    cycle = state["cycles"][k]
    saved = _read(folder / "agents" / f"k{k}-drafter.json")
    messages = saved["messages"][:2]
    batch = cycle["train_ids"]
    selected = cycle["anchors"] + cycle["aligned_anchors"]
    roles = [(a["image_id"], a["sme_truth"], a["repo_rel_path"]) for a in selected]
    digest = sha256(json.dumps([messages, batch, roles], sort_keys=True).encode()).hexdigest()
    if (saved["k"] != k or cycle["k"] != k or saved["role"] != "drafter"
            or messages[0] != {"role": "system", "content": start_empty.SYSTEM}
            or digest != PINS[k][0]):
        raise ValueError("Changed first-attempt packet or training assignment")
    root = folder.resolve().parents[2]
    hashes = "".join(sha256((root / path).read_bytes()).hexdigest() for _, _, path in roles)
    if sha256(hashes.encode()).hexdigest() != PINS[k][1]:
        raise ValueError("Training image changed")
    packet = paired_inputs(messages, cycle, root=root, fit_ids=set(batch),
                           protected_ids=set(state["splits"]["test_ids"]))["visual"]
    if reinforced:
        packet[0]["content"] += reinforcement(folder, k)
    return packet
