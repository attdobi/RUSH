"""A graph that has ended its growth, for the runs that read it or start from it."""
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pipeline import experiment as exp
from pipeline.experiment.split_plan import plan_summary
from pipeline.manifest import load_policy_markdown
from pipeline.policy_diff import _version_dir
from pipeline.providers.kg_label import example_pictures, learned_rules


@dataclass(frozen=True)
class GrownGraph:
    state: dict[str, Any]
    version: str
    folder: Path
    rules: list[str]
    # The labeled pictures that its rules come with: the label and the file.
    examples: tuple[tuple[str, str], ...] = ()


def must_have_ended(record: str, state: Mapping[str, Any], area: str) -> None:
    """A run that was stopped counts too. What it had kept by then stands."""
    if state["area"] != area or not state["status"].startswith(("completed", "stopped")):
        raise ValueError(f"{record} is not a finished run for {area}")


def must_not_know(record: str, state: Mapping[str, Any], plan: Mapping[str, Any]) -> None:
    """The final images of ``plan`` are new to a run that has learned from its training images.

    The plan keeps the two apart, so a run that trained on the same images has not trained on these.
    """
    grown, reads = state["split_plan"], plan_summary(plan)
    if (grown["fit_ids_sha256"] != reads["fit_ids_sha256"]
            or grown["gate_ids_sha256"] == reads["gate_ids_sha256"]):
        raise ValueError(f"{record} was not grown on this plan's training images, "
                         "or it chose its rules on the final images")


def must_suit_every_image(record: str, state: Mapping[str, Any]) -> None:
    """What has grown for pairs of labels is read on a second look, behind its labeled pictures (``pair_judge.py``)."""
    if "grows" in state:
        raise ValueError(f"{record} is only for images in doubt between two labels")


def load(root: Path, record: str, area: str) -> GrownGraph:
    state = json.loads(exp.state_path(root, record).read_text(encoding="utf-8"))
    must_have_ended(record, state, area)
    must_suit_every_image(record, state)
    folder = _version_dir(root, state["current_version"], area)
    policy = load_policy_markdown(folder)
    return GrownGraph(state, state["current_version"], folder, learned_rules(policy, area),
                      example_pictures(policy))


def load_start(root: Path, record: str, area: str) -> GrownGraph:
    """The graph whose answers a tree starts from."""
    graph = load(root, record, area)
    if not graph.rules:
        raise ValueError(f"{record} kept no rule, so its answers are those of the simple question")
    return graph
