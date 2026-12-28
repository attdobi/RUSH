"""What a second look at the images in doubt has changed, from the stored answers of a study.

All steps with ``look_again`` ask again about the same images and start from the same first answers, so a difference
between two of them comes from what goes along. An image without an answer is wrong.

Two answers without a second request stand beside them. ``lookup`` takes the label of the most similar labeled image,
so no model has a say. ``vote`` takes the label of the seven most similar ones where all agree, else the first answer.
A second look that does no better is not worth its time.

What is learned about two labels can repair a mistake only if the right label is one of them. ``in_reach`` says how many
mistakes like that a way leaves.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
import itertools
from pathlib import Path
from typing import Any, NamedTuple

from pipeline import experiment as exp
from pipeline.experiment import look_again
from pipeline.experiment.split_plan import load_split_plan
from pipeline.scoring.tasks import task_for_area

FIRST, LOOKUP, VOTE = "first", "lookup", "vote"
# What the site calls each of them.
NAMES = {FIRST: "simple question", LOOKUP: "most similar digit, without a model",
         VOTE: "simple question, outvoted by seven similar digits", "nearest": "second look, six similar digits",
         "named": "second look, told only the two labels", "told": "second look, six similar digits and words",
         "hard": "second look, six similar digits and hard cases", "more": "second look, twelve similar digits",
         "random": "second look, six digits drawn by chance"}


class Looks(NamedTuple):
    """The answers of a study that looks again."""
    truth: dict[str, str]
    images: dict[str, list[str]]        # All images that were read, by role.
    first: dict[str, str]
    pairs: dict[str, list[str]]         # The images in doubt, by the two labels.
    ways: dict[str, dict[str, str]]     # What each way says about them.

    def said(self, way: str) -> dict[str, str]:
        """The answers to all images. One that is not in doubt keeps its first answer."""
        if way == FIRST:
            return self.first
        doubt = {image for some in self.pairs.values() for image in some}
        return {**{image: label for image, label in self.first.items() if image not in doubt},
                **{image: label for image, label in self.ways[way].items() if image in doubt}}


def read(study: Mapping[str, Any], data: Path, plans: Path) -> Looks:
    """From the record of a study: every step that has looked again so far."""
    steps = [step for step in study["steps"] if "look_again" in step]
    if not steps:
        raise ValueError(f"{study['study_id']} looks at no image again")
    step, look = steps[0], steps[0]["look_again"]
    task, plan = task_for_area(step["area"]), load_split_plan(plans / step["plan"])
    if step.get("split_fingerprint") not in (None, plan["fingerprint"]):
        raise ValueError(f"{plans / step['plan']} is another plan than the one that the study has read")
    images = {"training": plan["fit_ids"], "validation": plan["gate_ids"]}
    if plan.get("leak_checks", {}).get("practice_on_training_images"):
        images = {"training": [*plan["fit_ids"], *plan["gate_ids"]]}
    alike = look_again.read_alikes(data / "studies" / study["study_id"] / "look-alikes.jsonl")
    ways = {LOOKUP: {image: one.near[0][0] for image, one in alike.items()},
            VOTE: {image: one.vote for image, one in alike.items()}}
    for step in steps:
        ways[step["look_again"]["way"]] = look_again.answers(
            [data / "runs" / run["id"] for run in step["records"]], task.classes)
    return Looks(truth=exp.load_truth_labels(plans / plan["manifest"], task=task), images=images,
                 first=look_again.answers([data / "runs" / run for run in look["first_answers"]], task.classes),
                 pairs=look_again.in_doubt(alike, itertools.chain(*images.values())), ways=ways)


def changes(before: Mapping[str, str], after: Mapping[str, str], truth: Mapping[str, str], images: Iterable[str]
            ) -> dict[str, float]:
    """How many of these images were wrong and are right now, and the other way around."""
    images = list(images)
    was, now = ([said.get(i) == truth[i] for i in images] for said in (before, after))
    repaired, spoiled = sum(n > w for w, n in zip(was, now)), sum(w > n for w, n in zip(was, now))
    return {"images": len(images), "wrong_before": was.count(False), "wrong_after": now.count(False),
            "repaired": repaired, "spoiled": spoiled,
            "p": round(min(1.0, 2 * exp.sign_test_p(max(repaired, spoiled), min(repaired, spoiled))), 4)}


def compare(looks: Looks) -> dict[str, dict]:
    """The first answers, each way with the two labels in doubt, and each pair of ways."""
    truth, first, pairs = looks.truth, looks.first, looks.pairs
    images = [*itertools.chain(*looks.images.values())]
    doubt = [image for some in pairs.values() for image in some]
    reach = [image for pair, some in pairs.items() for image in some if truth[image] in pair.split("|")]
    mistakes = [image for image in images if first.get(image) != truth[image]]
    found = {"first": {"images": len(images), "wrong": len(mistakes), "in_doubt": len(doubt),
                       "wrong_in_doubt": len(set(mistakes) & set(doubt)), "in_reach": len(set(mistakes) & set(reach))},
             "ways": {}, "against": {}}
    for way, again in looks.ways.items():
        one = changes(first, again, truth, doubt)
        found["ways"][way] = {**one, "right_of_all": len(images) - len(mistakes) + one["repaired"] - one["spoiled"],
                              "in_reach": changes(first, again, truth, reach)["wrong_after"],
                              "pairs": {pair: changes(first, again, truth, some) for pair, some in pairs.items()}}
    for a, b in itertools.combinations(looks.ways, 2):
        found["against"][f"{b} in place of {a}"] = changes(looks.ways[a], looks.ways[b], truth, doubt)
    return found


def in_short(found: Mapping[str, Any]) -> dict[str, Any]:
    """The same without the single pairs of labels, for the record of the study."""
    return {**found, "ways": {way: {key: value for key, value in one.items() if key != "pairs"}
                              for way, one in found["ways"].items()}}


def readings(looks: Looks, ways: Iterable[str]) -> Iterator[tuple[str, str, dict[str, str], dict[str, str]]]:
    """For each role of the images and each way: the role, what the site calls the way, its answers and the truth."""
    said = {way: looks.said(way) for way in ways}
    for role, ids in looks.images.items():
        truth = {image: looks.truth[image] for image in ids}
        for way, answers in said.items():
            yield role, NAMES[way], {image: answers[image] for image in ids if image in answers}, truth
