#!/usr/bin/env python3
"""What a second look at the images in doubt changes, for every step of a study with ``look_again``.

    python -m scripts.compare_looks STUDY_ID --plans DIR [--data DIR] [--json]

It reads the stored answers and asks no model. All steps look again at the same images and start from the same
first answers, so a difference between two of them comes from what goes along. An image without an answer is wrong.

Two answers without a second request stand beside them. ``lookup`` takes the label of the most similar labeled image,
so no model has a say. ``vote`` takes the label of the seven most similar ones where all agree, else the first answer.
A second look that does no better is not worth its time.

What is learned about two labels can repair a mistake only if the right label is one of them. ``in_reach`` says how many
mistakes like that a way leaves.
"""
from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping
import itertools
import json
from pathlib import Path

from pipeline import experiment as exp
from pipeline.experiment import look_again
from pipeline.experiment.split_plan import load_split_plan
from pipeline.io_paths import REPO_ROOT
from pipeline.scoring.tasks import task_for_area


def changes(before: Mapping[str, str], after: Mapping[str, str], truth: Mapping[str, str], images: Iterable[str]
            ) -> dict[str, float]:
    """How many of these images were wrong and are right now, and the other way around."""
    images = list(images)
    was, now = ([said.get(i) == truth[i] for i in images] for said in (before, after))
    repaired, spoiled = sum(n > w for w, n in zip(was, now)), sum(w > n for w, n in zip(was, now))
    return {"images": len(images), "wrong_before": was.count(False), "wrong_after": now.count(False),
            "repaired": repaired, "spoiled": spoiled,
            "p": round(min(1.0, 2 * exp.sign_test_p(max(repaired, spoiled), min(repaired, spoiled))), 4)}


def compare(study: Mapping, data: Path, plans: Path) -> dict[str, dict]:
    """The first answers, each way with the two labels in doubt, and each pair of ways."""
    steps = [step for step in study["steps"] if "look_again" in step]
    if not steps:
        raise ValueError(f"{study['study_id']} looks at no image again")
    step, look = steps[0], steps[0]["look_again"]
    labels, plan = task_for_area(step["area"]).classes, load_split_plan(plans / step["plan"])
    if step.get("split_fingerprint") not in (None, plan["fingerprint"]):
        raise ValueError(f"{plans / step['plan']} is another plan than the one that the study has read")
    truth = exp.load_truth_labels(plans / plan["manifest"], task=task_for_area(step["area"]))
    images = [*plan["fit_ids"], *plan["gate_ids"]]
    first = look_again.answers([data / "runs" / run for run in look["first_answers"]], labels)
    alike = look_again.read_alikes(data / "studies" / study["study_id"] / "look-alikes.jsonl")
    pairs = look_again.in_doubt(alike, images)
    doubt = [image for some in pairs.values() for image in some]
    reach = [image for pair, some in pairs.items() for image in some if truth[image] in pair.split("|")]

    second = {"lookup": {image: one.near[0][0] for image, one in alike.items()},
              "vote": {image: one.vote for image, one in alike.items()}}
    for step in steps:
        runs = [data / "runs" / run["id"] for run in step["records"]]
        second[step["look_again"]["way"]] = look_again.answers(runs, labels)
    mistakes = [image for image in images if first.get(image) != truth[image]]
    found = {"first": {"images": len(images), "wrong": len(mistakes), "in_doubt": len(doubt),
                       "wrong_in_doubt": len(set(mistakes) & set(doubt)), "in_reach": len(set(mistakes) & set(reach))},
             "ways": {}, "against": {}}
    for way, again in second.items():
        one = changes(first, again, truth, doubt)
        found["ways"][way] = {**one, "right_of_all": len(images) - len(mistakes) + one["repaired"] - one["spoiled"],
                              "in_reach": changes(first, again, truth, reach)["wrong_after"],
                              "pairs": {pair: changes(first, again, truth, some) for pair, some in pairs.items()}}
    for a, b in itertools.combinations(second, 2):
        found["against"][f"{b} in place of {a}"] = changes(second[a], second[b], truth, doubt)
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study")
    parser.add_argument("--plans", type=Path, required=True, help="The folder with the plans of the study")
    parser.add_argument("--data", type=Path, default=REPO_ROOT / "data", help="The folder with studies/ and runs/")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    study = json.loads((args.data / "studies" / args.study / "study.json").read_text(encoding="utf-8"))
    found = compare(study, args.data, args.plans)
    if args.json:
        print(json.dumps(found, indent=1))
        return 0

    def line(name: str, row: Mapping) -> str:
        return (f"{name}: {row['images']} images, wrong {row['wrong_before']} before and {row['wrong_after']} after, "
                f"{row['repaired']} repaired, {row['spoiled']} spoiled, p {row['p']:.3f}")

    first = found["first"]
    print(f"{first['images']} images, {first['wrong']} of them wrong at the first answer. "
          f"In doubt are {first['in_doubt']}, with {first['wrong_in_doubt']} of the mistakes. "
          f"For {first['in_reach']} of these the right label is one of the two.")
    for way, one in found["ways"].items():
        print(f"\n{line(way, one)}. Right of all: {one['right_of_all']}. Mistakes left in reach of words: "
              f"{one['in_reach']}, {one['in_reach'] / one['images']:.1%} of the images in doubt")
        for pair, row in sorted(one["pairs"].items(), key=lambda item: -item[1]["images"]):
            if row["images"] >= 10:     # --json has all of them.
                print(f"  {line(pair, row)}")
    print()
    for name, row in found["against"].items():
        print(line(name, row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
