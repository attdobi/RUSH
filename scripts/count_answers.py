#!/usr/bin/env python3
"""How often a model was right in the judges' steps of a study, and what its mistakes are.

    python -m scripts.count_answers STUDY --plans DIR [--data DIR] [--beside STUDY] [--json]

It reads the stored answers and asks no model. The first step is the simple question. Every other way to ask
is set beside its first reading, on the images that both have read. An image without an answer is wrong.
``scan_answers`` says how the replies came in, this says whether they were right.

A mistake lasts if it comes up in at least two of three readings of the same question. ``--beside`` names an
earlier study whose first step asked it about these images too, for example one with another model.
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterable, Mapping
import json
import math
from pathlib import Path
from typing import Any, NamedTuple

from pipeline import experiment as exp
from pipeline.experiment.split_plan import load_split_plan
from pipeline.io_paths import REPO_ROOT
from pipeline.runner import ASKED_ALIKE
from pipeline.scoring.tasks import task_for_area
from scripts.scan_answers import Reading as Replies, rows

NONE = "none"


class Reading(NamedTuple):
    """What was said once about a list of images."""
    title: str
    question: str                    # The same for two readings that asked the same way.
    role: dict[str, str]             # Image to "training" or "validation".
    votes: dict[str, dict[str, Any]]
    folders: list[Path]

    def said(self, image: str) -> str:
        return str(self.votes[image]["label"]) if image in self.votes else NONE

    def wrong(self, truth: Mapping[str, str], images: Iterable[str] | None = None) -> list[str]:
        return [i for i in (self.role if images is None else images) if self.said(i) != truth[i]]


def readings(study: Mapping[str, Any], data: Path) -> list[Reading]:
    """Every reading of the judges' steps, in the order they ran. A second run of one only fills its gaps."""
    found: dict[tuple[int, int], Reading] = {}
    for number, step in enumerate(study["steps"]):
        for record in step.get("records", []) if step["kind"] == "judges" else ():
            folder = data / "runs" / record["id"]
            run = json.loads((folder / "run_manifest.json").read_text(encoding="utf-8"))
            models = [m["model_id"] for m in run["models"]]
            asked = json.dumps([models, *(run.get(key) for key in ASKED_ALIKE)], sort_keys=True)
            one = found.setdefault((number, record.get("reading", 1)), Reading(step["title"], asked, {}, {}, []))
            one.role.update(dict.fromkeys(run["sample_ids"], record["images"]))
            one.folders.append(folder)
            labels = task_for_area(run["area"]).classes
            for vote in rows(folder / "label_votes.jsonl"):
                if vote["label"] in labels:
                    one.votes.setdefault(vote["image_id"], vote)
    return [found[key] for key in sorted(found)]


def spread(hits: int, of: int) -> list[float]:
    """The 95% range of a share in percent (Wilson)."""
    z, share = 1.96, hits / of
    middle, wide = share + z * z / (2 * of), z * math.sqrt(share * (1 - share) / of + z * z / (4 * of * of))
    return [round(100 * (middle + side * wide) / (1 + z * z / of), 1) for side in (-1, 1)]


def one_reading(reading: Reading, truth: Mapping[str, str]) -> dict[str, Any]:
    images, wrong = list(reading.role), set(reading.wrong(truth))
    replies = Replies(reading.folders).replies
    took = Counter({image: n for (_, image), n in replies.items()})
    late = [i for i in reading.votes if took[i] > 2]
    votes = reading.votes.values()
    return {
        "title": reading.title, "images": len(images), "right": len(images) - len(wrong),
        "right_percent": round(100 - 100 * len(wrong) / len(images), 2),
        "range_percent": spread(len(images) - len(wrong), len(images)),
        "wrong_by_role": {role: f"{sum(reading.role[i] == role for i in wrong)} of {n}"
                          for role, n in Counter(reading.role.values()).items()},
        "no_answer": len(images) - len(reading.votes),
        "answered_at_the_second_reply": sum(took[i] == 2 for i in reading.votes),
        "answered_later": len(late), "right_among_those": sum(i not in wrong for i in late),
        "tokens_written": round(sum(v.get("output_tokens") or 0 for v in votes) / max(1, len(votes))),
        "of_them_thinking": round(sum(v.get("reasoning_tokens") or 0 for v in votes) / max(1, len(votes))),
    }


def beside(first: Reading, other: Reading, truth: Mapping[str, str]) -> dict[str, Any]:
    """Another way to ask against the first reading, on the images that both have read."""
    images = [i for i in other.role if i in first.role]
    was, now = set(first.wrong(truth, images)), set(other.wrong(truth, images))
    repaired, spoiled = len(was - now), len(now - was)
    return {"title": other.title, "images": len(images), "wrong_at_first": len(was), "wrong_here": len(now),
            "repaired": repaired, "spoiled": spoiled,
            "p": round(min(1.0, 2 * exp.sign_test_p(max(repaired, spoiled), min(repaired, spoiled))), 4)}


def several(first: Reading, others: list[Reading], truth: Mapping[str, str]) -> dict[str, Any]:
    """How much the answers to one question move. The images are those that every reading has."""
    all_of_them = [first, *others]
    images = [i for i in first.role if all(i in r.role for r in others)]
    times = Counter(i for r in all_of_them for i in r.wrong(truth, images))
    lasting = [i for i in images if times[i] * 2 > len(all_of_them)]
    always = [i for i in images if times[i] == len(all_of_them)]
    per_reading = times.total() / len(all_of_them)
    of_all = len(first.wrong(truth)) / len(first.role)
    share = len(lasting) / per_reading if per_reading else 0
    return {
        "images": len(images), "readings": len(all_of_them),
        "right_in_each": [len(images) - len(r.wrong(truth, images)) for r in all_of_them],
        "wrong_so_many_times": {role: [sum(times[i] == n for i in images if role in ("all", first.role[i]))
                                       for n in range(len(all_of_them) + 1)]
                                for role in ("all", *sorted({first.role[i] for i in images}))},
        "answer_moved": sum(len({r.said(i) for r in all_of_them}) > 1 for i in images),
        "lasting": len(lasting), "share_that_lasts": round(share, 3),
        "lasting_percent_of_all": round(100 * of_all * share, 2),
        "always_wrong_by_true_label": dict(Counter(truth[i] for i in always).most_common()),
        "always_wrong_by_first_answer": dict(Counter(first.said(i) for i in always).most_common()),
        "always_the_same_wrong_answer": sum(len({r.said(i) for r in all_of_them}) == 1 for i in always),
        "kinds_always_wrong": kinds(first, always, truth),
    }


def kinds(reading: Reading, images: Iterable[str], truth: Mapping[str, str]) -> dict[str, int]:
    return dict(Counter(f"{truth[i]} read as {reading.said(i)}" for i in images).most_common())


def own_confidence(reading: Reading, truth: Mapping[str, str]) -> list[dict[str, Any]]:
    """What a second look would catch if only the images went back that the model was least sure of."""
    sure = {i: round(reading.votes[i].get("confidence") or 0, 2) if i in reading.votes else -1 for i in reading.role}
    wrong, seen, caught, steps = Counter(sure[i] for i in reading.wrong(truth)), 0, 0, []
    for level, images in sorted(Counter(sure.values()).items()):
        seen, caught = seen + images, caught + wrong[level]
        steps.append({"at_most": level, "images": seen, "mistakes_among_them": caught})
    return steps


def next_to(first: Reading, old: list[Reading], truth: Mapping[str, str]) -> dict[str, Any]:
    """An earlier study's readings of the same question, on the images that all have read."""
    images = [i for i in first.role if all(i in r.role for r in old)]
    missed = Counter(i for r in old for i in r.wrong(truth, images))
    mine = set(first.wrong(truth, images))
    groups = {"never misread there": [i for i in images if not missed[i]],
              "misread there at least once": [i for i in images if missed[i]],
              "misread there every time": [i for i in images if missed[i] == len(old)]}
    return {"images": len(images), "right_there": [len(images) - len(r.wrong(truth, images)) for r in old],
            "right_here": len(images) - len(mine),
            "misread_here": {name: f"{len(mine.intersection(some))} of {len(some)}" for name, some in groups.items()}}


def count(study: Mapping[str, Any], data: Path, plans: Path, earlier: Mapping[str, Any] | None = None) -> dict[str, Any]:
    truth: dict[str, str] = {}
    for step in study["steps"]:
        if step["kind"] == "judges":
            task = task_for_area(step["area"])
            truth |= exp.load_truth_labels(plans / load_split_plan(plans / step["plan"])["manifest"], task=task)
    first, *others = readings(study, data)
    again = [r for r in others if r.question == first.question]
    wrong = first.wrong(truth)
    found = {
        "readings": [one_reading(r, truth) for r in (first, *others)],
        "beside_the_first_reading": [beside(first, r, truth) for r in others if r.question != first.question],
        "mistakes": {"kinds": kinds(first, wrong, truth),
                     "by_answer": dict(Counter(first.said(i) for i in wrong).most_common()),
                     "by_true_label": dict(Counter(truth[i] for i in wrong).most_common())},
        "own_confidence": own_confidence(first, truth),
        "misread": [f"{i}: {truth[i]} read as {first.said(i)}" for i in sorted(wrong)],
    }
    if again:
        found["several_readings"] = several(first, again, truth)
    if earlier:
        old = readings(earlier, data)
        same_question = [r for r in old if r.question == old[0].question]
        found["beside_the_earlier_study"] = next_to(first, same_question, truth)
    return found


def in_lines(value: Any, depth: int = 0) -> Iterable[str]:
    """The result as indented lines. A list or a mapping without another one in it stays on one line."""
    for name, part in value.items() if isinstance(value, dict) else enumerate(value, start=1):
        start = "  " * depth + str(name).replace("_", " ")
        inside = list(part.values()) if isinstance(part, dict) else part if isinstance(part, list) else None
        if inside is None:
            yield f"{start}: {part}"
        elif any(isinstance(p, (dict, list)) for p in inside):
            yield start
            yield from in_lines(part, depth + 1)
        else:
            words = [f"{str(k).replace('_', ' ')} {v}" for k, v in part.items()] if isinstance(part, dict) else map(str, part)
            yield f"{start}: {', '.join(words) or 'none'}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study")
    parser.add_argument("--plans", type=Path, required=True, help="The folder with the plans of the study")
    parser.add_argument("--data", type=Path, default=REPO_ROOT / "data", help="The folder with studies/ and runs/")
    parser.add_argument("--beside", metavar="STUDY", help="An earlier study that asked the same question")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    def record(study: str) -> dict[str, Any]:
        return json.loads((args.data / "studies" / study / "study.json").read_text(encoding="utf-8"))

    study = record(args.study)
    if study["status"] != "completed":
        parser.error(f"{args.study} is {study['status']}. Its answers are counted when it has completed.")
    found = count(study, args.data, args.plans, record(args.beside) if args.beside else None)
    print(json.dumps(found, indent=1) if args.json else "\n".join(in_lines(found)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
