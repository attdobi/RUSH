"""Which labeled pictures an image is shown with when a model looks at it for the second time.

The model's first answer puts each image into a branch. A second request shows the image again, behind a few
labeled training pictures that fit its branch, and the second answer counts. So a request stays small, however
many pictures a graph holds. This module only picks the pictures. There are three ways, and one without any:

``mistakes``  images that the model has read wrong into this branch, and some that belong there
``random``    as many images of the same labels, drawn by chance
``nearest``   for each image the ones that look most like it, by the distance between the pixels
``none``      no pictures, which shows what a second request does by itself

All four look again at the same images, those of a branch with at least ``LEAST`` mistakes to learn from. So a
difference between two ways comes from the pictures. An image never sees itself, nor another copy of its file.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
import json
from pathlib import Path
import random

from pipeline.manifest import SampleRecord
from pipeline.scoring import _common

WAYS = ("mistakes", "random", "nearest", "none")
# LM Studio takes eight pictures in a request to a decision model, and one of them is the image to read.
PICTURES = 7
# So many of them belong to the branch. The others were read wrong into it.
OWN = 3
LEAST = PICTURES - OWN
Shown = dict[str, list[tuple[str, str]]]


def answers(runs: Iterable[Path], labels: Iterable[str]) -> dict[str, str]:
    """What a model said about each image in the runs of one reading. The first usable answer counts."""
    labels, said = frozenset(labels), {}
    for run in runs:
        for vote in _common.load_label_votes(run / "label_votes.jsonl") if (run / "label_votes.jsonl").is_file() else ():
            if vote["label"] in labels:
                said.setdefault(str(vote["image_id"]), vote["label"])
    return said


def shares(labels: Sequence[str], places: int) -> Counter[str]:
    """How many of the places each label gets, by how often it is there. The largest remainders fill up."""
    counts = Counter(labels)
    exact = {label: places * n / len(labels) for label, n in counts.items()}
    given = Counter({label: int(share) for label, share in exact.items()})
    left = places - given.total()
    for label in sorted(exact, key=lambda one: (given[one] - exact[one], one))[:left]:
        given[label] += 1
    return +given


def branches(first: Mapping[str, str], truth: Mapping[str, str], learn_from: Iterable[str]
             ) -> dict[str, tuple[list[str], list[str]]]:
    """For each branch with enough mistakes: the images read wrong into it, and those that belong there."""
    wrong: dict[str, list[str]] = {}
    right: dict[str, list[str]] = {}
    for image in sorted(learn_from):
        if said := first.get(image):
            (right if said == truth[image] else wrong).setdefault(said, []).append(image)
    return {branch: (images, right[branch]) for branch, images in sorted(wrong.items())
            if len(images) >= LEAST and len(right.get(branch, ())) >= OWN}


def pick(way: str, *, first: Mapping[str, str], records: Mapping[str, SampleRecord], learn_from: Iterable[str],
         again: Iterable[str], memory: Iterable[str], seed: str) -> Shown:
    """The pictures for each image to look at again, as label and image id in the order they are shown.

    ``first`` is what the model has said. It learns from its answers to ``learn_from`` and looks at ``again``
    once more. ``memory`` holds the labeled images that ``random`` and ``nearest`` may show. The sets are
    training images, and the last two never share one with ``again``.
    """
    if way not in WAYS:
        raise ValueError(f"{way!r} is none of {', '.join(WAYS)}")
    truth = {image: record.sme_label for image, record in records.items()}
    again = sorted(again)
    hidden = {records[image].sha256 for image in again}
    learn_from, memory = ([i for i in sorted(images) if records[i].sha256 not in hidden]
                          for images in (learn_from, memory))
    shown: Shown = {}
    for branch, (wrong, right) in branches(first, truth, learn_from).items():
        images = [image for image in again if first.get(image) == branch]
        if way == "none":
            shown.update((image, []) for image in images)
        elif way == "nearest":
            shown.update(nearest(images, memory, records))
        else:
            draw = random.Random(f"{seed}:{way}:{branch}")
            places = shares([truth[i] for i in wrong], LEAST)
            if way == "mistakes":
                pictures = [i for label, n in sorted(places.items())
                            for i in draw.sample([i for i in wrong if truth[i] == label], n)]
                pictures += draw.sample(right, OWN)
            else:
                places[branch] += OWN
                pictures = [i for label, n in sorted(places.items())
                            for i in draw.sample([i for i in memory if truth[i] == label], n)]
            draw.shuffle(pictures)
            shown.update((image, [(truth[i], i) for i in pictures]) for image in images)
    return shown


def nearest(images: Sequence[str], memory: Sequence[str], records: Mapping[str, SampleRecord],
            n: int = PICTURES) -> Shown:
    """The ``n`` images of the memory with the smallest squared distance, the nearest last.

    It counts the pixels of the original files. Of two that are equally near, the lower image id counts as nearer.
    """
    import numpy as np
    from PIL import Image

    def pixels(ids: Sequence[str]) -> np.ndarray:
        rows = []
        for image in ids:
            with Image.open(records[image].absolute_path) as picture:
                rows.append(np.asarray(picture.convert("L"), dtype=np.float64).ravel())
        return np.stack(rows)

    if not images:
        return {}
    memory = sorted(memory)
    known, asked = pixels(memory), pixels(images)
    far = (asked ** 2).sum(1)[:, None] - 2 * asked @ known.T + (known ** 2).sum(1)[None]
    order = np.argsort(far, axis=1, kind="stable")[:, :n]
    return {image: [(records[memory[i]].sme_label, memory[i]) for i in reversed(row)]
            for image, row in zip(images, order.tolist())}


def write(path: Path, shown: Shown) -> None:
    """One line per image, as ``--pictures`` of ``run_bulk_labeling.py`` reads it."""
    path.write_text("".join(json.dumps({"image_id": image, "pictures": pictures}) + "\n"
                            for image, pictures in sorted(shown.items())), encoding="utf-8")


def read(path: Path, records: Iterable[SampleRecord], images: Iterable[str]
         ) -> dict[str, tuple[tuple[str, Path], ...]]:
    """The pictures of these images, as label and file. It refuses a file that shows what nobody may see."""
    by_id = {record.sample_id: record for record in records}
    listed = {row["image_id"]: row["pictures"] for row in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
    found = {}
    for image in images:
        if image not in listed:
            raise ValueError(f"{path.name} says nothing about {image}")
        for label, shown in listed[image]:
            record = by_id.get(shown)
            if record is None or record.sme_label != label or record.split != "dev_golden":
                raise ValueError(f"{path.name}: {shown} is no training image with the label {label}")
            if record.sha256 == by_id[image].sha256:
                raise ValueError(f"{path.name}: {image} would see itself")
            if not record.exists():
                raise FileNotFoundError(f"{path.name}: the picture {shown} is missing")
        found[image] = tuple((label, by_id[shown].absolute_path) for label, shown in listed[image])
    return found
