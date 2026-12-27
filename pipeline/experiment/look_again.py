"""Which images a model looks at twice, and which labeled pictures it sees then.

A model has answered the simple question about an image. One of the labeled images looks most like it. If both
name the same label, the answer stands. If not, the image is in doubt between these two labels, and a second
request shows it again, behind three labeled pictures of each. So a second look goes to few images, and a
request stays small, however many labeled images there are. The pictures can be picked in three ways:

``hard``     images that were in doubt between the same two labels, the ones that look most like it
``nearest``  the ones that look most like it among all labeled images
``random``   some drawn by chance
``none``     no pictures, which shows what a second request does by itself

All four look again at the same images, so a difference between two ways comes from the pictures. Alike means a
small distance between the pixels. That works for digits, which are centered and of one size. An image never
sees itself, nor another copy of its file.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
import itertools
import json
from pathlib import Path
import random
from typing import NamedTuple

from pipeline.manifest import SampleRecord
from pipeline.scoring import _common

WAYS = ("hard", "nearest", "random", "none")
# Pictures of each of the two labels. LM Studio takes eight pictures in a request to a decision model.
EACH = 3
# So many of the images that look most like one can outvote its first answer.
VOTERS = 7
Labeled = tuple[str, str]       # Label and image id.
Records = Mapping[str, SampleRecord]


class Alike(NamedTuple):
    """What an answered image looks like among the labeled ones, the most similar first."""
    said: str
    near: list[Labeled]
    both: list[Labeled]     # The most similar ones of the two labels it is in doubt between. Empty without a doubt.

    @property
    def pair(self) -> str | None:
        """The two labels it is in doubt between, for example ``2|7``."""
        return "|".join(sorted((self.said, self.near[0][0]))) if self.both else None

    @property
    def vote(self) -> str:
        """An answer that costs no second request: the label of the most similar ones if all agree, else what it said."""
        labels = {label for label, _ in self.near}
        return labels.pop() if len(labels) == 1 else self.said


def answers(runs: Iterable[Path], labels: Iterable[str]) -> dict[str, str]:
    """What a model said about each image in the runs of one reading. The first usable answer counts."""
    labels, said = frozenset(labels), {}
    for run in runs:
        for vote in _common.load_label_votes(run / "label_votes.jsonl") if (run / "label_votes.jsonl").is_file() else ():
            if vote["label"] in labels:
                said.setdefault(str(vote["image_id"]), vote["label"])
    return said


def _ranked(images: Iterable[str], memory: Iterable[str], records: Records) -> Iterator[tuple[str, Iterator[Labeled]]]:
    """Each image with the labeled ones in ``memory``, the most similar first, without itself and its copies.

    It counts the squared distance between the pixels of the original files. Of two that are equally near, the
    lower image id comes first.
    """
    import numpy as np
    from PIL import Image

    def pixels(ids: list[str]) -> np.ndarray:
        rows = []
        for image in ids:
            with Image.open(records[image].absolute_path) as picture:
                rows.append(np.asarray(picture.convert("L"), dtype=np.float64).ravel())
        return np.stack(rows)

    def others(image: str, far: np.ndarray) -> Iterator[Labeled]:
        for place in np.argsort(far, kind="stable"):
            one = records[memory[place]]
            if one.sha256 != records[image].sha256:
                yield one.sme_label, one.sample_id

    images, memory = sorted(images), sorted(memory)
    if not images or not memory:
        return
    known = pixels(memory)
    size = (known ** 2).sum(1)
    for start in range(0, len(images), 500):    # All at once would need a gigabyte.
        some = images[start:start + 500]
        shown = pixels(some)
        for image, far in zip(some, (shown ** 2).sum(1)[:, None] - 2 * shown @ known.T + size):
            yield image, others(image, far)


def _of_each(ranked: Iterable[Labeled], labels: Iterable[str]) -> list[Labeled]:
    """The first ones of each label, label by label."""
    found: dict[str, list[Labeled]] = {label: [] for label in labels}
    for one in ranked:
        some = found.get(one[0])
        if some is not None and len(some) < EACH:
            some.append(one)
            if all(len(some) == EACH for some in found.values()):
                break
    return [one for some in found.values() for one in some]


def look_alikes(first: Mapping[str, str], memory: Iterable[str], records: Records) -> dict[str, Alike]:
    """What each answered image looks like. An image without a first answer is left out."""
    found = {}
    for image, ranked in _ranked(first, memory, records):
        near = list(itertools.islice(ranked, VOTERS))
        said, label = first[image], near[0][0]
        found[image] = Alike(said, near, [] if said == label else _of_each(
            itertools.chain(near, ranked), sorted((said, label))))
    return found


def in_doubt(alike: Mapping[str, Alike], images: Iterable[str]) -> dict[str, list[str]]:
    """The images in doubt, by the two labels."""
    pairs = defaultdict(list)
    for image in sorted(images):
        if image in alike and (pair := alike[image].pair):
            pairs[pair].append(image)
    return dict(sorted(pairs.items()))


def pick(way: str, *, alike: Mapping[str, Alike], records: Records, again: Iterable[str], learn_from: Iterable[str],
         memory: Iterable[str], seed: str) -> dict[str, list[Labeled]]:
    """The pictures for each image in doubt among ``again``, as label and image id in the order they are shown.

    ``hard`` takes them from the doubts among ``learn_from``. Where a label has too few there, the most similar
    ones of all fill up. ``random`` draws from ``memory``, anew for each image.
    """
    if way not in WAYS:
        raise ValueError(f"{way!r} is none of {', '.join(WAYS)}")
    by_label, cases, shown = defaultdict(list), in_doubt(alike, learn_from), {}
    for image in sorted(memory):
        by_label[records[image].sme_label].append(image)
    for pair, images in in_doubt(alike, again).items():
        labels = pair.split("|")
        learned = dict(_ranked(images, cases.get(pair, ()), records)) if way == "hard" else {}
        for image in images:
            # The order is drawn for each image, the same in all ways, so that neither label is always the last.
            draw = random.Random(f"{seed}:{image}")
            order, pictures = draw.sample(range(2 * EACH), 2 * EACH), []
            if way == "random":
                for label in labels:
                    others = [i for i in by_label[label] if records[i].sha256 != records[image].sha256]
                    pictures += [(label, i) for i in draw.sample(others, min(EACH, len(others)))]
            elif way != "none":
                pictures = _of_each(dict.fromkeys(itertools.chain(learned.get(image, ()), alike[image].both)), labels)
            shown[image] = [pictures[place] for place in order if place < len(pictures)]
    return shown


def write_alikes(path: Path, alike: Mapping[str, Alike]) -> None:
    path.write_text("".join(json.dumps({"image_id": image, **one._asdict()}) + "\n"
                            for image, one in sorted(alike.items())), encoding="utf-8")


def read_alikes(path: Path) -> dict[str, Alike]:
    rows = map(json.loads, path.read_text(encoding="utf-8").splitlines())
    return {row["image_id"]: Alike(row["said"], *([tuple(one) for one in row[key]] for key in ("near", "both")))
            for row in rows}


def write(path: Path, shown: Mapping[str, list[Labeled]]) -> None:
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
