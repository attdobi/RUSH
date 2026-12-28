"""Which images a model looks at twice, and what goes along with each on the second look.

A model has answered the simple question about an image. One of the labeled images looks most like it. If both
name the same label, the answer stands. If not, the image is in doubt between these two labels, and a second
request asks about it again. So a second look goes to few images, and a request stays small, however many
labeled images there are. What goes along with it is one of these:

``nearest``  three labeled images of each of the two labels, the ones that look most like it
``named``    no pictures, only a line that names the two labels
``told``     the same as ``nearest``, and a line for each of the two labels that says what it looks like
``hard``     the same as ``nearest``, and up to three more of each that were in doubt between the same two labels
``more``     six of each, the ones that look most like it
``random``   three of each, drawn by chance

All of them ask about the same images, so a difference between two of them comes from what goes along. ``told``
shows the same pictures as ``nearest``, and ``hard`` as many as ``more``. Alike means a small distance between the
pixels. That works for digits, which are centered and of one size. An image never sees itself, nor another copy of
its file.

That lookup reads digits well by itself. So a gain over the first answer alone says nothing about what a graph or
a tree has learned. Of these ways only ``hard`` shows something learned: what the model finds hard.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
import itertools
import json
from pathlib import Path
import random
from typing import Any, NamedTuple

from pipeline.manifest import SampleRecord
from pipeline.scoring import _common

WAYS = ("nearest", "named", "told", "hard", "more", "random")
# Pictures of each of the two labels. LM Studio takes eight pictures in a request to a decision model.
EACH = 3
TWICE = ("hard", "more")        # These show twice as many.
# So many of the images that look most like one can outvote its first answer.
VOTERS = 7
Labeled = tuple[str, str]       # Label and image id.
Records = Mapping[str, SampleRecord]


class Part(NamedTuple):
    """What goes along with one image: labeled pictures in the order they are shown, and lines in words."""
    pictures: Sequence[Labeled] | Sequence[tuple[str, Path]] = ()
    lines: Sequence[str] = ()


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
        """An answer without a second request: the label of the most similar ones if all agree, else what it said."""
        labels = {label for label, _ in self.near}
        return labels.pop() if len(labels) == 1 else self.said


def votes(runs: Iterable[Path], labels: Iterable[str]) -> dict[str, dict[str, Any]]:
    """What a model said about each image in the runs of one reading. The first usable answer counts."""
    labels, said = frozenset(labels), {}
    for path in (run / "label_votes.jsonl" for run in runs):
        for vote in _common.load_label_votes(path) if path.is_file() else ():
            if vote["label"] in labels:
                said.setdefault(str(vote["image_id"]), vote)
    return said


def answers(runs: Iterable[Path], labels: Iterable[str]) -> dict[str, str]:
    """The labels alone."""
    return {image: vote["label"] for image, vote in votes(runs, labels).items()}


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


def _of_each(ranked: Iterable[Labeled], labels: Iterable[str], each: int) -> list[Labeled]:
    """The first ones of each label, label by label."""
    found: dict[str, list[Labeled]] = {label: [] for label in labels}
    for one in ranked:
        some = found.get(one[0])
        if some is not None and len(some) < each:
            some.append(one)
            if all(len(some) == each for some in found.values()):
                break
    return [one for some in found.values() for one in some]


def look_alikes(first: Mapping[str, str], memory: Iterable[str], records: Records) -> dict[str, Alike]:
    """What each answered image looks like. An image without a first answer is left out."""
    found = {}
    for image, ranked in _ranked(first, memory, records):
        near = list(itertools.islice(ranked, VOTERS))
        said, label = first[image], near[0][0]
        found[image] = Alike(said, near, [] if said == label else _of_each(
            itertools.chain(near, ranked), sorted((said, label)), 2 * EACH))
    return found


def in_doubt(alike: Mapping[str, Alike], images: Iterable[str]) -> dict[str, list[str]]:
    """The images in doubt, by the two labels."""
    pairs = defaultdict(list)
    for image in sorted(images):
        if image in alike and (pair := alike[image].pair):
            pairs[pair].append(image)
    return dict(sorted(pairs.items()))


def pick(way: str, *, alike: Mapping[str, Alike], records: Records, again: Iterable[str], learn_from: Iterable[str],
         memory: Iterable[str], seed: str, words: Mapping[str, str] | None = None) -> dict[str, Part]:
    """What goes along with each image in doubt among ``again``.

    ``hard`` takes its hard cases from the doubts among ``learn_from``, the most similar ones first. Where a label
    has too few there, further similar ones fill up. ``random`` draws from ``memory``, anew for each image.
    ``words`` is what ``told`` says about each label.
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
            draw, each = random.Random(f"{seed}:{image}"), EACH * (1 + (way in TWICE))
            if way == "named":
                shown[image] = Part(lines=(f"The label is most likely {' or '.join(draw.sample(labels, 2))}.",))
                continue
            # The order is drawn for each image, so that neither label is always the last. Ways with as many
            # pictures have the labels in the same places.
            order, pictures = draw.sample(range(2 * each), 2 * each), []
            if way == "random":
                for label in labels:
                    others = [i for i in by_label[label] if records[i].sha256 != records[image].sha256]
                    pictures += [(label, i) for i in draw.sample(others, min(each, len(others)))]
            else:
                similar = alike[image].both
                pictures = _of_each(dict.fromkeys(itertools.chain(
                    _of_each(similar, labels, EACH), learned.get(image, ()), similar)), labels, each)
            shown[image] = Part([pictures[place] for place in order if place < len(pictures)],
                                [words[label] for label in draw.sample(labels, 2)] if way == "told" else ())
    return shown


def write_alikes(path: Path, alike: Mapping[str, Alike]) -> None:
    path.write_text("".join(json.dumps({"image_id": image, **one._asdict()}) + "\n"
                            for image, one in sorted(alike.items())), encoding="utf-8")


def read_alikes(path: Path) -> dict[str, Alike]:
    rows = map(json.loads, path.read_text(encoding="utf-8").splitlines())
    return {row["image_id"]: Alike(row["said"], *([tuple(one) for one in row[key]] for key in ("near", "both")))
            for row in rows}


def write(path: Path, shown: Mapping[str, Part]) -> None:
    """One line per image, as ``--parts`` of ``run_bulk_labeling.py`` reads it."""
    path.write_text("".join(json.dumps({"image_id": image, **part._asdict()}) + "\n"
                            for image, part in sorted(shown.items())), encoding="utf-8")


def listed(path: Path) -> dict[str, Part]:
    """What such a file says, the pictures by label and image id."""
    rows = map(json.loads, path.read_text(encoding="utf-8").splitlines())
    return {row["image_id"]: Part([tuple(one) for one in row["pictures"]], row["lines"]) for row in rows}


def read(path: Path, records: Iterable[SampleRecord], images: Iterable[str]) -> dict[str, Part]:
    """What goes along with these images, the pictures as files. It refuses to show what nobody may see."""
    by_id, parts, found = {record.sample_id: record for record in records}, listed(path), {}
    for image in images:
        if image not in parts:
            raise ValueError(f"{path.name} says nothing about {image}")
        for label, shown in parts[image].pictures:
            record = by_id.get(shown)
            if record is None or record.sme_label != label or record.split != "dev_golden":
                raise ValueError(f"{path.name}: {shown} is no training image with the label {label}")
            if record.sha256 == by_id[image].sha256:
                raise ValueError(f"{path.name}: {image} would see itself")
            if not record.exists():
                raise FileNotFoundError(f"{path.name}: the picture {shown} is missing")
        found[image] = Part(tuple((label, by_id[shown].absolute_path) for label, shown in parts[image].pictures),
                            tuple(parts[image].lines))
    return found
