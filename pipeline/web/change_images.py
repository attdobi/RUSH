"""The images behind the changes that a run kept, and the images that a rule decided.

A kept change has two sets of images, and the page shows them apart. The drafter wrote it from training
images that the judges had misread, which stand in the run's record (``anchors``). The check then read the
validation images again, and some answers turned from wrong to right or from right to wrong. This file finds
that second set in the stored passes of the judges.

Nothing is opened here: a pass is read only where the site already serves its file.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
from typing import Any, Iterable, NamedTuple, Sequence
from urllib.parse import quote

from pipeline import experiment as exp
from pipeline.thumbnails import thumbnail_rel_path_for_source, validate_source_repo_path

from . import policy_origins
from ._safety import APIError, safe_static_path

SAMPLE = 12
MEDICAL_EXCEPTION = "GA.exception.medical_prosthetic"


class Vote(NamedTuple):
    judge: str
    label: str | None
    sure: float | None
    rule: str
    cited: tuple[str, ...]


class Image(NamedTuple):
    src: str | None
    truth: str
    votes: tuple[Vote, ...]
    split: str | None


def _file(repo_root: Path, run_id: str | None) -> Path | None:
    """Where the answers of a pass are, or None when a visitor cannot open them."""
    try:
        path = safe_static_path(repo_root, f"/data/runs/{run_id}/scoring/misalignment.json")
    except APIError:
        return None
    return path if run_id and path.is_file() else None


def _reading(repo_root: Path, run_id: str | None) -> dict[str, Image]:
    """The answers of a pass by image. Empty when the site does not hold them."""
    path = _file(repo_root, run_id)
    return _rows(path, path.stat().st_mtime_ns) if path else {}


@lru_cache(maxsize=4)
def _rows(path: Path, _changed_ns: int) -> dict[str, Image]:
    return {str(row["image_id"]): Image(row.get("repo_rel_path"), str(row.get("sme_truth")), tuple(
        Vote(vote.get("labeler_id") or vote.get("model_id") or "", vote.get("label"), vote.get("confidence"),
             vote.get("l2_label") or "", tuple(vote.get("policy_citations") or ()))
        for vote in row.get("votes") or []), row.get("split")) for row in json.loads(path.read_text(encoding="utf-8"))["records"]}


def _group(image: Image, left_out: Iterable[str]) -> str | None:
    """What most of the judges answered. A tie is no answer."""
    top = Counter(vote.label for vote in image.votes
                  if vote.label not in (None, "", "abstain") and vote.judge not in left_out).most_common(2)
    return top[0][0] if top and (len(top) == 1 or top[0][1] > top[1][1]) else None


def spread(ids: Sequence[str], size: int = SAMPLE) -> list[str]:
    """Some of the images, taken at even distances, so that nobody picked them."""
    return [ids[at * len(ids) // size] for at in range(size)] if len(ids) > size else list(ids)


def _said(image: Image) -> list[list[Any]]:
    return [[vote.judge, vote.label, vote.sure] for vote in image.votes]


def _state(repo_root: Path, experiment_id: str) -> tuple[Path, dict[str, Any]]:
    try:
        exp.validate_experiment_id(experiment_id)
        return exp.experiment_dir(repo_root, experiment_id) / "experiment.json", exp.load_state(repo_root, experiment_id)
    except ValueError as wrong:
        raise APIError(400, "validation_error", str(wrong)) from wrong
    except FileNotFoundError as missing:
        raise APIError(404, "not_found", f"unknown experiment: {experiment_id}") from missing


def _passes(state: dict[str, Any]) -> list[tuple[dict[str, Any], str | None, str | None]]:
    """The start and every kept change, each with the validation pass before it and its own."""
    out, before = [], None
    for cycle in state.get("cycles") or []:
        # The policy in force may be read again before a check, also in an iteration that then keeps nothing.
        before = cycle.get("test_run_id") or before
        if cycle.get("k") == 0:
            out.append((cycle, None, before))
        elif cycle.get("status") == "accepted":
            out.append((cycle, before, cycle.get("candidate_run_id")))
            before = out[-1][2]
    return out


def changes(repo_root: Path | str, experiment_id: str) -> dict[str, Any]:
    """For every kept change: the validation images that it turned right or wrong."""
    path, _ = _state(Path(repo_root), experiment_id)
    return _changes(Path(repo_root), experiment_id, path.stat().st_mtime_ns)


@lru_cache(maxsize=32)
def _changes(repo_root: Path, experiment_id: str, _changed_ns: int) -> dict[str, Any]:
    _, state = _state(repo_root, experiment_id)
    return {"steps": [_step(repo_root, cycle, before, after)
                      for cycle, before, after in _passes(state) if cycle.get("k") != 0]}


def _step(repo_root: Path, cycle: dict[str, Any], before_id: str | None, after_id: str | None) -> dict[str, Any]:
    before, after = _reading(repo_root, before_id), _reading(repo_root, after_id)
    both = [image for image in before if image in after]
    if not both:
        return {"k": cycle["k"], "n": 0}
    gate = cycle.get("gate") or {}
    left_out = gate.get("system_exclude") or ()
    said = {image: (_group(before[image], left_out), _group(after[image], left_out)) for image in both}
    turned = {way: [image for image in both if said[image][at] == after[image].truth != said[image][1 - at]]
              for way, at in (("right", 1), ("wrong", 0))}
    # A later run counted these itself, over all the readings it took of an image. Only the first is stored,
    # so an image whose stored answer turned is a better example than one that turned in a later reading.
    flips = gate.get("flips") or {}
    shown, counted = dict(turned), {way: len(images) for way, images in turned.items()}
    for way, name in (("right", "good"), ("wrong", "bad")):
        if name in flips:
            counted[way] = flips[name]
            listed = set(flips.get(f"{name}_ids") or [])
            shown[way] = [image for image in turned[way] if image in listed]
    moved = {*turned["right"], *turned["wrong"], *(flips.get("good_ids") or []), *(flips.get("bad_ids") or [])}
    judges = len({vote.judge for image in both for vote in after[image].votes} - set(left_out))
    # A change of one judge among several. A single judge's own changes are counted above.
    single = [image for image in both if judges > 1 and image not in moved
              and {vote.judge: vote.label for vote in before[image].votes} != {vote.judge: vote.label for vote in after[image].votes}]

    def card(image: str) -> dict[str, Any]:
        return {"id": image, "src": after[image].src, "truth": after[image].truth, "said": said[image],
                "before": _said(before[image]), "after": _said(after[image])}

    return {"k": cycle["k"], "n": len(both), "readings": flips.get("readings") or 1,
            "judges": judges,
            **{way: {"n": counted[way], "images": [card(image) for image in spread(shown[way])]} for way in ("right", "wrong")},
            "single": {"n": len(single), "images": [card(image) for image in spread(single)]}}


def one(repo_root: Path | str, experiment_id: str, k: str, image_id: str) -> dict[str, Any]:
    """All that the judges wrote about one image of an iteration, and before the change if it was read then."""
    root = Path(repo_root)
    _, state = _state(root, experiment_id)
    cycle = next((cycle for cycle in state.get("cycles") or [] if str(cycle.get("k")) == k), None)
    if cycle is None:
        raise APIError(404, "not_found", f"unknown iteration: {k[:20]}")
    before = next((before for step, before, _ in _passes(state) if step is cycle), None)
    for run_id, earlier in ((cycle.get("candidate_run_id") or cycle.get("test_run_id"), before), (cycle.get("train_run_id"), None)):
        found = _record(root, run_id, image_id)
        if found:
            old = _record(root, earlier, image_id) or {}
            return {**found, "run_id": run_id, "before": old.get("votes")}
    raise APIError(404, "not_found", "this site does not hold the answers for this image")


def _record(repo_root: Path, run_id: str | None, image_id: str) -> dict[str, Any] | None:
    path = _file(repo_root, run_id)
    if path is None or image_id not in _reading(repo_root, run_id):
        return None
    return next(row for row in json.loads(path.read_text(encoding="utf-8"))["records"] if str(row["image_id"]) == image_id)


def rules(repo_root: Path | str, area: str, version: str) -> dict[str, Any]:
    """For every rule of a graph: the images its latest change was written from, and the validation images
    for whose answer a judge named it as the reason."""
    root = Path(repo_root)
    run_id = policy_origins.run_with(root, area, version)
    if run_id is None:
        return {"run": None, "rules": {}}
    path, _ = _state(root, run_id)
    return _rules(root, run_id, version, path.stat().st_mtime_ns)


def _visible_photo(repo_root: Path, src: str | None) -> bool:
    """Check the same source and static destination that the thumbnail route uses."""
    if not src or not src.startswith("data/images/genai-classification/"):
        return False
    try:
        source = validate_source_repo_path(repo_root, src)
        thumb = thumbnail_rel_path_for_source(source)
        target = thumb if (repo_root / thumb).is_file() else source
        return safe_static_path(repo_root, "/" + quote(target.as_posix())).is_file()
    except (ValueError, APIError):
        return False


def _mentions(repo_root: Path, state: dict[str, Any], through: int, rule: str) -> list[dict[str, Any]]:
    """Secondary citations through this version. Only development passes in this experiment count."""
    mentions = []
    for cycle in state.get("cycles") or []:
        k = cycle["k"]
        status = cycle.get("status") if k else "baseline"
        if k > through or status not in ("baseline", "accepted", "skipped"):
            continue
        # one() resolves a card by iteration and image ID, preferring validation on an ID collision.
        validation = _reading(repo_root, cycle.get("candidate_run_id") or cycle.get("test_run_id"))
        training = _reading(repo_root, cycle.get("train_run_id"))
        for split, rows in (("validation", validation), ("training", training)):
            for image, row in rows.items():
                if row.split != "dev_golden" or (split == "training" and image in validation):
                    continue
                votes = [[v.judge, v.label, v.sure, v.rule] for v in row.votes
                         if v.rule and v.rule != rule and rule in v.cited]
                if votes and _visible_photo(repo_root, row.src):
                    mentions.append({"id": image, "src": row.src, "truth": row.truth, "k": k,
                                     "split": split, "status": status, "votes": votes})
    return mentions


@lru_cache(maxsize=32)
def _rules(repo_root: Path, run_id: str, version: str, _changed_ns: int) -> dict[str, Any]:
    _, state = _state(repo_root, run_id)
    by_k = {cycle.get("k"): cycle for cycle in state.get("cycles") or []}
    out: dict[str, dict[str, Any]] = {}
    at, reading = 0, {}
    for cycle, _before, after in _passes(state):
        # Drafts that were checked as one stack have their images in the iterations that wrote them.
        for part in [by_k[k] for k in (cycle.get("stack_gate") or {}).get("cycles") or [cycle["k"]] if k and k in by_k]:
            evidence = [image for image in part.get("anchors") or [] if image.get("repo_rel_path")]
            for edit in part.get("edit_summary") or []:
                rule = str(edit.get("path") or "").removesuffix(".md")
                # A step can keep the lines of several writers. Then each image says for which of them it was.
                out.setdefault(rule, {})["from"] = {"k": part["k"], "change": edit.get("change"), "images": [
                    {"id": image["image_id"], "src": image["repo_rel_path"], "truth": image.get("sme_truth"),
                     "votes": [[vote.get("model"), vote.get("label"), vote.get("confidence")] for vote in image.get("votes") or []]}
                    for image in evidence if image.get("written_for", rule) == rule]}
        at, reading = cycle["k"], _reading(repo_root, after)
        if version == (cycle.get("new_version") if cycle["k"] else state.get("base_version")):
            break
    decided: dict[str, dict[str, list[Vote]]] = {}
    cited: dict[str, set[str]] = {}
    for image, row in reading.items():
        for vote in row.votes:
            if vote.rule:
                decided.setdefault(vote.rule, {}).setdefault(image, []).append(vote)
            for rule in vote.cited:
                cited.setdefault(rule, set()).add(image)
    for rule in {*decided, *cited}:
        images = decided.get(rule, {})
        right = {image: sum(vote.label == reading[image].truth for vote in votes) for image, votes in images.items()}
        out.setdefault(rule, {}).update(cited=len(cited.get(rule, ())), decided={
            "n": len(images), "right": sum(right.values()), "wrong": sum(map(len, images.values())) - sum(right.values()),
            "images": [{"id": image, "src": reading[image].src, "truth": reading[image].truth, "right": right[image],
                        "votes": [[vote.judge, vote.label, vote.sure] for vote in images[image]]} for image in spread(list(images), 8)]})
    # This exception belongs to the earlier photo graph. Avoid a history scan on the larger studies.
    if (state.get("area") == "Generative_AI" and MEDICAL_EXCEPTION not in decided
            and (repo_root / "policy-graph" / "Generative_AI" / version / f"{MEDICAL_EXCEPTION}.md").is_file()):
        mentions = _mentions(repo_root, state, at, MEDICAL_EXCEPTION)
        if mentions:
            out.setdefault(MEDICAL_EXCEPTION, {})["mentions"] = mentions
    return {"run": run_id, "k": at, "n": len(reading), "judges": len({vote.judge for row in reading.values() for vote in row.votes}),
            "names": bool(decided), "rules": out}
