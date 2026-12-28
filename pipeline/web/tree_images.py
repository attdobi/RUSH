"""The images beside a tree: a few at every place of it, and those behind each question that it learned.

A run stores the way of every validation image through its tree, up to 10,000 of them. The page shows a few
wherever the visitor looks, so this file takes them out on the server.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import json
from pathlib import Path
from typing import Any

from .change_images import spread

EACH = 5  # on each side of a question
Row = dict[str, Any]


def sample(rows: Sequence[Row]) -> dict[str, Any]:
    """At each question some images that got a yes and some that got a no. Where the tree ends, some
    that it got right and some that it got wrong. ``rows`` holds what ``handlers_tree`` says about an image."""
    kept: dict[int, int] = {}
    out: list[Row] = []

    def group(chosen: list[int]) -> dict[str, Any]:
        few = spread(chosen, EACH)
        for at in few:
            if at not in kept:
                kept[at] = len(out)
                out.append(rows[at])
        return {"n": len(chosen), "wrong": sum(rows[at]["label"] != rows[at]["truth"] for at in chosen),
                "rows": [kept[at] for at in few]}

    # The rows of one image, one a judge, stand together, and the images in the order of their names.
    order = sorted(range(len(rows)), key=lambda at: (rows[at]["id"], rows[at]["judge"]))
    here: dict[str, dict[str, list[int]]] = {}
    for at in order:
        for step in rows[at]["path"]:
            here.setdefault(step["node"], {}).setdefault(str(step["answer"]), []).append(at)
        # An image without an answer ends at that question, and stands there already.
        if rows[at]["leaf"] not in {step["node"] for step in rows[at]["path"]}:
            verdict = "right" if rows[at]["label"] == rows[at]["truth"] else "wrong"
            here.setdefault(rows[at]["leaf"], {}).setdefault(verdict, []).append(at)
    nodes = {node: {side: group(chosen) for side, chosen in sides.items()} for node, sides in here.items()}
    return {"rows": out, "nodes": nodes, "answers": len(rows), "judges": len({row["judge"] for row in rows})}


def learned(run_dir: Path, state: Mapping[str, Any], tree: Mapping[str, Any],
            source: Callable[[str], str | None]) -> dict[str, Any]:
    """Question that the run learned -> the images it was written from, and those that it turned."""
    return {node["node_id"]: found for node in tree["nodes"] if node["kind"] == "question"
            and (found := _behind(run_dir, state, node, source)) is not None}


def _behind(run_dir: Path, state: Mapping[str, Any], node: Mapping[str, Any],
            source: Callable[[str], str | None]) -> dict[str, Any] | None:
    k = (node.get("provenance") or {}).get("cycle")
    splits = [split for cycle in state.get("cycles") or [] if cycle.get("k") == k
              for split in cycle.get("splits") or [] if split.get("status") == "accepted"]
    if k is None or not splits:
        return None

    def asked(split: Mapping[str, Any]) -> set[Any]:
        pool = split.get("from_pool") or {}
        return {(split.get("chosen") or {}).get("question_id"), (pool.get("after") or {}).get("question_id")}

    split = next((split for split in splits if node.get("question_id") in asked(split)), splits[0])
    # A question can wait in the pool of the run, and come in later and at another place than it was written for.
    draft = next((one for one in state.get("pool") or [] if one.get("question_id") == node.get("question_id")), {})
    flips, chosen = (split.get("gate") or {}).get("flips"), split.get("chosen") or {}
    was, says = split.get("leaf_label"), [chosen.get("yes_label"), chosen.get("no_label")]

    def turned(way: str) -> dict[str, Any]:
        ids = [(image, source(image)) for image in flips.get(f"{way}_ids") or []]
        return {"n": flips.get(way) or 0, "images": [
            {"id": image, "src": src} for image, src in spread([one for one in ids if one[1]], EACH * 2)]}

    return {"k": k, "from": _written_from(run_dir, node, {k, draft.get("step")}, source),
            "written": {"k": draft["step"], "label": draft.get("label")} if draft.get("leaf_id") not in (None, node["node_id"]) else None,
            # What every image here was called before the question, and what it can be called now.
            "was": was, "says": [label for label in says if label is not None and label != was],
            **({"right": turned("good"), "wrong": turned("bad"), "readings": flips.get("readings") or 1} if flips else {})}


def _written_from(run_dir: Path, node: Mapping[str, Any], steps: set[Any],
                  source: Callable[[str], str | None]) -> list[dict[str, Any]]:
    """The training images in front of the drafter that wrote this question, as its record or the message in it
    names them. Several drafters can write side by side, so the answer with the question tells which one it was."""
    question = json.dumps(node["question"])[1:-1], json.dumps(node["question"], ensure_ascii=False)[1:-1]
    for step in sorted(step for step in steps if isinstance(step, int)):
        for path in sorted((run_dir / "agents").glob(f"k{step}-*.json")):
            try:
                call = json.loads(path.read_text(encoding="utf-8"))
                if not any(text in str(call.get("raw_response") or "") for text in question):
                    continue
                if (examples := call.get("examples")) is None:
                    said = call["messages"][-1]["content"]
                    said = said if isinstance(said, str) else next(part["text"] for part in said if part.get("type") == "text")
                    examples = json.loads(said)["examples"]
            except (OSError, ValueError, KeyError, IndexError, TypeError, StopIteration):
                continue
            return [{"id": one["image_id"], "src": source(one["image_id"]), "truth": one.get("truth")}
                    for one in examples if one.get("image_id")]
    return []
