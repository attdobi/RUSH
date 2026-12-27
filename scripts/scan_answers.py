"""Look for trouble in the answers of a study: what was asked again, came in another form, or could not be read.

    python -m scripts.scan_answers study-20261227T211340-49dd37 [--data DIR] [--json]

It reads the stored records, asks no model and writes nothing. It never says how many answers were right.
So it can also look at a run whose scores nobody may see yet.

A reading is what one model says once about a list of images. It can take several runs, because images without
an answer are asked for in a further one. The requests for an image are added up over all of them: ``costs.jsonl``
has a line for every reply. A model on a card of our own may get two (``given_up`` in ``pipeline.stored_answers``).

Every reply that was put in order is read once more by the reader of today, which may be stricter than the one
of the run. ``refused today`` counts those in which it finds no answer, or another one.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from pipeline.io_paths import REPO_ROOT
from pipeline.providers import kg_label
from pipeline.providers.batch_results import NO_USABLE_ANSWER, image_alias
from pipeline.providers.ontology import get_ontology
from pipeline.providers.openai_client import bare_word, only_item, only_json
from pipeline.providers.registry import on_our_own_card

RUN_ID = re.compile(r"\b\d{8}T\d{6}-[0-9a-f]{8}\b")
RECORDS = {"exp": ("experiments", "experiment.json"), "final": ("final-readings", "final.json"),
           "texp": ("tree-experiments", "experiment.json")}


def rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
            ] if path.is_file() else []


def form(reply: str, labels: Iterable[str]) -> str:
    """What was off in a reply that names one answer."""
    text = reply.rpartition("</think>")[2].strip()
    if bare_word(text, list(labels)):
        return "the bare word"
    try:
        said = kg_label.load(only_json(text))
    except ValueError:
        return "damaged JSON"
    if not isinstance(said, dict) or "items" not in said:
        return "no frame around the item"
    item = said["items"][0] if isinstance(said["items"], list) and said["items"] else said["items"]
    if not isinstance(item, dict):
        return "another form"
    if item.get("image_id") != image_alias(1):
        return "another name for the image, or none"
    if isinstance(item.get("conf_score"), str):
        return "the confidence in quotes"
    return "words or fields beside it"


def one(row: dict[str, Any], folder: Path, reply: str) -> dict[str, Any]:
    return {"model": row["model_id"], "image": row["image_id"], "run": folder.name, "reply": reply}


class Reading:
    """The runs of one reading, for one model or several."""

    def __init__(self, folders: Iterable[Path]) -> None:
        self.asked: set[tuple[str, str]] = set()
        self.replies: Counter[tuple[str, str]] = Counter()    # Replies until the first answer, which counts too.
        self.lost_on_the_way = 0
        self.extra_ms = 0
        self.answered: set[tuple[str, str]] = set()
        self.forms: Counter[str] = Counter()
        self.refused_today: list[dict[str, Any]] = []
        self.unread: list[dict[str, Any]] = []
        self.why: dict[tuple[str, str], str] = {}
        for folder in folders:
            self._add(folder)

    def _add(self, folder: Path) -> None:
        if not (folder / "run_manifest.json").is_file():
            return
        run = json.loads((folder / "run_manifest.json").read_text(encoding="utf-8"))
        labels = get_ontology(run["area"]).l1_classes
        models = [m["model_id"] for m in run["models"]]
        self.asked |= {(m, i) for m in models for i in run.get("sample_ids") or []}
        votes, errors = rows(folder / "label_votes.jsonl"), rows(folder / "errors.jsonl")
        here: Counter[tuple[str, str]] = Counter()
        for row in rows(folder / "costs.jsonl"):
            key = row["model_id"], row["image_id"]
            here[key] += 1
            if key not in self.answered:
                self.replies[key] += 1
            if row.get("error"):
                self.extra_ms += row.get("latency_ms") or 0
                if row.get("reply"):
                    self.unread.append(one(row, folder, row["reply"]))
        for row in (*votes, *errors):
            if row.get("image_id") and not row.get("taken_from"):
                key = row["model_id"], row["image_id"]
                self.asked.add(key)
                self.lost_on_the_way += max(0, (row.get("attempts") or 1) - here[key])
        for row in errors:
            if not row.get("image_id"):
                continue
            record = row.get("record") or {}
            self.why[row["model_id"], row["image_id"]] = (
                "cut off" if record.get("batch_parse_failure") == "max_tokens"
                else "never arrived" if row.get("reason") not in NO_USABLE_ANSWER
                else "empty" if on_our_own_card(row["model_id"]) and not record.get("reply") else "unreadable")
            if record.get("reply") and not any(u["reply"] == record["reply"] and u["image"] == row["image_id"]
                                               for u in self.unread):
                self.unread.append(one(row, folder, record["reply"]))
        self.answered |= {(v["model_id"], v["image_id"]) for v in votes}
        for row in rows(folder / "llm_outputs.jsonl"):
            if reply := row["output"].get("reply"):
                self.forms[form(reply, labels)] += 1
                item = only_item(reply, labels, run["prompt_version"])
                if item is None or item["label"] != row["output"]["label"]:
                    self.refused_today.append(one(row, folder, reply))

    def summary(self) -> dict[str, Any]:
        at = Counter(self.replies[key] for key in self.answered if key in self.replies)
        without = Counter(self.why.get(key, "not on record") for key in self.asked - self.answered)
        return {"images": len(self.asked), "replies": sum(self.replies.values()), "answered": len(self.answered),
                "answered_at_reply": {str(n): at[n] for n in sorted(at)},
                "most_replies_for_one": max(self.replies.values(), default=0),
                "without_answer": dict(sorted(without.items())), "other_form": dict(self.forms.most_common()),
                "refused_today": self.refused_today, "unread": self.unread, "lost_on_the_way": self.lost_on_the_way,
                "seconds_for_replies_without_answer": round(self.extra_ms / 1000, 1)}


def tree(folder: Path) -> dict[str, Any]:
    """The yes/no questions of a tree. A line of ``calls.jsonl`` is one request and, if it needed one, its retry."""
    calls = [c for c in rows(folder / "calls.jsonl") if c.get("role") == "router" and c.get("source") == "live"]
    errors = Counter(error for c in calls for error in (c.get("question_errors") or {}).values())
    return {"requests": len(calls), "at_reply": dict(sorted(Counter(str(c.get("attempts") or 1) for c in calls).items())),
            "without_answer": dict(errors.most_common())}


def readings(study: dict[str, Any], data: Path) -> Iterator[tuple[str, str, Any]]:
    """``(step, reading, what was found)`` for each part of a study."""
    for step in study["steps"]:
        by_reading: dict[int, list[Path]] = defaultdict(list)
        for record in step.get("records") or []:
            if record["kind"] == "judges":
                by_reading[record.get("reading", 1)].append(data / "runs" / record["id"])
                continue
            kind = RECORDS.get(str(record["id"]).partition("-")[0])
            if kind is None:
                continue
            folder = data / kind[0] / record["id"]
            text = (folder / kind[1]).read_text(encoding="utf-8") if (folder / kind[1]).is_file() else ""
            found = [Reading([data / "runs" / run]).summary() for run in dict.fromkeys(RUN_ID.findall(text))
                     if (data / "runs" / run).is_dir()]
            if found:
                yield step["title"], f"{record['id']}, {len(found)} runs", together(found)
            if (folder / "calls.jsonl").is_file():
                yield step["title"], f"{record['id']}, yes/no questions", tree(folder)
        for number, folders in sorted(by_reading.items()):
            yield step["title"], f"reading {number}", Reading(folders).summary()


def together(found: list[dict[str, Any]]) -> dict[str, Any]:
    """One summary for many runs. Each keeps its own count of replies for one image."""
    out: dict[str, Any] = {}
    for name in found[0]:
        values = [f[name] for f in found]
        out[name] = (max(values) if name == "most_replies_for_one"
                     else dict(sum((Counter(v) for v in values), Counter())) if isinstance(values[0], dict)
                     else sum(values, []) if isinstance(values[0], list) else round(sum(values), 1))
    return out


def in_words(counts: dict[str, int]) -> str:
    return ", ".join(f"{n} {what}" for what, n in counts.items()) or "none"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study")
    parser.add_argument("--data", type=Path, default=REPO_ROOT / "data", help="The folder with studies/ and runs/")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    study = json.loads((args.data / "studies" / args.study / "study.json").read_text(encoding="utf-8"))
    found = list(readings(study, args.data))
    if args.json:
        print(json.dumps([{"step": step, "reading": reading, **what} for step, reading, what in found], indent=1))
        return 0
    last = None
    for step, reading, what in found:
        if step != last:
            print(f"\n{step}")
            last = step
        if "requests" in what:
            print(f"  {reading}: {what['requests']} requests, by number of replies {what['at_reply']}\n"
                  f"    without an answer: {in_words(what['without_answer'])}")
            continue
        print(f"  {reading}: {what['images']} images, {what['replies']} replies, {what['answered']} answered\n"
              f"    answered at reply number: {what['answered_at_reply']}, most replies for one image: {what['most_replies_for_one']}\n"
              f"    without an answer: {in_words(what['without_answer'])}\n"
              f"    put in order: {sum(what['other_form'].values())} ({in_words(what['other_form'])}), refused today: {len(what['refused_today'])}\n"
              f"    requests that got lost on the way: {what['lost_on_the_way']}, "
              f"seconds for replies without an answer: {what['seconds_for_replies_without_answer']}")
        for name, title in (("unread", "no answer in"), ("refused_today", "refused today")):
            for reply in what[name][:10]:
                print(f"      {title}: {reply['image']} in {reply['run']}: {reply['reply'][:160]!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
