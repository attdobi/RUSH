#!/usr/bin/env python3
"""Build a ranked question bank from tree runs already paid for (no model call).

Collects every question earlier tree runs asked (their candidates and the
questions of their trees, for example the v0.1 seed tree compiled from the
knowledge graph), scores each on the training answers those runs logged, and
ranks them with ``pipeline/experiment/cue_bank.py``: class separation, judge
agreement, yes count, and the separation among images of the same shape and
source (the shortcut check). Writes a bank that ``run_tree_experiment.py
--question-bank`` reads; refused questions stay in the file, marked, and are
skipped when it is loaded.

    python scripts/build_question_bank.py data/tree-experiments/<texp-id> [...] \\
        [--extra questions.txt] [--out bank.json] [--top 30] [--json]

A question asked only at one leaf is scored on that leaf's images, so its
numbers are not comparable with a question asked on every training image;
``n_images`` says which. Use the result as a starting bank, not a verdict.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.experiment import cue_bank  # noqa: E402
from pipeline.tree.model import normalize_question, question_id  # noqa: E402


def run_questions(run_dir: Path) -> dict[str, str]:
    """``{question_id: text}`` of every question a tree run asked: its
    candidates (``experiment.json``) and its trees (``trees/*.json``)."""
    texts: dict[str, str] = {}

    def _add(text: Any) -> None:
        if text:
            norm = normalize_question(str(text))
            texts.setdefault(question_id(norm), norm)

    state_path = run_dir / "experiment.json"
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        for cycle in state.get("cycles") or []:
            for split in cycle.get("splits") or []:
                for cand in split.get("candidates") or []:
                    _add(cand.get("question"))
    for tree_path in sorted((run_dir / "trees").glob("*.json")):
        try:
            tree = json.loads(tree_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for node in tree.get("nodes") or []:
            _add(node.get("question"))
    return texts


def run_answers(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / "answers.jsonl"
    if not path.is_file():
        return []
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def truth_from_manifest(manifest: Path, positive_label: str = "ai_generated",
                        positive_class: str = "gen_ai", negative_class: str = "not_gen_ai",
                        ) -> dict[str, str]:
    truth: dict[str, str] = {}
    with manifest.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            sid, label = row.get("sample_id"), row.get("label")
            if sid and label:
                truth[str(sid)] = positive_class if label == positive_label else negative_class
    return truth


def build(runs: list[Path], *, manifest: Path, extra: list[str], positive_class: str,
          min_yes: int, min_agreement: float) -> list[dict[str, Any]]:
    texts: dict[str, str] = {}
    rows: list[dict[str, Any]] = []
    for run in runs:
        texts.update(run_questions(run))
        rows.extend(run_answers(run))
    for text in extra:
        norm = normalize_question(text)
        texts.setdefault(question_id(norm), norm)
    answers = cue_bank.answers_by_cue(rows, phases=("fit", "candidates"))
    truth = truth_from_manifest(manifest)
    meta = cue_bank.load_manifest_meta(manifest)
    return cue_bank.rank_cues(texts, answers, truth, positive_class=positive_class,
                              meta=meta, min_yes=min_yes, min_agreement=min_agreement)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="*", type=Path, help="Tree run folders.")
    ap.add_argument("--manifest", type=Path,
                    default=ROOT / "data/images/genai-classification/manifests/"
                                   "combined_labels.portable.jsonl")
    ap.add_argument("--extra", type=Path, default=None,
                    help="More questions (any format --question-bank reads).")
    ap.add_argument("--positive-class", default="gen_ai")
    ap.add_argument("--screen-min-yes", type=int, default=10)
    ap.add_argument("--screen-min-agreement", type=float, default=0.7)
    ap.add_argument("--top", type=int, default=30, help="Rows to print.")
    ap.add_argument("--out", type=Path, default=None, help="Write the ranked bank here.")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    extra = cue_bank.load_question_bank(args.extra) if args.extra else []
    ranked = build(list(args.runs), manifest=args.manifest, extra=extra,
                   positive_class=args.positive_class, min_yes=args.screen_min_yes,
                   min_agreement=args.screen_min_agreement)
    if args.out:
        cue_bank.write_bank(args.out, ranked, source={
            "runs": [r.name for r in args.runs],
            "images": "training answers logged by those runs"})
    if args.json:
        print(json.dumps({"summary": cue_bank.summary(ranked), "cues": ranked}, indent=1))
        return 0
    print(json.dumps(cue_bank.summary(ranked)))
    for r in ranked[: args.top]:
        flag = r["refused"] or ("hit" if r["hit"] else "")
        print(f"  sep {r['separation']} within {r['stratified_separation']} agree "
              f"{r['router_agreement']} yes {r['n_yes']} imgs {r['n_images']} | "
              f"{r['question'][:72]}" + (f"  [{flag}]" if flag else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
