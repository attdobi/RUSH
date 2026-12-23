#!/usr/bin/env python3
"""The drafter's hit rate in finished tree or boosted runs (no model call).

Reads ``experiment.json`` of each run folder given and scores every drafted
candidate from the counts the run recorded: class separation (yes rate on the
positive class minus yes rate on the others), yes samples and judge
agreement. A hit is ``|separation| >= 0.2`` with agreement ``>= 0.8``
(``pipeline/tree/drafter_quality.py``). Works on runs made before the drafter
fixes too, since it recomputes from the stored counts. Also says which
candidates the screen (``--screen-min-yes``, ``--screen-min-agreement``) and
the image-format guard would have refused.

    python scripts/drafter_quality_report.py data/tree-experiments/<texp-id> [...]
        [--positive-class gen_ai] [--screen-min-yes 10] [--screen-min-agreement 0.7]
        [--json]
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

from pipeline.tree import drafter_quality as dq  # noqa: E402


def _candidates(state: dict[str, Any]) -> list[dict[str, Any]]:
    """Every candidate row of a tree run (``cycles[].splits[].candidates``) or
    a boosted run (``cycles[].round.growth.candidates``), with its cycle and
    whether it was chosen."""
    out: list[dict[str, Any]] = []
    for cycle in state.get("cycles") or []:
        k = cycle.get("k")
        for split in cycle.get("splits") or []:
            chosen = (split.get("chosen") or {}).get("question")
            for cand in split.get("candidates") or []:
                out.append({**cand, "_k": k, "_where": split.get("leaf_id"),
                            "_chosen": cand.get("question") == chosen,
                            "_kept": cand.get("question") == chosen
                            and split.get("status") == "accepted"})
        rnd = cycle.get("round") or {}
        for cand in (rnd.get("growth") or {}).get("candidates") or []:
            out.append({**cand, "_k": k, "_where": "root", "_chosen": False,
                        "_kept": rnd.get("status") == "accepted"
                        and cand.get("question") in {q for q in
                                                     (rnd.get("learned") or [{}])[0]
                                                     .get("questions", [])}})
    return out


def report(run_dir: Path, *, positive_class: str | None, min_yes: int,
           min_agreement: float) -> dict[str, Any]:
    state = json.loads((run_dir / "experiment.json").read_text(encoding="utf-8"))
    rows = []
    for cand in _candidates(state):
        quality = dq.candidate_quality(cand.get("counts_yes"), cand.get("counts_no"),
                                       positive_class=positive_class,
                                       router_agreement=cand.get("router_agreement"))
        rows.append({
            "cycle_k": cand["_k"], "where": cand["_where"], "question": cand.get("question"),
            "kept": cand["_kept"], **quality, "hit": dq.is_hit(quality),
            "screen": dq.screen(quality, min_yes=min_yes, min_agreement=min_agreement),
            "format_cue": dq.format_cue_reason(str(cand.get("question") or "")),
        })
    return {
        "run": run_dir.name,
        "policy_kind": state.get("policy_kind", "decision_tree"),
        "hit_rate": dq.hit_rate(rows),
        "n_screened_out": sum(1 for r in rows if r["screen"]),
        "n_format_cues": sum(1 for r in rows if r["format_cue"]),
        "screen": {"min_yes": min_yes, "min_agreement": min_agreement},
        "candidates": rows,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+", type=Path, help="Tree or boost run folders.")
    ap.add_argument("--positive-class", default="gen_ai",
                    help="Positive class for the separation (none for MNIST).")
    ap.add_argument("--screen-min-yes", type=int, default=dq.DEFAULT_SCREEN_MIN_YES)
    ap.add_argument("--screen-min-agreement", type=float,
                    default=dq.DEFAULT_SCREEN_MIN_AGREEMENT)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    pos = None if str(args.positive_class).lower() == "none" else args.positive_class
    reports = []
    for run in args.runs:
        if not (run / "experiment.json").is_file():
            print(f"[drafter-quality] no experiment.json in {run.name}", file=sys.stderr)
            return 2
        reports.append(report(run, positive_class=pos, min_yes=args.screen_min_yes,
                              min_agreement=args.screen_min_agreement))
    if args.json:
        print(json.dumps(reports, indent=1))
        return 0
    for rep in reports:
        hr = rep["hit_rate"]
        print(f"{rep['run']} ({rep['policy_kind']}): {hr['n_hits']} of {hr['n_candidates']} "
              f"candidates are hits; median |separation| {hr['median_abs_separation']}, "
              f"median agreement {hr['median_router_agreement']}; screen would refuse "
              f"{rep['n_screened_out']}, format guard {rep['n_format_cues']}")
        for row in rep["candidates"]:
            flags = ", ".join(x for x in (
                "KEPT" if row["kept"] else "", "hit" if row["hit"] else "",
                row["screen"] or "", "format cue" if row["format_cue"] else "") if x)
            print(f"  k{row['cycle_k']} {row['where']}: sep {row['separation']} "
                  f"agree {row['router_agreement']} yes {row['n_yes']} | "
                  f"{str(row['question'])[:70]}" + (f"  [{flags}]" if flags else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
