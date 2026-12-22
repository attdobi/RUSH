"""How good are the drafter's questions, measured before any gate read.

The review (``docs/drafter-acceptance-review.md``, plan step G, and
``docs/DESIGN-impurity-guided-growth.md`` section 11) found the tree
drafter's questions weak: a median class separation of 0.16 on the real
tree run, judges agreeing on as few as 53% of images, and subject-matter
shortcuts among the kept splits.

This module holds what the tree and boosted arms share to fix that:

* :func:`candidate_quality` - one candidate's separation (yes rate on the
  positive class minus yes rate on the others), yes count and judge
  agreement, from counts the arms already record;
* :func:`screen` - the cheap screen a candidate must pass before it may be
  chosen: enough yes answers and enough judge agreement;
* :func:`hit_rate` - the drafter's hit rate for a run: the share of its
  candidates with ``|separation| >= 0.2`` and agreement ``>= 0.8``;
* :func:`tried_table` - every question tried so far in the run, with its
  measured separation, agreement and outcome, for the drafter packet;
* :func:`gate_context` and :data:`DRAFTER_FEEDBACK_GUIDANCE` - how the gate
  judges a change, for the drafter packet and its system prompt.

None of this calls a model.
"""
from __future__ import annotations

import re
import statistics
from typing import Any, Iterable, Mapping, Sequence

HIT_MIN_SEPARATION = 0.2
HIT_MIN_AGREEMENT = 0.8
DEFAULT_SCREEN_MIN_YES = 10          # yes answers over (image, judge) samples
DEFAULT_SCREEN_MIN_AGREEMENT = 0.7   # share of images both judges answer alike
DEFAULT_TRIED_LIMIT = 24             # rows of the tried-question table


def candidate_quality(
    counts_yes: Mapping[str, int] | None,
    counts_no: Mapping[str, int] | None,
    *,
    positive_class: str | None,
    router_agreement: float | None,
) -> dict[str, Any]:
    """Separation, yes count and agreement of one candidate.

    ``separation`` is the yes rate on ``positive_class`` minus the yes rate on
    every other class (None when a side has no samples). Without a positive
    class (MNIST) it is the largest one-class-against-the-rest separation
    over the classes present, and ``separation_class`` names that class: a
    question that isolates one digit or a group of digits scores high.
    Unknown answers are not in the counts.
    """
    yes = {str(k): int(v) for k, v in (counts_yes or {}).items()}
    no = {str(k): int(v) for k, v in (counts_no or {}).items()}
    n_yes = sum(yes.values())

    def _one_vs_rest(cls: str) -> tuple[float, float, float] | None:
        pos_total = yes.get(cls, 0) + no.get(cls, 0)
        neg_yes = sum(v for c, v in yes.items() if c != cls)
        neg_total = neg_yes + sum(v for c, v in no.items() if c != cls)
        if not (pos_total and neg_total):
            return None
        rate_pos, rate_neg = yes.get(cls, 0) / pos_total, neg_yes / neg_total
        return rate_pos - rate_neg, rate_pos, rate_neg

    separation = yes_pos = yes_neg = None
    sep_class = positive_class
    if positive_class is not None:
        found = _one_vs_rest(positive_class)
        if found is not None:
            separation, yes_pos, yes_neg = found
    else:
        best = None
        for cls in sorted(set(yes) | set(no)):
            found = _one_vs_rest(cls)
            if found is not None and (best is None or abs(found[0]) > abs(best[1][0]) + 1e-12):
                best = (cls, found)
        if best is not None:
            sep_class, (separation, yes_pos, yes_neg) = best
    out = {
        "separation": None if separation is None else round(separation, 4),
        "yes_rate_positive": None if yes_pos is None else round(yes_pos, 4),
        "yes_rate_negative": None if yes_neg is None else round(yes_neg, 4),
        "n_yes": n_yes,
        "router_agreement": router_agreement,
    }
    if positive_class is None:
        out["separation_class"] = None if separation is None else sep_class
    return out


def is_hit(quality: Mapping[str, Any], *, min_separation: float = HIT_MIN_SEPARATION,
           min_agreement: float = HIT_MIN_AGREEMENT) -> bool:
    sep = quality.get("separation")
    agree = quality.get("router_agreement")
    return (sep is not None and abs(float(sep)) >= min_separation - 1e-12
            and agree is not None and float(agree) >= min_agreement - 1e-12)


def screen(quality: Mapping[str, Any], *, min_yes: int = DEFAULT_SCREEN_MIN_YES,
           min_agreement: float = DEFAULT_SCREEN_MIN_AGREEMENT) -> str | None:
    """None when the candidate passes, else the reason it fails.

    ``router_agreement`` None (one judge, or no image read by two) passes the
    agreement part: there is nothing to disagree with.
    """
    if int(quality.get("n_yes") or 0) < min_yes:
        return f"screen: {quality.get('n_yes')} yes answer(s), fewer than {min_yes}"
    agree = quality.get("router_agreement")
    if agree is not None and float(agree) < min_agreement - 1e-12:
        return (f"screen: judges agree on {float(agree):.2f} of images, "
                f"under {min_agreement:g}")
    return None


def hit_rate(qualities: Iterable[Mapping[str, Any]], *,
             min_separation: float = HIT_MIN_SEPARATION,
             min_agreement: float = HIT_MIN_AGREEMENT) -> dict[str, Any]:
    """The drafter's hit rate over a run's candidates (one row per candidate
    reading; a carried question re-read later counts again)."""
    rows = list(qualities)
    seps = [abs(float(q["separation"])) for q in rows if q.get("separation") is not None]
    agrees = [float(q["router_agreement"]) for q in rows
              if q.get("router_agreement") is not None]
    hits = sum(1 for q in rows if is_hit(q, min_separation=min_separation,
                                         min_agreement=min_agreement))
    return {
        "n_candidates": len(rows),
        "n_hits": hits,
        "hit_rate": round(hits / len(rows), 4) if rows else None,
        "median_abs_separation": round(statistics.median(seps), 4) if seps else None,
        "max_abs_separation": round(max(seps), 4) if seps else None,
        "median_router_agreement": round(statistics.median(agrees), 4) if agrees else None,
        "min_router_agreement": round(min(agrees), 4) if agrees else None,
        "rule": {"min_abs_separation": min_separation, "min_router_agreement": min_agreement},
    }


def tried_table(rows: Sequence[Mapping[str, Any]], *,
                limit: int = DEFAULT_TRIED_LIMIT) -> list[dict[str, Any]]:
    """Compact rows for the drafter: question, where, separation, agreement,
    yes count and outcome. Newest last; a question tried twice keeps its
    latest row."""
    latest: dict[str, dict[str, Any]] = {}
    for row in rows:
        q = str(row.get("question") or "")
        if not q:
            continue
        latest.pop(q, None)
        latest[q] = {
            "question": q,
            "cycle_k": row.get("cycle_k"),
            "where": row.get("where"),
            "separation": row.get("separation"),
            "router_agreement": row.get("router_agreement"),
            "n_yes": row.get("n_yes"),
            "outcome": row.get("outcome"),
        }
        if row.get("separation_class") is not None:
            # Ten classes: the digit the separation is measured against.
            latest[q]["separation_class"] = row["separation_class"]
    return list(latest.values())[-limit:]


# Questions about the image FILE rather than its content. They separate the
# classes through how the data set was collected (the 20 December tree run on
# gate200 drafted "Are the image's width and height equal?": recall 0.07 to
# 0.87 at the gate, FPR 0.00 to 0.41), not through how an image was made.
_FORMAT_CUE = re.compile(
    r"\b(aspect[ -]ratio|width and height|height and width|square (image|frame|format)"
    r"|(image|file|pixel) (size|dimensions?|format)|resolution|megapixels?"
    r"|portrait or landscape|landscape or portrait|orientation of the (image|frame)"
    r"|jpe?g|png|webp|heic|file type|compress(ed|ion)|exif|metadata"
    r"|letterbox(ed|ing)?|black bars?|padding|cropp?ed to)\b",
    re.IGNORECASE,
)


# A file cue named after one of these is excluded, not asked about: "...
# beyond what optical effects, editing or compression explain?" (the v0.1
# seed tree words two of its questions that way).
_EXCLUSION = re.compile(
    r"\b(beyond what|not (explained|caused) by|inconsistent with|other than|rather than"
    r"|unrelated to|not due to|apart from|excluding|ignoring|regardless of"
    r"|not (just|merely|simply)|instead of)\b",
    re.IGNORECASE,
)


def format_cue_reason(question: str) -> str | None:
    """Why ``question`` is about the image file (size, shape, format,
    compression, metadata) rather than what it shows, or None. A file term
    that follows an exclusion ("beyond what compression explains",
    "inconsistent with blur or compression") does not count."""
    text = question or ""
    for m in _FORMAT_CUE.finditer(text):
        if _EXCLUSION.search(text[: m.start()]):
            continue
        return (f"asks about the image file ('{m.group(0)}'), a data set shortcut, "
                "not evidence of how the image was made")
    return None


def gate_context(*, rule_text: str, recall: float | None, fpr: float | None,
                 recall_tol: float, fpr_tol: float, n_gate: int) -> dict[str, Any]:
    """What the drafter is told about the gate (no image ids)."""
    return {
        "rule": rule_text,
        "validation_images": n_gate,
        "current_recall": recall,
        "current_fpr": fpr,
        "recall_tolerance": recall_tol,
        "fpr_tolerance": fpr_tol,
    }


# Appended to the tree or boosted drafter's system prompt only when the
# packet carries feedback (--drafter-feedback on), so runs without it keep
# the exact prompt they had.
DRAFTER_FEEDBACK_GUIDANCE = (
    "HOW A QUESTION IS JUDGED. gate_context states the rule: the routers "
    "answer your question on a fixed validation set you never see, larger "
    "than these examples. A change is kept only if one of recall and false "
    "positive rate improves and the other gets worse by no more than its "
    "tolerance, never both worse than at the run's start, and more validation "
    "images go wrong to right than right to wrong beyond chance. A question "
    "that sends real photos to the generated side raises the false positive "
    "rate and is rejected. So ask about evidence of HOW the image was made "
    "(rendering, light and shadow physics, reflections, text, anatomy, "
    "repeated textures, lens and sensor behaviour), not WHAT it shows: a "
    "subject (an animal, a face, glasses) is not evidence unless the counts "
    "show that subject is where the errors are. Never ask about the image "
    "file: its size, width and height or aspect ratio, resolution, borders, "
    "compression, file format or metadata. Those reflect how the data set "
    "was collected and are rejected. "
    "TRIED QUESTIONS. tried_questions lists every question this run has "
    "already measured, with its separation (the yes rate on the positive "
    "class minus the yes rate on the others: near 0 means it does not "
    "separate), router_agreement (the share of images on which the judges "
    "gave the same answer: low means the judges cannot see the cue "
    "reliably) and outcome. Do not propose a paraphrase of one, and learn "
    "from them: prefer coarse cues that two cheap judges would answer alike. "
    "CONTRAST. When examples come in pairs (contrast_pairs), each pair puts "
    "an image of one class next to an image of the other class that the "
    "current rules treat the same way. Ask what differs within the pairs."
)

# The same feedback for handwritten digits: there the cue IS what the image
# shows (strokes), and the gate's rates are averages over the ten classes.
DRAFTER_FEEDBACK_GUIDANCE_DIGITS = (
    "HOW A QUESTION IS JUDGED. gate_context states the rule: the routers "
    "answer your question on a fixed validation set you never see, larger "
    "than these examples. A change is kept only if one of recall and false "
    "positive rate (averaged over the classes) improves and the other gets "
    "worse by no more than its tolerance, never both worse than at the run's "
    "start, and more validation images go wrong to right than right to wrong "
    "beyond chance. So ask about stroke shape and topology that splits the "
    "classes mixed at this leaf (closed loops and how many, open tops or "
    "bottoms, bars, stems, crossings, stroke ends), coarse enough that two "
    "cheap judges would answer alike. "
    "TRIED QUESTIONS. tried_questions lists every question this run has "
    "already measured, with separation (the yes rate on the digit named in "
    "separation_class minus the yes rate on the other digits, for the digit "
    "the question splits off best; near 0 means it splits nothing), "
    "router_agreement (the share of images on which the judges gave the same "
    "answer: low means the judges cannot see the cue reliably) and outcome. "
    "Do not propose a paraphrase of one, and learn from them. "
    "CONTRAST. When examples come in pairs (contrast_pairs), each pair puts "
    "an image the leaf labels wrongly next to an image of another class that "
    "the current rules treat the same way. Ask what differs within the pairs."
)


# The hidden-rule test: any visible property may be the rule, so neither the
# advice against naming the subject nor the stroke-only advice applies.
DRAFTER_FEEDBACK_GUIDANCE_FLAGS = (
    "HOW A QUESTION IS JUDGED. gate_context states the rule: the routers "
    "answer your question on a fixed validation set you never see, larger "
    "than these examples. A change is kept only if one of recall and false "
    "positive rate improves and the other gets worse by no more than its "
    "tolerance, never both worse than at the run's start, and more validation "
    "images go wrong to right than right to wrong beyond chance. "
    "TRIED QUESTIONS. tried_questions lists every question this run has "
    "already measured, with its separation (the yes rate on flagged images "
    "minus the yes rate on the others: near 0 means it does not separate), "
    "router_agreement (the share of images on which the judges gave the same "
    "answer) and outcome. Do not propose a paraphrase of one, and learn from "
    "them. "
    "CONTRAST. When examples come in pairs (contrast_pairs), each pair puts a "
    "flagged image next to one that is not flagged and that the current rules "
    "treat the same way. Ask what differs within the pairs."
)


def feedback_guidance(area: str) -> str:
    """The feedback guidance for an area (digits get their own)."""
    return {"MNIST_Digits": DRAFTER_FEEDBACK_GUIDANCE_DIGITS,
            "Flagged_Digits": DRAFTER_FEEDBACK_GUIDANCE_FLAGS}.get(area, DRAFTER_FEEDBACK_GUIDANCE)


QUESTION_BANK_GUIDANCE = (
    "QUESTION BANK. question_bank_at_this_leaf lists questions the judges "
    "have already answered on this leaf's training images, with the same "
    "measures as tried_questions plus stratified_separation (the separation "
    "among images of the same shape and source; a question whose separation "
    "vanishes there follows the data set, not the image) and refused (why it "
    "cannot be used). Those questions are tested here anyway. Your job is to "
    "add what they miss: the examples are mostly images that no usable bank "
    "question reads correctly. Propose cues that would catch those, not "
    "paraphrases of the bank."
)


__all__ = [
    "DEFAULT_SCREEN_MIN_AGREEMENT",
    "DEFAULT_SCREEN_MIN_YES",
    "DEFAULT_TRIED_LIMIT",
    "DRAFTER_FEEDBACK_GUIDANCE",
    "DRAFTER_FEEDBACK_GUIDANCE_DIGITS",
    "DRAFTER_FEEDBACK_GUIDANCE_FLAGS",
    "QUESTION_BANK_GUIDANCE",
    "feedback_guidance",
    "HIT_MIN_AGREEMENT",
    "HIT_MIN_SEPARATION",
    "candidate_quality",
    "format_cue_reason",
    "gate_context",
    "hit_rate",
    "is_hit",
    "screen",
    "tried_table",
]
