"""A bank of candidate cues, scored on the training images before any gate read.

Attila, 2026-12-20 16:31 UTC: "we need to get smarter about rule creation
(nodes for the KG and questions for the tree)". Until now one drafter call
guessed a few questions for one leaf from a handful of images, and the arm
threw most of them away. The bank turns that around:

* many cues (yes/no questions) are collected: from the seed policy's own
  nodes, from earlier runs, and from bigger drafter batches;
* the judges answer all of them on the training images, one call per image
  (the answers are cached, so a cue is asked once per image and judge);
* each cue gets a score here, and only cues that separate the classes,
  that the judges agree on, and that do not just follow the image's shape
  or source, become a tree question or a knowledge-graph rule;
* the drafter is asked for new cues only where the bank runs out, and is
  shown the training misses that no good cue catches yet
  (:func:`uncovered_images`).

The shortcut check (:func:`shortcut_reason`) exists because the Generative_AI
sets carry one: 249 of the 250 AI images in training, validation and
benchmark are square, against 171 of the 250 real ones (portable manifest,
2026-12-20). A cue whose answers follow the shape separates the classes on
these sets and nowhere else. The check compares a cue's separation over all
images with its separation inside strata of images that share shape and
source (a Mantel-Haenszel style weighted mean): a real cue keeps its
separation inside the strata, a shortcut loses it.

Nothing here calls a model, and nothing here depends on either arm: the tree
and boosted arms (``pipeline/tree``) and the graph loop can all use it.
"""
from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from pipeline.tree.drafter_quality import (
    DEFAULT_SCREEN_MIN_AGREEMENT,
    DEFAULT_SCREEN_MIN_YES,
    HIT_MIN_AGREEMENT,
    HIT_MIN_SEPARATION,
    format_cue_reason,
)

YES, NO = "yes", "no"
SQUARE_TOLERANCE = 0.02          # |w - h| / max(w, h) at or under this is square
DEFAULT_STRATA = ("shape", "source")
SHORTCUT_MIN_SEPARATION = HIT_MIN_SEPARATION   # only cues that look useful are checked
SHORTCUT_MAX_RATIO = 0.5         # within-strata separation under half the overall one
SHORTCUT_MIN_COVERAGE = 0.5      # share of images in strata that hold both classes


# ---------------------------------------------------------------------------
# Image metadata


def shape_of(width: Any, height: Any) -> str | None:
    """``square``, ``wide`` or ``tall`` (None when a size is missing)."""
    try:
        w, h = float(width), float(height)
    except (TypeError, ValueError):
        return None
    if w <= 0 or h <= 0:
        return None
    if abs(w - h) / max(w, h) <= SQUARE_TOLERANCE:
        return "square"
    return "wide" if w > h else "tall"


def image_meta(manifest_rows: Iterable[Mapping[str, Any]],
               ids: Iterable[str] | None = None) -> dict[str, dict[str, Any]]:
    """Shape and source per image from manifest rows.

    Reads ``sample_id``, ``portable_width``/``portable_height`` (or ``width``/
    ``height``) and ``dataset`` (or ``source``). Rows without a size get no
    ``shape``; MNIST-style manifests without either give empty records.
    """
    keep = None if ids is None else set(ids)
    out: dict[str, dict[str, Any]] = {}
    for row in manifest_rows:
        sid = str(row.get("sample_id") or row.get("image_id") or "")
        if not sid or (keep is not None and sid not in keep):
            continue
        meta: dict[str, Any] = {}
        shape = shape_of(row.get("portable_width", row.get("width")),
                         row.get("portable_height", row.get("height")))
        if shape:
            meta["shape"] = shape
        source = row.get("dataset", row.get("source"))
        if source:
            meta["source"] = str(source)
        out[sid] = meta
    return out


def load_manifest_meta(path: str | Path, ids: Iterable[str] | None = None,
                       ) -> dict[str, dict[str, Any]]:
    """:func:`image_meta` over a JSONL manifest file."""
    rows = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return image_meta(rows, ids)


def shape_from_file(path: str | Path) -> str | None:
    """Shape from an image file's header (no full decode); None if unreadable."""
    try:
        from PIL import Image

        with Image.open(path) as img:
            return shape_of(*img.size)
    except (OSError, ValueError, ImportError):
        return None


def load_question_bank(path: str | Path) -> list[str]:
    """Question texts from a bank file, deduplicated in file order.

    Accepts a JSON list of strings, ``{"questions": [...]}``, a ranked bank
    written by :func:`write_bank` (rows with ``question``; refused rows are
    skipped), a saved decision tree (its question nodes), or a text file with
    one question per line (``#`` starts a comment).
    """
    raw = Path(path).read_text(encoding="utf-8")
    texts: list[str] = []
    try:
        data: Any = json.loads(raw)
    except json.JSONDecodeError:
        texts = [line.strip() for line in raw.splitlines()
                 if line.strip() and not line.strip().startswith("#")]
    else:
        if isinstance(data, Mapping) and isinstance(data.get("nodes"), list):
            texts = [str(n["question"]) for n in data["nodes"]
                     if isinstance(n, Mapping) and n.get("question")]
        else:
            rows = data.get("questions", data.get("cues")) if isinstance(data, Mapping) else data
            for row in rows or []:
                if isinstance(row, str):
                    texts.append(row)
                elif isinstance(row, Mapping) and row.get("question") and not row.get("refused"):
                    texts.append(str(row["question"]))
    return list(dict.fromkeys(t.strip() for t in texts if t and t.strip()))


def write_bank(path: str | Path, rows: Sequence[Mapping[str, Any]], *,
               source: Mapping[str, Any] | None = None) -> None:
    """Write a ranked bank (:func:`rank_cues` rows) that
    :func:`load_question_bank` can read back."""
    payload = {"schema": "rush.cue_bank.v1", "source": dict(source or {}),
               "summary": summary(rows), "cues": [dict(r) for r in rows]}
    Path(path).write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")


def shape_table(meta: Mapping[str, Mapping[str, Any]],
                truth: Mapping[str, str]) -> dict[str, dict[str, int]]:
    """Images per class and shape, to show a shape shortcut in a data set."""
    table: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for image_id, cls in truth.items():
        shape = (meta.get(image_id) or {}).get("shape", "unknown")
        table[str(cls)][shape] += 1
    return {c: dict(sorted(v.items())) for c, v in sorted(table.items())}


# ---------------------------------------------------------------------------
# Answers


def answers_by_cue(rows: Iterable[Mapping[str, Any]], *, phases: Sequence[str] | None = None,
                   ) -> dict[str, dict[str, dict[str, str]]]:
    """``{question_id: {image_id: {model_id: yes|no}}}`` from answer-store rows
    (``answers.jsonl`` of a tree run). Unknown answers and errors are left
    out; a later row for the same (question, image, model) replaces an
    earlier one. ``phases`` keeps only rows of those phases (for example
    ``("fit", "candidates")`` for training answers)."""
    keep = set(phases) if phases else None
    out: dict[str, dict[str, dict[str, str]]] = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        if keep is not None and row.get("phase") not in keep:
            continue
        ans = str(row.get("answer") or "").strip().lower()
        if ans not in (YES, NO) or row.get("error"):
            continue
        qid, image_id, model = row.get("question_id"), row.get("image_id"), row.get("model_id")
        if not (qid and image_id and model):
            continue
        out[str(qid)][str(image_id)][str(model)] = ans
    return {q: {i: dict(m) for i, m in imgs.items()} for q, imgs in out.items()}


# ---------------------------------------------------------------------------
# Scoring


def _separation(rows: Sequence[tuple[str, str]], positive_class: str,
                ) -> tuple[float | None, int, int]:
    """(yes rate on positives minus yes rate on the rest, n positive samples,
    n negative samples) over (truth, answer) samples."""
    pos = [a for c, a in rows if c == positive_class]
    neg = [a for c, a in rows if c != positive_class]
    if not pos or not neg:
        return None, len(pos), len(neg)
    return (sum(a == YES for a in pos) / len(pos)
            - sum(a == YES for a in neg) / len(neg)), len(pos), len(neg)


def score_cue(
    answers: Mapping[str, Mapping[str, str]],
    truth: Mapping[str, str],
    *,
    positive_class: str,
    meta: Mapping[str, Mapping[str, Any]] | None = None,
    strata: Sequence[str] = DEFAULT_STRATA,
    image_ids: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Score one cue from its answers ``{image_id: {model_id: yes|no}}``.

    Sample-level numbers (one sample per image and judge), as the tree arm
    counts them: ``separation`` (yes rate on ``positive_class`` minus yes
    rate on the rest), ``yes_rate_positive``, ``yes_rate_negative``,
    ``n_yes``; image-level ``router_agreement`` (share of images read by two
    or more judges that got one answer). With ``meta``, also
    ``stratified_separation``: the separation inside groups of images that
    share every key in ``strata`` (shape and source by default), averaged
    with weights ``n_pos * n_neg / (n_pos + n_neg)`` over the groups that hold
    both classes, and ``stratified_coverage``, the share of samples in such
    groups. ``image_ids`` limits the score to those images (a tree leaf).
    """
    keep = None if image_ids is None else set(image_ids)
    samples: list[tuple[str, str, str]] = []   # (image_id, truth, answer)
    n_multi = n_agree = 0
    for image_id, by_model in answers.items():
        if keep is not None and image_id not in keep:
            continue
        cls = truth.get(image_id)
        if cls is None or not by_model:
            continue
        values = [a for a in by_model.values() if a in (YES, NO)]
        if not values:
            continue
        samples.extend((image_id, str(cls), a) for a in values)
        if len(values) >= 2:
            n_multi += 1
            n_agree += int(len(set(values)) == 1)
    sep, n_pos, n_neg = _separation([(c, a) for _, c, a in samples], positive_class)
    yes_pos = (sum(1 for _, c, a in samples if c == positive_class and a == YES) / n_pos
               if n_pos else None)
    yes_neg = (sum(1 for _, c, a in samples if c != positive_class and a == YES) / n_neg
               if n_neg else None)
    out: dict[str, Any] = {
        "n_images": len({i for i, _, _ in samples}),
        "n_samples": len(samples),
        "n_yes": sum(1 for _, _, a in samples if a == YES),
        "separation": None if sep is None else round(sep, 4),
        "yes_rate_positive": None if yes_pos is None else round(yes_pos, 4),
        "yes_rate_negative": None if yes_neg is None else round(yes_neg, 4),
        "router_agreement": round(n_agree / n_multi, 4) if n_multi else None,
        "stratified_separation": None,
        "stratified_coverage": None,
    }
    if meta is not None and strata and samples:
        groups: dict[tuple[Any, ...], list[tuple[str, str]]] = defaultdict(list)
        for image_id, cls, ans in samples:
            m = meta.get(image_id) or {}
            groups[tuple(m.get(key) for key in strata)].append((cls, ans))
        num = den = 0.0
        covered = 0
        for rows in groups.values():
            s, gp, gn = _separation(rows, positive_class)
            if s is None:
                continue
            weight = gp * gn / (gp + gn)
            num += weight * s
            den += weight
            covered += len(rows)
        out["stratified_coverage"] = round(covered / len(samples), 4)
        if den > 0:
            out["stratified_separation"] = round(num / den, 4)
        out["strata"] = list(strata)
    return out


def shortcut_reason(score: Mapping[str, Any], *,
                    min_separation: float = SHORTCUT_MIN_SEPARATION,
                    max_ratio: float = SHORTCUT_MAX_RATIO,
                    min_coverage: float = SHORTCUT_MIN_COVERAGE) -> str | None:
    """None, or why a cue's separation looks like it comes from the images'
    shape or source rather than from what the cue asks.

    Checked only for cues with ``|separation| >= min_separation`` and a
    stratified score. A cue is refused when its separation inside groups of
    like images is under ``max_ratio`` of its overall separation (or has the
    other sign), or when under ``min_coverage`` of its samples sit in groups
    that hold both classes (then the strata cannot vouch for it).
    """
    sep = score.get("separation")
    if sep is None or abs(float(sep)) < min_separation - 1e-12:
        return None
    if score.get("stratified_coverage") is None:
        return None
    strata = "/".join(score.get("strata") or DEFAULT_STRATA)
    coverage = float(score["stratified_coverage"])
    within = score.get("stratified_separation")
    if within is None or coverage < min_coverage - 1e-12:
        return (f"shortcut: only {coverage:.0%} of its answers are on images whose "
                f"{strata} group holds both classes")
    if float(within) * float(sep) <= 0 or abs(float(within)) < max_ratio * abs(float(sep)):
        return (f"shortcut: separation {float(sep):+.2f} over all images but "
                f"{float(within):+.2f} among images of the same {strata}; the answers "
                f"follow the image's {strata}, not the cue")
    return None


def screen_reason(score: Mapping[str, Any], *, min_yes: int = DEFAULT_SCREEN_MIN_YES,
                  min_agreement: float = DEFAULT_SCREEN_MIN_AGREEMENT) -> str | None:
    """The same screen as the tree arm's (enough yes answers, judges who
    agree), on a bank score."""
    if int(score.get("n_yes") or 0) < min_yes:
        return f"screen: {score.get('n_yes')} yes answer(s), fewer than {min_yes}"
    agree = score.get("router_agreement")
    if agree is not None and float(agree) < min_agreement - 1e-12:
        return f"screen: judges agree on {float(agree):.2f} of images, under {min_agreement:g}"
    return None


def rank_cues(
    cues: Mapping[str, str],
    answers: Mapping[str, Mapping[str, Mapping[str, str]]],
    truth: Mapping[str, str],
    *,
    positive_class: str,
    meta: Mapping[str, Mapping[str, Any]] | None = None,
    strata: Sequence[str] = DEFAULT_STRATA,
    image_ids: Iterable[str] | None = None,
    min_yes: int = DEFAULT_SCREEN_MIN_YES,
    min_agreement: float = DEFAULT_SCREEN_MIN_AGREEMENT,
    word_guard: bool | None = None,
) -> list[dict[str, Any]]:
    """Score every cue ``{question_id: text}`` and sort the usable ones first.

    Each row: ``question_id``, ``question``, the :func:`score_cue` fields,
    ``refused`` (the first of: image-file wording, shortcut, screen; None
    when usable) and ``hit``. The wording guard runs only without ``meta``
    (``word_guard`` None) or when asked: with image metadata the shortcut
    check decides, so a size or shape question stays if it still separates
    the classes among images of the same shape and source (Attila,
    2026-12-20 16:43 UTC: reject such a rule "unless it really does help to
    classify"). Usable rows come first, by the absolute value of the
    stratified separation when there is one, else the plain separation.
    """
    ids = None if image_ids is None else list(image_ids)
    words = (meta is None) if word_guard is None else bool(word_guard)
    rows = []
    for qid, text in cues.items():
        sc = score_cue(answers.get(qid) or {}, truth, positive_class=positive_class,
                       meta=meta, strata=strata, image_ids=ids)
        refused = ((format_cue_reason(text) if words else None) or shortcut_reason(sc)
                   or screen_reason(sc, min_yes=min_yes, min_agreement=min_agreement))
        sep = sc.get("separation")
        agree = sc.get("router_agreement")
        hit = (refused is None and sep is not None and abs(sep) >= HIT_MIN_SEPARATION
               and (agree is None or agree >= HIT_MIN_AGREEMENT))
        rows.append({"question_id": qid, "question": text, **sc,
                     "refused": refused, "hit": bool(hit)})

    def _key(r: Mapping[str, Any]) -> tuple[Any, ...]:
        strength = r.get("stratified_separation")
        if strength is None:
            strength = r.get("separation")
        return (r["refused"] is not None, -abs(float(strength or 0.0)), r["question_id"])

    return sorted(rows, key=_key)


def summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Counts for a ranked bank: cues, usable, hits, refused by reason."""
    refused: dict[str, int] = defaultdict(int)
    for r in rows:
        reason = r.get("refused")
        if reason:
            refused[str(reason).split(":", 1)[0] if ":" in str(reason) else "image file"] += 1
    seps = [abs(float(r["separation"])) for r in rows if r.get("separation") is not None]
    return {
        "n_cues": len(rows),
        "n_usable": sum(1 for r in rows if not r.get("refused")),
        "n_hits": sum(1 for r in rows if r.get("hit")),
        "refused": dict(sorted(refused.items())),
        "median_abs_separation": round(statistics.median(seps), 4) if seps else None,
    }


# ---------------------------------------------------------------------------
# Where the bank runs out


def uncovered_images(
    answers: Mapping[str, Mapping[str, Mapping[str, str]]],
    truth: Mapping[str, str],
    good_cues: Mapping[str, float],
    *,
    positive_class: str,
    image_ids: Iterable[str] | None = None,
) -> dict[str, list[str]]:
    """Training images that no good cue reads correctly, for the drafter.

    ``good_cues`` maps question ids to the sign of their separation (+1: yes
    means the positive class, -1: yes means the other). An image counts as
    caught when at least one good cue's majority answer points to its true
    class. Returns ``{"missed_positive": [...], "missed_negative": [...]}``:
    positive images no cue flags, and negative images no cue clears. These
    are where a new cue is needed.
    """
    keep = None if image_ids is None else set(image_ids)
    missed_pos: list[str] = []
    missed_neg: list[str] = []
    for image_id, cls in sorted(truth.items()):
        if keep is not None and image_id not in keep:
            continue
        is_pos = str(cls) == positive_class
        caught = False
        for qid, sign in good_cues.items():
            by_model = (answers.get(qid) or {}).get(image_id) or {}
            yes = sum(1 for a in by_model.values() if a == YES)
            no = sum(1 for a in by_model.values() if a == NO)
            if yes == no:
                continue
            says_positive = (yes > no) == (sign > 0)
            if says_positive == is_pos:
                caught = True
                break
        if not caught:
            (missed_pos if is_pos else missed_neg).append(image_id)
    return {"missed_positive": missed_pos, "missed_negative": missed_neg}


__all__ = [
    "DEFAULT_STRATA",
    "answers_by_cue",
    "image_meta",
    "load_manifest_meta",
    "load_question_bank",
    "rank_cues",
    "score_cue",
    "screen_reason",
    "shape_from_file",
    "shape_of",
    "shape_table",
    "shortcut_reason",
    "summary",
    "uncovered_images",
    "write_bank",
]
