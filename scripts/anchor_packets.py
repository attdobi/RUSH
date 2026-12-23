"""Build the GenAI text, four-image and all-selected training conditions offline."""
from __future__ import annotations

from copy import deepcopy
from itertools import permutations
import json

from pipeline import experiment as exp
from pipeline.drafter_evidence import validate_packet
from pipeline.scoring.tasks import GENAI_BINARY
from scripts.build_apo_comparison import check
from scripts.replay_drafter_inputs import paired_inputs

ARMS = ("text", "focused", "all")
LABELS = dict(text="Text only", focused="Focused images", all="All selected images")
SOURCES = ((20, 1), (20, 2), (20, 3), (20, 4), (40, 1), (40, 2))
ORDERS = dict(zip(SOURCES, permutations(ARMS), strict=True))

# Constrain all conditions to the same edit budget and topology for this study.
# This replaces the general request to add subcategories in normal growth runs.
FIXED_GRAPH = (
    "For this comparison, edit a single existing Markdown file. The graph structure is fixed. "
    "Return the complete file. Copy the entire YAML header between the two --- lines exactly "
    "once, byte for byte, preserving all indentation and every existing key. Preserve all headings. "
    "Change only the rule body. Choose a specific node over the root where possible. "
    "Give one transferable rule grounded in a visible relationship, the closest plausible "
    "alternative explanation, and the condition that separates them. Keep every example's "
    "reference label, vote and explanation in mind. Some or all images may be absent. "
    "If images follow the records, use each marker to match its record."
)


def select_four(anchors, aligned, wrong):
    return select_examples(anchors, aligned, wrong, 2)


def select_examples(anchors, aligned, wrong, hard_limit):
    """Take majority errors first, then other split votes in the frozen order.

    Retain the first correct contrast of each reference class. Use the original
    contrast ranking within a class, independent of validation data or image IDs.
    """
    hard = sorted(anchors, key=lambda a: a["image_id"] not in wrong)[:hard_limit]
    controls = {}
    for row in aligned:
        controls.setdefault(row["sme_truth"], row)
    check(len(hard) == hard_limit and set(controls) == set(GENAI_BINARY.classes), "need all difficult examples and both correct contrasts")
    keep = {r["image_id"] for r in [*hard, *controls.values()]}
    check(len(keep) == hard_limit + 2, "duplicate evidence")
    return keep


def packets(messages, cycle, *, root, fit_ids, protected_ids, train_votes, body_edits=False, hard_limit=2):
    """Use exactly the same system prompt and two JSON blocks for all three calls."""
    source = paired_inputs(messages, cycle, root=root, fit_ids=fit_ids, protected_ids=protected_ids)
    stable, changing = [json.loads(p["text"]) for p in source["visual"][1]["content"][:2]]
    check(stable["area"] == "Generative_AI" and changing["base_version"] == "v0.1"
          and changing["max_changes"] == 1, "unexpected study source")
    system = exp.drafter_system_prompt(area="Generative_AI", max_changes=1, body_edits=body_edits)
    check(system.count(exp.GENAI_DRAFTER_GUIDANCE) == 1, "missing standard writer guidance")
    guidance = FIXED_GRAPH
    if body_edits:
        guidance = guidance.replace(
            "Return the complete file. Copy the entire YAML header between the two --- lines exactly "
            "once, byte for byte, preserving all indentation and every existing key.",
            "Return only the complete Markdown body in the body field. RUSH retains the YAML header.")
    system = system.replace(exp.GENAI_DRAFTER_GUIDANCE, guidance)
    if any(changing.get(k) for k in ("gate_context", "edit_history", "error_mix")):
        system += "\n\n" + exp.drafter_feedback_guidance("Generative_AI")
    if changing.get("growth_target"):
        system += "\n\n" + exp.GROWTH_TARGET_GUIDANCE

    hard, aligned = cycle["anchors"], cycle["aligned_anchors"]
    truth = {r["image_id"]: r["sme_truth"] for r in hard + aligned}
    check(len(truth) == len(hard) + len(aligned) and set(truth) <= set(cycle["train_ids"]),
          "invalid example roles")
    check(all(v["image_id"] in cycle["train_ids"] for v in train_votes), "unexpected training votes")
    panel = exp.system_decisions([v for v in train_votes if v["image_id"] in truth],
                                 truth, task=GENAI_BINARY)
    check(panel.keys() == truth.keys(), "missing training majority")
    wrong = {i for i in truth if truth[i] != panel[i]}
    right = {r["image_id"] for r in aligned}
    check(not wrong & right, "incorrect contrast")
    focused = select_examples(hard, aligned, wrong, hard_limit)
    parts = source["visual"][1]["content"]
    # The historical full packet was already validated. Repeat validation on
    # each attachment subset against the selected rows, without dropping any
    # written evidence from the actual requests.
    out = {}
    for mode, selected in (("text", set()), ("focused", focused), ("all", set(truth))):
        blocks = deepcopy(parts[:2])
        pos = 2
        evidence = deepcopy(changing)
        for key in ("misaligned_samples", "aligned_samples"):
            group = changing[key]
            shown = [r for r in group if r["image_id"] in selected]
            if shown:
                blocks.append(parts[pos])
            pos += 1
            for row in group:
                if row["image_id"] in selected:
                    blocks.extend(parts[pos:pos+2])
                pos += 2
            evidence[key] = shown
        check(pos == len(parts), "unexpected archived attachment")
        if selected:
            verify = [blocks[0], {"type": "text", "text": json.dumps(evidence)}, *blocks[2:]]
            verified = validate_packet([{"role": "user", "content": verify}],
                                       require_images=True, train_ids=cycle["train_ids"])
            check(verified["misaligned_images"] + verified["aligned_images"] == len(selected),
                  "incomplete attachment subset")
        out[mode] = dict(messages=[{"role": "system", "content": system},
                                   {"role": "user", "content": blocks}],
                         images=len(selected), correct=len(selected & right),
                         majority_errors=len(selected & wrong))
    return out


def check_draft(raw, *, base_dir, reserved, body_edits=False):
    """Use the live validator plus the stricter, preregistered fixed-header rule."""
    from pipeline.draft_validation import validate_candidate
    from pipeline.policy_diff import _proposal_from_llm_json
    try:
        files, removed = _proposal_from_llm_json(raw, body_base=base_dir if body_edits else None)
    except (ValueError, TypeError):
        return {}, ["invalid_response"]
    if removed or len(files) != 1:
        return {}, ["edit_budget"]
    name, content = next(iter(files.items()))
    if not (base_dir / name).is_file():
        return {}, ["changed_topology"]
    original = (base_dir / name).read_text(encoding="utf-8")
    if any(i in content for i in reserved):
        return {}, ["example_id"]
    if original.partition("\n---\n")[0] != content.partition("\n---\n")[0]:
        return {}, ["changed_header"]
    if original.strip() == content.strip():
        return {}, ["no_edit"]
    errors = validate_candidate(base_dir=base_dir, files=files, removed=[])
    return ({} if errors else files), errors
