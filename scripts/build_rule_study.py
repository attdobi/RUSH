"""Rebuild the fixed-graph, one-passage GenAI study from private records offline."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.io_paths import DEFAULT_POLICY_GRAPH_DIR as BASE
from pipeline.rule_focus import focus_prompt, parse_rule
from scripts.anchor_packets import ARMS, LABELS, ORDERS, SOURCES
from scripts.build_anchor_study import Study, signature, summarize
from scripts.build_apo_comparison import check, read
from scripts.build_kg_schedules import scores
from scripts.build_repeatability import WRITER, baseline_disagreement, compare, panel, writer_costs

REPAIR = ("The previous answer did not satisfy the output contract. Make one local change in an existing "
          "paragraph. Copy the before text exactly as a unique contiguous substring of the existing "
          "Markdown body. Use a short provider-neutral summary. Return valid JSON only.")

# Reviewed descriptions in text, four-image, all-selected order. No raw output in the report.
RULES = {
    (20, 1): (
        "Fused edges can signal generation when nearby details at the same depth stay sharp.",
        "Look for parts that melt together where they meet. Blur can also hide a joint.",
        "Check whether sharp surfaces join in a physically possible way, allowing for blur or overlap."),
    (20, 2): (
        "Trace both edges through a junction. An ordinary overlap leaves the nearer edge intact.",
        "Follow edges across a junction. Glare and ordinary overlap can explain missing edges.",
        "Trace narrow objects to their attachments and check whether the two edges still describe the same part."),
    (20, 3): (
        "Check whether repeated details remain attached to the shapes they describe in digital art.",
        "In stylized art, look for repeated details that detach or end in impossible places.",
        "Check for repeated ridges or strokes that flow into unrelated shapes."),
    (20, 4): (
        "Compare details at the same depth for repeated shapes that lose their physical structure.",
        "Check whether repeated markings and highlights follow the surface, even in convincing light.",
        "Check the placement of limbs or repeated parts against the whole object."),
    (40, 1): (
        "Follow sharp edges to their points of contact and look for impossible attachments.",
        "Trace sharp edges at joints. A detailed surface can hide a broken connection.",
        "Check for impossible joins between sharply rendered surfaces where overlap cannot explain them."),
    (40, 2): (
        "Check waxy skin alongside hair or fabric that blends across a sharp boundary.",
        "Look for waxy skin together with hair or clothing that melts into nearby surfaces at the same depth.",
        "Compare sharp facial details with nearby textures that smear or repeat at the same depth."),
}


def costs(directory, key, messages):
    bill = read(directory / (key + ".usage.json"))
    raw = (directory / (key + ".response")).read_text()
    check(bill["key"] == key and bill["input_hash"] == signature(messages)
          and bill["response_hash"] == sha256(raw.encode()).hexdigest(), "draft or request changed")
    charges = writer_costs(bill["usage"])
    del charges["new_draft_usd"]  # Historical cache prefix does not apply.
    check(math.isclose(charges["cost_usd"], bill["cost_usd"], abs_tol=1e-6), "unexpected draft cost")
    return raw, charges


def paired(audit, key, folder, tag, label, control=None):
    votes = audit.new_pass(key, folder, tag, label)
    record = audit.passes[-1]
    record["completed"] = len(votes)
    result, *judges = scores(votes, audit.truth)
    check(not any(j["unanswered"] for j in [result, *judges]), "unanswered vote")
    out = dict(caught=result["caught"], false_alarms=result["false_alarms"],
               judges=judges, validation_run=record["id"])
    if control is not None:
        changes = compare(panel(control, audit.truth), panel(votes, audit.truth), audit.truth)
        check(all(out[k] == v for k, v in changes["after"].items()), "invalid comparison")
        out.update(fixed=changes["fixed"], newly_wrong=changes["newly_wrong"])
    return out, votes


def rebuild_edit(audit, key, messages, hashes):
    messages[0]["content"] = focus_prompt(messages[0]["content"], allow_add=False)
    check(hashes[key] == signature(messages), "unexpected request")
    receipt = read(audit.directory / (key + ".ready.json"))
    attempts = []
    for suffix in ("", "-repair"):
        raw, cost = costs(audit.directory, key + suffix, messages)
        attempts.append(cost)
        try:
            files, removed, focus = parse_rule(raw, base_dir=BASE, allow_add=False,
                                              reserved=audit.fit | audit.gate | audit.sealed)
        except ValueError:
            if suffix:
                raise
            messages = messages + [dict(role="user", content=REPAIR)]
            continue
        check(len(files) == 1 and not removed and focus["change"] == "modified", "wrong edit type")
        break
    check(receipt == dict(key=key + suffix, attempts=len(attempts), valid=True), "unmatched edit")
    expected = {p.name: p.read_bytes() for p in BASE.iterdir() if p.is_file()}
    expected.update({k: v.encode() for k, v in files.items()})
    folder = audit.directory / key
    check({p.name: p.read_bytes() for p in folder.iterdir() if p.is_file()} == expected,
          "judged policy differs from the validated edit")
    return dict(attempts=len(attempts), node=focus["node"],
                **{k: round(sum(row[k] for row in attempts), 7) for k in attempts[0]})


def follow_up(directory, reference):
    audit = Study(directory)
    spec = read(directory / "inputs.json")
    order = ["scaled-1", "scaled-2"]
    check(spec["order"] == order and spec["repair_limit"] == 1
          and set(spec["hashes"]) == set(order) and read(directory / "design.json")["writer"] == WRITER,
          "unexpected follow-up")
    issued = set(order)
    rows = []
    summaries = (
        "Trace limbs from attachment to tip. Check for impossible joins beneath realistic fur or feathers.",
        "Check whether sharp portrait details disappear into waxy patches beside features at the same depth.")
    for step, key in enumerate(order, 1):
        inp = audit.inputs(40, step, body_edits=True, hard_limit=6)["focused"]
        small = audit.inputs(40, step, body_edits=True)["focused"]
        big, little = (row["messages"][1]["content"] for row in (inp, small))
        check(inp["images"] == 8 and inp["correct"] == 2 and little[:2] == big[:2]
              and all(part in big for part in little[2:] if part["type"] != "text"),
              "follow-up changed the four original attachments or text")
        draft = rebuild_edit(audit, key, inp["messages"], spec["hashes"])
        if draft["attempts"] == 2:
            issued.add(key + "-repair")
        label = f"Run 13 step {step} · Eight images"
        tag = "Generative_AI.single." + key
        result, _ = paired(audit, key, directory / key, tag, label, reference[0])
        result["repeat"], _ = paired(audit, key + "-repeat", directory / key, tag,
                                     label + " · repeat", reference[1])
        rows.append(dict(run=13, step=step, key="scaled", label="Eight images", images=8, correct=2,
                         majority_errors=inp["majority_errors"], valid=True, issues=[],
                         summary=summaries[step - 1], **draft, **result))
    for ext in (".usage.json", ".response"):
        check({p.name.removesuffix(ext) for p in directory.glob("*" + ext)} == issued, "extra follow-up")
    return rows, audit.passes + audit.excluded


def build(directory, summary="", detail=""):
    audit = Study(directory)
    design = read(directory / "design.json")
    spec = read(directory / "inputs.json")
    order = [f"trio-{n}-{k}-{m}" for n, k in SOURCES for m in ORDERS[n, k]]
    check(design["writer"] == WRITER and spec["order"] == order and spec["repair_limit"] == 1
          and set(spec["hashes"]) == set(order), "unexpected study design")
    audit.packets()
    controls, reference = zip(*(paired(audit, f"baseline-{i}", BASE, "v0.1", f"Unchanged policy · reading {i}")
                                for i in range(1, 4)))
    rows = []
    issued = set(order)
    for size, step in SOURCES:
        run = audit.states[size]["run_number"]
        inputs = audit.inputs(size, step, body_edits=True)
        arms = []
        for i, mode in enumerate(ARMS):
            key = f"trio-{size}-{step}-{mode}"
            inp = inputs[mode]
            draft = rebuild_edit(audit, key, inp["messages"], spec["hashes"])
            if draft["attempts"] == 2:
                issued.add(key + "-repair")
            tag = "Generative_AI.single." + key
            label = f"Run {run} step {step} · {LABELS[mode]}"
            result, _ = paired(audit, key, directory / key, tag, label, reference[0])
            if mode == "focused":
                result["repeat"], _ = paired(audit, key + "-repeat", directory / key, tag,
                                             label + " · repeat", reference[1])
                check(inp["images"] == 4 and inp["correct"] == 2, "invalid focus sample")
            arms.append(dict(key=mode, label=LABELS[mode], images=inp["images"], correct=inp["correct"],
                             majority_errors=inp["majority_errors"], valid=True, issues=[],
                             summary=RULES[size, step][i], **draft, **result))
        rows.append(dict(run=run, step=step, arms=arms))
    for ext in (".usage.json", ".response"):
        check({p.name.removesuffix(ext) for p in directory.glob("*" + ext)} == issued, "unaccounted draft")
    arms, matched = summarize(rows)
    for i, arm in enumerate(arms):
        drafts = [r["arms"][i] for r in rows]
        arm["attempts"] = sum(a["attempts"] for a in drafts)
        arm["judges"] = []
        for group in zip(*(a["judges"] for a in drafts), strict=True):
            check(len({g["model"] for g in group}) == 1, "inconsistent judge")
            arm["judges"].append(dict(model=group[0]["model"], **{
                k: round(mean(g[k] for g in group), 7) for k in ("caught", "false_alarms")}))
    check(len(set(audit.hashes.values())) == len(audit.hashes) == 280, "duplicate content")
    scaled, extra = follow_up(directory / "scaled", reference)
    billed = audit.passes + audit.excluded + extra
    ids = Counter(p["id"] for p in billed)
    check(len(audit.passes) == 27 and max(ids.values()) == 1
          and ids == Counter(read(p)["run_id"] for p in directory.rglob("*.pass.json")),
          "missing or duplicate judging record")
    writers = sum(a["cost_usd"] for r in rows for a in r["arms"])
    writers += sum(a["cost_usd"] for a in scaled)
    judges = sum(p["cost_usd"] for p in billed)
    return dict(schema="rush.rule-study/1", area="Generative_AI", plan=design["plan"],
                summary=summary, detail=detail, writer=WRITER, matched=matched, arms=arms, rows=rows,
                scaled=scaled, scaled_usd=round(sum(a["cost_usd"] for a in scaled + extra), 7),
                controls=list(controls), control_changes=baseline_disagreement(reference, audit.truth)["changed"],
                passes=billed, cost_usd=round(writers + judges, 7),
                writer_usd=round(writers, 7), judges_usd=round(judges, 7))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--summary", default="")
    parser.add_argument("--detail", default="")
    args = parser.parse_args()
    print(json.dumps(build(args.directory, args.summary, args.detail), indent=2, allow_nan=False))
