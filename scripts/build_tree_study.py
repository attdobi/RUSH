"""Audit the GenAI cold trees and the two first-split trials from private records.

python -m scripts.build_tree_study <study-directory>
The directory contains genai80.json and scores-{luna,gemini}/. The experiment
IDs below refer to data/tree-experiments. No benchmark calls or image reads.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path

from pipeline.experiment import sign_test_p
from pipeline.experiment.split_plan import load_split_plan
from pipeline.tree.model import DecisionTree
from pipeline.web import study
from scripts.build_decisions_audit import APIS, GEN, NEG, POS, check, index, lines, read
from scripts.tree_examples import packets, question

FINGERPRINT = "90e44963b5f71024ed9ab88b3cd5a2fa1223fe8925c582ea50ff7d5968ffb899"
IDS = {
    "luna": ("texp-20261222T040215-21aa16", "texp-20261222T040239-109fee", "texp-20261222T040451-0c8ad9",
             "texp-20261222T040542-a38309", "texp-20261222T040635-b00666",
             "texp-20261222T040742-fc73e0", "texp-20261222T040757-f57396"),
    "gemini": ("texp-20261222T040215-e07720", "texp-20261222T040239-eeddc3", "texp-20261222T040451-d6692a",
               "texp-20261222T040542-be52b6", "texp-20261222T040635-ee70c7"),
}
# Pin the reviewed candidate wording in order. No draft rationales or image IDs.
REVIEWED = {
    "luna": ("37a59763017fcfc92ad08e8a", "9fac3993950c7b1b00cfa57d", "8544f4ec8280d732e028236a"),
    "gemini": ("22e35f08948d85189cd8b224", "90b01ce80b975bd9b2edaab5", "708d0215e8776a66436be077"),
}


def rates(truth, pred, cost=None, wall=None):
    check(truth.keys() == pred.keys() and set(truth.values()) == {POS, NEG}
          and set(pred.values()) <= {POS, NEG}, "Incomplete predictions")
    def flagged(label):
        return sum(pred[i] == POS for i, y in truth.items() if y == label) / list(truth.values()).count(label)
    return dict(correct=sum(truth[i] == p for i, p in pred.items()), recall=flagged(POS), fpr=flagged(NEG),
                unanswered=0, cost_usd=cost, wall_s=wall)


def response(answer, p):
    check(type(p) in (int, float) and 0 <= p <= 1 and answer == ("yes" if p >= .5 else "no"),
          "Missing or inconsistent binary decision")


def price(rows):
    values = [r["cost_usd"] for r in rows]
    check(all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in values), "Unpriced call")
    return round(math.fsum(values), 10)


def summary_step(cycle, fit, gate):
    a, = cycle["splits"]
    check(set(a["example_ids"]) <= fit and len(a["example_ids"]) == len(set(a["example_ids"])),
          "Invalid training packet")
    def reason(q):
        raw = q.get("reject_reason") or ""
        if not raw:
            return None
        if "chance guard" in raw:
            return "Did not pass the training chance test"
        if "both children" in raw:
            return "Both branches predict the same label"
        if q.get("extra", {}).get("shortcut"):
            return "Possible image shape or source shortcut"
        return "Did not clear the training checks"
    candidates = [dict(question=q["question"], gini=q["gain"], reason=reason(q),
                       carried=q["carried"], yes=q["n_yes"], no=q["n_no"], missing=q["n_unknown"],
                       training_p=q["p_value"], alpha=q["alpha"]) for q in a["candidates"]]
    item = dict(k=cycle["k"], seen=cycle["n_fit_seen"], leaf=a["leaf_id"], examples=len(a["example_ids"]),
                status=a["status"], chosen=None, candidates=candidates, before=None, after=None,
                fixed=None, lost=None, p=None, cost_usd=cycle["cost_usd"],
                reason="No question passed all training checks.")
    if "gate" not in a:
        check(a["status"] != "accepted" and not any(q["valid"] for q in a["candidates"]),
              "Gate result is missing")
        return item
    g = a["gate"]
    flips = g["comparison"]["flips"]
    fixed, lost = flips["good"], flips["bad"]
    p = sign_test_p(fixed, lost)
    check(a["leaf_id"] == "r" and g["rule"]["phase"] == "binary_stump_bootstrap"
          and g["rule"]["complete"] and g["rule"]["both_classes"]
          and g["comparison"]["n_before"] == g["comparison"]["n_after"] == len(gate)
          and g["rule"]["pass"] == (a["status"] == "accepted") == (fixed > lost and p <= .1)
          and set(flips["good_ids"]) <= gate and set(flips["bad_ids"]) <= gate
          and len(set(flips["good_ids"]) | set(flips["bad_ids"])) == fixed + lost
          and a["chosen"]["question"] in [q["question"] for q in a["candidates"] if q["valid"]],
          "Inconsistent first split")
    check(g["recall_before"] == g["fpr_before"] == 1
          and g["recall_after"] == (100 - lost)/100 and g["fpr_after"] == (100 - fixed)/100,
          "Rechecked rates disagree with changed decisions")
    item.update(chosen=a["chosen"]["question"], fixed=fixed, lost=lost, p=round(p, 6),
                before=dict(correct=100, recall=1, fpr=1, unanswered=0),
                after=dict(correct=100 + fixed - lost, recall=g["recall_after"], fpr=g["fpr_after"], unanswered=0),
                reason=("Beat the constant prediction in the paired test. Later splits must protect both rates."
                        if a["status"] == "accepted" else "Did not beat the constant prediction in the paired test."))
    return item


def published_nodes(tree):
    """Publish only the actual topology, question and leaf prediction, including one-step trials."""
    return [dict(id=i, label=v.label if v.is_leaf else None, question=v.question) for i,v in tree.nodes.items()]


class Audit:
    def __init__(self, home, data):
        self.home, self.data = home, data
        plan = load_split_plan(home / "genai80.json")
        check(plan["fingerprint"] == FINGERPRINT and plan["development_only"] and plan["area"] == GEN
              and plan["seed"] == 42, "Wrong development plan")
        manifest = study.GENAI_PORTABLE_MANIFEST
        check(sha256(manifest.read_bytes()).hexdigest() == study.MANIFEST_HASH, "Manifest changed")
        ids = set(plan["fit_ids"] + plan["gate_ids"])
        by_id = {r["sample_id"]: r for r in lines(manifest) if r["sample_id"] in ids}
        check(len(by_id) == len({r["source_sha256"] for r in by_id.values()}) == 280
              and all(r["split"] == "dev_golden" for r in by_id.values()), "Wrong image roles")
        self.hashes = {i: r["sha256"] for i, r in by_id.items()}
        classes = {"ai_generated": POS, "not_ai_generated": NEG}
        self.fit, self.gate = [{i: classes[by_id[i]["label"]] for i in plan[k + "_ids"]} for k in ("fit", "gate")]
        check(Counter(self.fit.values()) == {POS: 40, NEG: 40} and Counter(self.gate.values()) == {POS: 100, NEG: 100},
              "Wrong class balance")
        self.total = 0.0

    def experiment(self, rid, steps):
        folder = self.data / rid
        s = read(folder / "experiment.json")
        cfg = s["config"]
        check(s["status"] == "completed" and not s["dry_run"] and s["experiment_id"] == rid
              and s["area"] == GEN and s["judge_models"] == [self.model]
              and s["split_plan"]["fingerprint"] == FINGERPRINT and not s["benchmark"]
              and not cfg["validation_final"] and cfg["k_max"] == steps and len(s["cycles"]) == steps+1
              and set(s["splits"]["test_ids"]) == self.gate.keys()
              and s["ledger_total"]["unpriced_calls"] == s["ledger_total"]["errors"] == 0, "Unexpected run")
        calls = lines(folder / "calls.jsonl") if (folder / "calls.jsonl").exists() else []
        check(math.isclose(price(calls), s["cost_usd_total"], abs_tol=1e-7), "Tree ledger mismatch")
        self.total += price(calls)
        router = [r for r in calls if r["role"] == "router"]
        for r in router:
            pool = self.gate if r["phase"] == "gate" else self.fit
            check(r["source"] == "live" and r["model_id"] == self.model and not r["error"]
                  and r["image_id"] in pool and self.hashes[r["image_id"]] == r["image_key"],
                  "Router input mismatch")
        tree = DecisionTree.load(folder / "tree.final.json")
        check(tree.fingerprint() == s["current_tree"]["fingerprint"], "Changed tree")
        return s, tree, router

    def replay(self, rid, expected=None):
        s, tree, calls = self.experiment(rid, 0)
        check(s["config"]["ask_scope"] == "tree" and tree.n_questions <= 1, "Unexpected readout")
        if expected is None:
            check(tree.questions() == {question().question_id: question().text} and tree.node("r.y").label == POS
                  and tree.node("r.n").label == NEG, "Wrong direct question")
        else:
            check(tree.fingerprint() == expected.fingerprint(), "Readout differs from retained tree")
        folder = self.data / rid
        trace = index(lines(folder / "traces" / f"gate-{tree.version}.jsonl"), self.gate, truth=True)
        answers = {}
        if tree.n_questions:
            by_id = index(calls, self.gate)
            answers = index(lines(folder / "answers.jsonl"), self.gate)
            for i, row in answers.items():
                call = by_id[i]
                check(call["phase"] == "gate" and call["question_ids"] == [row["question_id"]]
                      and row["question_id"] in tree.questions() and row["call_id"] == call["call_id"]
                      and not row["error"] and not call["question_errors"], "Question error")
                response(row["answer"], row["probability"])
        else:
            check(not calls, "A constant tree cannot make a call")
        pred = {}
        for i, t in trace.items():
            mapping = {answers[i]["question_id"]: answers[i]["answer"]} if answers else {}
            pred[i] = tree.decide(mapping).label
            check(t["tree_fingerprint"] == tree.fingerprint() and t["model_id"] == self.model
                  and not t["n_defaulted"] and t["label"] == pred[i], "Wrong prediction")
        return rates(self.gate, pred, price(calls), s["cycles"][0]["wall_s"]), pred

    def training(self, rid, steps, pin, packet=None):
        s, tree, calls = self.experiment(rid, steps)
        cfg = s["config"]
        check(cfg["binary_stump_bootstrap"] and cfg["gate_shape"] == "shared"
              and cfg["gate_flip_alpha"] == .1 and cfg["chance_alpha"] == .05
              and cfg["gate_reask"] == 2 and cfg["shortcut_check"] == "on"
              and cfg["batch_n"]*steps == 80 and cfg["criterion"] == "gini"
              and cfg["gate_mode"] == "metric" and cfg["leaf_priority"] == "impurity"
              and cfg["drafter_context"] == "text_and_images" and s["base_tree"]["n_leaves"] == 1,
              "Growth settings changed")
        cycles = s["cycles"][1:]
        questions = [q["question"] for c in cycles for a in c["splits"] for q in a["candidates"]]
        check(sha256(json.dumps(questions).encode()).hexdigest()[:24] == pin, "Unreviewed questions")
        if packet is not None:
            check(cycles[0]["splits"][0]["example_ids"] == packet, "Unexpected example selection")
        chosen = {a["chosen"]["question_id"] for c in cycles for a in c["splits"] if "chosen" in a}
        errors = [(key, err) for r in calls for key, err in r["question_errors"].items()]
        check(all(k not in chosen and e == "refusal" for k, e in errors)
              and len(errors) == s["ledger_total"]["question_errors"], "Unresolved router errors")
        seen, output = set(), []
        for cycle in cycles:
            seen.update(cycle["train_ids"])
            check(len(seen) == cycle["n_fit_seen"] == cycle["k"]*cfg["batch_n"], "Repeated training")
            output.append(summary_step(cycle, seen, self.gate.keys()))
        check(seen == self.fit.keys() and set(tree.questions().values()) ==
              {v["chosen"] for v in output if v["status"] == "accepted"}, "Wrong resulting tree")
        return tree, output, dict(experiment_id=rid, cost_usd=s["cost_usd_total"],
                                  writer_usd=s["ledger_total"]["drafter"]["cost_usd"],
                                  companion_refusals=len(errors))

    def report(self, name, model):
        self.model = model
        direct_id, growth_id, final_id, *trials = IDS[name]
        direct, a = self.replay(direct_id)
        tree, steps, info = self.training(growth_id, 4, REVIEWED[name][0])
        final, b = self.replay(final_id, tree)
        nodes = published_nodes(tree)
        fixed = sum(a[i] != y == b[i] for i,y in self.gate.items())
        lost = sum(a[i] == y != b[i] for i,y in self.gate.items())
        scan = self.home / ("scores-" + name)
        rows = index(lines(scan / "calls.jsonl"), self.fit)
        scores = {}
        q = question().question_id
        for i, r in rows.items():
            check(r["source"] == "live" and r["model_id"] == model and r["image_key"] == self.hashes[i]
                  and not r["question_errors"] and not r["error"] and r["question_ids"] == [q],
                  "Bad training scan")
            scores[i] = r["probabilities"][q]
            response(r["answers"][q], scores[i])
        scan_price = price(rows.values())
        self.total += scan_price
        arms = []
        for j, (method, selected) in enumerate(packets(self.fit, scores).items()):
            check(read(scan / f"{method}.json") == selected, "Wrong packet")
            sub, trial, details = self.training(trials[j], 1, REVIEWED[name][j+1], selected)
            if sub.n_questions:
                details["final_id"] = trials[j+2]
                details["final"], _ = self.replay(trials[j+2], sub)
            arms.append(dict(method=method, step=trial[0], nodes=published_nodes(sub), n=len(selected),
                             mean_confidence=round(math.fsum(max(scores[i],1-scores[i]) for i in selected)/len(selected),6),
                             errors=sum((scores[i] >= .5) != (self.fit[i] == POS) for i in selected), **details))
        return dict(model=model, direct_id=direct_id, final_id=final_id, direct_question=question().text,
                    direct=direct, final=final, fixed=fixed, lost=lost, nodes=nodes, steps=steps,
                    sampling=dict(scan_cost_usd=scan_price, scan_n=len(rows), arms=arms), **info)


def build(home, data):
    audit = Audit(home, data)
    runs = [audit.report(key, model) for key,model in zip(IDS, APIS, strict=True)]
    return dict(schema="rush.tree-study/1", studies=[dict(area=GEN, train_n=80, n=200, batch=20,
                fingerprint=FINGERPRINT, runs=runs, cost_usd=round(audit.total,10))])


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("home", type=Path)
    args.add_argument("--data", type=Path, default=Path("data/tree-experiments"))
    options = args.parse_args()
    print(json.dumps(build(options.home, options.data), indent=2, allow_nan=False))
