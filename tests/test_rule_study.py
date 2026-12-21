"""The published one-passage report must reconcile with its control pairs and ledger."""
from collections import Counter
import json
from pathlib import Path
from statistics import mean

import pytest

from scripts.build_rule_study import ARMS, RULES, SOURCES, summarize

ROOT = Path(__file__).resolve().parents[1]


def test_one_rule_totals_and_focused_repeats():
    raw = (ROOT / "web/rule-study.json").read_text()
    assert all(s not in raw for s in ("image_id", "sample_id", "train_ids", "repo_rel_path",
                                      "data:image/", "dev_golden_", "policy_markdown", "base64"))
    d = json.loads(raw)
    assert d["schema"] == "rush.rule-study/1" and d["area"] == "Generative_AI"
    assert d["plan"] == json.loads((ROOT / "web/anchor-study.json").read_text())["plan"]
    assert [(row["run"], row["step"]) for row in d["rows"]] == [(12 if n == 20 else 13, k) for n, k in SOURCES]
    arms, matched = summarize(d["rows"])
    assert d["matched"] == matched == 6
    assert len(d["controls"]) == 3
    assert len(d["arms"]) == 3
    assert len(d["control_changes"]) == 3
    reads = list(d["controls"])
    for i, arm in enumerate(d["arms"]):
        assert arms[i].items() <= arm.items()
        cases = [r["arms"][i] for r in d["rows"]]
        assert arm["attempts"] == sum(a["attempts"] for a in cases) == 7
        for j, judge in enumerate(arm["judges"]):
            for k in ("caught", "false_alarms"):
                assert judge[k] == pytest.approx(mean(a["judges"][j][k] for a in cases))
        for source, a in zip(SOURCES, cases, strict=True):
            assert a["key"] == ARMS[i] and a["summary"] == RULES[source][i]
            assert ("repeat" in a) == (a["key"] == "focused")
            if a["key"] == "focused":
                assert a["images"] == 4 and a["correct"] == 2
            for ref, row in zip(d["controls"], [a, a.get("repeat")]):
                if row is None:
                    continue
                assert row["fixed"] - row["newly_wrong"] == (row["caught"] - ref["caught"]
                                                        + ref["false_alarms"] - row["false_alarms"])
                reads.append(row)
    assert len(reads) == 27
    assert len(d["scaled"]) == 2
    for i, row in enumerate(d["scaled"], 1):
        assert (row["run"], row["step"], row["images"], row["correct"]) == (13, i, 8, 2)
        reads.extend([row, row["repeat"]])
    assert len(reads) == 31
    assert all(len(r["judges"]) == 3 and all(j["unanswered"] == 0 for j in r["judges"]) for r in reads)
    assert len(set(r["validation_run"] for r in reads)) == 31
    assert Counter(r["validation_run"] for r in reads) == Counter(p["id"] for p in d["passes"] if p["completed"] == 600)
    assert d["judges_usd"] == pytest.approx(sum(p["cost_usd"] for p in d["passes"]))
    main_writing = sum(a["cost_usd"] for r in d["rows"] for a in r["arms"])
    assert d["writer_usd"] == pytest.approx(main_writing + sum(a["cost_usd"] for a in d["scaled"]))
    assert d["cost_usd"] == pytest.approx(d["writer_usd"] + d["judges_usd"])
