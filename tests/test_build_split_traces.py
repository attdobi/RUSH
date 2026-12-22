"""Private training-only trace tests with synthetic image keys and scores."""
import json

import pytest

from scripts import build_split_traces as traces

MODEL = traces.APIS[0]
POS, NEG = traces.POS, traces.NEG


def write_rows(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_scan_balances_packets_and_keeps_confident_mistakes(tmp_path):
    truth = {str(i): POS if i < 10 else NEG for i in range(20)}
    scores = {i: (int(i) % 10) / 10 for i in truth}
    q = traces.question().question_id
    images = {i: {"sha256": i} for i in truth}
    calls = [dict(image_id=i, image_key=i, model_id=MODEL, source="live", question_errors={},
                  error=None, question_ids=[q], probabilities={q: p}, answers={q: "yes" if p >= .5 else "no"})
             for i, p in scores.items()]
    write_rows(tmp_path / "calls.jsonl", reversed(calls))
    packets = traces.packets(truth, scores)
    for method, selected in packets.items():
        (tmp_path / f"{method}.json").write_text(json.dumps(selected))
    votes, selected = traces.scan_votes(tmp_path, MODEL, truth, images)
    assert selected == packets
    assert votes["0"]["confidence"] == 1 and votes["0"]["label"] == NEG
    assert "uncertain" not in votes["0"]["sampled"]
    assert votes["5"]["confidence"] == .5 and votes["5"]["label"] == POS
    assert "uncertain" in votes["5"]["sampled"]
    (tmp_path / "uncertain.json").write_text("[]")
    with pytest.raises(ValueError, match="packet"):
        traces.scan_votes(tmp_path, MODEL, truth, images)


def split(tmp_path, fault=None):
    # Deliberately reverse yes/no polarity to ensure we read the chosen branch label.
    truth = {"a": NEG, "b": POS}
    images = {i: {"sha256": i} for i in truth}
    text = "Is a second outline visible?"
    q = traces.question_id(text)
    chosen = dict(question_id=q, question=text, valid=True, yes_label=NEG, no_label=POS,
                  counts_yes={NEG: 1}, counts_no={POS: 1})
    calls = [dict(phase="candidates", role="router", image_id=i, model_id=MODEL, image_key=i, error=None,
                  question_ids=[q], question_errors={}, source="live", call_id=i) for i in truth]
    answers = [dict(c, question_id=q, answer=a, probability=p)
               for c, a, p in zip(calls, ("yes", "no"), (.8, .25))]
    if fault:
        answers[0].update(fault)
    # Gate answers and companion questions never participate in the training comparisons.
    write_rows(tmp_path / "calls.jsonl", calls + [dict(calls[0], phase="gate")])
    write_rows(tmp_path / "answers.jsonl", answers + [dict(answers[0], phase="gate", probability=None),
                                                     dict(answers[0], question_id="other", probability=None)])
    return traces.selected_votes(tmp_path, MODEL, chosen, truth, images)


def test_branch_labels_come_from_training(tmp_path):
    votes = split(tmp_path)
    assert votes == {"a": dict(model=MODEL, label=NEG, confidence=.8, reason="Yes branch"),
                     "b": dict(model=MODEL, label=POS, confidence=.75, reason="No branch")}


@pytest.mark.parametrize("fault", [dict(image_id="outside"), dict(call_id="other"), dict(image_key="other"),
                                   dict(probability=None), dict(answer="no"), dict(error="refusal")])
def test_missing_mismatched_or_unanswered_vote_is_fatal(tmp_path, fault):
    with pytest.raises(ValueError):
        split(tmp_path, fault)
