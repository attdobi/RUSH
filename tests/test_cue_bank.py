"""The cue bank and the shortcut check (pipeline/experiment/cue_bank.py), and
the tree arm's ``--question-bank`` and ``--shortcut-check`` (Attila,
2026-12-20 16:31 UTC: "we need to get smarter about rule creation").

Nothing here calls a model.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from pipeline.experiment import cue_bank
from pipeline.tree import crank as tc
from pipeline.tree import drafter_quality, growth
from pipeline.tree.answers import FakeRouter, ImageRef, Question
from pipeline.tree.model import NO, YES, question_id
from tests.test_tree_crank import GOOD, MODELS, NOISE, _crank, _scripted_drafter, _world

SHAPE_Q = "Does the subject sit in a frame with equal margins on every side?"


# ---------------------------------------------------------------------------
# Shortcut check on a confounded set: every positive is square, half the
# negatives are wide (the Generative_AI sets: 249 of 250 AI images square,
# 171 of 250 real ones).


def _confounded(n: int = 20) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
    truth, meta = {}, {}
    for i in range(n):
        truth[f"p{i}"] = "gen_ai"
        meta[f"p{i}"] = {"shape": "square", "source": "s"}
        truth[f"n{i}"] = "not_gen_ai"
        meta[f"n{i}"] = {"shape": "square" if i % 2 else "wide", "source": "s"}
    return truth, meta


def _answers(truth, rule) -> dict[str, dict[str, str]]:
    return {i: {m: (YES if rule(i) else NO) for m in ("a", "b")} for i in truth}


def test_a_shape_cue_is_refused_and_a_real_cue_is_not() -> None:
    truth, meta = _confounded()
    shape = cue_bank.score_cue(_answers(truth, lambda i: meta[i]["shape"] == "square"),
                               truth, positive_class="gen_ai", meta=meta)
    assert shape["separation"] == 0.5
    assert shape["stratified_separation"] == 0.0     # among square images it says yes to all
    assert "shortcut" in cue_bank.shortcut_reason(shape)
    real = cue_bank.score_cue(_answers(truth, lambda i: truth[i] == "gen_ai"),
                              truth, positive_class="gen_ai", meta=meta)
    assert real["separation"] == real["stratified_separation"] == 1.0
    assert real["router_agreement"] == 1.0 and real["n_yes"] == 40
    assert cue_bank.shortcut_reason(real) is None
    # Without metadata nothing is refused, and a weak cue is never checked.
    assert cue_bank.shortcut_reason(cue_bank.score_cue(
        _answers(truth, lambda i: meta[i]["shape"] == "square"), truth,
        positive_class="gen_ai")) is None


def test_rank_puts_usable_cues_first_and_names_why_others_are_refused() -> None:
    truth, meta = _confounded()
    cues = {"q_real": "Are the hands deformed?", "q_shape": SHAPE_Q,
            "q_file": "Are the image's width and height equal?", "q_rare": "Is a cat shown?"}
    answers = {
        "q_real": _answers(truth, lambda i: truth[i] == "gen_ai"),
        "q_shape": _answers(truth, lambda i: meta[i]["shape"] == "square"),
        "q_file": _answers(truth, lambda i: meta[i]["shape"] == "square"),
        "q_rare": _answers(truth, lambda i: i == "p0"),
    }
    rows = cue_bank.rank_cues(cues, answers, truth, positive_class="gen_ai", meta=meta)
    assert [r["question_id"] for r in rows][0] == "q_real" and rows[0]["hit"]
    why = {r["question_id"]: r["refused"] for r in rows}
    assert why["q_real"] is None
    assert why["q_shape"].startswith("shortcut")
    # With image metadata the answers decide, not the wording.
    assert why["q_file"].startswith("shortcut")
    assert why["q_rare"].startswith("screen")
    assert cue_bank.summary(rows)["n_usable"] == 1
    no_meta = {r["question_id"]: r["refused"] for r in
               cue_bank.rank_cues(cues, answers, truth, positive_class="gen_ai")}
    assert "image file" in no_meta["q_file"] and no_meta["q_shape"] is None


def test_uncovered_images_are_the_ones_no_good_cue_reads_right() -> None:
    truth = {"p1": "gen_ai", "p2": "gen_ai", "n1": "not_gen_ai", "n2": "not_gen_ai"}
    answers = {"q": {"p1": {"a": YES}, "p2": {"a": NO}, "n1": {"a": NO}, "n2": {"a": YES}}}
    out = cue_bank.uncovered_images(answers, truth, {"q": 1.0}, positive_class="gen_ai")
    assert out == {"missed_positive": ["p2"], "missed_negative": ["n2"]}


def test_bank_files_in_every_format_load(tmp_path: Path) -> None:
    (tmp_path / "list.json").write_text(json.dumps(["Q1?", "Q2?", "Q1?"]))
    (tmp_path / "dict.json").write_text(json.dumps({"questions": ["Q3?"]}))
    (tmp_path / "tree.json").write_text(json.dumps({"nodes": [
        {"node_id": "r", "question": "Q4?"}, {"node_id": "r.y", "label": "gen_ai"}]}))
    (tmp_path / "lines.txt").write_text("# comment\nQ5?\n\nQ6?\n")
    cue_bank.write_bank(tmp_path / "bank.json", [
        {"question": "Q7?", "refused": None}, {"question": "Q8?", "refused": "screen: 1"}])
    assert cue_bank.load_question_bank(tmp_path / "list.json") == ["Q1?", "Q2?"]
    assert cue_bank.load_question_bank(tmp_path / "dict.json") == ["Q3?"]
    assert cue_bank.load_question_bank(tmp_path / "tree.json") == ["Q4?"]
    assert cue_bank.load_question_bank(tmp_path / "lines.txt") == ["Q5?", "Q6?"]
    assert cue_bank.load_question_bank(tmp_path / "bank.json") == ["Q7?"]


def test_shape_and_manifest_meta(tmp_path: Path) -> None:
    assert cue_bank.shape_of(512, 512) == "square" and cue_bank.shape_of(512, 510) == "square"
    assert cue_bank.shape_of(640, 480) == "wide" and cue_bank.shape_of(480, 640) == "tall"
    assert cue_bank.shape_of(None, 3) is None
    manifest = tmp_path / "m.jsonl"
    manifest.write_text("\n".join(json.dumps(r) for r in (
        {"sample_id": "a", "portable_width": 512, "portable_height": 512, "dataset": "x"},
        {"sample_id": "b", "width": 800, "height": 600},
        {"sample_id": "c", "dataset": "y"})))
    meta = cue_bank.load_manifest_meta(manifest, ids=["a", "b"])
    assert meta == {"a": {"shape": "square", "source": "x"}, "b": {"shape": "wide"}}


def test_the_real_data_set_carries_the_shape_shortcut() -> None:
    root = Path(__file__).resolve().parents[1]
    manifest = root / "data/images/genai-classification/manifests/combined_labels.portable.jsonl"
    plan_path = root / "data/split-plans/Generative_AI.seed42.fit100.gate200.val200.json"
    if not manifest.is_file() or not plan_path.is_file():
        pytest.skip("portable manifest or split plan not in this checkout")
    plan = json.loads(plan_path.read_text())
    ids = [*plan["fit_ids"], *plan["gate_ids"], *plan["validation_ids"]]
    meta = cue_bank.load_manifest_meta(manifest, ids)
    truth = {}
    for line in manifest.read_text().splitlines():
        row = json.loads(line)
        if row["sample_id"] in meta:
            truth[row["sample_id"]] = row["label"]
    table = cue_bank.shape_table(meta, truth)
    assert table["ai_generated"].get("square") == 249
    # 171 real images are exactly square, one more within the 2% tolerance.
    assert table["not_ai_generated"].get("square") == 172


# ---------------------------------------------------------------------------
# The file-cue guard ignores file terms named as exclusions.


def test_file_terms_inside_an_exclusion_do_not_count() -> None:
    seed = ("Do scene details exhibit conflicting shadows beyond what optical effects, "
            "conventional editing, compression, or intentional stylization explain?")
    text = ("Do visible text regions contain pseudo-letters inconsistent with blur, "
            "compression, or unfamiliar scripts?")
    assert drafter_quality.format_cue_reason(seed) is None
    assert drafter_quality.format_cue_reason(text) is None
    assert drafter_quality.format_cue_reason("Are the image's width and height equal?")
    assert drafter_quality.format_cue_reason("Is JPEG compression visible, rather than noise?")


# ---------------------------------------------------------------------------
# Chance test permutations


def test_permutations_grow_with_the_candidate_family() -> None:
    assert growth.permutations_for(200, alpha=0.05, n_candidates=3) == 200
    assert growth.permutations_for(200, alpha=0.05, n_candidates=5) == 200
    assert growth.permutations_for(200, alpha=0.05, n_candidates=8) == 319
    assert growth.permutations_for(200, alpha=0.05, n_candidates=30) == 1199
    assert growth.permutations_for(200, alpha=0.0, n_candidates=30) == 200
    # The floor 1/(N+1) is then at most half the Bonferroni level.
    for n in (6, 11, 30):
        n_perm = growth.permutations_for(200, alpha=0.05, n_candidates=n)
        assert 1 / (n_perm + 1) <= 0.05 / n / 2 + 1e-12


# ---------------------------------------------------------------------------
# The tree arm


def _shape_world():
    """The test world, with every gen_ai image square and half the others wide."""
    plan, truth, images = _world()
    meta = {}
    for n, image_id in enumerate(sorted(truth)):
        wide = truth[image_id] != "gen_ai" and n % 2 == 0
        meta[image_id] = {"shape": "wide" if wide else "square", "source": "s"}
    return plan, truth, images, meta


def _shape_oracle(truth, meta):
    good, shape = question_id(GOOD), question_id(SHAPE_Q)

    def _strategy(model_id: str, image: ImageRef, question: Question) -> str:
        if question.question_id == good:
            return YES if truth[image.image_id] == "gen_ai" else NO
        if question.question_id == shape:
            return YES if meta[image.image_id]["shape"] == "square" else NO
        digest = hashlib.sha256(f"{model_id}|{image.key}|{question.question_id}".encode()).digest()
        return YES if digest[0] % 2 else NO

    return _strategy


def _shape_crank(tmp_path: Path, name: str, *, drafter, **config) -> tc.TreeCrank:
    plan, truth, images, meta = _shape_world()
    routers = [FakeRouter(m, strategy=_shape_oracle(truth, meta)) for m in MODELS]
    crank = _crank(tmp_path / name, plan=plan, truth=truth, images=images, routers=routers,
                   drafter=drafter, **config)
    crank.image_meta = meta
    return crank


def test_shortcut_check_refuses_a_shape_question_in_the_tree_arm(tmp_path: Path) -> None:
    off = _shape_crank(tmp_path, "off", drafter=_scripted_drafter(SHAPE_Q), k_max=1,
                       batch_n=30).run()
    row_off = off["cycles"][1]["splits"][0]["candidates"][0]
    assert row_off["valid"], row_off.get("reject_reason")
    on = _shape_crank(tmp_path, "on", drafter=_scripted_drafter(SHAPE_Q), k_max=1,
                      batch_n=30, shortcut_check="on").run()
    row_on = on["cycles"][1]["splits"][0]["candidates"][0]
    assert not row_on["valid"] and row_on["reject_reason"].startswith("shortcut")
    assert row_on["quality"]["stratified_separation"] is not None
    assert on["cycles"][1]["splits"][0]["status"] == "no_valid_split"


def test_question_bank_is_tested_at_the_leaf_and_shown_to_the_drafter(tmp_path: Path) -> None:
    drafter = _scripted_drafter(NOISE)
    crank = _shape_crank(tmp_path, "bank", drafter=drafter, k_max=2, batch_n=30,
                         question_bank=(GOOD, SHAPE_Q), candidate_batching="per_image",
                         shortcut_check="on")
    state = crank.run()
    split = state["cycles"][1]["splits"][0]
    by_q = {row["question"]: row for row in split["candidates"]}
    assert by_q[GOOD]["from_bank"] and not by_q[NOISE]["from_bank"]
    assert split["chosen"]["question"] == GOOD          # the bank's cue wins the leaf
    assert by_q[SHAPE_Q]["reject_reason"].startswith("shortcut")
    bank_rows = {r["question"]: r for r in split["question_bank"]}
    assert bank_rows[GOOD]["refused"] is None and bank_rows[SHAPE_Q]["refused"]
    # The drafter saw the bank and its guidance.
    first = drafter.calls[0]
    assert drafter_quality.QUESTION_BANK_GUIDANCE in first[0]["content"]
    content = first[1]["content"]
    payload = json.loads(content if isinstance(content, str) else content[0]["text"])
    assert {r["question"] for r in payload["question_bank_at_this_leaf"]} == {GOOD, SHAPE_Q}
    # The run's ranked bank: GOOD usable on top, the shape cue refused.
    bank = json.loads((tmp_path / "bank" / "run" / "cue_bank.json").read_text())
    assert bank["cues"][0]["question"] == GOOD and bank["cues"][0]["refused"] is None
    refused = {c["question"]: c["refused"] for c in bank["cues"]}
    assert refused[SHAPE_Q].startswith("shortcut")
    assert state["cue_bank"]["n_cues"] >= 3
    assert cue_bank.load_question_bank(tmp_path / "bank" / "run" / "cue_bank.json")[0] == GOOD


def test_bank_answers_are_cached_across_cycles(tmp_path: Path) -> None:
    crank = _shape_crank(tmp_path, "cache", drafter=_scripted_drafter(NOISE), k_max=2,
                         question_bank=(SHAPE_Q,), candidate_batching="per_image",
                         min_gain=0.99)   # nothing is accepted: the root leaf is tried twice
    state = crank.run()
    rows = [json.loads(line) for line in
            (tmp_path / "cache" / "run" / "answers.jsonl").read_text().splitlines()]
    shape_rows = [r for r in rows if r["question_id"] == question_id(SHAPE_Q)]
    pairs = {(r["image_id"], r["model_id"]) for r in shape_rows}
    assert len(shape_rows) == len(pairs)                 # each (image, judge) asked once
    assert len(state["cycles"]) == 3


def test_bank_needs_per_image_batching() -> None:
    with pytest.raises(ValueError, match="per_image"):
        tc.TreeConfig(area="Generative_AI", models=list(MODELS), seed=1,
                      question_bank=(GOOD,)).validate()
