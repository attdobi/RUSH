"""The tree arm's drafter fixes (plan step G of
``docs/drafter-acceptance-review.md``): gate and tried-question feedback,
contrastive example pairs, one router call per image for a round's
candidates, and the yes-count / judge-agreement screen.

Every setting defaults to the behavior the tree arm had before, and the
first tests pin that. Nothing here calls a model.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from pipeline.tree import crank as tc
from pipeline.tree import drafter_quality, growth
from pipeline.tree.answers import FakeRouter, ImageRef, Question
from pipeline.tree.drafter import build_question_messages, drafter_system_prompt
from pipeline.tree.model import NO, YES, DecisionTree, question_id
from tests.test_tree_crank import (
    GOOD,
    MODELS,
    NOISE,
    _crank,
    _drafter_sequence,
    _oracle,
    _scripted_drafter,
    _weak_oracle,
    _world,
)

NEAR = "Do the shadows fall in more than one direction?"
RARE = "Is there a visible watermark in a corner?"
SPLIT_JUDGES = "Does the skin look waxy and uniform?"


def _payload(messages: list[dict[str, Any]]) -> dict[str, Any]:
    content = messages[1]["content"]
    return json.loads(content if isinstance(content, str) else content[0]["text"])


def _stump() -> DecisionTree:
    return DecisionTree.stump(area="Generative_AI", classes=("gen_ai", "not_gen_ai"),
                              label="gen_ai", version="t0")


def _message_args() -> dict[str, Any]:
    return dict(
        tree=_stump(), leaf_id="r", class_counts={"gen_ai": 3, "not_gen_ai": 2},
        examples=[{"image_id": "a", "truth": "gen_ai"}, {"image_id": "b", "truth": "not_gen_ai"}],
        max_candidates=3, k=1, tried_here=["Is the sky green?"],
    )


# ---------------------------------------------------------------------------
# build_question_messages


def test_messages_without_the_new_arguments_are_what_they_were() -> None:
    args = _message_args()
    base = build_question_messages(**args)
    explicit = build_question_messages(**args, gate_context=None, tried_questions=None,
                                       contrast_pairs=None)
    empty = build_question_messages(**args, gate_context={}, tried_questions=[],
                                    contrast_pairs=[])
    assert json.dumps(base) == json.dumps(explicit) == json.dumps(empty)
    assert base[0]["content"] == drafter_system_prompt(area="Generative_AI", max_candidates=3)
    payload = json.loads(base[1]["content"])
    assert list(payload) == [
        "task", "area", "classes", "tree_version", "cycle_k", "max_candidates", "leaf",
        "questions_already_in_tree", "examples", "questions_already_tried_at_this_leaf",
    ]
    assert payload["examples"] == [{"image_id": "a", "truth": "gen_ai"},
                                   {"image_id": "b", "truth": "not_gen_ai"}]
    assert base[1]["content"] == json.dumps(payload, indent=2)


def test_any_feedback_argument_adds_its_key_and_the_guidance() -> None:
    args = _message_args()
    plain = drafter_system_prompt(area="Generative_AI", max_candidates=3, feedback=True)
    # With feedback on, the hint list no longer suggests an image-file cue
    # the parser would refuse.
    assert "compression blocks" in drafter_system_prompt(area="Generative_AI", max_candidates=3)
    assert "compression blocks" not in plain
    for key, value in (
        ("gate_context", {"rule": "a rule", "current_fpr": 0.1}),
        ("tried_questions", [{"question": "Q?", "separation": 0.05}]),
        ("contrast_pairs", [{"pair": 1, "a": "a", "b": "b"}]),
    ):
        messages = build_question_messages(**args, **{key: value})
        assert messages[0]["content"] == (
            plain + "\n\n" + drafter_quality.DRAFTER_FEEDBACK_GUIDANCE)
        payload = _payload(messages)
        assert payload[key] == value
        assert {"gate_context", "tried_questions", "contrast_pairs"} & set(payload) == {key}
    paired = build_question_messages(**{
        **args, "examples": [{"image_id": "a", "truth": "gen_ai", "pair": 1},
                             {"image_id": "b", "truth": "not_gen_ai", "pair": 1}],
    }, contrast_pairs=[{"pair": 1, "a": "a", "b": "b"}])
    assert all(e["pair"] == 1 for e in _payload(paired)["examples"])


# ---------------------------------------------------------------------------
# Defaults reproduce the old run


def _run(tmp_path: Path, name: str, *, strategy=None, drafter=None, **config):
    plan, truth, images = _world()
    routers = [FakeRouter(m, strategy=(strategy or _oracle)(truth)) for m in MODELS]
    drafter = drafter or _scripted_drafter(NOISE, GOOD)
    crank = _crank(tmp_path / name, plan=plan, truth=truth, images=images, routers=routers,
                   drafter=drafter, **config)
    return crank, crank.run(), routers, drafter


def test_defaults_send_the_old_messages_and_make_the_old_calls(tmp_path: Path) -> None:
    crank, state, routers, drafter = _run(tmp_path, "default")
    explicit = _run(tmp_path, "explicit", drafter_feedback="off", examples_mode="random",
                    candidate_batching="per_question", screen_min_yes=0,
                    screen_min_agreement=0.0)
    assert json.dumps(drafter.calls) == json.dumps(explicit[3].calls)
    assert [r.n_calls for r in routers] == [r.n_calls for r in explicit[2]]
    assert state["ledger_total"]["router_calls"] == explicit[1]["ledger_total"]["router_calls"]

    # The first packet, rebuilt by hand from what the crank had, byte for byte.
    first = state["cycles"][1]["splits"][0]
    expected = build_question_messages(
        tree=crank.base_tree, leaf_id="r", class_counts=first["class_counts"],
        examples=[{"image_id": i, "truth": crank.truth[i]} for i in first["example_ids"]],
        max_candidates=2, k=1, provider="openai", tried_here=[],
    )
    assert json.dumps(drafter.calls[0]) == json.dumps(expected)
    assert drafter_quality.DRAFTER_FEEDBACK_GUIDANCE not in drafter.calls[0][0]["content"]
    for key in ("gate_context", "tried_questions", "contrast_pairs"):
        assert key not in _payload(drafter.calls[0])
    # per_question: every candidate call holds exactly one question.
    rows = [json.loads(line) for line in
            (tmp_path / "default" / "run" / "calls.jsonl").read_text().splitlines()]
    candidate_rows = [r for r in rows if r.get("phase") == "candidates"]
    assert candidate_rows and all(len(r["question_ids"]) == 1 for r in candidate_rows)
    # One call per candidate per (fit image, router): 2 questions, 10 images, 3 routers.
    assert len(candidate_rows) == 2 * 10 * 3
    assert "contrast_pairs" not in first


def test_every_candidate_gets_a_quality_row_and_the_run_a_hit_rate(tmp_path: Path) -> None:
    _crank_obj, state, _routers, _drafter = _run(tmp_path, "quality")
    rows = state["cycles"][1]["splits"][0]["candidates"]
    by_question = {row["question"]: row["quality"] for row in rows}
    assert by_question[GOOD]["separation"] == 1.0            # the oracle answers from the label
    assert abs(by_question[NOISE]["separation"]) < 1.0
    assert by_question[GOOD]["n_yes"] > 0 and "router_agreement" in by_question[GOOD]
    quality = state["drafter_quality"]
    assert quality["n_candidates"] == sum(
        len(split["candidates"]) for cycle in state["cycles"][1:] for split in cycle["splits"])
    assert quality["n_candidates"] >= 2 and quality["n_hits"] >= 1
    assert quality == json.loads(
        (tmp_path / "quality" / "run" / "experiment.json").read_text())["drafter_quality"]


# ---------------------------------------------------------------------------
# One call per image


def test_per_image_batching_makes_fewer_calls_with_the_same_answers(tmp_path: Path) -> None:
    # min_gain 0.99 rejects everything, so the cycle 1 near miss is carried
    # into cycle 2 and must ride in the same call as that cycle's new question.
    def _both(name: str, batching: str):
        return _run(tmp_path, name, strategy=_weak_oracle, k_max=2, min_gain=0.99,
                    drafter=_drafter_sequence((tc_near(), NOISE), (NOISE + " Really?",)),
                    candidate_batching=batching)

    one, one_state, one_routers, _ = _both("per_question", "per_question")
    many, many_state, many_routers, _ = _both("per_image", "per_image")

    calls_one = one_state["ledger_total"]["candidates"]
    calls_many = many_state["ledger_total"]["candidates"]
    assert calls_many["questions"] == calls_one["questions"]
    assert calls_many["calls"] < calls_one["calls"]
    # Cycle 1: 10 fit images x 3 routers, two questions in one call each.
    # Cycle 2: 20 images x 3 routers; the 10 old ones lack only the new
    # question, the 10 new ones lack the carried one too.
    assert calls_many["calls"] == 10 * 3 + 20 * 3
    assert calls_one["calls"] == 2 * 10 * 3 + (10 * 3 + 20 * 3)
    assert sum(r.n_calls for r in many_routers) < sum(r.n_calls for r in one_routers)

    def _answers(crank: tc.TreeCrank) -> dict[tuple[str, str, str], str]:
        rows = [json.loads(line) for line in
                (crank.out_dir / "answers.jsonl").read_text().splitlines()]
        return {(r["image_id"], r["question_id"], r["model_id"]): r["answer"] for r in rows}

    assert _answers(one) == _answers(many)

    def _strip(state: dict[str, Any]) -> list[Any]:
        return [[(row["question"], row["gain"], row["valid"], row["reject_reason"],
                  row["carried"], row["quality"]) for row in split["candidates"]]
                for cycle in state["cycles"][1:] for split in cycle["splits"]]

    assert _strip(one_state) == _strip(many_state)
    second = many_state["cycles"][2]["splits"][0]
    assert second["carried_questions"] == [tc_near()]
    rows = [json.loads(line) for line in (many.out_dir / "calls.jsonl").read_text().splitlines()]
    sizes = {len(r["question_ids"]) for r in rows if r.get("phase") == "candidates"}
    assert sizes == {1, 2}


def tc_near() -> str:
    from tests.test_tree_crank import NEAR as crank_near

    return crank_near


def test_ask_questions_skips_what_the_store_already_holds(tmp_path: Path) -> None:
    plan, truth, images = _world()
    routers = [FakeRouter(m, strategy=_oracle(truth)) for m in MODELS]
    crank = _crank(tmp_path, plan=plan, truth=truth, images=images, routers=routers)
    ids = sorted(plan["fit_ids"])[:4]
    pairs = [(i, m) for i in ids for m in MODELS]
    q_good, q_noise = (Question(question_id(q), q) for q in (GOOD, NOISE))
    crank._ask_question(q_good, pairs[:3], phase="candidates", k=1)
    before = sum(r.n_calls for r in routers)
    crank._ask_questions([q_good, q_noise, q_noise], pairs, phase="candidates", k=1)
    assert sum(r.n_calls for r in routers) - before == len(pairs)
    # 3 pairs lacked one question, the others two; a repeated question is asked once.
    assert sum(r.n_questions for r in routers) == 3 + 3 + (len(pairs) - 3) * 2
    crank._ask_questions([q_good, q_noise], pairs, phase="candidates", k=1)
    assert sum(r.n_calls for r in routers) - before == len(pairs)   # all cached now


# ---------------------------------------------------------------------------
# Contrastive pairs


def test_contrast_pairs_put_a_wrong_image_next_to_a_right_one(tmp_path: Path) -> None:
    crank, state, _routers, drafter = _run(tmp_path, "contrast", examples_mode="contrast",
                                           examples_per_class=3)
    first = state["cycles"][1]["splits"][0]
    pairs = first["contrast_pairs"]
    leaf_label = first["leaf_label"]
    assert pairs and len(pairs) <= 3                      # 3 per class x 2 classes = 6 images
    used = [i for pair in pairs for i in (pair["a"], pair["b"])]
    assert len(set(used)) == len(used) and set(used) <= set(plan_fit(crank))
    assert first["example_ids"] == used
    for pair in pairs:
        assert crank.truth[pair["a"]] != leaf_label        # the leaf labels it wrongly
        assert crank.truth[pair["b"]] == leaf_label        # and this one rightly
    payload = _payload(drafter.calls[0])
    assert payload["contrast_pairs"] == pairs
    assert [(e["image_id"], e["pair"]) for e in payload["examples"]] == [
        (i, pair["pair"]) for pair in pairs for i in (pair["a"], pair["b"])]
    assert all(e["truth"] == crank.truth[e["image_id"]] for e in payload["examples"])
    assert drafter_quality.DRAFTER_FEEDBACK_GUIDANCE in drafter.calls[0][0]["content"]

    # Seeded: the same run picks the same pairs.
    again = _run(tmp_path, "contrast-again", examples_mode="contrast", examples_per_class=3)
    assert again[1]["cycles"][1]["splits"][0]["contrast_pairs"] == pairs


def plan_fit(crank: tc.TreeCrank) -> list[str]:
    return crank.fit_pool


def test_contrast_falls_back_to_random_examples_at_a_leaf_with_no_pair(tmp_path: Path) -> None:
    plan, truth, images = _world()
    crank = _crank(tmp_path, plan=plan, truth=truth, images=images, examples_mode="contrast")
    ids = [i for i in sorted(plan["fit_ids"]) if truth[i] == "not_gen_ai"][:5]
    members = growth.make_samples(ids, MODELS, truth)
    # Every image at the leaf is labelled wrongly: nothing right to pair with.
    assert crank._contrast_examples(members, k=1, leaf_id="r", leaf_label="gen_ai") == ([], [])


def test_contrast_images_load_through_the_example_loader(tmp_path: Path) -> None:
    plan, truth, images = _world()
    loaded: list[str] = []

    def _loader(image_id: str) -> dict[str, Any]:
        loaded.append(image_id)
        return {"mime_type": "image/png", "b64": "AAAA"}

    drafter = _scripted_drafter(NOISE, GOOD)
    cfg = tc.TreeConfig(area=plan["area"], models=list(MODELS), seed=7, k_max=1, batch_n=10,
                        candidates=2, min_leaf=2, permutations=100, examples_mode="contrast",
                        drafter_context="text_and_images")
    crank = tc.TreeCrank(
        config=cfg, plan=plan, truth=truth, images=images, task=tc_task(),
        routers=[FakeRouter(m, strategy=_oracle(truth)) for m in MODELS],
        drafter_chat=drafter, out_dir=tmp_path / "run", image_loader=_loader,
        log=lambda _text: None,
    )
    state = crank.run()
    first = state["cycles"][1]["splits"][0]
    assert loaded == first["example_ids"]
    texts = [p["text"] for p in drafter.calls[0][1]["content"] if p.get("type") == "text"]
    assert any("(pair 1)" in text for text in texts)


def tc_task():
    from pipeline.scoring.tasks import GENAI_BINARY

    return GENAI_BINARY


# ---------------------------------------------------------------------------
# The screen


def _screen_world(truth: dict[str, str]):
    """GOOD and NOISE as in ``_oracle``; RARE is yes on very few images (all
    generated); SPLIT_JUDGES follows the label for m1 and m2 and is answered
    the other way round by m3, so the judges disagree on every image."""
    base = _oracle(truth)
    rare, split = question_id(RARE), question_id(SPLIT_JUDGES)

    def _strategy(model_id: str, image: ImageRef, question: Question) -> str:
        label_yes = truth[image.image_id] == "gen_ai"
        if question.question_id == rare:
            digest = hashlib.sha256(f"rare|{image.key}".encode()).digest()
            return YES if label_yes and digest[0] % 3 == 0 else NO
        if question.question_id == split:
            return YES if label_yes != (model_id == "m3") else NO
        return base(model_id, image, question)

    return _strategy


def test_the_screen_rejects_few_yes_and_low_agreement_candidates(tmp_path: Path) -> None:
    def _go(name: str, **config):
        return _run(tmp_path, name, strategy=_screen_world, k_max=1, candidates=3,
                    drafter=_scripted_drafter(RARE, SPLIT_JUDGES, GOOD), min_leaf=1,
                    chance_alpha=0.0, **config)[1]

    off = {row["question"]: row for row in _go("off")["cycles"][1]["splits"][0]["candidates"]}
    assert off[RARE]["quality"]["n_yes"] < 12 < off[GOOD]["quality"]["n_yes"]
    assert off[SPLIT_JUDGES]["quality"]["router_agreement"] == 0.0
    assert off[SPLIT_JUDGES]["valid"] and off[RARE]["valid"]   # nothing screens by default

    state = _go("on", screen_min_yes=12, screen_min_agreement=0.7)
    split = state["cycles"][1]["splits"][0]
    on = {row["question"]: row for row in split["candidates"]}
    assert not on[RARE]["valid"] and on[RARE]["reject_reason"].startswith("screen: ")
    assert "yes answer" in on[RARE]["reject_reason"]
    assert not on[SPLIT_JUDGES]["valid"] and "judges agree" in on[SPLIT_JUDGES]["reject_reason"]
    assert on[GOOD]["valid"] and split["chosen"]["question"] == GOOD
    # Screened candidates were tested: the measured numbers do not change.
    for question in (RARE, SPLIT_JUDGES, GOOD):
        assert on[question]["gain"] == off[question]["gain"]
        assert on[question]["quality"] == off[question]["quality"]

    only_bad = _run(tmp_path, "only-bad", strategy=_screen_world, k_max=1, candidates=2,
                    drafter=_scripted_drafter(RARE, SPLIT_JUDGES), min_leaf=1,
                    chance_alpha=0.0, screen_min_yes=12, screen_min_agreement=0.7)[1]
    attempt = only_bad["cycles"][1]["splits"][0]
    assert attempt["status"] == "no_valid_split" and only_bad["n_accepted"] == 0


# ---------------------------------------------------------------------------
# Feedback


def test_feedback_tells_the_drafter_the_gate_and_what_was_tried(tmp_path: Path) -> None:
    near = tc_near()
    drafter = _drafter_sequence((near, NOISE), (NOISE + " Really?",))
    crank, state, _routers, _ = _run(tmp_path, "feedback", strategy=_weak_oracle, k_max=2,
                                     min_gain=0.99, drafter=drafter, drafter_feedback="on")
    first, second = drafter.seen[0], drafter.seen[1]
    for messages in (first, second):
        assert messages[0]["content"].endswith(
            "\n\n" + drafter_quality.DRAFTER_FEEDBACK_GUIDANCE)
    first_payload, second_payload = _payload(first), _payload(second)

    gate = first_payload["gate_context"]
    assert gate["validation_images"] == len(crank.gate_ids) == 20
    assert gate["rule"].startswith("Hard rule this run")
    limits = gate["training_split"]
    assert limits["min_answers_per_branch"] == len(crank.config.models) * crank.config.min_leaf
    assert limits["min_gain"] == crank.config.min_gain
    assert limits["router_answers"] >= limits["unique_images"] > 0
    assert gate["recall_tolerance"] == crank.config.gate_recall_tol
    assert gate["fpr_tolerance"] == crank.config.gate_fpr_tol
    # The stump calls everything gen_ai: every positive caught, every negative flagged.
    assert gate["current_recall"] == 1.0 and gate["current_fpr"] == 1.0
    assert "tried_questions" not in first_payload          # nothing measured yet
    assert not set(crank.gate_ids) & set(json.dumps(first_payload).split('"'))

    tried = {row["question"]: row for row in second_payload["tried_questions"]}
    assert set(tried) == {near, NOISE}
    measured = {row["question"]: row["quality"]
                for row in state["cycles"][1]["splits"][0]["candidates"]}
    for question, row in tried.items():
        assert row["cycle_k"] == 1 and row["where"] == "r"
        assert row["separation"] == measured[question]["separation"] is not None
        assert row["n_yes"] == measured[question]["n_yes"]
        assert row["router_agreement"] == measured[question]["router_agreement"]
        assert row["outcome"].startswith("rejected: ")
    assert tried[near]["separation"] > abs(tried[NOISE]["separation"])
    assert state["drafter_quality"]["n_candidates"] == 4      # 2, then the carried one + 1


def test_feedback_records_kept_and_gate_rejected_outcomes(tmp_path: Path) -> None:
    crank, state, _routers, _ = _run(tmp_path, "kept", drafter_feedback="on")
    assert state["n_accepted"] == 1
    outcomes = {row["question"]: row["outcome"] for row in crank._tried_rows}
    assert outcomes[GOOD] == "kept"
    assert outcomes[NOISE] == "not chosen" or outcomes[NOISE].startswith("rejected: ")


def test_feedback_gives_no_rates_without_a_positive_class(tmp_path: Path) -> None:
    from pipeline.scoring.tasks import MNIST_MULTICLASS
    from pipeline.tree.drafter import fake_question_drafter

    classes = tuple(str(d) for d in range(10))
    plan, truth, images = _world(classes=classes, dev=8, locked=4, gate_n=20, fit_n=40,
                                 validation_n=20, area="MNIST_Digits")
    seen: list[list[dict[str, Any]]] = []
    fake = fake_question_drafter()

    def _chat(messages: list[dict[str, Any]], **kwargs: Any) -> str:
        seen.append(messages)
        return fake(messages, **kwargs)

    crank = _crank(tmp_path, plan=plan, truth=truth, images=images, task=MNIST_MULTICLASS,
                   routers=[FakeRouter(m) for m in MODELS], drafter=_chat, k_max=1,
                   batch_n=20, drafter_feedback="on")
    state = crank.run()
    assert state["status"] == "completed"
    gate = _payload(seen[0])["gate_context"]
    assert gate["current_recall"] is None and gate["current_fpr"] is None
    rows = state["cycles"][1]["splits"][0]["candidates"]
    # Separation is one digit against the rest, and names its digit.
    assert rows and all("separation_class" in row["quality"] for row in rows)
    assert all(row["quality"]["separation_class"] in classes for row in rows
               if row["quality"]["separation"] is not None)


# ---------------------------------------------------------------------------
# The estimate


def test_estimate_counts_one_candidate_call_per_image_and_round(tmp_path: Path) -> None:
    import importlib.util
    import sys

    path = Path(__file__).resolve().parents[1] / "scripts" / "run_tree_experiment.py"
    name = "run_tree_experiment_for_drafter_fixes"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    rte = importlib.util.module_from_spec(spec)
    sys.modules[name] = rte
    try:
        spec.loader.exec_module(rte)
        plan, _truth, _images = _world()

        def _estimate(**config):
            cfg = tc.TreeConfig(area="Generative_AI", models=list(MODELS), seed=7, k_max=2,
                                batch_n=15, candidates=3, refine_rounds=1, **config)
            return rte.estimate_run(cfg, plan, _stump())

        one, many = _estimate(), _estimate(candidate_batching="per_image")
    finally:
        sys.modules.pop(name, None)
    calls_one, calls_many = one["worst_case_router_calls"], many["worst_case_router_calls"]
    # per_question: 3 candidates x 2 rounds, plus the carried one from cycle 2 on.
    assert calls_one["candidates"] == 15 * 3 * 6 + 30 * 3 * 7
    # per_image: one call per (image, router) per drafter round.
    assert calls_many["candidates"] == 15 * 3 * 2 + 30 * 3 * 2
    for key in ("gate_baseline", "fit", "gate", "validation", "repeat"):
        assert calls_many[key] == calls_one[key]
    assert calls_many["total"] == sum(v for k, v in calls_many.items() if k != "total")
    assert "candidate_batching" in many["assumptions"]
    assert "candidate_batching" not in one["assumptions"]
    # Up to candidates + carry_over questions ride in one candidate call.
    assert "up to 4 questions" in many["assumptions"]["candidate_batching"]


def test_digits_feedback_guidance_talks_about_strokes_not_files():
    from pipeline.tree.drafter_quality import (
        DRAFTER_FEEDBACK_GUIDANCE, DRAFTER_FEEDBACK_GUIDANCE_DIGITS, feedback_guidance)

    assert feedback_guidance("MNIST_Digits") == DRAFTER_FEEDBACK_GUIDANCE_DIGITS
    assert feedback_guidance("Generative_AI") == DRAFTER_FEEDBACK_GUIDANCE
    assert "loops" in DRAFTER_FEEDBACK_GUIDANCE_DIGITS
    assert "averaged over the classes" in DRAFTER_FEEDBACK_GUIDANCE_DIGITS


def test_digits_gate_rule_text_has_no_trust_and_safety_sentence():
    from pipeline import experiment as exp

    text = exp.gate_rule_text("recall_fpr", rel_tol=0.0, abs_tol=0.0, epsilon=0.0,
                              min_items=1, area="MNIST_Digits")
    assert "trust and safety" not in text
    assert "ten digits" in text
