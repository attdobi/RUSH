"""Labeled pictures that come with a rule: in the policy, in every provider's request, in the runner. No paid calls."""
import json
import shutil
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import pytest

from pipeline import runner
from pipeline.draft_validation import sync_declared_edges, validate_candidate
from pipeline.experiment import rule_pool
from pipeline.experiment.rule_writer import RuleWriter
from pipeline.manifest import SampleRecord, load_policy_markdown
from pipeline.providers import kg_label
from pipeline.providers.kg_label import AFTER_EXAMPLES, BEFORE_EXAMPLES, BRIEF, LABEL_ONLY
from pipeline.providers.ontology import GENAI_ONTOLOGY, MNIST_ONTOLOGY, QUESTION_AREA
from pipeline.tree.question_pool import Kind, Sheet
from pipeline.web.handlers_runs import _judge_text
from tests.test_provider_image_batches import FLASH, HAIKU, LUNA, _blocks, _mock_client, _requests, _sent
from tests.test_rule_writer import SEEDS, reply

AREA = MNIST_ONTOLOGY.area
START = SEEDS / AREA / "v0.0"
SHOWN = [("8", "data/images/a.png"), ("9", "data/images/b.png")]


@pytest.fixture(autouse=True)
def _tokens(monkeypatch):
    monkeypatch.setattr(kg_label, "encoding", lambda: SimpleNamespace(encode_ordinary=str.split))


def _grown(folder, *rules):
    """The start policy with one rule for each list of example pictures."""
    graph = START
    for n, examples in enumerate(rules):
        files, _, _ = RuleWriter(AREA).place(json.loads(reply(favors="8")), base_dir=graph, examples=examples)
        assert validate_candidate(base_dir=graph, files=files, removed=[]) == []
        grown = shutil.copytree(graph, folder / str(n))
        for name, node in files.items():
            (grown / name).write_text(node)
        sync_declared_edges(base_dir=graph, out_dir=grown, files=files)
        graph = grown
    return graph


def test_a_rule_lists_its_pictures_and_only_their_labels_reach_a_writer(tmp_path):
    policy = load_policy_markdown(_grown(tmp_path / "p", SHOWN, [SHOWN[1], ("4", "data/images/c.png")], []))
    # An image that two rules share is shown once.
    assert kg_label.example_pictures(policy) == (*SHOWN, ("4", "data/images/c.png"))
    told = kg_label.name_examples_by_label(policy)
    assert "canonical_examples: [8, 9]\n" in told and "canonical_examples: [9, 4]\n" in told
    assert "data/images" not in told + kg_label.brief_prompt(policy, area=AREA)[1]
    plain = load_policy_markdown(START)
    assert kg_label.example_pictures(plain) == () and kg_label.name_examples_by_label(plain) == plain
    with pytest.raises(ValueError, match="one label and its file"):
        kg_label.example_pictures(load_policy_markdown(_grown(tmp_path / "q", SHOWN, [("4", SHOWN[0][1])])))


def test_the_site_shows_the_instructions_that_come_with_pictures(tmp_path):
    for graph, line in ((_grown(tmp_path, SHOWN), kg_label.ONLY_MARKED), (START, kg_label.NO_EXAMPLES)):
        text = _judge_text(load_policy_markdown(graph), AREA)
        assert [said for said in (kg_label.ONLY_MARKED, kg_label.NO_EXAMPLES) if said in text] == [line]


def _said(model, params):
    """The parts of a request in order: the words, or the word picture."""
    words = [part.get("text") or "picture" for part in _blocks(model, params)]
    # Google's request opens with the fixed instruction, unless that is the system text.
    joined = model.startswith("google/") and "system_instruction" not in params["config"]
    return [w.partition("\n\n")[2] or w for w in words] if joined else words


@pytest.mark.parametrize("model", ["anthropic/claude-fable-5-2-low", "anthropic/claude-opus-5-6-low",
                                   "openai/gpt-6.3-astra-low", "google/gemini-4-carbon-low", HAIKU, LUNA, FLASH,
                                   "anthropic/claude-haiku-5-5-none", "openai/gpt-6-luna-none"])
@pytest.mark.parametrize("ontology", [MNIST_ONTOLOGY, GENAI_ONTOLOGY], ids=["mnist", "genai"])
def test_a_single_image_gets_the_same_request_at_every_provider(tmp_path, model, ontology):
    """The baseline: the fixed instruction as the system text, one image, then the question, word for word."""
    policy = load_policy_markdown(SEEDS / ontology.area / "v0.0")
    first = runner.picture_first(1, BRIEF, ontology.area, model)
    (image,) = _requests(tmp_path, model, 1, ontology)
    client, send = _mock_client(model, {"items": [
        {"image_id": "img001", "label": ontology.l1_classes[0], "conf_score": .9, "reasoning": "A loop."}]})
    (vote,) = client.batch_label([replace(image, prompt_version=BRIEF, policy_markdown=policy, pictures_first=first)])
    assert (vote.label, vote.confidence, vote.justification) == (ontology.l1_classes[0], .9, "A loop.")
    params = send.call_args.kwargs
    system, question = kg_label.brief_prompt(policy, area=ontology.area)
    assert _said(model, params) == ["IMAGE 1 image_id=img001", "picture", question]
    assert {"anthropic": lambda: params["system"], "openai": lambda: params["messages"][0]["content"],
            "google": lambda: params["config"]["system_instruction"]}[model.partition("/")[0]]() == system
    if model.endswith("-none"):
        # Thinking is off wherever a model lets us. Claude thinks unless it is told not to.
        assert params.get("reasoning_effort", params.get("thinking")) in ("none", {"type": "disabled"})


@pytest.mark.parametrize("model", [LUNA, FLASH, HAIKU])
@pytest.mark.parametrize("last", [False, True], ids=["question first", "pictures first"])
@pytest.mark.parametrize("version", [BRIEF, LABEL_ONLY])
def test_every_provider_shows_the_examples_right_before_the_images(tmp_path, monkeypatch, model, last, version):
    monkeypatch.setenv("RUSH_ANTHROPIC_PROMPT_CACHE", "on")
    *requests, one, two = _requests(tmp_path, model, 4, MNIST_ONTOLOGY)
    examples = ("8", one.image_path), ("9", two.image_path)
    policy = load_policy_markdown(START)
    plain = [replace(r, prompt_version=version, policy_markdown=policy) for r in requests]
    asked = [replace(r, examples=examples, pictures_first=last) for r in plain]
    more = {} if version == LABEL_ONLY else {"conf_score": .9, "reasoning": "A loop."}
    client, send = _mock_client(model, {"items": [
        {"image_id": f"img{n:03d}", "label": str(n), **more} for n in (1, 2)]})
    assert [r.label for r in client.batch_label(asked)] == ["1", "2"]
    params = send.call_args.kwargs
    question = kg_label.brief_prompt(policy, area=AREA)[1]
    images = ["IMAGE 1 image_id=img001", "picture", "IMAGE 2 image_id=img002", "picture"]
    shown = [BEFORE_EXAMPLES, "EXAMPLE, correct label 8:", "picture", "EXAMPLE, correct label 9:", "picture",
             AFTER_EXAMPLES]
    assert _said(model, params) == [*shown, *images, question] if last else [question, *shown, *images]
    # The pictures are prepared like every other image, and their ids stay here.
    sent = json.dumps(params, default=str)
    assert _sent(one).to_base64() in sent and _sent(two).to_base64() in sent
    assert kg_label.ONLY_MARKED in sent and kg_label.NO_EXAMPLES not in sent and "private-source" not in sent
    # What stays the same from one request to the next is kept by the provider, the examples included.
    marked = [n for n, part in enumerate(_blocks(model, params))
              if "cache_control" in part or "prompt_cache_breakpoint" in part]
    assert marked == {LUNA: [6 - last], FLASH: [], HAIKU: [5 - last] if last else [0, 5]}[model]
    # Without examples the request is the usual one.
    client.batch_label([replace(r, pictures_first=last) for r in plain])
    params = send.call_args.kwargs
    assert _said(model, params) == [*images, question] if last else [question, *images]
    assert kg_label.NO_EXAMPLES in json.dumps(params, default=str)


@pytest.mark.parametrize("model", [LUNA, FLASH, HAIKU])
def test_a_study_can_put_the_rules_or_the_question_in_front_of_a_single_image(tmp_path, monkeypatch, model):
    policy = load_policy_markdown(_grown(tmp_path / "p", []))
    question, rules = kg_label.around_photos(kg_label.brief_prompt(policy, area=AREA)[1], AREA)
    image = ["IMAGE 1 image_id=img001", "picture"]
    client, send = _mock_client(model, {"items": [
        {"image_id": "img001", "label": "8", "conf_score": .9, "reasoning": "A loop."}]})
    (asked,) = _requests(tmp_path, model, 1, MNIST_ONTOLOGY)

    def marked():
        return [n for n, part in enumerate(_blocks(model, send.call_args.kwargs)) if "cache_control" in part]

    def sent(order, policy=policy, area=AREA):
        monkeypatch.setenv(kg_label.ORDER_VAR, order)
        first = runner.picture_first(1, BRIEF, area)
        client.batch_label([replace(asked, prompt_version=BRIEF, policy_markdown=policy, pictures_first=first)])
        return _said(model, send.call_args.kwargs)

    monkeypatch.setenv("RUSH_ANTHROPIC_PROMPT_CACHE", "on")
    assert rules.startswith("Rules\n- ") and sent("") == [*image, f"{question}\n\n{rules}"]
    # Claude keeps all that is the same in front of the picture: here only the caption, behind the system text.
    assert marked() == ([0] if model == HAIKU else [])
    assert sent(kg_label.RULES_FIRST) == [rules, *image, question]
    assert marked() == ([1] if model == HAIKU else [])
    assert sent(kg_label.QUESTION_FIRST) == [f"{question}\n\n{rules}", *image]
    assert marked() == ([0] if model == HAIKU else [])
    monkeypatch.setenv("RUSH_ANTHROPIC_PROMPT_CACHE", "off")
    sent("")
    assert marked() == []
    # The simple question stays what it was before the first rule.
    plain = load_policy_markdown(START)
    assert sent(kg_label.RULES_FIRST, plain) == sent("", plain) == [*image, question]
    with pytest.raises(ValueError, match="ONE_IMAGE_ORDER"):
        sent("image last")


def test_the_order_is_for_single_images_and_leaves_the_questions_of_a_tree_alone(monkeypatch):
    assert kg_label.order_on_record() == {} and runner.picture_first(1, BRIEF, AREA)
    monkeypatch.setenv(kg_label.ORDER_VAR, kg_label.QUESTION_FIRST)
    assert kg_label.order_on_record() == {"one_image_order": "question, rules, image"}
    assert not runner.picture_first(1, BRIEF, AREA) and not runner.picture_first(10, BRIEF, AREA)
    assert runner.picture_first(1, BRIEF, QUESTION_AREA) and kg_label.one_image_order(QUESTION_AREA) is None


def test_a_question_of_a_tree_names_the_correct_answer():
    assert kg_label.example_caption("yes", QUESTION_AREA) == "EXAMPLE, the correct answer is yes:"
    # The pictures of a second look are labeled digits. What they are is no answer to the question.
    assert kg_label.example_caption("4", QUESTION_AREA) == "EXAMPLE, an image of label 4:"


@pytest.mark.parametrize("change", [{"examples": (("8", None),)}, {"pictures_first": True}])
def test_requests_that_differ_in_their_examples_never_mix_and_older_prompts_take_none(tmp_path, change):
    requests = [replace(r, prompt_version=BRIEF) for r in _requests(tmp_path, HAIKU, 2, MNIST_ONTOLOGY)]
    client, send = _mock_client(HAIKU, {"items": []})
    with pytest.raises(ValueError):
        client.batch_label([requests[0], replace(requests[1], **change)])
    with pytest.raises(ValueError, match="no place for example pictures"):
        client.batch_label([replace(r, prompt_version="kg-label-v1", **change) for r in requests])
    send.assert_not_called()


def test_the_runner_sends_the_pictures_of_a_policy_with_every_request(tmp_path, monkeypatch):
    requests = _requests(tmp_path, HAIKU, 5, MNIST_ONTOLOGY)
    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)
    monkeypatch.setattr("pipeline.runner.LabelCache", lambda: pytest.fail("unexpected cache access"))
    shown = [("8", requests[3].image_path.name), ("9", requests[4].image_path.name)]
    samples = [SampleRecord(r.image_id, str(r.image_path), "dev_golden", "a", "1", "test", f"{i:064x}", "test")
               for i, r in enumerate(requests[:3])]
    seen = []

    class Reader:
        model_id = HAIKU
        spec = SimpleNamespace(model_id=HAIKU)

        def batch_label(self, asked):
            seen.append(asked)
            raise RuntimeError("the request is all that matters here")

        label = lambda self, request: self.batch_label([request])  # noqa: E731

    def read(folder, size, version=BRIEF):
        seen.clear()
        runner.run_labeling(models=[HAIKU], samples=samples, runs_root=tmp_path / "runs", area=AREA,
                            policy_graph_dir=folder, policy_graph_version=f"{AREA}.v0.1", batch_size=size,
                            prompt_version=version, client_factory=lambda _: Reader(), dry_run=False)
        return seen

    grown = _grown(tmp_path / "grown", shown)
    for size in (1, 3):
        asked = read(grown, size)
        assert {len(group) for group in asked} == {size}
        for group in asked:
            assert group[0].examples == tuple((label, tmp_path / name) for label, name in shown)
            # One image alone stands before the question. More of them come after it.
            assert group[0].pictures_first is (size == 1)
    assert {group[0].examples for group in read(START, 3)} == {()}
    with pytest.raises(ValueError, match="cannot show the example pictures"):
        read(grown, 3, "v0.1.0")
    requests[4].image_path.unlink()
    with pytest.raises(FileNotFoundError, match="1 example pictures of the policy are missing"):
        read(grown, 3)
    assert seen == []


KIND = Kind("9", "9", "8", tuple("abcdef"))
SHEET = Sheet(KIND, wrong=tuple("abcdef"), right_here=tuple("rstuvw"), right_elsewhere=("z",))
TRUTH = {**dict.fromkeys("abcdef", "8"), **dict.fromkeys("rstuvw", "9")}


def test_the_pictures_of_a_rule_show_both_labels_of_its_mistakes():
    shown, again, other = (rule_pool.pictures(SHEET, 2, TRUTH, seed=seed) for seed in "112")
    assert len(shown) == 4 and shown == again != other
    assert {label for label, i in shown if i in KIND.mistakes} == {"8"}
    assert {label for label, i in shown if i in SHEET.right_here} == {"9"}
    assert rule_pool.pictures(SHEET, 0, TRUTH, seed="1") == ()
    rule = rule_pool.by_example(SHEET, 3, 1, 2, TRUTH, seed="1")
    assert rule.name == "k3-e1" and rule.label == "8" and len(rule.examples) == 4
    assert sorted(rule.sheet["wrong_ids"] + rule.sheet["right_ids"]) == sorted(i for _, i in rule.examples)
    row = rule.record()
    assert row["by_example"] and row["examples"][0] == dict(zip(("label", "image_id"), rule.examples[0]))


def test_every_picture_has_its_own_true_label():
    """A writer that improves a rule sees the answers its rule turned wrong. They can have any label."""
    truth = {**TRUTH, "r": "4", "s": "2", "t": "7"}
    shown = rule_pool.pictures(replace(SHEET, right_here=("r", "s", "t")), 3, truth, seed="1")
    assert len(shown) == 6 and all(label == truth[i] for label, i in shown)


def test_a_set_shows_mistakes_of_several_kinds():
    kinds = [Kind(said, said, true, tuple(f"{true}{said}{n}" for n in range(many))) for said, true, many in (
        ("9", "8", 90), ("7", "2", 20), ("0", "6", 20), ("2", "8", 12), ("7", "8", 9), ("9", "4", 7), ("4", "9", 3),
        ("5", "3", 2))]
    drawn = [rule_pool.a_set(kinds, 2, n, 2, seed=f"s{n}") for n in range(40)]
    assert drawn[0] == rule_pool.a_set(kinds, 2, 0, 2, seed="s0") and drawn[0].name == "k2-e0"
    for rule in drawn:
        # Two mistakes of each kind, with their true label. Every answer counts for it.
        assert len({i for _, i in rule.examples}) == 12 and all(i.startswith(label) for label, i in rule.examples)
        assert len({i[:2] for _, i in rule.examples}) == rule_pool.KINDS_IN_A_SET and rule.label is None
        assert rule.sheet["wrong_ids"] == [i for _, i in rule.examples] and len(rule.doc["title"]) <= 80
    had = [sum(any(i.startswith(pair) for _, i in rule.examples) for rule in drawn) for pair in ("89", "35")]
    assert had[0] == 40 > 2 * had[1]
    assert (drawn[0].record()["label"], drawn[0].record()["true"]) == ("several", "several")
    assert len(rule_pool.a_set(kinds[-1:], 1, 1, 3, seed="1").examples) == 2


def test_a_set_is_as_large_with_two_labels():
    kinds = [Kind(said, said, true, tuple(f"{true}{n}" for n in range(many)))
             for said, true, many in (("not_gen_ai", "gen_ai", 90), ("gen_ai", "not_gen_ai", 20))]
    rule = rule_pool.a_set(kinds, 1, 1, 2, seed="1")
    assert Counter(label for label, _ in rule.examples) == {"gen_ai": 6, "not_gen_ai": 6}
    assert len({i for _, i in rule.examples}) == 12 and all(i.startswith(label) for label, i in rule.examples)


def test_all_that_a_set_changes_counts_when_it_is_tried_out():
    truth = dict(a="8", b="7", c="9", d="1", e="1")
    before = [dict(a="9", b="1", c="9", d="1", e="1")] * 2
    rule = rule_pool.a_set([Kind("9", "9", "8", ("a", "z"))], 1, 1, 2, seed="1")
    counted = rule_pool.tried_out(rule, before, dict(a="8", b="7", c="8", d="7", e="1"), truth)
    # Its own picture is left out.
    assert (counted["fixed_ids"], counted["broke_ids"], counted["net"]) == (["b"], ["c", "d"], -1)
    requests = [[f"i{n}"] for n in range(60)]
    truth = {i: "8" for (i,) in requests}
    lasting = {"i7", "i50"}
    assert [len(rule_pool.trial_images(rule, requests, lasting, truth, part=part)) for part in (3, 6)] == [20, 10]
    assert lasting < set(rule_pool.trial_images(rule, requests, lasting, truth, part=6))


def test_a_rule_by_example_shows_and_says_nothing(tmp_path):
    kinds = [KIND, Kind("7", "7", "2", tuple("ghi"))]
    graph = START
    for n, rule in enumerate((
            rule_pool.by_example(SHEET, 3, 1, 2, TRUTH, seed="1"), rule_pool.a_set(kinds, 4, 2, 2, seed="1"))):
        shown = [(label, f"data/images/{i}.png") for label, i in rule.examples]
        files, _, _ = RuleWriter(AREA).place(rule.doc, base_dir=graph, examples=shown)
        assert validate_candidate(base_dir=graph, files=files, removed=[]) == []
        grown = shutil.copytree(graph, tmp_path / str(n))
        for name, node in files.items():
            (grown / name).write_text(node)
        sync_declared_edges(base_dir=graph, out_dir=grown, files=files)
        graph = grown
    policy = load_policy_markdown(graph)
    # Two rules of the graph, and the prompt is the bare question. The pictures stand in front of the image.
    assert kg_label.learned_rules(policy, AREA) == [kg_label.BY_EXAMPLE] * 2
    assert kg_label.brief_prompt(policy, area=AREA)[1] == kg_label.MNIST_QUESTION
    # Four of the pair, then six and the only three of the set. A picture that both show is sent once.
    assert 9 <= len(kg_label.example_pictures(policy)) <= 13
    assert kg_label.task_with_rules("Q?", [kg_label.BY_EXAMPLE, "Say 8."]) == "Q?\n\nRules\n- Say 8."


def test_only_the_file_of_an_example_picture_may_carry_the_name_of_an_image():
    rule = rule_pool.by_example(SHEET, 1, 1, 2, TRUTH, seed="1")
    shown = [(label, f"data/images/dev_golden_{n}.jpg") for n, (label, _) in enumerate(rule.examples)]
    files, _, _ = RuleWriter(AREA).place(rule.doc, base_dir=START, examples=shown)
    assert validate_candidate(base_dir=START, files=files, removed=[]) == []
    (name, node), = files.items()
    for named in (node + "\nLike dev_golden_0 in the examples.\n", node.replace("  - 8 data/images/", "  - ", 1)):
        assert validate_candidate(base_dir=START, files={name: named}, removed=[]) == ["judge_metadata"]


def test_a_trial_leaves_out_the_pictures_that_the_rule_itself_shows():
    truth = dict(a="8", b="8", r="9", s="9")
    before = [dict(a="9", b="9", r="9", s="9")] * 2
    after = dict(a="8", b="8", r="8", s="8")
    rule = rule_pool.Rule(dict(summary="s", title="t", rule="r", favors="8"), KIND, 1, 1, {})
    counted = rule_pool.tried_out(rule, before, after, truth)
    assert (counted["fixed_ids"], counted["broke_ids"]) == (["a", "b"], ["r", "s"])
    counted = rule_pool.tried_out(replace(rule, examples=(("8", "a"), ("9", "r"))), before, after, truth)
    assert (counted["fixed_ids"], counted["broke_ids"]) == (["b"], ["s"])
