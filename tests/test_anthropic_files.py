"""Photos that are uploaded once: what a request holds, what it costs, and what is uploaded."""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from pipeline import runner
from pipeline.experiment.rule_writer import RuleWriter
from pipeline.manifest import load_policy_markdown
from pipeline.providers import anthropic_files as files
from pipeline.providers import kg_label
from pipeline.providers.anthropic_client import FIVE_MINUTES
from pipeline.providers.base import LabelRequest
from pipeline.providers.pricing import compute_call_cost
from pipeline.providers.registry import build_client
from scripts import upload_photos

HAIKU = "anthropic/claude-haiku-5-5-low"
REPO = Path(__file__).resolve().parents[1]
RULE = "Favor gen_ai when the same small pattern repeats without any change."


@pytest.fixture
def photos(tmp_path, monkeypatch):
    """Three photos and an index that knows the first two. Returns requests and the sent parameters."""
    paths = []
    for n in range(3):
        paths.append(tmp_path / f"real-{n}.png")
        Image.effect_noise((300, 240), 40 + n).convert("RGB").save(paths[-1])
    index = tmp_path / "uploads/anthropic.json"
    shape = dict(max_size=(1024, 1024), jpeg_quality=85)
    uploads = files.Uploads(index)
    uploads.prepared_as = files.settings(**shape)
    for n, path in enumerate(paths[:2]):
        image = upload_photos.prepare_image_bytes(path.read_bytes(), **shape)
        uploads.files[files.fingerprint(path.read_bytes())] = dict(
            file_id=f"file_{n}", expires_at=time.time() + 9999, sha256=image.sha256, width=image.width,
            height=image.height, byte_size=image.byte_size)
    uploads.save()
    files._read.cache_clear()
    monkeypatch.setattr(kg_label, "encoding", lambda: SimpleNamespace(encode_ordinary=str.split))
    send = Mock(return_value=SimpleNamespace(
        content=[SimpleNamespace(type="text", text=json.dumps({"items": [
            dict(image_id=f"img{n + 1:03d}", label=label, conf_score=.9, reasoning="an even light on both sides")
            for n, label in enumerate(("gen_ai", "not_gen_ai", "gen_ai"))]}))],
        stop_reason="end_turn", model_dump=lambda: {},
        usage=SimpleNamespace(input_tokens=90, output_tokens=60, cache_read_input_tokens=0,
                              cache_creation_input_tokens=3000)))
    client = build_client(HAIKU, client=SimpleNamespace(messages=SimpleNamespace(create=send)))

    def ask(policy, area="Generative_AI", on=True, examples=(), pictures_first=False):
        if on:
            monkeypatch.setenv(files.FILES_VAR, str(index))
        else:
            monkeypatch.delenv(files.FILES_VAR, raising=False)
        got = client.batch_label([LabelRequest(
            image_path=path, image_id=path.stem, area=area, policy_markdown=policy, policy_graph_version="v",
            prompt_version=kg_label.BRIEF, model_id=HAIKU, examples=examples, pictures_first=pictures_first)
            for path in paths])
        return got, send.call_args.kwargs["messages"][0]["content"]

    return SimpleNamespace(ask=ask, index=index, paths=paths)


def _policy(tmp_path, rule=None):
    folder = shutil.copytree(REPO / "policy-graph/Generative_AI/v0.0", tmp_path / f"policy-{bool(rule)}")
    if rule:
        reply = json.dumps(dict(summary="One pattern.", title="Repeats", rule=rule, favors="gen_ai"))
        for name, text in RuleWriter("Generative_AI").parse(reply, base_dir=folder)[0].items():
            (folder / name).write_text(text)
    return load_policy_markdown(folder)


def _kinds(blocks):
    return [b["source"]["type"] if b["type"] == "image" else b["text"] for b in blocks]


def test_the_rules_come_after_the_photos_and_the_question_before_them(photos, tmp_path):
    got, blocks = photos.ask(_policy(tmp_path, RULE))
    question = kg_label.GENAI_QUESTION
    captions = [f"IMAGE {n} image_id=img00{n}" for n in (1, 2, 3)]
    assert _kinds(blocks) == [question, captions[0], "file", captions[1], "file", captions[2], "base64",
                              f"Rules\n- {RULE}"]
    assert [b["source"]["file_id"] for b in blocks if b.get("source", {}).get("type") == "file"] == ["file_0", "file_1"]
    # All that is the same in every run is kept for an hour. The mark on the last photo covers it, and the one on
    # the first caption covers what is the same for every photo.
    assert {n: b["cache_control"] for n, b in enumerate(blocks) if "cache_control" in b} == {
        1: files.CACHE, 6: files.CACHE} and files.CACHE == {"type": "ephemeral", "ttl": "1h"}
    # Without a rule the request ends with the photos, so both readings share what is kept.
    _, plain = photos.ask(_policy(tmp_path))
    assert plain == blocks[:-1]
    assert [r.label for r in got] == ["gen_ai", "not_gen_ai", "gen_ai"]


def test_a_single_photo_is_only_kept_when_no_rules_stand_before_it(photos, tmp_path, monkeypatch):
    photos.paths[:] = photos.paths[:1]
    rules, caption = f"Rules\n- {RULE}", "IMAGE 1 image_id=img001"
    for order, first, expected in (
            (kg_label.RULES_FIRST, True, [rules, caption, "file", kg_label.GENAI_QUESTION]),
            (kg_label.QUESTION_FIRST, False, [f"{kg_label.GENAI_QUESTION}\n\n{rules}", caption, "file"])):
        monkeypatch.setenv(kg_label.ORDER_VAR, order)
        _, blocks = photos.ask(_policy(tmp_path / order, RULE), pictures_first=first)
        assert _kinds(blocks) == expected
        _, plain = photos.ask(_policy(tmp_path / order), pictures_first=first)
        marks = [next(b.get("cache_control") for b in sent if b["type"] == "image") for sent in (blocks, plain)]
        assert marks == [None, files.CACHE]
        # What stands before the photo is kept either way, once, and as long as the photo: Claude refuses a mark
        # for an hour behind one for five minutes.
        assert all([b["cache_control"] for b in sent if b["type"] == "text" and "cache_control" in b] == [files.CACHE]
                   for sent in (blocks, plain))


def test_photos_that_are_read_only_once_are_not_stored(photos, tmp_path, monkeypatch):
    """Storing costs twice the usual price for these tokens. It pays off from the second reading on.

    What all requests share is then kept for five minutes at a time, which each request renews.
    """
    _, stored = photos.ask(_policy(tmp_path / "again"))
    monkeypatch.setenv(files.ONCE_VAR, "1")
    _, once = photos.ask(_policy(tmp_path / "once"))
    marks = [[(b["type"], b.pop("cache_control")) for b in blocks if "cache_control" in b] for blocks in (stored, once)]
    assert once == stored and marks == [[("text", files.CACHE), ("image", files.CACHE)], [("text", FIVE_MINUTES)]]


def test_only_the_example_pictures_of_a_graph_can_go_by_file_id(photos, tmp_path, monkeypatch):
    policy = _policy(tmp_path, RULE)
    examples = tuple(("gen_ai", path) for path in photos.paths)
    _, before = photos.ask(policy, on=False, examples=examples)
    monkeypatch.setenv(files.EXAMPLES_VAR, str(photos.index))
    _, blocks = photos.ask(policy, on=False, examples=examples)
    pictures = [b["source"]["type"] for b in blocks if b["type"] == "image"]
    # The third one was not uploaded. The images to label go out in full, though the index has two of them.
    assert pictures == ["file", "file", "base64", *["base64"] * 3]
    # Nothing else about the request changes.
    assert [{**b, "source": 0} if "source" in b else b for b in blocks] == [
        {**b, "source": 0} if "source" in b else b for b in before]
    assert files.on_record() == {"claude_examples": files.EXAMPLES_BY_FILE_ID}
    # A study that uploads its photos has the examples among them.
    monkeypatch.delenv(files.EXAMPLES_VAR)
    _, blocks = photos.ask(policy, examples=examples)
    assert [b["source"]["type"] for b in blocks if b["type"] == "image"] == ["file", "file", "base64"] * 2


def test_a_tree_asks_its_question_after_the_photos(photos):
    question = "Do both eyes show the same small lights?"
    _, blocks = photos.ask(question, area="Tree_Question")
    assert _kinds(blocks)[-1] == kg_label.question_for_each(question, 3) and _kinds(blocks)[0].startswith("IMAGE 1")


def test_other_studies_send_their_pictures_as_before(photos, tmp_path):
    _, blocks = photos.ask(_policy(tmp_path, RULE), on=False)
    assert _kinds(blocks)[0] == f"{kg_label.GENAI_QUESTION}\n\nRules\n- {RULE}"
    assert _kinds(blocks)[2::2] == ["base64"] * 3 and blocks[0]["cache_control"] == {"type": "ephemeral"}


def test_an_answer_names_the_same_picture_either_way_and_the_hour_is_paid(photos, tmp_path):
    known, _ = photos.ask(_policy(tmp_path))
    sent, _ = photos.ask(_policy(tmp_path / "again"), on=False)
    keys = ("sha256", "width", "height", "byte_size")
    assert [[getattr(r, f"prepared_image_{k}") for k in keys] for r in known] == [
        [getattr(r, f"prepared_image_{k}") for k in keys] for r in sent]
    hour, short = (compute_call_cost(HAIKU, 90, 60, cached_input_tokens=0, cache_creation_input_tokens=3000,
                                     write_factor=factor) for factor in (2.0, 1.25))
    assert sum(r.cost_usd for r in known) == pytest.approx(hour)
    assert sum(r.cost_usd for r in sent) == pytest.approx(short) and hour > short


def test_a_run_says_that_its_photos_went_by_file_id(photos, monkeypatch):
    monkeypatch.delenv(files.FILES_VAR, raising=False)
    assert files.on_record() == {}
    monkeypatch.setenv(files.FILES_VAR, str(photos.index))
    assert files.on_record() == {"claude_photos": files.BY_FILE_ID}


def test_an_upload_that_ended_or_was_made_another_way_is_not_used(photos, tmp_path):
    uploads = files.Uploads(photos.index)
    first, second = uploads.files.values()
    first["expires_at"] = time.time() + 60
    uploads.save()
    files._read.cache_clear()
    _, blocks = photos.ask(_policy(tmp_path))
    assert _kinds(blocks)[2::2] == ["base64", "file", "base64"]
    uploads.prepared_as["jpeg_quality"] = 70
    uploads.save()
    files._read.cache_clear()
    _, blocks = photos.ask("Is it round?", area="Tree_Question")
    assert _kinds(blocks)[1:-1:2] == ["base64"] * 3


@pytest.fixture
def plan(photos, tmp_path, monkeypatch):
    rows = [dict(sample_id=f"s{n}", repo_rel_path=path.name) for n, path in enumerate(photos.paths)]
    (tmp_path / "m.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    doc = {"schema": "rush-split-plan/1", "area": "Generative_AI", "seed": 42, "development_only": True,
           "manifest": "m.jsonl", "validation_split": "validation", "fit_ids": ["s0", "s2"], "gate_ids": ["s1"],
           "validation_ids": ["sealed"], "fingerprint": None}
    (tmp_path / "p.json").write_text(json.dumps(doc))
    monkeypatch.setattr(upload_photos, "ROOT", tmp_path)
    upload = Mock(side_effect=lambda **_: SimpleNamespace(id=f"new_{upload.call_count}"))
    monkeypatch.setattr(upload_photos, "build_client", lambda _: build_client(
        HAIKU, client=SimpleNamespace(files=SimpleNamespace(upload=upload))))
    argv = ["--split-plan", str(tmp_path / "p.json"), "--manifest", str(tmp_path / "m.jsonl"),
            "--index", str(photos.index)]
    return SimpleNamespace(argv=argv, upload=upload, doc=doc, path=tmp_path / "p.json")


def test_only_photos_without_a_lasting_upload_are_sent(photos, plan, capsys):
    # The two known ones end within the night, so all three are due. A rehearsal only counts them.
    assert upload_photos.main(plan.argv) == 0 and not plan.upload.called
    assert json.loads(capsys.readouterr().out)["to_upload"] == 3
    assert upload_photos.main([*plan.argv, "--live"]) == 0
    assert plan.upload.call_count == 3
    names = [call.kwargs["file"][0] for call in plan.upload.call_args_list]
    assert not any("real" in name for name in names) and len(set(names)) == 3
    assert {call.kwargs["expires_in_seconds"] for call in plan.upload.call_args_list} == {172_800}
    index = files.Uploads(photos.index)
    assert len(index.files) == 3 and all(index.valid(key, left_s=170_000) for key in index.files)
    assert upload_photos.main([*plan.argv, "--live"]) == 0 and plan.upload.call_count == 3
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["known"] == 3


def test_after_a_change_of_preparation_only_the_photos_that_look_different_are_sent(photos, plan, capsys):
    before = files.Uploads(photos.index)
    before.prepared_as["min_edge"] = 200
    one, two = before.files.values()
    one["expires_at"] = two["expires_at"] = time.time() + 170_000
    two["sha256"] = "another picture"
    before.save()
    # A rehearsal counts and leaves the index as it was.
    assert upload_photos.main(plan.argv) == 0 and files.Uploads(photos.index).prepared_as == before.prepared_as
    assert json.loads(capsys.readouterr().out) == dict(kind="uploads", known=1, uploaded=0, to_upload=2)
    assert upload_photos.main([*plan.argv, "--live"]) == 0 and plan.upload.call_count == 2
    after = files.Uploads(photos.index)
    assert after.prepared_as == files.settings(max_size=(1024, 1024), jpeg_quality=85)
    assert sorted(row["file_id"] for row in after.files.values()) == ["file_0", "new_1", "new_2"]


def test_the_examples_of_a_graph_are_uploaded_once_to_an_index_of_their_own(photos, plan, tmp_path, monkeypatch):
    upload_photos.examples(photos.paths, "MNIST_Digits")
    assert not plan.upload.called
    own = tmp_path / "uploads/anthropic-examples.json"
    monkeypatch.setenv(files.EXAMPLES_VAR, str(own))
    upload_photos.examples([], "MNIST_Digits")
    assert not own.exists()
    upload_photos.examples([*photos.paths[:2], photos.paths[0]], "MNIST_Digits")
    upload_photos.examples(photos.paths, "MNIST_Digits")
    assert plan.upload.call_count == 3 and len(files.Uploads(own).files) == 3
    assert len(files.Uploads(photos.index).files) == 2


@pytest.mark.parametrize("area", ("MNIST_Digits", "Generative_AI"))
def test_the_requests_of_an_area_find_what_was_uploaded_for_it(area, photos, plan, tmp_path, monkeypatch):
    """Digits and photos have sizes of their own. With another one every picture would go out in full."""
    monkeypatch.setenv(files.EXAMPLES_VAR, str(tmp_path / "examples.json"))
    upload_photos.examples(photos.paths, area)
    request = runner._build_request(
        SimpleNamespace(absolute_path=photos.paths[0], sample_id="one"), SimpleNamespace(model_id=HAIKU),
        policy_markdown="", policy_graph_version="v", prompt_version=kg_label.BRIEF, area=area,
        examples=tuple((area, path) for path in photos.paths))
    found = [files.for_examples().find(path, files.settings(
        max_size=request.max_image_size, jpeg_quality=request.jpeg_quality)) for _, path in request.examples]
    assert sorted(file_id for file_id, _ in filter(None, found)) == ["new_1", "new_2", "new_3"]


def test_a_plan_with_sealed_images_uploads_nothing(plan, capsys):
    plan.path.write_text(json.dumps({**plan.doc, "development_only": False}))
    assert upload_photos.main([*plan.argv, "--live"]) == 2 and not plan.upload.called
    assert "not a development plan" in capsys.readouterr().err


def test_photos_that_were_uploaded_before_a_failure_are_not_lost(photos, plan):
    plan.upload.side_effect = [SimpleNamespace(id="new_1"), ValueError("no"), ValueError("no")]
    with pytest.raises(ValueError):
        upload_photos.upload(upload_photos.photos(plan.path, plan.path.with_name("m.jsonl")), photos.index,
                             area="Generative_AI", live=True, at_once=1)
    assert [row["file_id"] for row in files.Uploads(photos.index).files.values()].count("new_1") == 1
