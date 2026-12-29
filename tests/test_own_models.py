"""Chat models that stand only in a private file of this computer. No server, no paid calls."""
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import jsonschema
import pytest

from pipeline import runner
from pipeline.providers import kg_label
from pipeline.providers.registry import (
    MODEL_REGISTRY, build_client, on_our_own_card, own_card_on_record, own_models,
)
from pipeline.runner import reads_alone
from pipeline.tree.answers import ImageGroup, ImageRef, Question, RegistryRouter
from tests.test_decisions_learner import _asked, _run

ROOT = Path(__file__).resolve().parents[1]
MINE, LINE = "local/photos-a", "Thinking: as little as possible."
ENTRY = {"model": "somebody/some-model-7b", "max_completion_tokens": 900, "system_line": LINE}
A_FIVE = '{"items": [{"image_id": "img001", "label": "5", "conf_score": 0.9, "reasoning": "A flat top."}]}'


def own_models_entry(changed):
    return own_models(json.dumps({MINE: {**ENTRY, **changed}}))[MINE]


@pytest.fixture
def mine(monkeypatch):
    """The registry of a computer with one model in its private file, and a stand-in for its server."""
    monkeypatch.setattr(kg_label, "encoding", lambda: SimpleNamespace(encode_ordinary=str.split))
    monkeypatch.setenv("RUSH_LOCAL_BASE_URL", "http://127.0.0.1:1/v1")
    monkeypatch.setitem(MODEL_REGISTRY, MINE, own_models_entry({}))
    calls = []

    def create(**call):
        calls.append(call)
        said = A_FIVE.replace('"5"', '"yes"') if "Use yes or no" in call["messages"][0]["content"] else A_FIVE
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=said), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=700, completion_tokens=90, prompt_tokens_details=None,
                                  completion_tokens_details=SimpleNamespace(reasoning_tokens=76)))

    service = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return SimpleNamespace(calls=calls, service=service, client=build_client(MINE, client=service))


def test_the_file_says_what_the_server_is_asked_with():
    (spec,) = own_models(json.dumps({MINE: {**ENTRY, "reasoning_effort": "low"}})).values()
    assert (spec.model_id, spec.provider, spec.provider_model_name, spec.private) == (
        MINE, "local", "somebody/some-model-7b", True)
    assert spec.params == {"max_completion_tokens": 900, "reasoning_effort": "low", "system_line": LINE}
    # The name alone is enough. Nothing is then said about thinking.
    (short,) = own_models(json.dumps({MINE: {"model": "m"}})).values()
    assert short.params == {"max_completion_tokens": 4000}
    assert own_models("{}") == {} and not any(spec.private for spec in MODEL_REGISTRY.values())


@pytest.mark.parametrize(("listed", "why"), [
    ({"openai/mine": ENTRY}, "openai/mine: an id starts with local/"),
    ({"local/qwen4-35b-a3b": ENTRY}, "not one of the repository's own"),
    ({MINE: "somebody/some-model-7b"}, "an entry has max_completion_tokens, model, reasoning_effort, system_line"),
    ({MINE: {**ENTRY, "temperature": 1}}, "an entry has"),
    ({MINE: {"system_line": LINE}}, "model is missing"),
    ({MINE: {**ENTRY, "max_completion_tokens": 0}}, "a whole number above zero"),
    ({MINE: {**ENTRY, "max_completion_tokens": True}}, "a whole number above zero"),
    ({MINE: {**ENTRY, "reasoning_effort": "a lot"}}, "reasoning_effort is one of none, minimal, low"),
    ({MINE: {**ENTRY, "system_line": "two\nlines"}}, "system_line is one line"),
    ({MINE: {**ENTRY, "system_line": " "}}, "system_line is one line"),
    ([ENTRY], "one JSON object"),
])
def test_an_entry_that_is_not_right_is_refused_with_its_id(listed, why):
    with pytest.raises(ValueError, match=why):
        own_models(json.dumps(listed))


def _elsewhere(code, **env):
    """What a program of its own prints, with these settings of the computer."""
    ran = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env={**os.environ, **env},
                         capture_output=True, text=True, timeout=60)
    assert ran.returncode == 0, ran.stderr
    return ran.stdout.strip(), ran.stderr


def test_every_program_knows_the_models_and_no_file_of_the_repository_names_them(tmp_path):
    file = tmp_path / "models.json"
    file.write_text(json.dumps({MINE: ENTRY}))
    said, _ = _elsewhere(f"""
from pathlib import Path
from pipeline.providers.pricing import price_for
from pipeline.providers.registry import MODEL_REGISTRY
from pipeline.tree.answers import known_router_ids
from scripts.sync_model_prices import PICKER, updated_picker
picker = PICKER.read_text(encoding='utf-8')
print({MINE!r} in MODEL_REGISTRY, {MINE!r} in known_router_ids(), price_for({MINE!r})['output_per_mtok'],
      updated_picker(picker) == picker)""", RUSH_OWN_MODELS=str(file))
    assert said == "True True 0.0 True"


@pytest.mark.parametrize("text", ["{", '{"openai/mine": {"model": "m"}}', None])
def test_a_file_that_cannot_be_read_adds_nothing_and_says_why(tmp_path, text):
    """The site keeps running, and a run that asks for the model does not start."""
    file = tmp_path / "models.json"
    if text is not None:
        file.write_text(text)
    said, warned = _elsewhere("from pipeline.providers.registry import MODEL_REGISTRY\n"
                              "print(sum(spec.private for spec in MODEL_REGISTRY.values()))", RUSH_OWN_MODELS=str(file))
    assert said == "0" and "No model taken from models.json: " in warned
    assert str(tmp_path) not in warned.partition("No model taken from ")[2].partition(":")[0]


def test_the_line_stands_in_front_of_every_system_prompt(mine, tmp_path):
    """For the simple question or a graph, and for both ways to ask a tree's questions."""
    assert on_our_own_card(MINE) and reads_alone(MINE)
    (request,) = _asked(tmp_path, MINE, 1)
    (vote,) = mine.client.batch_label([request])
    assert (vote.label, vote.reasoning_tokens) == ("5", 76)
    router = RegistryRouter(MINE, client=mine.service)
    image, question = ImageRef("a", path=request.image_path), Question("q", "Is there a hand?")
    (member,) = router.ask_group(ImageGroup((image,), pictures_first=True), question).members
    assert (member.answers, member.probabilities) == ({"q": "yes"}, {"q": .9})
    router.ask(image, [question])
    # Without the private entry the same request goes out without the line.
    build_client("local/qwen4-35b-a3b", client=mine.service).batch_label([request])
    *with_line, without = [call["messages"][0] for call in mine.calls]
    assert len(with_line) == 3 and {message["role"] for message in with_line} == {"system"}
    assert all(message["content"].startswith(f"{LINE}\n\n") for message in with_line)
    # Behind the line stands the prompt that every other judge gets.
    assert with_line[0]["content"] == f"{LINE}\n\n{without['content']}" and LINE not in without["content"]
    call = mine.calls[0]
    assert (call["model"], call["max_tokens"]) == ("somebody/some-model-7b", 900)
    assert "reasoning_effort" not in call and "system_line" not in call


def test_the_record_of_a_run_holds_the_settings_and_not_the_name(mine, tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)

    def read(**more):
        file, votes = _run(tmp_path, [MINE], batch_size=1, dry_run=False, client_factory=lambda _: mine.client, **more)
        return file, votes, json.loads((file.parent / "run_manifest.json").read_text())

    first, votes, manifest = read()
    assert {v["label"] for v in votes} == {"5"} and len(mine.calls) == 7
    (settings,) = manifest["own_models"].values()
    assert settings["system_line"] == LINE and settings["max_completion_tokens"] == 900
    schema = json.loads((ROOT / "schemas/run-manifest.schema.json").read_text())
    jsonschema.validate(manifest["own_models"], schema["properties"]["own_models"])
    # The public site can show this record.
    assert "some-model" not in json.dumps(manifest)
    # A later run takes the answers over, unless the id stands for another model or setting by then.
    read(stored_answers=[first])
    assert len(mine.calls) == 7
    for other in ({"model": "somebody/other-model-7b"}, {"system_line": "Think."}, {"max_completion_tokens": 901}):
        monkeypatch.setitem(MODEL_REGISTRY, MINE, own_models_entry(other))
        with pytest.raises(ValueError, match="given with another own_models"):
            read(stored_answers=[first])
    assert len(mine.calls) == 7


def test_nothing_is_added_to_the_record_of_the_repositorys_own_models():
    assert own_card_on_record(["local/qwen4-35b-a3b", "openai/gpt-6-luna-low", "decisions/local/x"]) == {}
