"""How large a picture is when a model gets it.

An MNIST digit is 28x28 and goes to every model at 280 (docs/image-size.md). At 1024px digits
blow the context of compact local reasoning models (gemma 400s / over-reasons + abstains).
All other pictures keep their size, up to 1024px. The runner threads the ontology's
max_image_size onto LabelRequest.
"""
from __future__ import annotations

import base64
import json
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from PIL import Image
import pytest

from pipeline.labeling.image_prep import prepare_image_bytes
from pipeline.providers import kg_label
from pipeline.providers.base import LabelRequest
from pipeline.providers.decisions import DecisionQuestion, DecisionsClient
from pipeline.providers.ontology import get_ontology
from pipeline.providers.registry import MODEL_REGISTRY, build_client
from pipeline.runner import _build_request
from pipeline.manifest import SampleRecord, load_policy_markdown
from pipeline.tree import answers
from pipeline.web.study import PANEL


def _png(width: int, height: int) -> bytes:
    out = BytesIO()
    Image.linear_gradient("L").resize((width, height)).save(out, format="PNG")
    return out.getvalue()


def test_every_judge_gets_the_same_digit(tmp_path, monkeypatch):
    monkeypatch.setattr(kg_label, "encoding", lambda: SimpleNamespace(encode_ordinary=str.split))
    path = tmp_path / "digit.png"
    path.write_bytes(_png(28, 28))
    policy = load_policy_markdown(Path(__file__).parents[1] / "policy-graph/MNIST_Digits/v0.0")
    digit, sent = prepare_image_bytes(_png(28, 28)).to_base64(), Mock(side_effect=ValueError("enough"))
    for model in PANEL:
        service = Mock()
        for call in (service.messages.create, service.chat.completions.create, service.models.generate_content):
            call.side_effect = sent
        request = LabelRequest(image_path=path, image_id="a", area="MNIST_Digits", policy_markdown=policy,
                               policy_graph_version="v", prompt_version=kg_label.BRIEF, model_id=model,
                               max_image_size=get_ontology("MNIST_Digits").max_image_size)
        build_client(model, client=service).batch_label([request])
        assert digit in json.dumps(sent.call_args.kwargs, default=str), model
    assert sent.call_count == len(PANEL)


@pytest.mark.parametrize("model, router", [
    ("decisions/gpt-6-luna", answers.DecisionsRouter),
    ("decisions/gemini-decision-2", answers.GeminiDecisionsRouter),
])
def test_a_decisions_model_gets_the_same_size_alone_and_in_a_tree(tmp_path, model, router):
    path = tmp_path / "digit.png"
    path.write_bytes(_png(28, 28))
    sent = []

    class Service:      # stands in for the OpenAI SDK and for httpx
        def __init__(self):
            self.decisions = self

        def create(self, **payload):
            sent.append(payload["input"][0]["content"][1]["image_url"].split(",")[1])
            return {}

        def post(self, _, *, json, headers):
            sent.append(json["input"][1]["data"])
            return SimpleNamespace(status_code=200, json=dict, text="", headers={})

    keys = {"api_key": "k"} if "gemini" in model else {}
    DecisionsClient(model, client=Service(), **keys).ask(path, DecisionQuestion("q", "yes_no", "Is it a 3?"))
    router(model, client=Service(), **keys).ask(
        answers.ImageRef(image_id="a", path=path), [answers.Question("q", "Is it a 3?")])
    assert [Image.open(BytesIO(base64.b64decode(data))).size for data in sent] == [(280, 280)] * 2


def test_only_a_digit_is_enlarged():
    digit = prepare_image_bytes(_png(28, 28))
    assert (digit.width, digit.height) == (280, 280)
    assert prepare_image_bytes(_png(28, 28), max_size=get_ontology("MNIST_Digits").max_image_size) == digit
    for size in ((50, 20), (28, 42), (640, 480)):
        photo = prepare_image_bytes(_png(*size))
        assert (photo.width, photo.height) == size


def test_records_from_before_the_change_can_still_be_checked():
    before = prepare_image_bytes(_png(28, 28), digits_as_they_are=True)
    assert (before.width, before.height) == (28, 28)


def test_digits_are_capped_at_the_size_they_are_sent_at():
    for area in ("MNIST_Digits", "Flagged_Digits"):
        assert get_ontology(area).max_image_size == (280, 280)


def test_genai_ontology_stays_1024():
    assert get_ontology("Generative_AI").max_image_size == (1024, 1024)


def _sample() -> SampleRecord:
    return SampleRecord(
        sample_id="s1",
        repo_rel_path="data/x.png",
        split="train",
        sme_label_raw="ai_generated",
        sme_label="gen_ai",
        dataset="mnist",
        sha256="0" * 64,
        sampling_version="v1",
    )


def _build(area: str):
    spec = MODEL_REGISTRY["openai/gpt-5.5"]
    return _build_request(
        _sample(),
        spec,
        policy_markdown="p",
        policy_graph_version=f"{area}.v1",
        prompt_version="v1",
        area=area,
    )


def test_runner_threads_mnist_small_image():
    assert _build("MNIST_Digits").max_image_size == (280, 280)


def test_runner_threads_genai_full_image():
    req = _build("Generative_AI")
    assert req.max_image_size == (1024, 1024)


def test_gemma_disables_reasoning():
    spec = MODEL_REGISTRY["local/gemma-4-26b-a4b-qat"]
    assert spec.params.get("reasoning_effort") == "none"
