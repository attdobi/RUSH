"""Area-aware and model-aware image sizing.

MNIST source digits are 28x28. At 1024px they blow the context of compact local
reasoning models (gemma 400s / over-reasons + abstains), so MNIST prepares small
(<=224px). GenAI keeps the 1024px baseline. The runner threads the ontology's
max_image_size onto LabelRequest. Only a model that reads tiny pictures badly gets
them enlarged (docs/image-size.md).
"""
from __future__ import annotations

import base64
from io import BytesIO
from types import SimpleNamespace

from PIL import Image
import pytest

from pipeline.labeling.image_prep import prepare_image_bytes
from pipeline.providers.decisions import DecisionQuestion, DecisionsClient
from pipeline.providers.ontology import get_ontology
from pipeline.providers.registry import MODEL_REGISTRY, build_client
from pipeline.runner import _build_request
from pipeline.manifest import SampleRecord
from pipeline.tree import answers


def _png(width: int, height: int) -> bytes:
    out = BytesIO()
    Image.linear_gradient("L").resize((width, height)).save(out, format="PNG")
    return out.getvalue()


@pytest.mark.parametrize("model, size", [
    ("anthropic/claude-haiku-5-5-low", 224), ("openai/gpt-6-luna-low", 28),
    ("google/gemini-3.5-flash-lite", 28),
])
def test_of_the_judges_only_claude_gets_a_digit_enlarged(model, size):
    prepared = prepare_image_bytes(
        _png(28, 28), max_size=get_ontology("MNIST_Digits").max_image_size,
        min_edge=build_client(model, client=object()).min_image_edge)
    assert (prepared.width, prepared.height) == (size, size)


@pytest.mark.parametrize("model, router, size", [
    ("decisions/gpt-6-luna", answers.DecisionsRouter, 56),
    ("decisions/gemini-decision-2", answers.GeminiDecisionsRouter, 28),
])
def test_a_decisions_model_gets_the_same_size_alone_and_in_a_tree(tmp_path, model, router, size):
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
    assert [Image.open(BytesIO(base64.b64decode(data))).size for data in sent] == [(size, size)] * 2


def test_a_tiny_picture_is_enlarged_by_a_whole_factor_and_never_cropped():
    prepared = prepare_image_bytes(_png(50, 20), min_edge=200)
    assert (prepared.width, prepared.height) == (200, 80)
    for size in ((200, 90), (640, 480)):
        assert prepare_image_bytes(_png(*size), min_edge=200) == prepare_image_bytes(_png(*size))


def test_mnist_ontology_caps_at_224():
    assert get_ontology("MNIST_Digits").max_image_size == (224, 224)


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
    assert _build("MNIST_Digits").max_image_size == (224, 224)


def test_runner_threads_genai_full_image():
    req = _build("Generative_AI")
    assert req.max_image_size == (1024, 1024)


def test_gemma_disables_reasoning():
    spec = MODEL_REGISTRY["local/gemma-4-26b-a4b-qat"]
    assert spec.params.get("reasoning_effort") == "none"
