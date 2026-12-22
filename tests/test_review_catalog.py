"""The About calculator and experimental roles must offer supported models."""
from html.parser import HTMLParser
from pathlib import Path
import re

from pipeline.policy_diff import ALLOWED_POLICY_MODELS
from pipeline.providers.pricing import PRICING
from pipeline.providers.registry import MODEL_REGISTRY

WEB = Path(__file__).resolve().parents[1] / "web"


class Options(HTMLParser):
    def __init__(self):
        super().__init__()
        self.select = None
        self.options = {}

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "select":
            self.select = attrs.get("id")
            self.options[self.select] = []
        if tag == "option" and self.select:
            self.options[self.select].append(attrs["value"])

    def handle_endtag(self, tag):
        if tag == "select":
            self.select = None


def test_web_roles_supported_and_priced():
    form = Options()
    form.feed((WEB / "index.html").read_text())
    drafter = form.options["experimentDrafterModel"]
    gate = form.options["experimentGateModel"]
    assert len(drafter) == len(set(drafter))
    assert len(gate) == len(set(gate))
    assert set(drafter) <= ALLOWED_POLICY_MODELS
    assert set(drafter) <= set(PRICING)
    assert set(drafter) <= set(gate)
    assert {"agent_only:" + model for model in drafter} <= set(gate)
    assert "openai/gpt-6-luna-low" in drafter
    # The current Gemini drafter adapter is text only. The standard task
    # requires training images for every draft, including custom runs.
    assert "openai/gpt-6.3-astra-medium" in drafter
    assert all(model.startswith(("openai/", "anthropic/")) for model in drafter)


def test_about_examples_are_in_the_judge_picker():
    picker = (WEB / "run-trigger.js").read_text()
    ids = re.findall(r"\{ id: '([^']+)', checked:", picker)
    assert len(ids) == len(set(ids)) >= 8
    assert set(ids) <= set(MODEL_REGISTRY) & set(PRICING)
    about = (WEB / "about.js").read_text()
    examples = about.split("const comparison = new Set([", 1)[1].split("]);", 1)[0]
    featured = re.findall(r"'([^']+)'", examples)
    # The three-judge panel includes Haiku in the picker and price comparison.
    assert len(featured) == len(set(featured)) == 12
    assert {"google/gemini-3.1-flash-lite", "google/gemini-3.5-flash-lite"} <= set(featured)
    assert "anthropic/claude-haiku-5-5-low" in featured
    assert "{ id: 'anthropic/claude-haiku-5-5-low', checked: true }" in picker
    assert set(featured) <= set(ids)


def test_mobile_landing_and_static_assets():
    index = (WEB / "index.html").read_text()
    assert '<body class="view-about">' in index
    for filename in ("workspace.css", "graph-light.css", "results-light.css", "vendor/d3.v7.min.js"):
        assert filename in index and (WEB / filename).is_file()
    about = (WEB / "about.js").read_text()
    assert 'href="https://judge-learning-loop.adobi.chatgpt.site/"' in about
    assert 'target="_blank" rel="noopener noreferrer"' in about
    assert 'value="selected" selected>Selected only' in index
    assert 'id="experimentAllowSpend" type="checkbox" />' in index
