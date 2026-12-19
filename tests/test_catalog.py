"""Exercise the local release in process and inside the worker environment. No live API calls."""
import json
from pathlib import Path
import subprocess
import sys

import httpx
import pytest

from pipeline.policy_diff import ALLOWED_POLICY_MODELS
from pipeline.providers import MODEL_REGISTRY, build_client
from pipeline.providers._config import resolve_temperature
from pipeline.providers.pricing import compute_call_cost, estimate_per_thousand_labels
from pipeline.providers.registry import get_chat_callable
from pipeline.web._safety import validate_experiment_payload

RATES = {
    "openai/gpt-6-luna-low": (.10,.50,.01),
    "openai/gpt-6.1-terra-low": (1,5,.05),
    "openai/gpt-6.2-sol-medium": (2,10,.10),
    "openai/gpt-6.3-astra-medium": (8,40,.40),
    "anthropic/claude-haiku-5-5-low": (.10,.50,.01),
    "anthropic/claude-sonnet-5-5-medium": (2,10,.10),
    "anthropic/claude-opus-5-5-medium": (4,20,.20),
    "anthropic/claude-fable-5-2-high": (8,40,.20),
    "google/gemini-helium-low": (1.50,7.50,.075),
    "google/gemini-4-neon-medium": (3,15,.15),
    "google/gemini-4-carbon-medium": (4,20,.2),
}
CORE = ["openai/gpt-6-luna-low", "anthropic/claude-haiku-5-5-low", "google/gemini-3.1-flash-lite"]
MODELS = [*RATES,"google/gemini-3.8-flash-low"]


@pytest.mark.parametrize("key", RATES)
def test_rates_and_usage(key):
    base, output, cached = RATES[key]
    reads = 300
    writes = 0 if key.startswith("google/") else 120
    prompt = 1200 if key.startswith("anthropic/") else 1200+reads+writes
    expected = (base*(1200+1.25*writes) + output*150 + cached*reads)/1e6
    assert compute_call_cost(key, prompt, 150, cached_input_tokens=reads,
                             cache_creation_input_tokens=writes) == pytest.approx(expected)


def test_panel():
    assert sum(map(estimate_per_thousand_labels,CORE)) == pytest.approx(4.275)
    # The same panel with the other two Gemini candidates: 3.5 Flash-Lite, and
    # Helium as first shipped on 18 December.
    for gemini, total in (("google/gemini-3.5-flash-lite",4.95),("google/gemini-helium-low",16.575)):
        assert sum(map(estimate_per_thousand_labels,[*CORE[:2],gemini])) == pytest.approx(total)


@pytest.mark.parametrize("key", MODELS)
def test_judges_and_agents(key, monkeypatch):
    from pipeline.providers import auth
    from google import genai
    from google.genai import types
    import openai
    import anthropic

    assert key in ALLOWED_POLICY_MODELS
    spec = MODEL_REGISTRY[key]
    vendor, model = key.split("/")
    actual, effort = model.rsplit("-",1)
    assert actual == spec.provider_model_name
    assert resolve_temperature(key) is None
    payload = validate_experiment_payload(dict(
        demo="genai", models=list(dict.fromkeys([*CORE,key])),
        drafter_model=key, gate_model=key, gate_mode="agent", live=False))
    assert payload["drafter_model"] == payload["gate_model"] == key
    calls = []
    def answer(request):
        calls.append((request.url.path,json.loads(request.content)))
        if vendor == "openai":
            data = {"id":"test","object":"chat.completion","created":1,"model":actual,
                    "choices":[{"index":0,"message":{"role":"assistant","content":"{}"},"finish_reason":"stop"}],
                    "usage":{"prompt_tokens":600,"completion_tokens":12,"total_tokens":612}}
        elif vendor == "anthropic":
            data = {"id":"test","type":"message","role":"assistant","model":actual,"stop_reason":"end_turn",
                    "content":[{"type":"text","text":"{}"}],"usage":{"input_tokens":600,"output_tokens":12}}
        else:
            data = {"candidates":[{"content":{"parts":[{"text":"{}"}],"role":"model"},"finishReason":"STOP"}],
                    "usageMetadata":{"promptTokenCount":600,"candidatesTokenCount":8,"thoughtsTokenCount":4}}
        return httpx.Response(200,json=data)
    transport=httpx.MockTransport(answer)
    monkeypatch.setattr(auth,"get_secret",lambda *a,**kw:"offline-test")
    judge = build_client(key)
    if vendor == "google":
        fake=genai.Client(api_key="offline-test",http_options=types.HttpOptions(client_args={"transport":transport}))
        monkeypatch.setattr(genai,"Client",lambda **kw:fake)
        content=[{"role":"user","parts":[{"text":"JSON"},{"inline_data":{"mime_type":"image/jpeg","data":"YWJj"}}]}]
        fake.models.generate_content(**judge._build_api_params(contents=content))
    elif vendor == "anthropic":
        fake=anthropic.Anthropic(api_key="offline-test",http_client=httpx.Client(transport=transport))
        monkeypatch.setattr(anthropic,"Anthropic",lambda **kw:fake)
        fake.messages.create(**judge._build_api_params(messages=[{"role":"user","content":"JSON"}]))
    else:
        fake=openai.OpenAI(api_key="offline-test",http_client=httpx.Client(transport=transport))
        monkeypatch.setattr(openai,"OpenAI",lambda **kw:fake)
        fake.chat.completions.create(**judge._build_api_params(messages=[{"role":"user","content":"JSON"}]))
    usage=[]
    chat=get_chat_callable(key,usage_sink=usage)
    assert chat([{"role":"user","content":"JSON"}],model_id=key) == "{}"
    assert usage[0]["input_tokens"] == 600 and usage[0]["output_tokens"] == 12
    assert len(calls)==2
    for path, body in calls:
        assert "temperature" not in body
        if vendor=="google":
            assert path.endswith("/"+actual+":generateContent")
            config=body["generationConfig"]
            # The installed Google SDK uses the proto field name inside
            # thinkingConfig. Newer releases can emit the JSON alias.
            thinking=config["thinkingConfig"]
            assert thinking.get("thinkingLevel", thinking.get("thinking_level")).lower()==effort
            assert not {"temperature","topK","topP"} & set(config)
            if "3.8" not in actual:
                assert body["cacheControl"] == {"mode":"OFF"}
        else:
            assert body["model"] == actual
            if vendor=="anthropic":
                assert body["thinking"]["type"]=="adaptive"
                assert body["output_config"]["effort"]==effort
            else:
                assert body["reasoning_effort"] == effort
                assert body["response_format"]["type"] == "json_object"


def test_worker_catalog():
    root=Path(__file__).resolve().parents[1]
    # Simulate the actual script directory and cwd without executing any jobs.
    probe = '''
import runpy, sys
from pathlib import Path
root=Path.cwd()
sys.path.insert(0,str(root/'scripts'))
runpy.run_path(str(root/'scripts'/sys.argv[1]),run_name='offline_inspection')
from pipeline.io_paths import REPO_ROOT
from pipeline.providers import registry
from pipeline.policy_diff import ALLOWED_POLICY_MODELS
assert REPO_ROOT == root
assert Path(registry.__file__).resolve().is_relative_to(Path(sys.argv[2]))
assert 'openai/gpt-6.3-astra-medium' in registry.MODEL_REGISTRY
assert 'google/gemini-helium-low' in ALLOWED_POLICY_MODELS
'''
    for script in ('run_experiment.py','run_bulk_labeling.py'):
        subprocess.run([sys.executable,'-B','-P','-c',probe,script,str(root)],cwd=root,check=True)
