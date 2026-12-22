"""Offline checks of the manifest's physical request and billing evidence."""
import json
from unittest.mock import Mock

import pytest

from pipeline import runner
from pipeline.manifest import SampleRecord


MODEL = "anthropic/claude-haiku-5-5-low"


class RecordedClient(runner.DeterministicFakeClient):
    def _response_for(self, request):
        row = super()._response_for(request)
        row.input_tokens, row.output_tokens = 100, 11
        row.cached_input_tokens, row.cache_creation_input_tokens = 13, 7
        row.raw_provider_payload = {"payload": "private-marker"}
        return row

    def batch_label(self, requests):
        rows = super().batch_label(requests)
        for row in rows:
            row.raw_provider_payload["request_image_count"] = len(requests)
            row.request_input_tokens = len(requests) * row.input_tokens
        return rows


def _run(root, client=RecordedClient, *, n=10, models=(MODEL,), dry_run=False, **options):
    samples = [
        SampleRecord(
            sample_id=f"private_sample_{i}", repo_rel_path=f"fake/{i}.jpg",
            split="dev_golden", sme_label_raw="ai_generated", sme_label="gen_ai",
            dataset="test", sha256=f"{i:064x}", sampling_version="test-sampling-v1",
        )
        for i in range(n)
    ]
    summary = runner.run_labeling(
        models=models, samples=samples, split="dev_golden", runs_root=root,
        client_factory=lambda spec: client(spec.model_id), dry_run=dry_run,
        concurrency=2, batch_size=10, **options,
    )
    manifest = json.loads((summary.paths.root / "run_manifest.json").read_text())
    assert "private" not in json.dumps(manifest["cost"]["per_model"])
    return manifest


def test_physical_requests_use_provider_evidence_per_model(tmp_path):
    other = "openai/gpt-5.5"

    class FanOutClient(RecordedClient):
        def batch_label(self, requests):
            rows = super().batch_label(requests)
            for row in rows:
                if self.model_id == other:
                    row.raw_provider_payload["request_image_count"] = 1
                else:
                    row.attempts = 2
            return rows

    models = _run(tmp_path, FanOutClient, n=20, models=(MODEL, other))["cost"]["per_model"]
    # Two shared calls with one transport retry apiece, each billed once.
    assert models[MODEL]["request_size_histogram"] == {"10": 4}
    assert models[MODEL]["multi_image_requests"] == models[MODEL]["physical_requests"] == 4
    assert models[MODEL]["total_cached_input_tokens"] == 20 * 13
    assert models[MODEL]["total_cache_write_tokens"] == 20 * 7
    assert models[other]["request_size_histogram"] == {"1": 20}
    assert models[other]["multi_image_requests"] == 0
    assert models[other]["physical_requests"] == 20


def test_discarded_and_unparseable_replies_remain_billed(tmp_path):
    class InvalidClient(RecordedClient):
        def batch_label(self, requests):
            rows = super().batch_label(requests)
            rows[0].error = "parse_failed"
            rows[1].label = "invalid-label"
            return rows

    manifest = _run(tmp_path, InvalidClient)
    cost = manifest["cost"]
    audit = cost["per_model"][MODEL]
    assert manifest["totals"]["errored_calls"] == 2
    # The ten images were asked once more, because one reply was unreadable.
    assert audit["request_size_histogram"] == {"10": 2}
    assert audit["physical_requests"] == 2
    assert audit["multi_image_requests"] == 2
    assert audit["total_cached_input_tokens"] == 20 * 13
    assert audit["total_cache_write_tokens"] == 20 * 7
    assert audit["total_cost_usd"] > 0
    assert audit["total_cost_usd"] == pytest.approx(cost["total_cost_usd"])
    assert manifest["per_model_timing"]["total"]["total_cost_usd"] == pytest.approx(
        cost["total_cost_usd"]
    )


def test_direct_singleton_retry_still_counted(tmp_path):
    class RetryClient(RecordedClient):
        def label(self, request):
            row = super().label(request)
            row.error = "parse_failed"
            return row

    manifest = _run(tmp_path, RetryClient, n=1)
    audit = manifest["cost"]["per_model"][MODEL]
    assert audit["request_size_histogram"] == {"1": 2}
    assert audit["physical_requests"] == 2
    assert audit["multi_image_requests"] == 0
    assert audit["total_cached_input_tokens"] == 2 * 13


@pytest.mark.parametrize("marker", [None, True, -2, 9, "10"])
def test_bad_or_missing_evidence_never_infers_scheduled_size(tmp_path, marker):
    class UnknownClient(RecordedClient):
        def batch_label(self, requests):
            rows = super().batch_label(requests)
            if marker is None:
                rows[0].raw_provider_payload.clear()
            else:
                rows[0].raw_provider_payload["request_image_count"] = marker
            return rows

    audit = _run(tmp_path, UnknownClient)["cost"]["per_model"][MODEL]
    assert audit["request_size_histogram"] == {}
    assert audit["unverified_request_groups"] == 1
    assert audit["physical_requests"] is None
    assert audit["multi_image_requests"] is None


def test_dry_run_makes_no_physical_requests(tmp_path):
    audit = _run(tmp_path, dry_run=True)["cost"]["per_model"][MODEL]
    assert audit["request_size_histogram"] == {}
    assert audit["physical_requests"] == audit["multi_image_requests"] == 0


@pytest.mark.parametrize("hits", [3, 10])
def test_verdict_cache_hits_do_not_count_as_provider_requests(tmp_path, monkeypatch, hits):
    cache = Mock()
    cache.stats = {"hits": hits, "misses": 10 - hits, "stored": 0}
    cache.manifest_block.return_value = {"enabled": True, **cache.stats}
    cached = {
        "majority_label": "gen_ai", "labels": ["gen_ai"], "n_samples": 1, "flip_rate": 0.0,
        "response": {"justification": "cached example", "confidence": 0.9},
    }
    cache.lookup.side_effect = [cached] * hits + [None] * (10 - hits)
    monkeypatch.setattr(runner, "LabelCache", lambda: cache)
    manifest = _run(tmp_path, label_cache=True, batch_size_overrides={MODEL: 1})
    audit = manifest["cost"]["per_model"][MODEL]
    assert manifest["totals"]["errored_calls"] == 0
    assert audit["request_size_histogram"] == ({"1": 7} if hits == 3 else {})
    assert audit["physical_requests"] == 10 - hits
    assert audit["total_cached_input_tokens"] == (10 - hits) * 13


def test_batched_judge_never_opens_verdict_cache(tmp_path, monkeypatch):
    cache = Mock(side_effect=AssertionError("batched judges must bypass verdict reuse"))
    monkeypatch.setattr(runner, "LabelCache", cache)
    manifest = _run(tmp_path, label_cache=True)
    cache.assert_not_called()
    assert manifest["label_cache"]["enabled"] is False
    assert "Batched" in manifest["label_cache"]["reason"]
    audit = manifest["cost"]["per_model"][MODEL]
    assert audit["request_size_histogram"] == {"10": 1}
    assert audit["total_cached_input_tokens"] == 10 * 13
