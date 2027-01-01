"""Bulk-labeling run orchestrator (X2).

Walks ``N images × M models`` deterministically, writes a validated
``run_manifest.json``, calls each provider client (X1) per image, and persists
``label_votes.jsonl`` + ``llm_outputs.jsonl`` + ``errors.jsonl``.

Image bytes never leave X1's shared ``image_prep`` helper. The runner only
records the audit metadata (``prepared_image_*`` fields) returned on each
``LabelResponse``.

Design choices
--------------
* **Determinism first.** Sample IDs and (image, model) pairs are sorted before
  dispatch (§5.6). Tests run with ``concurrency=1`` to keep ordering exact.
* **Concurrency.** One dedicated ``ThreadPoolExecutor`` per lane — a lane is
  a hosted provider bucket (sized ``concurrency`` × the number of models it
  carries, so every judge keeps ``concurrency`` calls in flight) or a distinct
  local model (sized by ``registry.local_at_once``, one GPU card). Batches
  inside a lane are interleaved round-robin across models so two judges from
  the same provider run side by side rather than head-to-tail. Lanes run
  fully in parallel; a batch only ever occupies a worker in its own lane, so
  a slow local lane can never starve a hosted lane (no head-of-line
  blocking). At ``concurrency=1`` dispatch stays sequential and sample-major
  for exact deterministic ordering.
* **No tight loops.** Retries are X1's responsibility inside the client.
* **Dry runs.** A built-in ``DeterministicFakeClient`` (used by tests + the
  CLI when ``--dry-run`` is set) produces stable, no-network responses with
  fake but well-formed prepared-image audit metadata.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, Future
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import re
import shutil
from itertools import zip_longest
import threading
from pathlib import Path
from typing import Callable, Iterable

from . import persistence
from .label_cache import (
    LabelCache,
    prompt_fingerprint,
    required_samples,
    serve_payload,
)
from .providers import decisions, kg_label
from .providers._config import resolve_temperature
from .providers.base import LabelClient, LabelRequest, LabelResponse
from .providers.batch_results import ask_again
from .providers.pricing import compute_call_cost, PRICING_VERSION
from .providers.registry import local_at_once, own_card_on_record
from .providers.ontology import get_ontology
from .scoring.cost_ledger import (
    build_cost_row,
    build_model_speed_summary,
    build_per_model_timing_block,
    rollup_cost_rows,
)
from .io_paths import (
    DEFAULT_POLICY_GRAPH_DIR,
    DEFAULT_POLICY_GRAPH_VERSION,
    DEFAULT_RUNS_ROOT,
    DEFAULT_SAMPLE_MANIFEST,
    REPO_ROOT,
    RunPaths,
    mint_run_id,
    run_paths,
)
from .manifest import (
    HOLDOUT_SPLITS,
    SampleRecord,
    load_policy_markdown,
    load_records,
    select_samples,
)
from .policy_render import compress_policy_markdown
from .experiment import look_again
from .scoring.tasks import task_for_area
from .stored_answers import StoredAnswers
from .web.demo_area import DIGIT_IMAGE_AREAS, area_from_policy_version
from .web.demo_area import normalize_policy_area

# Shared image-prep defaults (mirrored in run_manifest.image_prep).
IMAGE_PREP_LONGEST_EDGE_PX = 1024
IMAGE_PREP_FORMAT = "JPEG"
IMAGE_PREP_QUALITY = 85
IMAGE_PREP_HELPER = "pipeline.labeling.image_prep"

DEFAULT_PROMPT_VERSION = "v0.1"

# What a run must have in common with an earlier one to take its answers over.
ASKED_ALIKE = ("area", "policy_graph_version", "prompt_version", "batch_size", "image_prep", "dry_run",
               "max_tokens", "own_models", "parts", "google_system_text")

# Provider tag for local GPU models (see pipeline/providers/registry.py).
# Each local model runs on its OWN dedicated GPU card (Attila's rig: two RTX
# 3090s, one model per card), so LM Studio can serve them simultaneously. Thus
# local semaphores are keyed by MODEL_ID (each card = its own lock domain),
# letting distinct local models run in parallel across cards. A 27B on a 24GB
# card is near capacity, so each local model serializes its own calls, unless
# RUSH_LOCAL_AT_ONCE says that its server takes more (registry.local_at_once).
# Hosted providers are keyed by PROVIDER (shared API rate limit) at size
# `concurrency` per model sharing the lane (interleaved round-robin).
LOCAL_PROVIDER_TAG = "local"


def _sem_key_and_size(
    provider: str, model_id: str, concurrency: int
) -> tuple[str, int]:
    """Resolve the semaphore lock-domain key and in-flight size for a spec.

    - Local provider, chat and Decisions models alike: key on ``model_id`` (each local model = its own GPU
      card), size ``registry.local_at_once``, one unless its server takes more. Distinct
      local models get distinct semaphores → they run in parallel across cards.
    - Hosted providers: key on ``provider`` (shared API rate limit), size
      ``concurrency`` *per model* — the dispatch loop scales the lane executor
      by the number of distinct models sharing the lane, so a second judge
      from the same provider never halves (or waits on) the first.

    Keyed on the provider tag so any future local model is covered without
    hardcoding model ids.
    """
    if provider == LOCAL_PROVIDER_TAG or model_id.startswith(decisions.LOCAL_PREFIX):
        return model_id, min(concurrency, local_at_once())
    return provider, concurrency


@dataclass(frozen=True)
class ModelSpec:
    """Lightweight runner-side view of a configured model.

    The runtime registry lives in X1's ``pipeline.providers.registry``; the
    runner only needs the id and (optionally) the phase/params for the manifest.
    """

    model_id: str
    phase: str | None = None
    params: dict | None = None
    resolved_temperature: float | None = None

    @property
    def provider(self) -> str:
        """Provider prefix used to bucket per-provider concurrency caps."""
        return self.model_id.split("/", 1)[0] if "/" in self.model_id else self.model_id


ClientFactory = Callable[[ModelSpec], LabelClient]


@dataclass
class RunSummary:
    """Returned to the CLI / tests after a run completes."""

    run_id: str
    paths: RunPaths
    expected_calls: int
    completed_calls: int = 0
    errored_calls: int = 0
    started_at: str = ""
    finished_at: str = ""
    dry_run: bool = False
    batch_size: int = 20
    effective_batches: int = 0
    total_cost_usd: float = 0.0
    per_batch_costs: list[dict] = field(default_factory=list)
    per_model_expected: dict[str, int] = field(default_factory=dict)
    per_model_completed: dict[str, int] = field(default_factory=dict)
    per_model_errored: dict[str, int] = field(default_factory=dict)
    fatal_error: str | None = None
    label_cache_hits: int = 0
    label_cache_misses: int = 0
    label_cache_stored: int = 0


# ---------------------------------------------------------------------------
# Built-in deterministic fake client (offline tests + --dry-run)
# ---------------------------------------------------------------------------


class DeterministicFakeClient(LabelClient):
    """Offline-only client used by tests and ``--dry-run``.

    Produces fully schema-valid responses whose values are a deterministic
    function of ``(model_id, image_id)`` so test assertions are stable.
    Does not read image bytes; fabricates plausible prepared-image metadata.
    Subclasses X1's :class:`pipeline.providers.base.LabelClient` so it
    satisfies the same contract real provider clients do.
    """

    provider_id = "dryrun"

    def __init__(
        self,
        model_id: str,
        *,
        label_strategy: Callable[[str, str], str] | None = None,
    ) -> None:
        # Bypass the ABC's ClientConfig requirement: the dry-run client
        # carries only a model_id and an optional label strategy.
        self.model_id = model_id
        self.label_strategy = label_strategy

    def _digest(self, image_id: str, salt: str = "") -> str:
        return hashlib.sha256(f"{self.model_id}|{image_id}|{salt}".encode("utf-8")).hexdigest()

    def _fake_label(self, request: LabelRequest) -> str:
        if self.label_strategy is not None:
            return self.label_strategy(self.model_id, request.image_id)
        if request.area == "MNIST_Digits":
            # MNIST dry-runs must exercise the same 10-class pipeline as live
            # runs. Prefer the sample id's truth-ish digit prefix when present
            # only through a deterministic hash, never by reading filenames.
            # The short judge instructions ask for a digit and allow nothing else.
            bucket = int(self._digest(request.image_id, "mnist-label")[:2], 16) % (
                10 if request.prompt_version in kg_label.VERSIONS else 11)
            return "abstain" if bucket == 10 else str(bucket)
        yes, no = get_ontology(request.area).l1_classes
        # Cycle deterministically so test fixtures get a mix of labels.
        bucket = int(self._digest(request.image_id, "label")[:2], 16) % 5
        if bucket == 0 and request.prompt_version not in kg_label.VERSIONS:
            return "abstain"
        return yes if bucket % 2 == 0 else no

    def _response_for(self, request: LabelRequest) -> LabelResponse:
        digest = self._digest(request.image_id)
        label = self._fake_label(request)
        is_boundary = int(digest[6:8], 16) % 4 == 0
        boundary_pair: list[str] = []
        if request.area == "MNIST_Digits" and is_boundary and label != "abstain":
            other = str((int(label) + 1) % 10)
            boundary_pair = sorted([label, other])
        l2_label = (
            f"MD.digit.{label}"
            if request.area == "MNIST_Digits" and label != "abstain"
            else ""
        )
        return LabelResponse(
            image_id=request.image_id,
            model_id=request.model_id,
            label=label,
            l2_label=l2_label,
            justification=(
                "Deterministic dry-run response: this image was NOT sent to a "
                "provider. Generated for offline schema validation."
            ),
            confidence=round((int(digest[:4], 16) % 1000) / 1000.0, 3),
            difficulty=("low", "medium", "high")[int(digest[4:6], 16) % 3],
            is_boundary=is_boundary,
            raw_provider_payload={"dry_run": True, "model_id": request.model_id},
            error=None,
            latency_ms=0,
            attempts=1,
            prepared_image_sha256=digest,  # fake but well-formed sha256
            prepared_image_width=IMAGE_PREP_LONGEST_EDGE_PX,
            prepared_image_height=IMAGE_PREP_LONGEST_EDGE_PX,
            prepared_image_mime_type="image/jpeg",
            prepared_image_byte_size=int(digest[8:14], 16) % 200_000 + 10_000,
            # A model on a card of our own says how long it thought.
            reasoning_tokens=int(digest[14:16], 16) if self.model_id.startswith("local/") else None,
            is_boundary_between=boundary_pair,
            policy_citations=[l2_label] if l2_label else [],
            policy_quotes=(
                ["Deterministic dry-run policy quote (offline schema validation)."]
                if l2_label else []
            ),
        )

    def _answer(self, request: LabelRequest) -> LabelResponse:
        """A Decisions model gives no reason, but a probability for every label, the highest for its answer."""
        response = self._response_for(request)
        if not decisions.is_decision_model(self.model_id):
            return response
        others = [name for name in task_for_area(request.area).classes if name != response.label]
        response.confidence = 0.5 + (response.confidence or 0.0) / 2
        response.probabilities = {response.label: response.confidence,
                                  **dict.fromkeys(others, (1 - response.confidence) / len(others))}
        response.justification = ""
        return response

    def label(self, request: LabelRequest) -> LabelResponse:
        return self._answer(request)

    def batch_label(self, requests: list[LabelRequest]) -> list[LabelResponse]:
        return [self._answer(request) for request in requests]


def deterministic_fake_factory(_spec: ModelSpec) -> LabelClient:
    return DeterministicFakeClient(model_id=_spec.model_id)


# ---------------------------------------------------------------------------
# Build helpers
# ---------------------------------------------------------------------------


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _build_request(
    sample: SampleRecord,
    model_spec: ModelSpec,
    *,
    policy_markdown: str,
    policy_graph_version: str,
    prompt_version: str,
    area: str,
    examples: tuple[tuple[str, Path], ...] = (),
    pictures_first: bool = False,
) -> LabelRequest:
    # The area sets the picture size: every digit goes out at 280 x 280 pixels, a photo
    # at up to 1024. It reaches prepare_image_for_labeling as LabelRequest.max_image_size.
    max_image_size = get_ontology(area).max_image_size
    return LabelRequest(
        image_path=sample.absolute_path,
        image_id=sample.sample_id,
        policy_markdown=policy_markdown,
        policy_graph_version=policy_graph_version,
        prompt_version=prompt_version,
        model_id=model_spec.model_id,
        area=area,
        max_image_size=max_image_size,
        examples=examples,
        pictures_first=pictures_first,
    )


def picture_first(per_request: int, prompt_version: str, area: str, model_id: str = "") -> bool:
    """An image that is read alone stands in front of the question, unless the study says otherwise.

    The older prompts keep their order. A Decisions model always gets its question last.
    """
    if decisions.is_decision_model(model_id):
        return per_request == 1
    return (per_request == 1 and prompt_version in (kg_label.BRIEF, kg_label.LABEL_ONLY)
            and kg_label.one_image_order(area) != kg_label.QUESTION_FIRST)


def _policy_examples(policy_markdown: str, prompt_version: str) -> tuple[tuple[str, Path], ...]:
    """The example pictures of a policy. The older prompts show none, so they refuse such a policy."""
    examples = tuple((label, REPO_ROOT / path) for label, path in kg_label.example_pictures(policy_markdown))
    if examples and prompt_version not in (kg_label.BRIEF, kg_label.LABEL_ONLY):
        raise ValueError(f"{prompt_version} cannot show the example pictures of this policy")
    if missing := [path.name for _, path in examples if not path.is_file()]:
        raise FileNotFoundError(f"{len(missing)} example pictures of the policy are missing, such as {missing[0]}")
    return examples


def _coerce_optional_confidence(value: object) -> float | None:
    """Schema allows confidence: number | null. Coerce safely so providers
    that legitimately propagate `None` (e.g. missing/malformed fields) do not
    crash the runner. Anything that can't become a float is treated as null.
    """
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _compact_output(record: dict, version: str) -> None:
    """Retain only the evidence the compact judge was asked to supply."""
    record["prompt_version"] = version
    for field in ("l2_label", "difficulty", "is_boundary", "is_boundary_between",
                  "policy_citations", "policy_quotes"):
        record.pop(field, None)
    if version != kg_label.BRIEF:
        record["confidence"] = None
        record.pop("justification", None)
        record.pop("justification_too_long", None)
    elif record["justification"]:
        record["justification"], trimmed = kg_label.short_reason(record["justification"])
        if trimmed:
            record["justification_too_long"] = True


def _build_llm_output(response: LabelResponse, *, prompt_version: str = DEFAULT_PROMPT_VERSION,
                      area: str = "Generative_AI") -> dict:
    """Project a LabelResponse onto the llm-output.schema.json shape."""
    output: dict = {
        "label": response.label,
        "l2_label": response.l2_label,
        "justification": response.justification,
        "confidence": _coerce_optional_confidence(response.confidence),
        "difficulty": response.difficulty,
        "is_boundary": bool(response.is_boundary),
        "latency_ms": int(max(0, response.latency_ms)),
    }
    if response.is_boundary_between:
        output["is_boundary_between"] = list(response.is_boundary_between)
    if response.policy_citations:
        output["policy_citations"] = list(response.policy_citations)
    if response.policy_quotes:
        output["policy_quotes"] = list(response.policy_quotes)
    if response.justification_too_long:
        output["justification_too_long"] = True
    if response.probabilities:
        output["probabilities"] = dict(response.probabilities)
    if response.prepared_image_sha256:
        output["prepared_image_sha256"] = response.prepared_image_sha256
    if response.prepared_image_width:
        output["prepared_image_width"] = int(response.prepared_image_width)
    if response.prepared_image_height:
        output["prepared_image_height"] = int(response.prepared_image_height)
    if response.prepared_image_mime_type:
        output["prepared_image_mime_type"] = response.prepared_image_mime_type
    if response.prepared_image_byte_size:
        output["prepared_image_byte_size"] = int(response.prepared_image_byte_size)
    if response.input_tokens is not None:
        output["input_tokens"] = int(response.input_tokens)
    if response.output_tokens is not None:
        output["output_tokens"] = int(response.output_tokens)
    if response.reasoning_tokens is not None:
        output["reasoning_tokens"] = int(response.reasoning_tokens)
    if response.cached_input_tokens is not None:
        output["cached_input_tokens"] = int(response.cached_input_tokens)
    if response.cache_creation_input_tokens is not None:
        output["cache_creation_input_tokens"] = int(response.cache_creation_input_tokens)
    if response.cost_usd is not None:
        output["cost_usd"] = float(response.cost_usd)
    if prompt_version in kg_label.VERSIONS:
        _compact_output(output, prompt_version)
        if area != "Generative_AI":
            output["area"] = area
    return output


def _build_label_vote(
    response: LabelResponse,
    *,
    run_id: str,
    policy_graph_version: str,
    prompt_version: str,
) -> dict:
    """Project a LabelResponse onto label-vote.schema.json (cold-start)."""
    vote: dict = {
        "run_id": run_id,
        "image_id": response.image_id,
        "labeler_type": "llm",
        "labeler_id": response.model_id,
        "model_id": response.model_id,
        "label": response.label,
        "node_ids": [response.l2_label] if response.l2_label else [],
        "confidence": _coerce_optional_confidence(response.confidence),
        "justification": response.justification or "(no justification provided)",
        "policy_graph_version": policy_graph_version,
        "prompt_version": prompt_version,
        "label_tier": "provisional",
        "l2_label": response.l2_label,
        "is_boundary": bool(response.is_boundary),
        "difficulty": response.difficulty,
        "latency_ms": int(response.latency_ms),
        "attempts": int(max(1, response.attempts)),
    }
    if response.is_boundary_between:
        vote["is_boundary_between"] = list(response.is_boundary_between)
    # The full model reply survives to the vote record — scoring and the Run
    # summary view surface citations/quotes per judge ("all fields returned
    # by the llm", Attila 2026-07-06).
    if response.policy_citations:
        vote["policy_citations"] = list(response.policy_citations)
    if response.policy_quotes:
        vote["policy_quotes"] = list(response.policy_quotes)
    if response.justification_too_long:
        vote["justification_too_long"] = True
    if response.probabilities:
        vote["probabilities"] = dict(response.probabilities)
    if response.prepared_image_sha256:
        vote["prepared_image_sha256"] = response.prepared_image_sha256
    if response.prepared_image_width:
        vote["prepared_image_width"] = int(response.prepared_image_width)
    if response.prepared_image_height:
        vote["prepared_image_height"] = int(response.prepared_image_height)
    if response.prepared_image_mime_type:
        vote["prepared_image_mime_type"] = response.prepared_image_mime_type
    if response.prepared_image_byte_size:
        vote["prepared_image_byte_size"] = int(response.prepared_image_byte_size)
    if response.input_tokens is not None:
        vote["input_tokens"] = int(response.input_tokens)
    if response.output_tokens is not None:
        vote["output_tokens"] = int(response.output_tokens)
    if response.reasoning_tokens is not None:
        vote["reasoning_tokens"] = int(response.reasoning_tokens)
    if response.cached_input_tokens is not None:
        vote["cached_input_tokens"] = int(response.cached_input_tokens)
    if response.cache_creation_input_tokens is not None:
        vote["cache_creation_input_tokens"] = int(response.cache_creation_input_tokens)
    if response.cost_usd is not None:
        vote["cost_usd"] = float(response.cost_usd)
    if prompt_version in kg_label.VERSIONS:
        vote["justification"] = response.justification
        _compact_output(vote, prompt_version)
        vote["node_ids"] = []
        vote.setdefault("justification", "")  # LabelVote requires a string.
    return vote


def _response_from_cached(
    image_id: str, model_id: str, served: dict
) -> LabelResponse:
    """Rehydrate a LabelResponse from a served label-cache payload.

    Token/cost fields were stripped at serve time (the cached call costs
    nothing); ``cost_usd=0.0`` (not None) so persistence never recomputes a
    phantom price for it.
    """
    return LabelResponse(
        image_id=image_id,
        model_id=model_id,
        label=str(served.get("label", "")),
        l2_label=str(served.get("l2_label", "")),
        justification=str(served.get("justification", "")),
        confidence=_coerce_optional_confidence(served.get("confidence")),
        difficulty=str(served.get("difficulty", "medium")),
        is_boundary=bool(served.get("is_boundary")),
        raw_provider_payload={"label_cache": True},
        error=None,
        latency_ms=0,
        attempts=1,
        prepared_image_sha256=str(served.get("prepared_image_sha256", "")),
        prepared_image_width=int(served.get("prepared_image_width", 0) or 0),
        prepared_image_height=int(served.get("prepared_image_height", 0) or 0),
        prepared_image_mime_type=str(served.get("prepared_image_mime_type", "")),
        prepared_image_byte_size=int(served.get("prepared_image_byte_size", 0) or 0),
        is_boundary_between=list(served.get("is_boundary_between") or []),
        policy_citations=list(served.get("policy_citations") or []),
        policy_quotes=list(served.get("policy_quotes") or []),
        justification_too_long=bool(served.get("justification_too_long")),
        cost_usd=0.0,
    )


def _model_runtime_config(
    models: list[ModelSpec],
    *,
    reasoning_effort: str | None = None,
) -> dict[str, dict]:
    """Return auditable per-model runtime knobs that affect provider behavior."""
    out: dict[str, dict] = {}
    for model in models:
        params = dict(model.params or {})
        if model.model_id == "openai/gpt-5.5" and reasoning_effort is not None:
            params["reasoning_effort"] = reasoning_effort
        runtime: dict = {}
        if params.get("reasoning_effort") is not None:
            runtime["reasoning_effort"] = params["reasoning_effort"]
        if params.get("thinking_budget_tokens") is not None:
            runtime["thinking_budget_tokens"] = params["thinking_budget_tokens"]
        if runtime:
            out[model.model_id] = runtime
    return out


# How images are grouped into multi-image calls (2026-12-20). Manifest ids
# sort by source and class, so batches cut from id order were mostly one class
# from one source (15 of 20 batches of ten on a 200-image benchmark run), and a
# judge reading ten AI images side by side is not reading production traffic.
# "mixed" (default) orders the images by a fixed hash of their id before
# cutting batches: the same images always land in the same batches, with no
# grouping by source or class. "id" keeps the old order.
BATCH_ORDERS = ("mixed", "id")
DEFAULT_BATCH_ORDER = "mixed"
_BATCH_ORDER_SALT = "rush-batch-order-v1:"


def _initial_manifest(
    *,
    run_id: str,
    started_at: str,
    sample_manifest_rel: str,
    sample_ids: list[str],
    models: list[ModelSpec],
    policy_graph_version: str,
    prompt_version: str,
    sampling_version: str,
    split: str | None,
    limit: int | None,
    concurrency: int,
    expected_calls: int,
    dry_run: bool,
    batch_size: int = 20,
    batch_order: str = DEFAULT_BATCH_ORDER,
    batch_size_overrides: dict[str, int] | None = None,
    effective_batches: int = 0,
    reasoning_effort: str | None = None,
    area: str = "Generative_AI",
    policy_version: str = "v0.1",
    compressed_policy_models: list[str] | None = None,
    policy_render_chars: dict | None = None,
) -> dict:
    manifest: dict = {
        "run_id": run_id,
        "started_at": started_at,
        "finished_at": None,
        "status": "running",
        "sample_manifest_path": sample_manifest_rel,
        "sample_ids": sample_ids,
        "model_runtime_config": _model_runtime_config(
            models,
            reasoning_effort=reasoning_effort,
        ),
        "models": [
            {
                k: v
                for k, v in {
                    "model_id": m.model_id,
                    "phase": m.phase,
                    "params": m.params,
                    "resolved_temperature": (
                        m.resolved_temperature
                        if m.resolved_temperature is not None
                        else resolve_temperature(m.model_id)
                    ),
                }.items()
                if v is not None or k in {"model_id", "resolved_temperature"}
            }
            for m in models
        ],
        "area": area,
        "policy_version": policy_version,
        "policy_graph_version": policy_graph_version,
        "prompt_version": prompt_version,
        "sampling_version": sampling_version,
        "concurrency": concurrency,
        "batch_size": batch_size,
        "batch_order": batch_order,
        **({"batch_size_overrides": dict(batch_size_overrides)} if batch_size_overrides else {}),
        "effective_batches": effective_batches,
        "image_prep": {
            "longest_edge_px": IMAGE_PREP_LONGEST_EDGE_PX,
            "format": IMAGE_PREP_FORMAT,
            "quality": IMAGE_PREP_QUALITY,
            "helper_module": IMAGE_PREP_HELPER,
        },
        "totals": {
            "expected_calls": expected_calls,
            "completed_calls": 0,
            "errored_calls": 0,
        },
        "dry_run": dry_run,
        **own_card_on_record(m.model_id for m in models),
        # Until 31 December 2026 Google's models got the fixed instruction behind a single picture, with the question.
        **({"google_system_text": True} if picture_first(batch_size, prompt_version, area)
           and any(m.model_id.startswith("google/") for m in models) else {}),
    }
    if split is not None:
        manifest["split"] = split
    if limit is not None:
        manifest["limit"] = limit
    if compressed_policy_models:
        # Policy-rendering × judge-scale axis: which judges labeled under the
        # deterministic digest instead of the full bundle, and both renders'
        # sizes — the run is only comparable/reproducible with this recorded.
        manifest["compressed_policy_models"] = sorted(compressed_policy_models)
        if policy_render_chars:
            manifest["policy_render_chars"] = policy_render_chars
    return manifest


def _coerce_models(models: Iterable[str | ModelSpec]) -> list[ModelSpec]:
    out: list[ModelSpec] = []
    seen: set[str] = set()
    for m in models:
        spec = m if isinstance(m, ModelSpec) else ModelSpec(model_id=m)
        if spec.model_id in seen:
            continue
        seen.add(spec.model_id)
        out.append(spec)
    out.sort(key=lambda s: s.model_id)
    return out


def _chunked(
    items: list[tuple[SampleRecord, ModelSpec]],
    size: int,
) -> list[list[tuple[SampleRecord, ModelSpec]]]:
    chunks = [items[i : i + size] for i in range(0, len(items), size)]
    # Preserve the order and request cap without a one-image tail (e.g. 10, 9, 2).
    if size >= 3 and len(chunks) >= 2 and len(chunks[-1]) == 1:
        chunks[-1].insert(0, chunks[-2].pop())
    return chunks




def parse_batch_size_for(text: str | None) -> dict[str, int]:
    """``"model=N,model=N"`` -> ``{model: N}`` (images per call for those
    judges only; 2026-12-20: Gemini 3.1 Flash-Lite lost 14 of 200 images
    at 10 per call in mixed batches, while Luna gained)."""
    out: dict[str, int] = {}
    for part in (text or "").split(","):
        part = part.strip()
        if not part:
            continue
        model, sep, size = part.rpartition("=")
        if not sep or not model.strip():
            raise ValueError(f"expected model=N, got {part!r}")
        try:
            n = int(size)
        except ValueError as exc:
            raise ValueError(f"images per call must be a whole number, got {part!r}") from exc
        if n < 1:
            raise ValueError(f"images per call must be >= 1, got {part!r}")
        out[model.strip()] = n
    return out


def _mixed_order(selected: list[SampleRecord]) -> list[SampleRecord]:
    return sorted(selected, key=lambda r: hashlib.sha256(
        (_BATCH_ORDER_SALT + r.sample_id).encode("utf-8")).hexdigest())


def reads_alone(model_id: str) -> bool:
    """Whether this model gets every image in a request of its own, whatever a run asks for."""
    return model_id.startswith("local/") or (
        decisions.is_decision_model(model_id) and not decisions.takes_several_images(model_id))


def _model_batch_size(model_id: str, default: int, overrides: dict[str, int]) -> int:
    """Use the same grouping for dispatch and for verdict-cache eligibility."""
    return 1 if reads_alone(model_id) else overrides.get(model_id, default)


def _build_work_batches(
    selected: list[SampleRecord],
    model_specs: list[ModelSpec],
    *,
    batch_size: int,
    batch_order: str = DEFAULT_BATCH_ORDER,
    batch_size_overrides: dict[str, int] | None = None,
) -> list[list[tuple[SampleRecord, ModelSpec]]]:
    """Build deterministic logical provider batches.

    One image per call for every judge intentionally preserves the
    historical sample-major dispatch order byte-for-byte. Larger batches
    group by model because one provider batch call can only target one
    concrete model. Local models keep singleton dispatch even when API models
    are batched. ``batch_size_overrides`` sets images per call for named
    judges. ``batch_order`` (:data:`BATCH_ORDERS`) says which images share a
    call.
    """
    if batch_order not in BATCH_ORDERS:
        raise ValueError(f"batch_order must be one of {BATCH_ORDERS}")
    overrides = dict(batch_size_overrides or {})
    sizes = {
        spec.model_id: _model_batch_size(spec.model_id, batch_size, overrides)
        for spec in model_specs
    }
    if all(n == 1 for n in sizes.values()):
        return [[(s, m)] for s in selected for m in model_specs]

    ordered = _mixed_order(selected) if batch_order == "mixed" else selected
    batches: list[list[tuple[SampleRecord, ModelSpec]]] = []
    for spec in model_specs:
        model_pairs = [(sample, spec) for sample in ordered]
        batches.extend(_chunked(model_pairs, sizes[spec.model_id]))
    return batches


def _interleave_lane_batches(
    entries: list[tuple[int, list[tuple[SampleRecord, ModelSpec]]]],
) -> list[tuple[int, list[tuple[SampleRecord, ModelSpec]]]]:
    """Round-robin a lane's batches across its models (fair scheduling).

    ``_build_work_batches`` emits batches model-major (all of model A, then
    all of model B). Submitted as-is to a shared hosted-provider lane, model
    B's first call would not start until model A's queue drained — two OpenAI
    judges ran head-to-tail in production (the second judge's first call
    started the second the first judge's last call finished). Interleaving
    A0, B0, A1, B1, … keeps every model in flight from the first wave.
    Per-model batch order and batch indices (the cost-ledger key) are
    preserved; model order is sorted for determinism.
    """
    by_model: dict[str, list[tuple[int, list[tuple[SampleRecord, ModelSpec]]]]] = {}
    for entry in entries:
        by_model.setdefault(entry[1][0][1].model_id, []).append(entry)
    queues = [by_model[model_id] for model_id in sorted(by_model)]
    interleaved: list[tuple[int, list[tuple[SampleRecord, ModelSpec]]]] = []
    for wave in zip_longest(*queues):
        interleaved.extend(entry for entry in wave if entry is not None)
    return interleaved


def _fatal_error_reason(summary: RunSummary) -> str | None:
    """Return a run-level failure reason for completed runs without usable coverage."""
    if summary.expected_calls > 0 and summary.completed_calls == 0:
        return "all calls failed"

    failed_models = [
        model_id
        for model_id, expected in sorted(summary.per_model_expected.items())
        if expected > 0
        and summary.per_model_completed.get(model_id, 0) == 0
        and summary.per_model_errored.get(model_id, 0) >= expected
    ]
    if failed_models:
        return "all calls failed for model(s): " + ", ".join(failed_models)
    return None


def run_completed_with_results(summary: RunSummary) -> bool:
    """True when the pass produced at least one usable label and has no fatal gap."""
    return summary.completed_calls > 0 and _fatal_error_reason(summary) is None


def _request_sizes(responses: list[LabelResponse]) -> Counter[int] | None:
    """Count provider attempts once per request, before any parse retries.

    A direct label() call covers one image. A batch_label() call may itself
    fan out, so never infer its physical grouping from the scheduler. Each
    actual request must describe its size consistently on all its replies.
    """
    sizes: Counter[int] = Counter()
    index = 0
    while index < len(responses):
        response = responses[index]
        if not isinstance(response.raw_provider_payload, dict):
            return None
        size = response.raw_provider_payload.get(
            "request_image_count", 1 if len(responses) == 1 else None
        )
        attempts = response.attempts
        if (type(size) is not int or size <= 0 or index + size > len(responses)
                or type(attempts) is not int or attempts <= 0):
            return None
        for other in responses[index + 1:index + size]:
            if not isinstance(other.raw_provider_payload, dict):
                return None
            reported = other.raw_provider_payload.get("request_image_count")
            if type(reported) is not int or reported != size or other.attempts != attempts:
                return None
        sizes[size] += attempts
        index += size
    return sizes or None


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def run_labeling(
    *,
    models: Iterable[str | ModelSpec],
    sample_manifest_path: Path | None = None,
    samples: Iterable[SampleRecord] | None = None,
    split: str | None = None,
    limit: int | None = None,
    sample_ids: Iterable[str] | None = None,
    runs_root: Path | None = None,
    policy_graph_dir: Path | None = None,
    policy_graph_version: str = DEFAULT_POLICY_GRAPH_VERSION,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    sampling_version: str = "genai-gold-sampling-v1",
    client_factory: ClientFactory = deterministic_fake_factory,
    concurrency: int = 1,
    batch_size: int | None = None,
    allow_holdout: bool = False,
    run_id: str | None = None,
    dry_run: bool = True,
    reasoning_effort: str | None = None,
    area: str | None = None,
    policy_version: str | None = None,
    compressed_models: frozenset[str] | set[str] | None = None,
    label_cache: bool = False,
    batch_order: str = DEFAULT_BATCH_ORDER,
    batch_size_overrides: dict[str, int] | None = None,
    stored_answers: Iterable[Path] = (),
    half_price: dict | None = None,
    parts: Path | None = None,
) -> RunSummary:
    """Execute one labeling run.

    Defaults are intentionally safe: ``client_factory`` is the deterministic
    fake and ``dry_run=True``. The CLI flips ``dry_run=False`` only after
    real provider clients are wired by X1 and Pista approves spend.

    ``compressed_models``: judge ids that label under the deterministic
    structural digest of the policy bundle instead of the full render (small
    judges measurably collapse under the full bundle — see
    :mod:`pipeline.policy_render`). Per-judge, so the policy-rendering ×
    judge-scale axis is a recorded property of every run.

    ``label_cache``: singleton judges can reuse (image, prompt, model) keys
    already sampled enough times (see :mod:`pipeline.label_cache` — 3 live
    rounds for temp != 0 judges, 1 for temp == 0). Live runs only: dry runs
    never touch the database, per the standing dry-run contract. Fail-open —
    a missing/unreachable Postgres disables the cache and the run proceeds
    fully live, with the reason recorded in the manifest.

    ``stored_answers``: vote files of earlier runs that asked the same question about the same images. Their
    answers are taken over at no cost, and only the other images go to a judge (:mod:`pipeline.stored_answers`).
    Each image needs a request of its own, because the images of a shared one change each other's answers.

    ``half_price``: what the manifest says about the batches that the clients of this run have their answers from
    (:mod:`pipeline.providers.anthropic_batches`), or about Google's tier (:class:`.gemini_client.Flex`), which
    counts in it until the run has ended.

    ``parts``: a file that says which labeled pictures and lines go along with each image, behind those of the
    policy (:mod:`pipeline.experiment.look_again`). The run keeps a copy.
    """
    run_area = normalize_policy_area(area) if area is not None else area_from_policy_version(policy_graph_version)
    digit_brief = run_area in DIGIT_IMAGE_AREAS and prompt_version in (kg_label.BRIEF, kg_label.LABEL_ONLY)
    if batch_size is None:
        batch_size = 10 if digit_brief else 20
    if concurrency < 1:
        raise ValueError(f"concurrency must be >= 1, got {concurrency}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    model_specs = _coerce_models(models)
    if not model_specs:
        raise ValueError("no models supplied")

    # 1. Resolve samples (deterministic ordering applied inside select_samples).
    if samples is None:
        records = load_records(sample_manifest_path)
    else:
        records = list(samples)
    selected = select_samples(records, split=split, limit=limit, sample_ids=sample_ids)
    if not selected:
        raise ValueError("no samples matched the selection (split/limit/sample_ids)")
    selected_sampling_versions = sorted({r.sampling_version for r in selected if r.sampling_version})
    if len(selected_sampling_versions) == 1:
        sampling_version = selected_sampling_versions[0]

    selected_holdout_splits = sorted({r.split for r in selected if r.split in HOLDOUT_SPLITS})
    if selected_holdout_splits and not allow_holdout:
        raise PermissionError(
            "refusing to run against locked benchmark (test) split(s) "
            f"{', '.join(selected_holdout_splits)!r} without allow_holdout=True"
        )

    # 2. Resolve paths + run_id + policy markdown.
    rid = run_id or mint_run_id()
    paths = run_paths(rid, runs_root=runs_root)
    paths.ensure()

    if prompt_version == kg_label.VERSION and run_area != "Generative_AI":
        raise ValueError(f"{prompt_version} requires Generative_AI")
    if prompt_version == kg_label.BRIEF and decisions.gives_reasons(s.model_id for s in model_specs):
        kg_label.encoding()
    manifest_policy_version = policy_version or (
        policy_graph_version.removeprefix(f"{run_area}.")
        if policy_graph_version.startswith(f"{run_area}.")
        else policy_graph_version
    )

    policy_dir = policy_graph_dir or DEFAULT_POLICY_GRAPH_DIR
    policy_markdown = load_policy_markdown(policy_dir)
    policy_examples = _policy_examples(policy_markdown, prompt_version)
    part_of: dict[str, look_again.Part] = {}
    nothing = look_again.Part()
    if parts is not None:
        if batch_size != 1 or batch_size_overrides or prompt_version not in (kg_label.BRIEF, kg_label.LABEL_ONLY):
            raise ValueError("a part of its own for each image needs one image per request and a brief judge prompt")
        part_of = look_again.read(parts, records, [r.sample_id for r in selected])
        shutil.copyfile(parts, paths.root / "parts.jsonl")
    if digit_brief:
        if compressed_models:
            raise ValueError("MNIST brief judgments require the original digit boundary text")
        kg_label.check_start(policy_markdown, run_area)
    compressed_ids = frozenset(compressed_models or ())
    unknown_compressed = compressed_ids - {s.model_id for s in model_specs}
    if unknown_compressed:
        raise ValueError(
            "compressed_models not in this run's panel: "
            + ", ".join(sorted(unknown_compressed))
        )
    # Digested ONCE per run — deterministic projection of the same bundle, so
    # (policy version, render) still pins the exact prompt bytes per judge.
    policy_markdown_compressed = (
        compress_policy_markdown(policy_markdown) if compressed_ids else ""
    )

    overrides = dict(batch_size_overrides or {})
    unknown_overrides = set(overrides) - {s.model_id for s in model_specs}
    if unknown_overrides:
        raise ValueError("batch_size_overrides not in this run's panel: "
                         + ", ".join(sorted(unknown_overrides)))
    if any(n < 1 for n in overrides.values()):
        raise ValueError("batch_size_overrides must be >= 1")

    # Cross-run label cache: per-judge content-derived prompt fingerprint
    # (hashes the exact render this judge sees, so full vs compressed split
    # naturally) + per-judge sampling requirement from resolved temperature.
    cache: LabelCache | None = None
    prompt_fp: dict[str, str] = {}
    samples_required: dict[str, int] = {}
    # The compact study always requests fresh verdicts, including singleton
    # groups. Provider-side reuse of identical policy prefixes is independent.
    if label_cache and not dry_run and prompt_version not in kg_label.VERSIONS:
        run_ontology = get_ontology(run_area)
        for spec in model_specs:
            # A cached verdict would change its neighbours' prompts. Never
            # read or seed the singleton cache for a batched judge, even on
            # a one-image tail. Provider prompt caching remains independent.
            if _model_batch_size(spec.model_id, batch_size, overrides) != 1:
                continue
            spec_temperature = (
                spec.resolved_temperature
                if spec.resolved_temperature is not None
                else resolve_temperature(spec.model_id)
            )
            prompt_fp[spec.model_id] = prompt_fingerprint(
                area=run_area,
                prompt_version=prompt_version,
                system_prompt=run_ontology.system_prompt,
                user_instructions=run_ontology.user_instructions,
                response_schema=run_ontology.response_schema,
                policy_markdown=(
                    policy_markdown_compressed
                    if spec.model_id in compressed_ids
                    else policy_markdown
                ),
                max_image_size=run_ontology.max_image_size,
                jpeg_quality=IMAGE_PREP_QUALITY,
                temperature=spec_temperature,
                reasoning_effort=reasoning_effort,
                model_params=spec.params or {},
            )
            samples_required[spec.model_id] = required_samples(spec_temperature)
        if prompt_fp:
            cache = LabelCache()
    abstain_sentinel = get_ontology(run_area).abstain_label

    sample_manifest_path = sample_manifest_path or DEFAULT_SAMPLE_MANIFEST
    try:
        sample_manifest_rel = str(sample_manifest_path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        sample_manifest_rel = str(sample_manifest_path)

    sample_ids_sorted = [r.sample_id for r in selected]
    expected = len(sample_ids_sorted) * len(model_specs)
    batches = _build_work_batches(selected, model_specs, batch_size=batch_size,
                                  batch_order=batch_order,
                                  batch_size_overrides=overrides)
    effective_batches = len(batches)
    started_at = _utcnow_iso()

    # 3. Write initial run manifest (validated).
    manifest = _initial_manifest(
        run_id=rid,
        started_at=started_at,
        sample_manifest_rel=sample_manifest_rel,
        sample_ids=sample_ids_sorted,
        models=model_specs,
        area=run_area,
        policy_version=manifest_policy_version,
        policy_graph_version=policy_graph_version,
        prompt_version=prompt_version,
        sampling_version=sampling_version,
        split=split,
        limit=limit,
        concurrency=concurrency,
        batch_size=batch_size,
        batch_order=batch_order,
        batch_size_overrides=overrides,
        effective_batches=effective_batches,
        expected_calls=expected,
        dry_run=dry_run,
        reasoning_effort=reasoning_effort,
        compressed_policy_models=sorted(compressed_ids),
        policy_render_chars=(
            {"full": len(policy_markdown),
             "compressed": len(policy_markdown_compressed)}
            if compressed_ids else None
        ),
    )
    if parts is not None:
        manifest["parts"] = hashlib.sha256(parts.read_bytes()).hexdigest()
    stored: StoredAnswers | None = None
    if stored_answers := list(stored_answers):
        if batch_size != 1 or overrides or prompt_version not in kg_label.VERSIONS:
            raise ValueError("stored answers need one image per request and a brief judge prompt")
        stored = StoredAnswers(stored_answers, like={key: manifest.get(key) for key in ASKED_ALIKE},
                               labels=task_for_area(run_area).classes)
        manifest["stored_answers"] = {"runs": stored.runs, "used": 0}
    if half_price is not None:
        manifest["half_price"] = half_price
    persistence.write_run_manifest(paths, manifest)

    # 4. Dispatch logical batches deterministically.
    summary = RunSummary(
        run_id=rid,
        paths=paths,
        expected_calls=expected,
        started_at=started_at,
        dry_run=dry_run,
        batch_size=batch_size,
        effective_batches=effective_batches,
        per_model_expected={spec.model_id: len(selected) for spec in model_specs},
        per_model_completed={spec.model_id: 0 for spec in model_specs},
        per_model_errored={spec.model_id: 0 for spec in model_specs},
    )

    # Per-batch cost ledger (batch_index -> record). Keyed by index so the
    # manifest stays deterministic regardless of concurrent completion order.
    batch_costs: dict[int, dict] = {}
    cost_lock = threading.Lock()
    request_sizes = {spec.model_id: Counter() for spec in model_specs}
    unverified_groups: Counter[str] = Counter()

    def _observe_requests(model_id: str, responses: list[LabelResponse]) -> None:
        if dry_run:
            return
        sizes = _request_sizes(responses)
        with cost_lock:
            if sizes is None:
                unverified_groups[model_id] += 1
            else:
                request_sizes[model_id].update(sizes)

    # Per-provider client cache. Concurrency is enforced structurally by the
    # per-lane executors below (one executor per hosted provider bucket / per
    # distinct local model), each sized to its own cap. This replaces the old
    # single-pool + in-worker-semaphore design, which let a slow local lane
    # park worker slots and starve hosted lanes (head-of-line blocking).
    client_cache: dict[str, LabelClient] = {}
    cache_lock = threading.Lock()

    def _client_for(spec: ModelSpec) -> LabelClient:
        with cache_lock:
            if spec.model_id not in client_cache:
                client_cache[spec.model_id] = client_factory(spec)
            return client_cache[spec.model_id]

    write_lock = threading.Lock()  # keeps JSONL appends from interleaving

    # Durable per-image cost ledger rows (X1). Written to costs.jsonl with
    # LIVE registry rates + pricing_version so future analysis has current,
    # self-describing cost data (not stale historical cost_usd).
    cost_rows: list[dict] = []

    def _persist_response(
        response: LabelResponse,
        batch_index: int = 0,
        cache_meta: dict | None = None,
        taken_from: str | None = None,
    ) -> bool:
        if response.cost_usd is None:
            response.cost_usd = compute_call_cost(
                response.model_id,
                response.input_tokens,
                response.output_tokens,
                image_count=1,
                cached_input_tokens=response.cached_input_tokens,
                cache_creation_input_tokens=response.cache_creation_input_tokens,
                request_input_tokens=response.request_input_tokens,
            )

        # If the client returned a populated `error`, persist as failure.
        if response.error:
            # Only retain a local failure category. Never persist a provider
            # reply, image or free-form error in the supplemental record.
            detail = (response.raw_provider_payload or {}).get("batch_parse_failure")
            record = None
            if response.error == "parse_failed" and detail in (
                "max_tokens", "refusal", "model_context_window_exceeded", "unexpected_stop",
                "empty_text", "invalid_json", "wrong_envelope", "blocked", *decisions.NO_ANSWER,
            ):
                record = {"batch_index": batch_index, "batch_parse_failure": detail}
                # The provider's own name for the block, such as PROHIBITED_CONTENT.
                code = str((response.raw_provider_payload or {}).get("block_reason") or "")
                if re.fullmatch(r"[A-Z_]{1,40}", code):
                    record["block_reason"] = code
            # What a model on a card of our own said is ours to keep. It shows why no answer was found in it.
            if said := (response.raw_provider_payload or {}).get("own_reply"):
                record = {"batch_index": batch_index, **(record or {}), "reply": said}
            with write_lock:
                persistence.append_error(
                    paths,
                    stage="provider_call",
                    image_id=response.image_id,
                    model_id=response.model_id,
                    reason=response.error,
                    record=record,
                    attempts=max(1, response.attempts),
                )
            _book_billed_failure(response, batch_index)
            return False

        try:
            llm_output = _build_llm_output(response, prompt_version=prompt_version, area=run_area)
            label_vote = _build_label_vote(
                response,
                run_id=rid,
                policy_graph_version=policy_graph_version,
                prompt_version=prompt_version,
            )
            if cache_meta:
                # Auditability contract: a served majority-of-N label is
                # denoised relative to a fresh single-shot sample, so every
                # cached vote says so — and carries the intra-rater flip rate.
                llm_output["label_cache"] = dict(cache_meta)
                label_vote["label_cache"] = dict(cache_meta)
            if (response.raw_provider_payload or {}).get("put_in_order"):
                llm_output["reply"] = response.raw_provider_payload["own_reply"]
            if taken_from:
                llm_output["taken_from"] = label_vote["taken_from"] = taken_from
                with cost_lock:
                    manifest["stored_answers"]["used"] += 1
            with write_lock:
                persistence.append_llm_output(
                    paths,
                    llm_output,
                    image_id=response.image_id,
                    model_id=response.model_id,
                )
                persistence.append_label_vote(paths, label_vote)
                if cache_meta or taken_from:
                    # No provider call happened: no cost row (zero-token rows
                    # would pollute the speed/cost ledgers).
                    return True
                # Durable, analysis-ready cost row: LIVE registry rates +
                # pricing_version (recomputed, not the possibly-stale
                # provider/response cost).
                cost_row = build_cost_row(
                    run_id=rid,
                    batch_index=batch_index,
                    image_id=response.image_id,
                    model_id=response.model_id,
                    input_tokens=response.input_tokens,
                    output_tokens=response.output_tokens,
                    latency_ms=response.latency_ms,
                    recorded_at=_utcnow_iso(),
                    cached_input_tokens=response.cached_input_tokens,
                    cache_creation_input_tokens=response.cache_creation_input_tokens,
                    request_input_tokens=response.request_input_tokens,
                    # Batched calls were priced once for the whole prompt.
                    # Retain the exact share even for indivisible token counts.
                    cost_usd=response.cost_usd if response.request_input_tokens is not None else None,
                )
                persistence.append_cost_row(paths, cost_row)
                cost_rows.append(cost_row)
            return True
        except persistence.PersistenceError:
            # The provider charged for a reply even if our vote schema
            # rejected it. Cache hits and stored answers never reached the provider.
            if not (cache_meta or taken_from):
                _book_billed_failure(response, batch_index)
            return False

    def _book_billed_failure(response: LabelResponse, batch_index: int) -> float:
        """Put a call that reached the provider but produced no vote (for
        example a reply cut off by the output cap) into the cost ledger.
        Returns its cost (0.0 when the provider reported no usage)."""
        if response.cost_usd is None:
            response.cost_usd = compute_call_cost(
                response.model_id,
                response.input_tokens,
                response.output_tokens,
                image_count=1,
                cached_input_tokens=response.cached_input_tokens,
                cache_creation_input_tokens=response.cache_creation_input_tokens,
                request_input_tokens=response.request_input_tokens,
            )
        if (response.input_tokens is None and response.output_tokens is None
                and not response.cost_usd and not response.cached_input_tokens
                and not response.cache_creation_input_tokens):
            return 0.0
        cost_row = build_cost_row(
            run_id=rid,
            batch_index=batch_index,
            image_id=response.image_id,
            model_id=response.model_id,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            latency_ms=response.latency_ms,
            recorded_at=_utcnow_iso(),
            cached_input_tokens=response.cached_input_tokens,
            cache_creation_input_tokens=response.cache_creation_input_tokens,
            request_input_tokens=response.request_input_tokens,
            cost_usd=response.cost_usd,
        )
        cost_row["error"] = response.error or "discarded"
        # The words of our own model, as in errors.jsonl. That file has only its last reply about an image.
        if said := (response.raw_provider_payload or {}).get("own_reply"):
            cost_row["reply"] = said
        with write_lock:
            persistence.append_cost_row(paths, cost_row)
            cost_rows.append(cost_row)
        # Same source as a vote's share of its batch total.
        return float(response.cost_usd or 0.0)

    def _record_batch_cost(
        batch_index: int,
        model_id: str,
        images: int,
        cost: float | None,
    ) -> None:
        with cost_lock:
            batch_costs[batch_index] = {
                "batch_index": batch_index,
                "model_id": model_id,
                "images": images,
                "cost_usd": cost,
                "cost_per_image_usd": (
                    (cost / images) if (cost is not None and images > 0) else None
                ),
            }

    def _process_batch(
        batch_index: int,
        batch: list[tuple[SampleRecord, ModelSpec]],
    ) -> tuple[str, int, int]:
        # Every batch is homogeneous by model/provider (except historical
        # singleton batches, where homogeneity is trivially true). No semaphore
        # here: the owning lane executor caps this batch's concurrency, so a
        # blocked call only ties up its own lane's worker(s), never another
        # lane's.
        _, spec = batch[0]
        # Per-judge render: flagged judges get the deterministic digest, the
        # rest the full bundle (batches are homogeneous by model).
        batch_policy = (
            policy_markdown_compressed
            if spec.model_id in compressed_ids
            else policy_markdown
        )

        # Label cache: serve every (image, prompt, model) key already sampled
        # to its requirement; only the rest go to the provider. The manifest
        # sample sha256 is the cache identity — samples without one (older
        # manifests) simply stay live.
        completed = 0
        errored = 0
        fp = prompt_fp.get(spec.model_id, "")
        live_positions = list(range(len(batch)))
        if cache is not None and fp:
            live_positions = []
            for pos, (sample, _model_spec) in enumerate(batch):
                voted = (
                    cache.lookup(
                        sample.sha256,
                        fp,
                        spec.model_id,
                        required=samples_required[spec.model_id],
                    )
                    if sample.sha256
                    else None
                )
                if voted is None:
                    live_positions.append(pos)
                    continue
                cache_meta = {
                    "hit": True,
                    "n_samples": voted["n_samples"],
                    "flip_rate": voted["flip_rate"],
                    "labels": voted["labels"],
                    "prompt_sha256": fp,
                }
                served = _response_from_cached(
                    sample.sample_id, spec.model_id, serve_payload(voted)
                )
                if _persist_response(
                    served, batch_index=batch_index, cache_meta=cache_meta
                ):
                    completed += 1
                else:
                    errored += 1
        if stored is not None and (answer := stored.of(spec.model_id, batch[0][0].sample_id)):
            live_positions = []
            response, run = answer
            if _persist_response(response, batch_index=batch_index, taken_from=run):
                completed += 1
            else:
                errored += 1
        if not live_positions:
            _record_batch_cost(batch_index, spec.model_id, len(batch), 0.0)
            return spec.model_id, completed, errored

        live_pairs = [batch[pos] for pos in live_positions]
        requests = [
            _build_request(
                sample,
                model_spec,
                policy_markdown=kg_label.with_lines(batch_policy, part_of.get(sample.sample_id, nothing).lines),
                policy_graph_version=policy_graph_version,
                prompt_version=prompt_version,
                area=run_area,
                examples=(*policy_examples, *part_of.get(sample.sample_id, nothing).pictures),
                pictures_first=picture_first(_model_batch_size(spec.model_id, batch_size, overrides),
                                             prompt_version, run_area, spec.model_id),
            )
            for sample, model_spec in live_pairs
        ]
        try:
            client = _client_for(spec)
            if len(requests) == 1:
                responses = [client.label(requests[0])]
            else:
                batch_method = getattr(client, "batch_label", None)
                if callable(batch_method):
                    responses = list(batch_method(requests))
                else:
                    responses = [client.label(request) for request in requests]
        except Exception as exc:  # client raised; treat each image as a hard error.
            _observe_requests(spec.model_id, [])
            with write_lock:
                for sample, model_spec in live_pairs:
                    persistence.append_error(
                        paths,
                        stage="provider_call",
                        image_id=sample.sample_id,
                        model_id=model_spec.model_id,
                        reason=f"{type(exc).__name__}: {exc}",
                    )
            _record_batch_cost(batch_index, spec.model_id, len(batch), None)
            return spec.model_id, completed, errored + len(live_pairs)

        if len(responses) != len(requests):
            _observe_requests(spec.model_id, [])
            with write_lock:
                for sample, model_spec in live_pairs:
                    persistence.append_error(
                        paths,
                        stage="provider_call",
                        image_id=sample.sample_id,
                        model_id=model_spec.model_id,
                        reason=(
                            "provider returned mismatched batch size: "
                            f"expected {len(requests)}, got {len(responses)}"
                        ),
                    )
            _record_batch_cost(batch_index, spec.model_id, len(batch), None)
            return spec.model_id, completed, errored + len(live_pairs)

        _observe_requests(spec.model_id, responses)
        responses, replaced = ask_again(client, requests, responses, observe=_observe_requests)

        batch_cost: float | None = None
        for failed in replaced:
            billed = _book_billed_failure(failed, batch_index)
            if billed:
                batch_cost = (batch_cost or 0.0) + billed
        for pos, response in zip(live_positions, responses):
            if _persist_response(response, batch_index=batch_index):
                completed += 1
                if response.cost_usd is not None:
                    batch_cost = (batch_cost or 0.0) + float(response.cost_usd)
                if (
                    cache is not None
                    and fp
                    and response.error is None
                    and response.label != abstain_sentinel
                ):
                    # Store the same llm-output projection we persist, so a
                    # future served vote is byte-equivalent to this one.
                    sample = batch[pos][0]
                    if sample.sha256:
                        cache.store(
                            sample.sha256,
                            fp,
                            spec.model_id,
                            _build_llm_output(response),
                            area=run_area,
                            policy_graph_version=policy_graph_version,
                            prompt_version=prompt_version,
                            policy_render=(
                                "compressed"
                                if spec.model_id in compressed_ids
                                else "full"
                            ),
                            run_id=rid,
                        )
            else:
                errored += 1
                if response.cost_usd:
                    batch_cost = (batch_cost or 0.0) + float(response.cost_usd)
        _record_batch_cost(batch_index, spec.model_id, len(batch), batch_cost)
        return spec.model_id, completed, errored

    # One lane at concurrency 1 runs inline. With more than one lane (two
    # local models on their own cards, or two providers) the lanes still run
    # side by side: ``--concurrency`` is a per-provider (per-card) limit, so
    # its default of 1 must not make a second GPU wait for the first.
    n_lanes = len({
        _sem_key_and_size(batch[0][1].provider, batch[0][1].model_id, concurrency)[0]
        for batch in batches if batch
    })
    if concurrency == 1 and n_lanes <= 1:
        for batch_index, batch in enumerate(batches):
            model_id, completed, errored = _process_batch(batch_index, batch)
            summary.completed_calls += completed
            summary.errored_calls += errored
            summary.per_model_completed[model_id] += completed
            summary.per_model_errored[model_id] += errored
    else:
        # Per-lane executors: one dedicated ThreadPoolExecutor per lane, where a
        # lane is a hosted provider bucket (key=provider, size=concurrency) or a
        # distinct local model (key=model_id, size=local_at_once()).
        # Every lane runs concurrently with every other lane, and each lane is
        # sized to its own cap. Because a batch only ever occupies a worker in
        # its OWN lane's executor, a slow/blocked local lane can never hold
        # worker slots belonging to another lane — no head-of-line blocking, no
        # cross-lane starvation. This structurally replaces the old shared-pool
        # + in-worker-semaphore design.
        lanes: dict[str, list[tuple[int, list[tuple[SampleRecord, ModelSpec]]]]] = {}
        lane_size: dict[str, int] = {}
        for batch_index, batch in enumerate(batches):
            spec = batch[0][1]
            key, size = _sem_key_and_size(spec.provider, spec.model_id, concurrency)
            lanes.setdefault(key, []).append((batch_index, batch))
            lane_size[key] = size

        executors: list[ThreadPoolExecutor] = []
        futures: list[Future] = []
        try:
            for key, lane_batches in lanes.items():
                # Fair scheduling within the lane: interleave across models so
                # a second judge from the same provider starts immediately,
                # and size the pool per model so it does not halve the first
                # judge's in-flight calls. Local lanes are keyed per model
                # (n_models == 1), so both are no-ops there. Rate-limit
                # pushback stays handled by the clients' 429 retry/backoff.
                lane_batches = _interleave_lane_batches(lane_batches)
                n_lane_models = len({b[0][1].model_id for _, b in lane_batches})
                pool = ThreadPoolExecutor(
                    max_workers=max(1, lane_size[key] * max(1, n_lane_models)),
                    thread_name_prefix=f"lane-{key}",
                )
                executors.append(pool)
                for batch_index, batch in lane_batches:
                    futures.append(pool.submit(_process_batch, batch_index, batch))
            for fut in futures:
                model_id, completed, errored = fut.result()
                summary.completed_calls += completed
                summary.errored_calls += errored
                summary.per_model_completed[model_id] += completed
                summary.per_model_errored[model_id] += errored
        finally:
            for pool in executors:
                pool.shutdown(wait=True)

    # 5. Finalize manifest (including per-batch + per-image cost ledger).
    summary.finished_at = _utcnow_iso()
    per_batch_costs = [batch_costs[i] for i in sorted(batch_costs)]
    summary.per_batch_costs = per_batch_costs
    known_costs = [b["cost_usd"] for b in per_batch_costs if b["cost_usd"] is not None]
    total_cost = float(sum(known_costs)) if known_costs else 0.0
    total_images = sum(
        b["images"] for b in per_batch_costs if b["cost_usd"] is not None
    )
    summary.total_cost_usd = total_cost
    # Per-LLM breakdown + pricing_version stamp from the durable ledger rows.
    ledger = rollup_cost_rows(cost_rows)
    # A fully cached model has no cost rows. A failed call may have no
    # usage. Distinguish both from missing request telemetry and never
    # expose provider payloads or individual sample identifiers here.
    empty_cost = rollup_cost_rows([])["total"]
    for model_id, sizes in request_sizes.items():
        bucket = ledger["per_model"].setdefault(model_id, empty_cost.copy())
        unknown = unverified_groups[model_id]
        bucket.update(
            physical_requests=None if unknown else sum(sizes.values()),
            multi_image_requests=None if unknown else sum(n for size, n in sizes.items() if size > 1),
            request_size_histogram={str(size): sizes[size] for size in sorted(sizes)},
            unverified_request_groups=unknown,
        )
    model_speed_summary = build_model_speed_summary(cost_rows)
    per_model_timing = build_per_model_timing_block(cost_rows)
    cost_block = {
        "total_cost_usd": total_cost,
        "cost_per_image_usd": (total_cost / total_images) if total_images else None,
        "priced_images": total_images,
        "batches_with_unknown_cost": sum(
            1 for b in per_batch_costs if b["cost_usd"] is None
        ),
        "per_batch": per_batch_costs,
        # Per-LLM breakdown (analysis-ready) recomputed from LIVE registry.
        "per_model": ledger["per_model"],
        "pricing_version": PRICING_VERSION,
        "pricing_versions_present": ledger["pricing_versions"],
    }
    persistence.write_model_speed_summary(
        paths,
        {
            "run_id": rid,
            "generated_at": summary.finished_at,
            "models": model_speed_summary,
            "per_model_timing": per_model_timing,
        },
    )
    final_manifest = dict(manifest)
    summary.fatal_error = _fatal_error_reason(summary)
    completed_with_errors = (
        summary.fatal_error is None
        and summary.completed_calls > 0
        and summary.errored_calls > 0
    )
    final_manifest["finished_at"] = summary.finished_at
    final_manifest["status"] = "failed" if summary.fatal_error else "completed"
    final_manifest["completed_with_errors"] = completed_with_errors
    if summary.fatal_error:
        final_manifest["abort_reason"] = summary.fatal_error
    final_manifest["totals"] = {
        "expected_calls": expected,
        "completed_calls": summary.completed_calls,
        "errored_calls": summary.errored_calls,
    }
    final_manifest["cost"] = cost_block
    final_manifest["per_model_timing"] = per_model_timing
    if label_cache:
        if cache is not None:
            final_manifest["label_cache"] = cache.manifest_block(
                samples_required=samples_required
            )
            if len(prompt_fp) < len(model_specs):
                final_manifest["label_cache"].setdefault(
                    "reason", "Only judges configured for one image per request can reuse labels."
                )
            summary.label_cache_hits = cache.stats["hits"]
            summary.label_cache_misses = cache.stats["misses"]
            summary.label_cache_stored = cache.stats["stored"]
        else:
            final_manifest["label_cache"] = {
                "enabled": False,
                "reason": ("dry runs never touch the label cache" if dry_run else
                           f"{prompt_version} always requests fresh labels." if prompt_version in kg_label.VERSIONS else
                           "Batched judges neither reuse nor store labels in the label cache."),
            }
    persistence.write_run_manifest(paths, final_manifest)
    return summary


__all__ = [
    "ModelSpec",
    "RunSummary",
    "DeterministicFakeClient",
    "deterministic_fake_factory",
    "run_labeling",
    "IMAGE_PREP_LONGEST_EDGE_PX",
    "IMAGE_PREP_FORMAT",
    "IMAGE_PREP_QUALITY",
    "IMAGE_PREP_HELPER",
    "DEFAULT_PROMPT_VERSION",
    "LOCAL_PROVIDER_TAG",
    "_sem_key_and_size",
    "_fatal_error_reason",
    "reads_alone",
    "run_completed_with_results",
]
