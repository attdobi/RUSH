"""Safety and request-validation helpers for the local RUSH web server."""
from __future__ import annotations

from datetime import datetime, timezone
import hmac
import json
import os
from pathlib import Path
import re
from typing import Any
from urllib.parse import unquote, urlsplit

from pipeline.providers.registry import MODEL_REGISTRY, local_reasoning_choices
from pipeline.web import study_images
from pipeline.web.demo_area import normalize_policy_area

_ALLOWED_SPLITS = {"dev_golden", "holdout", "all"}
_ALLOWED_MODES = {"cold_start", "warm_start"}
_ALLOWED_REASONING_EFFORTS = {"high", "xhigh"}
_POLICY_VERSION_RE = re.compile(r"^v\d+(\.\d+)?$")
DEFAULT_BATCH_SIZE = 20
# Set in the server's environment or its .env file, never in the repository.
LAUNCH_CODE_ENV = "RUSH_LAUNCH_CODE"
MIN_LAUNCH_CODE_LENGTH = 12

_STATIC_PREFIXES: tuple[tuple[str, str], ...] = (
    # /api/thumbnail 302-redirects into one of these two directories depending on
    # whether a derived thumbnail exists; both must be reachable as static GETs.
    (
        "/data/images/genai-classification/derived/thumbnails/",
        "data/images/genai-classification/derived/thumbnails",
    ),
    (
        "/data/images/genai-classification/source-datasets/",
        "data/images/genai-classification/source-datasets",
    ),
    (
        "/data/images/genai-classification/sample/",
        "data/images/genai-classification/sample",
    ),
    (
        "/data/images/genai-classification/manifests/",
        "data/images/genai-classification/manifests",
    ),
    (
        "/data/images/mnist-classification/manifests/",
        "data/images/mnist-classification/manifests",
    ),
    (
        "/data/images/mnist-classification/derived/thumbnails/",
        "data/images/mnist-classification/derived/thumbnails",
    ),
    (
        "/data/images/mnist-classification/source-datasets/",
        "data/images/mnist-classification/source-datasets",
    ),
    *((f"/{folder}/", folder) for folder in study_images.FOLDERS),
    ("/data/runs/", "data/runs"),
    ("/policy-graph/", "policy-graph"),
    ("/docs/visuals/", "docs/visuals"),
    ("/schemas/", "schemas"),
)

# Under data/runs, an entry whose name starts with "_" is not a run. "_jobs"
# holds the job state files and job logs, which record command lines and
# absolute paths of this host, and the other "_" entries are archives. The site
# is public and no page loads these as files (run status comes from /api/*),
# so they are never served.
_RUNS_URL_PREFIX = "/data/runs/"
_PRIVATE_RUN_ENTRY_PREFIX = "_"


class APIError(Exception):
    """Exception that maps cleanly onto the JSON error envelope."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.details = details or {}

    def to_payload(self) -> dict[str, Any]:
        error: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.details:
            error["details"] = self.details
        return {"error": error}


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ensure_repo_relative(repo_root: Path, candidate: Path) -> Path:
    """Resolve ``candidate`` and require it to remain under ``repo_root``."""
    root = repo_root.resolve()
    resolved = candidate.resolve()
    if not resolved.is_relative_to(root):
        raise APIError(404, "not_found", "path is outside the repository root")
    return resolved


def _ensure_under_root(root: Path, candidate: Path) -> Path:
    """Resolve ``candidate`` and require it to remain under ``root``."""
    resolved_root = root.resolve()
    resolved = candidate.resolve()
    if not resolved.is_relative_to(resolved_root):
        raise APIError(404, "not_found", "path is outside the allowed static root")
    return resolved


def _normalized_url_path(request_path: str) -> tuple[str, list[str]]:
    parsed_path = unquote(urlsplit(request_path).path)
    if "\x00" in parsed_path:
        raise APIError(400, "bad_path", "path contains a NUL byte")
    parts = [part for part in parsed_path.split("/") if part]
    if any(part.startswith(".") for part in parts):
        raise APIError(404, "not_found", "dotfile access is not allowed")
    normalized = "/" + "/".join(parts)
    if parsed_path.endswith("/") and normalized != "/":
        normalized += "/"
    return normalized, parts


def whitelisted_static_prefix(request_path: str) -> str | None:
    """Return the URL whitelist prefix matching ``request_path``, if any."""
    normalized, _parts = _normalized_url_path(request_path)
    for url_prefix, _repo_rel in _STATIC_PREFIXES:
        if normalized.startswith(url_prefix):
            return url_prefix
    return None


def safe_static_path(
    repo_root: Path,
    web_root_or_request_path: Path | str,
    request_path: str | None = None,
) -> Path:
    """Translate a URL path to an allowed read-only static file path safely.

    Generic static URLs are rooted at ``web_root``. Only explicit read-only URL
    prefixes may resolve to repository directories outside ``web_root``.
    """
    if request_path is None:
        web_root = Path(repo_root) / "web"
        request_path = str(web_root_or_request_path)
    else:
        web_root = Path(web_root_or_request_path)

    repo = repo_root.resolve()
    web = web_root.resolve()
    normalized, parts = _normalized_url_path(request_path)

    for url_prefix, repo_rel in _STATIC_PREFIXES:
        if normalized.startswith(url_prefix):
            suffix = normalized.removeprefix(url_prefix).strip("/")
            suffix_parts = [part for part in suffix.split("/") if part]
            allowed_root = (repo / repo_rel).resolve()
            candidate = allowed_root.joinpath(*suffix_parts) if suffix_parts else allowed_root
            resolved = _ensure_under_root(allowed_root, candidate)
            # A link must not lead to another image, so the file needs the name that was asked for.
            if repo_rel in study_images.FOLDERS and not (
                    suffix_parts == [resolved.name]
                    and study_images.is_open(repo, repo_rel, resolved.name)):
                raise APIError(404, "not_found", "this image is not served")
            if repo_rel.endswith(("/source-datasets", "/derived/thumbnails")) and not study_images.is_published(repo, "/".join((repo_rel, *suffix_parts))):
                raise APIError(404, "not_found", "this image is not served")
            if url_prefix == _RUNS_URL_PREFIX:
                # Check the address as asked and the file it resolves to, so a
                # link inside a run folder cannot lead back into "_jobs".
                entries = [suffix_parts[0]] if suffix_parts else []
                entries.extend(resolved.relative_to(allowed_root).parts[:1])
                if any(entry.startswith(_PRIVATE_RUN_ENTRY_PREFIX) for entry in entries):
                    raise APIError(404, "not_found", "this folder is not served")
                if any(study_images.is_closed_run(repo, allowed_root / entry) for entry in entries):
                    raise APIError(404, "not_found", "this pass opens when its final reading is complete")
            return resolved

    # Browsers resolve relative assets from /web/ and /web/index.html as /web/*.
    # Treat that route prefix as the web root instead of 404ing CSS/JS assets.
    if parts and parts[0] == "web":
        parts = parts[1:]

    rel = Path(*parts) if parts else Path(".")
    return _ensure_under_root(web, web / rel)


def read_json_body(handler, *, max_bytes: int = 64 * 1024) -> dict[str, Any]:
    raw_len = handler.headers.get("Content-Length", "0")
    try:
        length = int(raw_len)
    except ValueError as exc:
        raise APIError(400, "bad_content_length", "Content-Length must be an integer") from exc
    if length < 0 or length > max_bytes:
        raise APIError(413, "body_too_large", "request body is too large")
    raw = handler.rfile.read(length) if length else b"{}"
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise APIError(400, "bad_json", "request body must be valid JSON") from exc
    if not isinstance(payload, dict):
        raise APIError(400, "bad_request", "request JSON must be an object")
    return payload


def _require_bool_true(payload: dict[str, Any], name: str, message: str) -> None:
    if payload.get(name) is not True:
        raise APIError(400, "validation_error", message, details={"field": name})


def _validate_local_reasoning(payload: dict[str, Any]) -> dict[str, bool | str]:
    """Local model id -> reasoning level (a string the model offers) or the
    older on/off boolean."""
    raw = payload.get("local_reasoning")
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise APIError(
            400,
            "validation_error",
            "local_reasoning must be an object mapping local model ids to a reasoning level",
            details={"field": "local_reasoning"},
        )

    out: dict[str, bool | str] = {}
    for model_id, enabled in raw.items():
        if not isinstance(model_id, str) or not model_id.startswith("local/"):
            raise APIError(
                400,
                "validation_error",
                "local_reasoning keys must be local model ids",
                details={"field": "local_reasoning", "model_id": model_id},
            )
        reg_spec = MODEL_REGISTRY.get(model_id)
        if reg_spec is None or reg_spec.provider != "local":
            raise APIError(
                400,
                "unknown_model_id",
                f"unknown local model_id: {model_id}",
                details={"field": "local_reasoning", "model_id": model_id},
            )
        if isinstance(enabled, str):
            choices = local_reasoning_choices(model_id)
            if enabled not in choices:
                raise APIError(
                    400,
                    "validation_error",
                    f"local_reasoning for {model_id} must be one of {', '.join(choices)}",
                    details={"field": "local_reasoning", "model_id": model_id},
                )
        elif not isinstance(enabled, bool):
            raise APIError(
                400,
                "validation_error",
                "local_reasoning values must be a reasoning level or a boolean",
                details={"field": "local_reasoning", "model_id": model_id},
            )
        out[model_id] = enabled
    return out


def require_launch_code(body: dict[str, Any]) -> None:
    """Check the launch code on a request that writes or spends, and remove it.

    Every POST goes through here before it is routed. The code is taken out of
    ``body`` so that no handler can store it.
    """
    supplied = body.pop("launch_pin", None)
    expected = os.environ.get(LAUNCH_CODE_ENV, "").strip()
    if len(expected) < MIN_LAUNCH_CODE_LENGTH:
        raise APIError(
            503,
            "launch_code_not_set",
            "Runs and changes are turned off until a launch password is set.",
        )
    if not isinstance(supplied, str) or not supplied.strip():
        raise APIError(
            403,
            "launch_pin_required",
            "Enter the launch password.",
            details={"field": "launch_pin"},
        )
    if not hmac.compare_digest(supplied.strip().encode("utf-8"), expected.encode("utf-8")):
        raise APIError(
            403,
            "launch_pin_invalid",
            "That is not the launch password.",
            details={"field": "launch_pin"},
        )


def validate_start_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize ``POST /api/runs/start`` JSON."""
    raw_demo = payload.get("demo")
    if raw_demo is not None and not isinstance(raw_demo, str):
        raise APIError(
            400,
            "validation_error",
            "demo must be a string when provided",
            details={"field": "demo"},
        )
    raw_area = payload.get("area")
    if raw_area is not None and not isinstance(raw_area, str):
        raise APIError(
            400,
            "validation_error",
            "area must be a string when provided",
            details={"field": "area"},
        )
    try:
        area = normalize_policy_area(raw_area, demo=raw_demo)
    except ValueError as exc:
        raise APIError(
            400,
            "validation_error",
            str(exc),
            details={"field": "area"},
        ) from exc

    raw_models = payload.get("models")
    if not isinstance(raw_models, list) or not raw_models:
        raise APIError(400, "validation_error", "models must be a non-empty list")
    models: list[str] = []
    for model in raw_models:
        if not isinstance(model, str) or not model.strip():
            raise APIError(400, "validation_error", "models must contain non-empty strings")
        model_id = model.strip()
        if model_id not in MODEL_REGISTRY:
            raise APIError(
                400,
                "unknown_model_id",
                f"unknown model_id: {model_id}",
                details={"model_id": model_id},
            )
        if model_id not in models:
            models.append(model_id)

    split = payload.get("split", "all")
    if split not in _ALLOWED_SPLITS:
        raise APIError(
            400,
            "validation_error",
            "split must be one of: all, dev_golden, holdout",
            details={"field": "split"},
        )

    mode = payload.get("mode", "cold_start")
    if mode not in _ALLOWED_MODES:
        raise APIError(
            400,
            "validation_error",
            "mode must be one of: cold_start, warm_start",
            details={"field": "mode"},
        )

    reasoning_effort = payload.get("reasoning_effort")
    if reasoning_effort is not None and (
        not isinstance(reasoning_effort, str)
        or reasoning_effort not in _ALLOWED_REASONING_EFFORTS
    ):
        raise APIError(
            400,
            "validation_error",
            "reasoning_effort must be one of: high, xhigh",
            details={"field": "reasoning_effort"},
        )

    local_reasoning = _validate_local_reasoning(payload)

    policy_version = payload.get("policy_version", "v0.1")
    if not isinstance(policy_version, str) or not _POLICY_VERSION_RE.match(policy_version):
        raise APIError(
            400,
            "validation_error",
            "policy_version must match ^v\\d+(\\.\\d+)?$",
            details={"field": "policy_version"},
        )

    _require_bool_true(
        payload,
        "allow_spend",
        "allow_spend: true is required before starting a live run",
    )
    if split in {"holdout", "all"}:
        _require_bool_true(
            payload,
            "allow_holdout",
            "allow_holdout: true is required before labeling locked holdout records (the benchmark (test) pool)",
        )

    concurrency = payload.get("concurrency", 1)
    if not isinstance(concurrency, int) or isinstance(concurrency, bool) or not (1 <= concurrency <= 4):
        raise APIError(
            400,
            "validation_error",
            "concurrency must be an integer in [1, 4]",
            details={"field": "concurrency"},
        )

    batch_size = payload.get("batch_size", DEFAULT_BATCH_SIZE)
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise APIError(
            400,
            "validation_error",
            "batch_size must be a positive integer",
            details={"field": "batch_size"},
        )

    has_limit = payload.get("limit") is not None
    has_sample_ids = payload.get("sample_ids") is not None
    if has_limit == has_sample_ids:
        raise APIError(
            400,
            "validation_error",
            "provide exactly one of limit or sample_ids",
            details={"fields": ["limit", "sample_ids"]},
        )

    limit = payload.get("limit")
    if limit is not None and (
        not isinstance(limit, int) or isinstance(limit, bool) or limit < 1
    ):
        raise APIError(
            400,
            "validation_error",
            "limit must be a positive integer",
            details={"field": "limit"},
        )

    sample_ids: str | None = None
    raw_sample_ids = payload.get("sample_ids")
    if raw_sample_ids is not None:
        if isinstance(raw_sample_ids, str):
            ids = [s.strip() for s in raw_sample_ids.split(",") if s.strip()]
        elif isinstance(raw_sample_ids, list):
            ids = []
            for item in raw_sample_ids:
                if not isinstance(item, str) or not item.strip():
                    raise APIError(
                        400,
                        "validation_error",
                        "sample_ids list must contain non-empty strings",
                    )
                ids.append(item.strip())
        else:
            raise APIError(
                400,
                "validation_error",
                "sample_ids must be a CSV string or list of strings",
                details={"field": "sample_ids"},
            )
        if not ids:
            raise APIError(400, "validation_error", "sample_ids must not be empty")
        sample_ids = ",".join(ids)

    return {
        "models": models,
        "demo": raw_demo.strip() if isinstance(raw_demo, str) and raw_demo.strip() else None,
        "area": area,
        "split": split,
        "limit": limit,
        "sample_ids": sample_ids,
        "policy_version": policy_version,
        "mode": mode,
        "reasoning_effort": reasoning_effort,
        "local_reasoning": local_reasoning,
        "compressed_models": _compressed_models(
            payload.get("compressed_models"), models
        ),
        "label_cache": payload.get("label_cache") is True,
        "allow_spend": True,
        "allow_holdout": payload.get("allow_holdout") is True,
        "concurrency": concurrency,
        "batch_size": batch_size,
    }


def validate_cascade_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate ``POST /api/runs/start-cascade`` JSON.

    The base fields (cheap-tier models, split, spend gates, ...) reuse
    ``validate_start_payload``; on top of that the cascade needs a non-empty
    ``escalate_models`` tier-2 panel, at least two cheap models (a one-model
    "consensus" never disagrees, so nothing would escalate), and a split+limit
    slice rather than explicit sample_ids.
    """
    request = validate_start_payload(payload)

    raw_escalate = payload.get("escalate_models")
    if not isinstance(raw_escalate, list) or not raw_escalate:
        raise APIError(
            400,
            "validation_error",
            "escalate_models must be a non-empty list",
            details={"field": "escalate_models"},
        )
    escalate: list[str] = []
    for model in raw_escalate:
        if not isinstance(model, str) or not model.strip():
            raise APIError(
                400,
                "validation_error",
                "escalate_models must contain non-empty strings",
                details={"field": "escalate_models"},
            )
        model_id = model.strip()
        if model_id not in MODEL_REGISTRY:
            raise APIError(
                400,
                "unknown_model_id",
                f"unknown model_id: {model_id}",
                details={"model_id": model_id},
            )
        if model_id not in escalate:
            escalate.append(model_id)

    if len(request["models"]) < 2:
        raise APIError(
            400,
            "validation_error",
            "cascade needs at least 2 cheap-tier models for a consensus signal",
            details={"field": "models"},
        )
    if request.get("sample_ids"):
        raise APIError(
            400,
            "validation_error",
            "cascade runs take split+limit; sample_ids is not supported",
            details={"field": "sample_ids"},
        )

    request["escalate_models"] = escalate
    return request


def _experiment_strategy(value: object) -> str:
    strategy = str(value or "random_misalignment")
    # Derive the allow-set from the canonical tuple so a new strategy never
    # gets 400'd here after the CLI/UI already offer it (top_importance did).
    from pipeline.experiment import STRATEGIES
    if strategy not in STRATEGIES:
        raise APIError(
            400, "validation_error",
            "strategy must be one of: " + ", ".join(STRATEGIES),
            details={"field": "strategy"},
        )
    return strategy


EXPERIMENT_IMAGES_PER_CALL = 10
_JUDGE_PROVIDERS = ("openai", "google", "anthropic")


def _experiment_provider_settings(payload: dict[str, Any], objective: str) -> dict[str, Any]:
    """Validate provider grouping both at the API boundary and before dispatch."""
    if "study_batch_n" in payload:
        # The fixed study owns its own CLI options, including request sizes.
        from . import study
        for key in ("images_per_call", "gate_reask_original_groups", "single_rule", "drafter_images",
                    "stack_size", "focused_training", "contrastive_drafter", "split_plan", "manifest",
                    *study.worker_options(payload["study_batch_n"])):
            if key in payload:
                raise APIError(400, "validation_error", f"The study fixes {key}.",
                               details={"field": key})
        return {}

    raw_area = payload.get("area")
    demo = payload.get("demo")
    try:
        area = normalize_policy_area(raw_area if isinstance(raw_area, str) else None,
                                     demo=demo if isinstance(demo, str) else None)
    except ValueError as exc:
        raise APIError(400, "validation_error", "Choose a valid policy area.",
                       details={"field": "area"}) from exc
    if area == "Generative_AI":
        for key, lo, hi in (("max_anchors", 1, 10), ("max_aligned_anchors", 0, 5)):
            value = payload.get(key)
            if value is not None and (type(value) is not int or not lo <= value <= hi):
                raise APIError(400, "validation_error", f"{key} must be an integer in [{lo}, {hi}].",
                               details={"field": key})
    single = payload.get("single_rule", False)
    if type(single) is not bool:
        raise APIError(400, "validation_error", "single_rule must be a boolean.",
                       details={"field": "single_rule"})
    if single:
        for key in ("max_changes", "stack_size"):
            value = payload.get(key, 1)
            if type(value) is not int or value != 1:
                raise APIError(400, "validation_error", "Single-rule editing needs one change and no stacking.",
                               details={"field": key})
    selection = payload.get("drafter_images", "all")
    if selection not in ("all", "focused", "scaled"):
        raise APIError(400, "validation_error", "Choose focused, scaled or all for drafter images.",
                       details={"field": "drafter_images"})
    if selection != "all":
        if ((raw_area is not None and not isinstance(raw_area, str))
                or (demo is not None and not isinstance(demo, str))):
            raise APIError(400, "validation_error", "Choose a valid policy area.",
                           details={"field": "area"})
        if (area != "Generative_AI" or payload.get("drafter_context", "text_and_images") != "text_and_images"
                or str(payload.get("drafter_model", "")).strip().startswith("google/")):
            raise APIError(400, "validation_error",
                           f"{selection.title()} images require a GenAI drafter using images and text.",
                           details={"field": "drafter_images"})
    sizes = payload.get("images_per_call", {})
    if not isinstance(sizes, dict) or any(p not in _JUDGE_PROVIDERS for p in sizes):
        raise APIError(400, "validation_error",
                       "images_per_call must be an object keyed by openai, google or anthropic.",
                       details={"field": "images_per_call"})
    if any(type(n) is not int or not 2 <= n <= 20 for n in sizes.values()):
        raise APIError(400, "validation_error", "Images per call must be integers from 2 to 20.",
                       details={"field": "images_per_call"})
    cache = payload.get("anthropic_prompt_cache", True)
    if not isinstance(cache, bool):
        raise APIError(400, "validation_error", "anthropic_prompt_cache must be a boolean.",
                       details={"field": "anthropic_prompt_cache"})
    widths = {p: sizes.get(p, EXPERIMENT_IMAGES_PER_CALL) for p in _JUDGE_PROVIDERS}
    recheck = payload.get("gate_reask_original_groups", False)
    if not isinstance(recheck, bool):
        raise APIError(400, "validation_error", "gate_reask_original_groups must be a boolean.",
                       details={"field": "gate_reask_original_groups"})
    if recheck:
        # Fixed validation is already mandatory for recall_fpr. A common
        # width ensures the same group of peers can be replayed for all judges.
        models = payload.get("models")
        if (objective != "recall_fpr" or not isinstance(models, list) or not 2 <= len(models) <= 5
                or any(not isinstance(m, str) or m not in MODEL_REGISTRY
                       or MODEL_REGISTRY[m].provider not in {"anthropic", "gemini", "openai"}
                       or widths.get(m.split("/", 1)[0]) != 10 for m in models)
                or len(set(models)) != len(models)):
            raise APIError(
                400, "validation_error",
                "Rechecking original groups requires fixed recall and FPR validation "
                "with distinct hosted judges at 10 images per call.",
                details={"field": "gate_reask_original_groups"},
            )
    return {
        "single_rule": single,
        "drafter_images": selection,
        "images_per_call": widths,
        "anthropic_prompt_cache": cache,
        "gate_reask_original_groups": recheck,
    }


def experiment_launch_settings(payload: dict[str, Any]) -> dict[str, Any]:
    """Apply the driver defaults and keep web experiments on development data."""
    from pipeline import experiment as exp
    from pipeline.providers import kg_label

    objective = payload.get("gate_objective", exp.DEFAULT_GATE_OBJECTIVE)
    if not isinstance(objective, str) or objective not in exp.GATE_OBJECTIVES:
        raise APIError(
            400, "validation_error",
            "gate_objective must be one of " + ", ".join(exp.GATE_OBJECTIVES),
            details={"field": "gate_objective"},
        )

    test_mode = _test_mode(payload.get("test_mode"))
    if objective == "recall_fpr" and test_mode != "fixed":
        raise APIError(
            400, "validation_error",
            "Recall and FPR require fixed validation images to compare against the starting policy.",
            details={"field": "test_mode"},
        )
    for field in ("holdout_final", "validation_final"):
        requested = payload.get(field, False)
        if not isinstance(requested, bool):
            raise APIError(400, "validation_error", f"{field} must be a boolean",
                           details={"field": field})
        if requested:
            raise APIError(
                400, "validation_error",
                "The benchmark is closed during development. Launch with training and validation only.",
                details={"field": field},
            )

    def tolerance(field: str, default: float) -> float:
        value = payload.get(field, default)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not 0 <= value <= 1
        ):
            raise APIError(
                400, "validation_error", f"{field} must be a number in [0, 1]",
                details={"field": field},
            )
        return float(value)

    if payload.get("policy_version") == "v0.0" and "study_batch_n" not in payload:
        raise APIError(400, "validation_error", "For a simple prompt, choose a verified development schedule.",
                       details={"field": "policy_version"})

    prompt = payload.get("judge_prompt", "v0.1")
    if prompt not in ("v0.1", *kg_label.VERSIONS):
        raise APIError(400, "validation_error", "Unknown judge prompt.", details={"field": "judge_prompt"})
    if prompt in kg_label.VERSIONS:
        from . import study
        models = payload.get("models")
        area = normalize_policy_area(payload.get("area"), demo=payload.get("demo"))
        digit_study = (area == study.MNIST_POLICY_AREA and "study_batch_n" in payload
                       and payload.get("policy_version") == "v0.0" and prompt == kg_label.BRIEF)
        if ((area != "Generative_AI" and not digit_study)
                or not isinstance(models, list) or not models
                or (not payload.get("study_custom") and any(m not in (*study.PANEL, study.GEMINI) for m in models))
                or payload.get("label_cache")):
            raise APIError(400, "validation_error",
                           "Short prompts require GenAI or a digit study, supported hosted judges and fresh votes.",
                           details={"field": "judge_prompt"})
        if payload.get("strategy") == "impurity_focus":
            raise APIError(400, "validation_error", "Impurity targeting needs a prompt with rule citations.",
                           details={"field": "strategy"})
        if prompt == kg_label.VERSION and payload.get("strategy") == "top_gradient":
            raise APIError(400, "validation_error", "Gradient ranking needs a prompt with confidence scores.",
                           details={"field": "strategy"})
    return {
        **({"judge_prompt": prompt} if "judge_prompt" in payload else {}),
        **_experiment_provider_settings(payload, objective),
        "gate_objective": objective,
        "gate_recall_tol": tolerance("gate_recall_tol", exp.DEFAULT_GATE_RECALL_TOL),
        "gate_fpr_tol": tolerance("gate_fpr_tol", exp.DEFAULT_GATE_FPR_TOL),
        "test_mode": test_mode,
        "holdout_final": False,
        "validation_final": False,
    }


def apply_study_schedule(payload: dict[str, Any], area: str) -> dict[str, Any]:
    if "study_batch_n" not in payload:
        if "study_custom" in payload:
            raise APIError(400, "validation_error", "Choose a verified schedule first.")
        return payload
    from . import study

    try:
        preset = study.settings(area, payload["study_batch_n"])
    except ValueError as exc:
        raise APIError(400, "validation_error", str(exc), details={"field": "study_batch_n"}) from exc
    custom = payload.get("study_custom", False)
    if type(custom) is not bool:
        raise APIError(400, "validation_error", "Invalid study settings.")
    if custom:
        # A different panel or tolerance changes a run, never its seed or image roles.
        for key in ("models", "gate_recall_tol", "gate_fpr_tol", "drafter_model",
                    "max_anchors", "max_aligned_anchors", "strategy"):
            if key in payload:
                preset[key] = payload[key]
        for key, limit in (("max_anchors", 10), ("max_aligned_anchors", 5)):
            if type(preset[key]) is not int or not 1 <= preset[key] <= limit:
                raise APIError(400, "validation_error", f"{key} must be between 1 and {limit}.")
        models = preset["models"]
        if (not isinstance(models, list) or not 2 <= len(models) <= 5
                or any(not isinstance(m, str) or m not in MODEL_REGISTRY
                       or MODEL_REGISTRY[m].provider not in {"openai", "anthropic", "gemini"} for m in models)
                or len(set(models)) != len(models)):
            raise APIError(400, "validation_error", "Choose two to five different hosted judges.")
    for key, value in preset.items():
        if key in payload and (payload[key] != value or isinstance(payload[key], bool) != isinstance(value, bool)):
            raise APIError(400, "validation_error", f"The study fixes {key}.",
                           details={"field": key})
    return {**payload, **preset}


def validate_experiment_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate ``POST /api/experiments/start`` JSON (the crank launcher).

    An experiment is a seeded PPO iteration run: judge panel (2-5 models),
    k_max cycles of batch_n train images each, a fixed seeded validation (gate) partition
    of test_n images gating acceptance, and edits clipped to 1..5 changes.
    """
    raw_area = payload.get("area")
    try:
        area = normalize_policy_area(
            raw_area if isinstance(raw_area, str) else None,
            demo=payload.get("demo") if isinstance(payload.get("demo"), str) else None,
        )
    except ValueError as exc:
        raise APIError(400, "validation_error", str(exc), details={"field": "area"}) from exc

    payload = apply_study_schedule(payload, area)
    raw_models = payload.get("models")
    if not isinstance(raw_models, list) or not raw_models:
        raise APIError(400, "validation_error", "models must be a non-empty list")
    models: list[str] = []
    for model in raw_models:
        if not isinstance(model, str) or not model.strip():
            raise APIError(400, "validation_error", "models must contain non-empty strings")
        model_id = model.strip()
        if model_id not in MODEL_REGISTRY:
            raise APIError(
                400, "unknown_model_id", f"unknown model_id: {model_id}",
                details={"model_id": model_id},
            )
        if model_id not in models:
            models.append(model_id)
    if not 2 <= len(models) <= 5:
        raise APIError(
            400, "validation_error",
            "experiment judge panel must have 2-5 models",
            details={"field": "models"},
        )

    def _int_field(name: str, default: int, lo: int, hi: int) -> int:
        raw = payload.get(name, default)
        if raw is None:
            raw = default
        if not isinstance(raw, int) or isinstance(raw, bool) or not lo <= raw <= hi:
            raise APIError(
                400, "validation_error",
                f"{name} must be an integer in [{lo}, {hi}]",
                details={"field": name},
            )
        return raw

    seed = payload.get("seed")
    if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
        raise APIError(400, "validation_error", "seed must be an integer",
                       details={"field": "seed"})

    # The test partition is carved from the area's dev_golden pool; a test_n
    # at or above the pool size would kill the driver at startup with no
    # experiment record (the GenAI pool is 40, far below MNIST's) — reject it
    # HERE so the UI shows a real error instead of silence.
    test_n = _int_field("test_n", 100, 10, 1000)
    pool_n = _dev_golden_pool_n(area)
    if pool_n is not None and test_n >= pool_n:
        raise APIError(
            400, "validation_error",
            f"test_n (the validation (gate) size) must be at most {pool_n - 1} for {area}: its dev_golden "
            f"pool has only {pool_n} images and the remainder becomes the "
            "train pool",
            details={"field": "test_n", "dev_golden_pool": pool_n},
        )

    import math

    epsilon = payload.get("epsilon", 0)
    if (
        not isinstance(epsilon, (int, float))
        or isinstance(epsilon, bool)
        or not math.isfinite(epsilon)
        or epsilon < 0
    ):
        raise APIError(400, "validation_error", "epsilon must be a finite non-negative number",
                       details={"field": "epsilon"})

    # Protocol A label corruption (sim/label-noise): a fraction of golden
    # labels flipped IN MEMORY for the run's train/test partitions. Capped at
    # 0.6 — past that a "corrupted run" is mostly noise labeling itself.
    corrupt_labels = payload.get("corrupt_labels", 0)
    if corrupt_labels is None:
        corrupt_labels = 0
    if (
        not isinstance(corrupt_labels, (int, float))
        or isinstance(corrupt_labels, bool)
        or not math.isfinite(corrupt_labels)
        or not 0 <= corrupt_labels <= 0.6
    ):
        raise APIError(400, "validation_error",
                       "corrupt_labels must be a number in [0, 0.6]",
                       details={"field": "corrupt_labels"})

    launch_settings = experiment_launch_settings(payload)
    gate_mode = payload.get("gate_mode") or "agent"
    if gate_mode not in {"agent", "agent_only", "metric_only", "off"}:
        raise APIError(400, "validation_error",
                       "gate_mode must be agent|agent_only|metric_only|off",
                       details={"field": "gate_mode"})
    if gate_mode == "off" and payload.get("live", True) is False:
        # Mirrors the driver guard: a dry run with the gate off would mint
        # real policy-graph versions out of fake-label no-op edits.
        raise APIError(400, "validation_error", "gate_mode off requires a live run",
                       details={"field": "gate_mode"})

    def _agent_model(name: str, default: str, *, policy_allowed_only: bool = False) -> str:
        raw = payload.get(name) or default
        if not isinstance(raw, str) or raw.strip() not in MODEL_REGISTRY:
            raise APIError(400, "unknown_model_id", f"unknown {name}: {raw}",
                           details={"field": name})
        model_id = raw.strip()
        provider = model_id.split("/", 1)[0]
        if provider not in {"openai", "anthropic", "google"}:
            raise APIError(
                400, "validation_error",
                f"{name} must be an openai/*, anthropic/*, or google/* model "
                "(text-only agent path)",
                details={"field": name},
            )
        if policy_allowed_only:
            from pipeline.policy_diff import ALLOWED_POLICY_MODELS

            # Proposals attribute their drafter honestly only for the policy
            # whitelist; anything else would be recorded as gpt-5.5.
            if model_id not in ALLOWED_POLICY_MODELS:
                raise APIError(
                    400, "validation_error",
                    f"{name} must be one of {sorted(ALLOWED_POLICY_MODELS)}",
                    details={"field": name},
                )
        return model_id

    live = payload.get("live", True)
    if not isinstance(live, bool):
        raise APIError(400, "validation_error", "live must be a boolean",
                       details={"field": "live"})
    if live and payload.get("allow_spend") is not True:
        raise APIError(
            402, "spend_not_allowed",
            "allow_spend must be true to start a live experiment",
            details={"field": "allow_spend"},
        )

    drafter_model = _agent_model(
        "drafter_model", "openai/gpt-5.5", policy_allowed_only=True
    )
    drafter_context = _drafter_context(payload.get("drafter_context"), drafter_model)
    if drafter_model.startswith("google/") and drafter_context == "text_and_images":
        # The drafter's image attachments are shaped for OpenAI/Anthropic
        # transports; the gemini text transport would silently DROP the
        # anchor pixels — refuse loudly instead of degrading quietly.
        raise APIError(
            400, "validation_error",
            "gemini drafters support Input = text only (anchor images are "
            "not wired for the gemini transport yet)",
            details={"field": "drafter_context"},
        )

    if live and "study_batch_n" not in payload:
        raise APIError(400, "validation_error", "Choose a verified simple-prompt study for live growth.",
                       details={"field": "study_batch_n"})

    return {
        "area": area,
        **({"study_batch_n": payload["study_batch_n"]} if "study_batch_n" in payload else {}),
        **({"study_custom": True} if payload.get("study_custom") else {}),
        "demo": payload.get("demo"),
        "models": models,
        "seed": seed,
        "k_max": _int_field("k_max", 5, 1, 50),
        "batch_n": _int_field("batch_n", 20, 2, 200),
        "test_n": test_n,
        # Preserve the previous API default for clients without a rule limit.
        "max_changes": _int_field("max_changes", 1 if launch_settings.get("single_rule") else 3, 1, 5),
        "max_anchors": _int_field("max_anchors", 10, 1, 20),
        "max_aligned_anchors": _int_field("max_aligned_anchors", 5, 0, 20),
        "concurrency": _int_field("concurrency", 4, 1, 4),
        "epsilon": float(epsilon),
        **launch_settings,
        "gate_mode": gate_mode,
        "gate_model": _agent_model("gate_model", "openai/gpt-5.5"),
        "gate_persona": _gate_persona(payload.get("gate_persona")),
        "drafter_model": drafter_model,
        "drafter_context": drafter_context,
        "compressed_models": _compressed_models(
            payload.get("compressed_models"), models
        ),
        "label_cache": payload.get("label_cache") is True,
        "corrupt_labels": float(corrupt_labels),
        "corrupt_mode": _corrupt_mode(payload.get("corrupt_mode")),
        "compliance_deweight": payload.get("compliance_deweight") is not False,
        "strategy": _experiment_strategy(payload.get("strategy")),
        "policy_version": _experiment_policy_version(payload.get("policy_version")),
        "live": live,
        "allow_spend": bool(payload.get("allow_spend")),
    }


def _test_mode(raw: Any) -> str:
    """Gate-partition mode: fixed (default) or per-cycle resample."""
    if raw in (None, "", "fixed"):
        return "fixed"
    if raw == "resample":
        return "resample"
    raise APIError(400, "validation_error",
                   "test_mode (how the validation (gate) set is drawn) must be 'fixed' or 'resample'",
                   details={"field": "test_mode"})


def _corrupt_mode(raw: Any) -> str:
    """Protocol A flip pool: random (uniform over dev) or anchors (k=0 misses)."""
    if raw in (None, "", "random"):
        return "random"
    if raw == "anchors":
        return "anchors"
    raise APIError(400, "validation_error",
                   "corrupt_mode must be 'random' or 'anchors'",
                   details={"field": "corrupt_mode"})


def _gate_persona(raw: Any) -> str:
    """Gate-agent stance; the allow-set derives from the prompt registry."""
    from pipeline.experiment import DEFAULT_GATE_PERSONA, GATE_PERSONAS

    if raw in (None, ""):
        return DEFAULT_GATE_PERSONA
    if raw not in GATE_PERSONAS:
        raise APIError(400, "validation_error",
                       f"gate_persona must be one of {sorted(GATE_PERSONAS)}",
                       details={"field": "gate_persona"})
    return str(raw)


# dev_golden pool sizes cached by RESOLVED manifest path + mtime (not by
# area): the GenAI manifest can flip portable -> full mid-process, and can be
# RE-MINTED from the UI (POST /api/genai/splits/mint rewrites the same file)
# — both must be picked up without a restart.
_DEV_GOLDEN_POOL_CACHE: dict[tuple[str, float], int] = {}


def _dev_golden_pool_n(area: str) -> int | None:
    """Size of the area's dev_golden pool, or None when unknowable.

    Soft-fails on any manifest problem: this check exists to give launches a
    clear early error, never to block them on a filesystem hiccup.
    """
    try:
        from pipeline.io_paths import MNIST_SAMPLE_MANIFEST, genai_manifest_default
        from pipeline.manifest import load_records

        path = MNIST_SAMPLE_MANIFEST if area == "MNIST_Digits" else genai_manifest_default()
        key = (str(path), path.stat().st_mtime)
        cached = _DEV_GOLDEN_POOL_CACHE.get(key)
        if cached is not None:
            return cached
        pool_n = sum(1 for r in load_records(path) if r.split == "dev_golden")
    except Exception:  # noqa: BLE001 - advisory check only
        return None
    _DEV_GOLDEN_POOL_CACHE[key] = pool_n
    return pool_n


def _compressed_models(raw: Any, models: list[str]) -> list[str]:
    """Judges labeling under the compressed policy render (per-judge knob,
    Attila 2026-07-09 — the policy-rendering × judge-scale axis). Must be a
    subset of the run's panel."""
    if raw in (None, ""):
        return []
    if not isinstance(raw, list) or not all(isinstance(m, str) for m in raw):
        raise APIError(400, "validation_error",
                       "compressed_models must be a list of model ids",
                       details={"field": "compressed_models"})
    unknown = sorted(set(raw) - set(models))
    if unknown:
        raise APIError(400, "validation_error",
                       "compressed_models must be a subset of models; "
                       f"unknown: {', '.join(unknown)}",
                       details={"field": "compressed_models"})
    return sorted(set(raw))


def _drafter_context(raw: Any, drafter_model: str | None = None) -> str:
    """What the drafter (optimizer) sees per anchor: with or without images.

    Default text_and_images since 2026-12-20 (Attila: "By default the drafter
    agent should also see the images"), text_only for a Gemini drafter, whose
    transport does not carry the images (2026-07-09 the default was
    text_only).
    """
    if raw in (None, ""):
        return "text_only" if str(drafter_model or "").startswith("google/") \
            else "text_and_images"
    if raw not in {"text_and_images", "text_only"}:
        raise APIError(400, "validation_error",
                       "drafter_context must be text_and_images|text_only",
                       details={"field": "drafter_context"})
    return str(raw)


def _experiment_policy_version(raw: Any) -> str | None:
    if raw in (None, ""):
        return None
    if not isinstance(raw, str) or not _POLICY_VERSION_RE.match(raw.strip()):
        raise APIError(400, "validation_error", f"invalid policy_version: {raw!r}",
                       details={"field": "policy_version"})
    return raw.strip()
