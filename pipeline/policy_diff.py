"""Policy proposal storage, diffs, and accept/reject lifecycle.

This module owns the server-side policy proposal workflow for the web API:
proposals are staged under ``data/policy_proposals/<proposal_id>/`` and only
``accept_proposal`` creates a new ``policy-graph/Generative_AI/vX.Y`` version.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from contextvars import copy_context
import difflib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import time
import uuid
from typing import Any, Callable, Iterable

from pipeline.policy_iterator import (
    PolicyIterationInputs,
    build_user_prompt,
    load_policy_markdown,
    strip_leading_markers,
)
from pipeline.providers.base import is_billing_refusal
from pipeline.providers.ontology import get_ontology
from pipeline.providers.retries import wait_for_credit
from pipeline.scoring.decision_quality import split_kind

DOMAIN = "Generative_AI"
_ALLOWED_DOMAINS = {"Generative_AI", "MNIST_Digits", "Flagged_Digits"}
DEFAULT_POLICY_MODEL = "openai/gpt-5.5"
ANTHROPIC_POLICY_MODEL = "anthropic/claude-opus-4-7"
# gpt-5.5 reasoning-effort variants are the same drafter at different depths;
# the experiment crank selects among them, so proposals attribute honestly.
ALLOWED_POLICY_MODELS = {
    DEFAULT_POLICY_MODEL,
    ANTHROPIC_POLICY_MODEL,
    "openai/gpt-5.5-high",
    "openai/gpt-5.5-medium",
    "openai/gpt-5.5-low",
    # Cheap drafter lane (Attila 2026-07-07): with the anchor IMAGES now in
    # the drafter packet, a low-cost model is a legitimate optimizer choice.
    "openai/gpt-5.4-mini-low",
    "openai/gpt-6-luna-low",
    "openai/gpt-6.1-terra-low",
    "openai/gpt-6.2-sol-medium",
    "openai/gpt-6.3-astra-medium",
    "anthropic/claude-fable-5-2-high",
    "google/gemini-3.8-flash-low",
    "google/gemini-helium-low",
    "google/gemini-4-neon-medium",
    "google/gemini-4-carbon-medium",

    "anthropic/claude-haiku-5-5-low",
    "anthropic/claude-sonnet-5-5-medium",
    "anthropic/claude-opus-5-5-medium",
    # Gemini drafters (Attila 2026-07-09) — text_only input mode only: the
    # drafter's image-attachment path shapes parts for OpenAI/Anthropic, and
    # the gemini text transport would silently drop them (validated at both
    # the web layer and the driver).
    "google/gemini-3.5-flash",
    "google/gemini-3.1-flash-lite",
    "google/gemini-3.5-flash-lite",
    "google/gemini-3.6-flash",
}
_VERSION_RE = re.compile(r"^v(\d+)\.(\d+)$")

ChatCallable = Callable[..., str]
ProgressCallable = Callable[[dict[str, Any]], None]

DEFAULT_LLM_TIMEOUT_S = 60.0
DEFAULT_LLM_RETRIES = 2
DEFAULT_LLM_BACKOFF_S = 1.0
# For the drafter of a graph or a tree. With pauses of 2, 4, 8, 16 and 32 seconds
# a minute without a connection doesn't cost a step.
DRAFT_RETRIES = 5


@dataclass(frozen=True)
class ProposedFile:
    """Full proposed contents for one added/changed markdown file."""

    path: str
    content: str


def _repo_root(repo_root: Path | str) -> Path:
    return Path(repo_root).resolve()


def _policy_domain_dir(repo_root: Path | str, domain: str = DOMAIN) -> Path:
    return _repo_root(repo_root) / "policy-graph" / domain


def _version_dir(repo_root: Path | str, base_version: str, domain: str = DOMAIN) -> Path:
    version = _validate_version(base_version)
    path = _policy_domain_dir(repo_root, domain) / version
    if not path.is_dir():
        raise FileNotFoundError(f"unknown policy version: {version}")
    return path


def _proposal_root(repo_root: Path | str) -> Path:
    return _repo_root(repo_root) / "data" / "policy_proposals"


def _proposal_dir(repo_root: Path | str, proposal_id: str) -> Path:
    proposal_id = _validate_proposal_id(proposal_id)
    return _proposal_root(repo_root) / proposal_id


def _archive_dir(repo_root: Path | str, proposal_id: str) -> Path:
    proposal_id = _validate_proposal_id(proposal_id)
    return _proposal_root(repo_root) / "_archive" / proposal_id


def _validate_version(version: str) -> str:
    if not _VERSION_RE.match(version):
        raise ValueError(f"invalid policy version: {version!r}")
    return version


def _validate_proposal_id(proposal_id: str) -> str:
    if not proposal_id or "/" in proposal_id or ".." in proposal_id:
        raise ValueError(f"invalid proposal_id: {proposal_id!r}")
    return proposal_id


def _validate_md_filename(filename: str) -> str:
    path = PurePosixPath(filename)
    if (
        not filename
        or path.is_absolute()
        or len(path.parts) != 1
        or path.name in {".", ".."}
        or path.name != filename
        or not filename.endswith(".md")
    ):
        raise ValueError(f"invalid markdown filename: {filename!r}")
    return filename


def _atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _now_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")


def _new_proposal_id() -> str:
    return f"{_now_stamp()}-{uuid.uuid4().hex[:8]}"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


_PROPOSAL_STATUSES = {"pending", "accepted", "rejected", "parse_error"}


def _error_summary(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"


def _change_count(meta: dict[str, Any]) -> int:
    return sum(
        len(meta.get(key, []) or [])
        for key in ("files_changed", "files_added", "files_removed")
    )


def _proposal_summary(meta: dict[str, Any]) -> str:
    status = str(meta.get("status") or "pending")
    if status == "parse_error":
        err = meta.get("error") or meta.get("parse_error") or meta.get("raw_response")
        return str(err or "Proposal could not be parsed.")[:500]
    kind = meta.get("kind") or "propose_diff"
    changed = len(meta.get("files_changed", []) or [])
    added = len(meta.get("files_added", []) or [])
    removed = len(meta.get("files_removed", []) or [])
    return f"{kind}: {changed} changed, {added} added, {removed} removed"


def _normalize_proposal_meta(meta: dict[str, Any]) -> dict[str, Any]:
    """Return proposal metadata with stable list/detail fields for the UI."""
    out = dict(meta)
    status = str(out.get("status") or "pending")
    if status not in _PROPOSAL_STATUSES:
        status = "parse_error"
    out["status"] = status
    out.setdefault("kind", "propose_diff")
    out.setdefault("files_changed", [])
    out.setdefault("files_added", [])
    out.setdefault("files_removed", [])
    out["change_count"] = _change_count(out)
    out["summary"] = _proposal_summary(out)
    return out


def _run_has_score_inputs(run_dir: Path) -> bool:
    return (run_dir / "label_votes.jsonl").exists() and (run_dir / "llm_outputs.jsonl").exists()


def _load_run_inputs(
    repo_root: Path,
    run_id: str,
    base_version: str,
    domain: str = DOMAIN,
) -> PolicyIterationInputs:
    run_dir = repo_root / "data" / "runs" / run_id
    mis_path = run_dir / "scoring" / "misalignment.json"
    bord_path = run_dir / "scoring" / "borderline.json"
    if not mis_path.exists() and _run_has_score_inputs(run_dir):
        try:
            from pipeline.scoring.run_scoring import run_scoring  # noqa: PLC0415

            run_scoring(run_id, repo_root, runs_root=repo_root / "data" / "runs")
        except Exception as exc:  # noqa: BLE001 - preserve policy API failure path with context
            raise FileNotFoundError(
                f"missing scoring misalignment file and auto-scoring failed: {mis_path}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
    if not mis_path.exists():
        raise FileNotFoundError(f"missing scoring misalignment file: {mis_path}")
    misalignment = json.loads(mis_path.read_text(encoding="utf-8"))
    borderline = json.loads(bord_path.read_text(encoding="utf-8")) if bord_path.exists() else None
    policy_dir = _version_dir(repo_root, base_version, domain)
    return PolicyIterationInputs(
        misalignment=misalignment,
        borderline=borderline,
        policy_markdown=load_policy_markdown(policy_dir),
        policy_graph_version=f"{domain}.{base_version}",
    )


def _coerce_content(value: Any, *, filename: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"proposed content for {filename} must be a string")
    # Draft LLMs echo the bundle's ``<!-- name.md -->`` markers into full-file
    # content; strip them so the persisted node keeps ``---`` frontmatter at BOF.
    return strip_leading_markers(value)


def _proposal_from_llm_json(raw: str, *, body_base: Path | None = None) -> tuple[dict[str, str], list[str]]:
    """Parse and validate an LLM draft into proposed files + removals.

    With body_base supplied, a modification may return only the Markdown
    body. Attach the exact header from the active version before clipping.
    A full-file edit still passes through the same structural checks.

    Accepted JSON shape is intentionally simple and full-content based::

        {"files": [
          {"path": "GA.root.md", "change": "modified", "content": "..."},
          {"path": "GA.new.md", "change": "added", "content": "..."},
          {"path": "GA.old.md", "change": "removed"}
        ]}
    """
    try:
        doc = json.loads(raw)
    except json.JSONDecodeError as exc:
        # Models sometimes wrap the object in ```json fences or lead with
        # prose. Salvage the outermost {...} span before giving up — free,
        # vs. a re-ask round trip (see call_and_parse_with_reask).
        start, end = raw.find("{"), raw.rfind("}")
        salvaged = None
        if 0 <= start < end:
            try:
                salvaged = json.loads(raw[start:end + 1])
            except json.JSONDecodeError:
                salvaged = None
        if salvaged is None:
            raise ValueError(f"LLM response was not valid JSON: {exc}") from exc
        doc = salvaged
    if not isinstance(doc, dict):
        raise ValueError("LLM response must be a JSON object")
    files = doc.get("files")
    if not isinstance(files, list):
        raise ValueError("LLM response must contain files: [...]")

    proposed: dict[str, str] = {}
    removed: list[str] = []
    for idx, item in enumerate(files):
        if not isinstance(item, dict):
            raise ValueError(f"files[{idx}] must be an object")
        filename = _validate_md_filename(str(item.get("path", "")))
        change = item.get("change") or item.get("status")
        if change not in {"modified", "added", "removed"}:
            raise ValueError(f"files[{idx}].change must be modified, added, or removed")
        if body_base is not None and (filename in proposed or filename in removed):
            raise ValueError("A node may appear only once per edit")
        if "body" in item:
            if (body_base is None or change != "modified" or "content" in item
                    or "proposed_content" in item or not isinstance(item["body"], str)):
                raise ValueError("Use body only for an existing node, without a content field")
            path = body_base / filename
            if path.is_symlink() or not path.is_file():
                raise ValueError("A body edit requires an existing policy node")
            current = path.read_text(encoding="utf-8")
            prefix, marker, _ = current.partition("\n---\n")
            body = item["body"].lstrip()
            if (not marker or not prefix.startswith("---\n") or "\nnode_type:" not in prefix
                    or not body.startswith("# ") or re.search(r"(?m)^---\s*$", body)):
                raise ValueError("Provide only the Markdown body starting with its title, without YAML")
            proposed[filename] = prefix + marker + body
            continue
        if change == "removed":
            removed.append(filename)
            continue
        content = item.get("content", item.get("proposed_content"))
        proposed[filename] = _coerce_content(content, filename=filename)
    return proposed, removed


def _write_proposal_dir(
    *,
    repo_root: Path,
    proposal_id: str,
    metadata: dict[str, Any],
    prompt: dict[str, Any],
    raw_response: str,
    proposed_files: dict[str, str],
) -> dict[str, Any]:
    prop_dir = _proposal_dir(repo_root, proposal_id)
    if prop_dir.exists():
        raise FileExistsError(f"proposal already exists: {proposal_id}")
    proposed_dir = prop_dir / "proposed"
    proposed_dir.mkdir(parents=True, exist_ok=False)

    normalized = _normalize_proposal_meta(metadata)
    for filename, content in proposed_files.items():
        _atomic_write_text(proposed_dir / _validate_md_filename(filename), content)
    _atomic_write_json(prop_dir / "prompt.json", prompt)
    _atomic_write_text(prop_dir / "raw_response.txt", raw_response)
    _atomic_write_json(prop_dir / "proposal.json", normalized)
    return normalized


def _classify_changes_cold_start(
    proposed_files: dict[str, str],
) -> tuple[list[str], list[str], list[str]]:
    """Cold-start classification: no base dir, so every file is 'added'.

    Returns ``(changed=[], added=[...], removed=[])``.
    """
    added: list[str] = []
    for filename in sorted(proposed_files):
        added.append(_validate_md_filename(filename))
    return [], added, []


def _classify_changes(
    *,
    base_dir: Path,
    proposed_files: dict[str, str],
    files_removed: Iterable[str],
) -> tuple[list[str], list[str], list[str]]:
    changed: list[str] = []
    added: list[str] = []
    removed: list[str] = []
    for filename, content in sorted(proposed_files.items()):
        filename = _validate_md_filename(filename)
        base_file = base_dir / filename
        if base_file.exists():
            before = base_file.read_text(encoding="utf-8")
            if before != content:
                changed.append(filename)
        else:
            added.append(filename)
    for filename in sorted(files_removed):
        filename = _validate_md_filename(filename)
        if filename in proposed_files:
            raise ValueError(f"file cannot be both proposed and removed: {filename}")
        removed.append(filename)
    return changed, added, removed


def _chat_callable_for(effective_model: str) -> ChatCallable:
    """Provider-dispatched text chat for an ALLOWED_POLICY_MODELS id."""
    if effective_model.startswith("openai/"):
        from pipeline.providers.openai_chat import policy_chat_callable
    elif effective_model.startswith("anthropic/"):
        from pipeline.providers.anthropic_chat import policy_chat_callable
    elif effective_model.startswith("google/"):
        from pipeline.providers.gemini_chat import policy_chat_callable
    else:  # guarded by ALLOWED_POLICY_MODELS at every entry point
        raise ValueError(f"unsupported policy proposal model_id: {effective_model}")
    return policy_chat_callable(effective_model)


def _is_retryable_llm_exception(exc: BaseException) -> bool:
    """A timeout, a lost connection or a busy provider. A refusal for money or access is none of them."""
    if is_billing_refusal(exc):
        return False
    if isinstance(exc, (TimeoutError, FutureTimeoutError, ConnectionError)):
        return True
    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and (status == 429 or status >= 500):
        return True
    marker = f"{type(exc).__name__}: {exc}".lower()
    return any(sign in marker for sign in ("timeout", "timed out", "connection"))


def _call_chat_with_retries(
    chat_callable: ChatCallable,
    messages: list[dict[str, str]],
    *,
    model_id: str,
    reasoning_effort: str,
    timeout_s: float = DEFAULT_LLM_TIMEOUT_S,
    retries: int = DEFAULT_LLM_RETRIES,
    backoff_s: float = DEFAULT_LLM_BACKOFF_S,
    progress_callback: ProgressCallable | None = None,
    prompt_cache_key: str | None = None,
    reasoning_effort_override: str | None = None,
) -> str:
    """Call the policy LLM with a per-attempt timeout and bounded retries.

    Waiting for an account to be topped up uses up no attempt.
    """
    attempts = max(1, int(retries) + 1)
    timeout_s = max(0.1, float(timeout_s))
    backoff_s = max(0.0, float(backoff_s))
    last_exc: BaseException | None = None
    # OpenAI cache-shard routing hint; the Anthropic transport ignores it
    # (its caching is the cache_control breakpoints). Forwarded only when
    # set so key-less calls keep working with strict-signature fakes.
    extra_kwargs: dict[str, Any] = {"prompt_cache_key": prompt_cache_key} if prompt_cache_key else {}
    if reasoning_effort_override:
        # Overrides the effort an id's suffix pins (OpenAI transport only).
        extra_kwargs["reasoning_effort_override"] = reasoning_effort_override

    def once() -> str:
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="policy-propose")
        future = executor.submit(
            copy_context().run,
            chat_callable,
            messages,
            model_id=model_id,
            reasoning_effort=reasoning_effort,
            **extra_kwargs,
        )
        try:
            return future.result(timeout=timeout_s)
        except FutureTimeoutError as exc:
            future.cancel()
            raise TimeoutError(f"LLM call timed out after {timeout_s:g}s") from exc
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    for attempt in range(1, attempts + 1):
        if progress_callback:
            progress_callback(
                {
                    "status": "building",
                    "attempt": attempt,
                    "max_attempts": attempts,
                    "retry_count": attempt - 1,
                    "max_retries": attempts - 1,
                }
            )
        try:
            return wait_for_credit(once, label=model_id)
        except Exception as exc:  # noqa: BLE001 - transport-specific timeout classes vary
            last_exc = exc

        if attempt >= attempts or not _is_retryable_llm_exception(last_exc):
            assert last_exc is not None
            raise last_exc

        if progress_callback:
            progress_callback(
                {
                    "status": "building_retry",
                    "attempt": attempt + 1,
                    "max_attempts": attempts,
                    "retry_count": attempt,
                    "max_retries": attempts - 1,
                    "reason": str(last_exc),
                }
            )
        time.sleep(backoff_s * (2 ** (attempt - 1)))

    assert last_exc is not None
    raise last_exc


def call_and_parse_with_reask(
    chat_callable: ChatCallable,
    messages: list[dict[str, str]],
    *,
    parse: Callable[[str], Any],
    parse_attempts: int = 3,
    on_parse_retry: Callable[[int, Exception], None] | None = None,
    **chat_kwargs: Any,
) -> tuple[str, Any, list[dict[str, str]]]:
    """Call the LLM and parse its reply, RE-ASKING on a malformed completion.

    Transport failures (timeouts, 5xx) retry inside
    :func:`_call_chat_with_retries` as before; this loop handles the OTHER
    failure mode — a syntactically bad completion (empty string, prose, or
    broken JSON: "Expecting value: line 1 column 1"). Instead of abandoning
    work already paid for (the crank's train batch + labeling spend), the
    bad reply is echoed back as an assistant turn with the parse error and
    a corrective instruction, up to ``parse_attempts`` total completions.

    Returns ``(raw, parsed, conversation)`` — the conversation includes any
    corrective turns so callers can persist the full exchange. The final
    attempt's parse error propagates unchanged.
    """
    attempts = max(1, int(parse_attempts))
    convo = list(messages)
    for attempt in range(1, attempts + 1):
        raw = _call_chat_with_retries(chat_callable, convo, **chat_kwargs)
        try:
            return raw, parse(raw), convo
        except ValueError as parse_exc:
            if attempt >= attempts:
                raise
            if on_parse_retry is not None:
                on_parse_retry(attempt, parse_exc)
            convo = convo + [
                {"role": "assistant",
                 "content": (raw or "(empty response)")[:4000]},
                {"role": "user",
                 "content": (
                     f"Your previous reply could not be parsed ({parse_exc}). "
                     "Respond again with EXACTLY one JSON object in the "
                     "required schema — no prose, no markdown fences, no text "
                     "before or after the JSON."
                 )},
            ]
    raise AssertionError("unreachable")  # pragma: no cover


def propose_diff(
    *,
    repo_root: Path | str,
    run_id: str,
    base_version: str = "v0.1",
    domain: str = DOMAIN,
    model_id: str | None = None,
    proposed_files: dict[str, str] | None = None,
    files_removed: Iterable[str] | None = None,
    chat_callable: ChatCallable | None = None,
    llm_timeout_s: float = DEFAULT_LLM_TIMEOUT_S,
    llm_retries: int = DEFAULT_LLM_RETRIES,
    llm_backoff_s: float = DEFAULT_LLM_BACKOFF_S,
    progress_callback: ProgressCallable | None = None,
) -> dict[str, Any]:
    """Create a policy proposal without modifying ``policy-graph``.

    Tests and internal callers may pass ``proposed_files`` directly to avoid an
    LLM call. Production callers omit it; the default model is GPT-5.5.
    Parse failures are persisted as ``status: parse_error`` with the raw text.
    """
    root = _repo_root(repo_root)
    base_version = _validate_version(base_version)
    base_dir = _version_dir(root, base_version, domain)
    effective_model = model_id or DEFAULT_POLICY_MODEL
    if effective_model not in ALLOWED_POLICY_MODELS:
        raise ValueError(f"unsupported policy proposal model_id: {effective_model}")

    proposal_id = _new_proposal_id()
    created_at = datetime.now(timezone.utc).isoformat()

    if proposed_files is None:
        if chat_callable is None:
            chat_callable = _chat_callable_for(effective_model)
        inputs = _load_run_inputs(root, run_id, base_version, domain)
        user_payload = build_user_prompt(inputs)
        prompt = {
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are RUSH's policy diff writer. Return JSON only. "
                        "Draft minimal full-file markdown changes using this shape: "
                        "{\"files\":[{\"path\":\"name.md\",\"change\":\"modified|added|removed\","
                        "\"content\":\"full markdown for added/modified files\"}]}. "
                        "Never return unified diffs."
                    ),
                },
                {"role": "user", "content": json.dumps(user_payload, indent=2)},
            ],
            "user_payload": user_payload,
        }
        try:
            raw_response = _call_chat_with_retries(
                chat_callable,
                prompt["messages"],
                model_id=effective_model,
                reasoning_effort="high",
                timeout_s=llm_timeout_s,
                retries=llm_retries,
                backoff_s=llm_backoff_s,
                progress_callback=progress_callback,
                prompt_cache_key=(
                    f"rush:policy-diff:{effective_model}"
                    if effective_model.startswith("openai/")
                    else None
                ),
            )
        except Exception as exc:  # noqa: BLE001 - persist provider/proxy failures for review
            error = _error_summary(exc)
            metadata = {
                "proposal_id": proposal_id,
                "kind": "propose_diff",
                "base_version": base_version,
                "domain": domain,
                "model_id": effective_model,
                "run_id": run_id,
                "created_at": created_at,
                "status": "parse_error",
                "error": error,
                "error_type": "provider_error",
                "files_changed": [],
                "files_added": [],
                "files_removed": [],
                "raw_response": "",
            }
            return _write_proposal_dir(
                repo_root=root,
                proposal_id=proposal_id,
                metadata=metadata,
                prompt=prompt,
                raw_response="",
                proposed_files={},
            )
        try:
            proposed_files, removed = _proposal_from_llm_json(raw_response)
        except ValueError as exc:
            metadata = {
                "proposal_id": proposal_id,
                "kind": "propose_diff",
                "base_version": base_version,
                "domain": domain,
                "model_id": effective_model,
                "run_id": run_id,
                "created_at": created_at,
                "status": "parse_error",
                "error": str(exc),
                "error_type": "parse_error",
                "files_changed": [],
                "files_added": [],
                "files_removed": [],
                "raw_response": raw_response,
                "raw_response_excerpt": raw_response[:1200],
            }
            return _write_proposal_dir(
                repo_root=root,
                proposal_id=proposal_id,
                metadata=metadata,
                prompt=prompt,
                raw_response=raw_response,
                proposed_files={},
            )
        files_removed = removed
    else:
        prompt = {
            "source": "direct_api",
            "run_id": run_id,
            "base_version": base_version,
            "domain": domain,
            "model_id": effective_model,
            "files": sorted(proposed_files),
            "files_removed": sorted(files_removed or []),
        }
        proposed_files = {
            _validate_md_filename(filename): _coerce_content(content, filename=filename)
            for filename, content in proposed_files.items()
        }
        raw_response = json.dumps(
            {
                "files": [
                    {"path": filename, "change": "proposed", "content": content}
                    for filename, content in sorted(proposed_files.items())
                ],
                "files_removed": sorted(files_removed or []),
            },
            sort_keys=True,
        )

    removed_list = [_validate_md_filename(f) for f in (files_removed or [])]
    changed, added, removed = _classify_changes(
        base_dir=base_dir,
        proposed_files=proposed_files,
        files_removed=removed_list,
    )
    metadata = {
        "proposal_id": proposal_id,
        "kind": "propose_diff",
        "base_version": base_version,
        "domain": domain,
        "model_id": effective_model,
        "run_id": run_id,
        "created_at": created_at,
        "status": "pending",
        "files_changed": changed,
        "files_added": added,
        "files_removed": removed,
    }
    return _write_proposal_dir(
        repo_root=root,
        proposal_id=proposal_id,
        metadata=metadata,
        prompt=prompt,
        raw_response=raw_response,
        proposed_files=proposed_files,
    )


_COLD_START_SYSTEM_PROMPT = (
    "You are seeding a policy graph from scratch. Return only JSON. "
    "Each markdown file MUST start with YAML frontmatter compatible with the "
    "existing schema (id, version, title, area, node_type, polarity, parent, "
    "status, edges). Produce a SKELETON graph: a root node plus 3-6 seed "
    "children that mix positive evidence, boundary cases, and provenance/negative "
    "signals. Return ONLY .md node files — express relationships as `edges:` in "
    "each node's frontmatter, not as a separate edges.json (the parser rejects "
    "non-.md files, which would fail the whole proposal). "
    "Use this shape: {\"files\":[{\"path\":\"GA.root.md\",\"change\":\"added\",\"content\":\"...full markdown...\"}]}. "
    "Never return unified diffs. Never invent example image URLs."
)


_GROW_BATCH_SYSTEM_PROMPT = (
    "You are RUSH's policy diff writer. Return JSON only. "
    "Draft minimal full-file markdown changes using this shape: "
    "{\"files\":[{\"path\":\"name.md\",\"change\":\"modified|added|removed\","
    "\"content\":\"full markdown for added/modified files\"}]}. "
    "Never return unified diffs. You are growing an existing policy graph from a "
    "stratified batch of SME-labeled misclassifications (balanced positive vs. "
    "negative examples). Prefer small additive nodes / minor clarifications over "
    "large rewrites."
)


def seed_cold_start_proposal(
    *,
    repo_root: Path | str,
    task_description: str,
    model_id: str | None = None,
    domain: str = DOMAIN,
    chat_callable: ChatCallable | None = None,
    proposed_files: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Seed a brand-new policy graph from a free-form task description.

    Produces a ``cold_start`` proposal with no base_version. Tests / internal
    callers may pass ``proposed_files`` directly to skip the LLM call.
    Parse failures persist as ``status: parse_error`` with the raw text.
    """
    if not isinstance(task_description, str) or not task_description.strip():
        raise ValueError("task_description must be a non-empty string")
    if domain not in _ALLOWED_DOMAINS:
        raise ValueError(f"unsupported domain: {domain!r}")

    root = _repo_root(repo_root)
    effective_model = model_id or DEFAULT_POLICY_MODEL
    if effective_model not in ALLOWED_POLICY_MODELS:
        raise ValueError(f"unsupported policy proposal model_id: {effective_model}")

    proposal_id = _new_proposal_id()
    created_at = datetime.now(timezone.utc).isoformat()
    task_description_trunc = task_description[:2000]

    if proposed_files is None:
        if chat_callable is None:
            chat_callable = _chat_callable_for(effective_model)

        user_payload = {
            "domain": domain,
            "task_description": task_description_trunc,
            "instructions": (
                "Return a skeleton policy graph for this classification task: "
                "a root node plus 3-6 seed nodes (mix positive evidence, boundary, "
                "provenance/negative). All markdown files must include YAML "
                "frontmatter (id, version, title, area, node_type, polarity, "
                "parent, status, edges)."
            ),
        }
        prompt = {
            "messages": [
                {"role": "system", "content": _COLD_START_SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(user_payload, indent=2)},
            ],
            "user_payload": user_payload,
        }
        try:
            raw_response = chat_callable(
                prompt["messages"], model_id=effective_model, reasoning_effort="high"
            )
        except Exception as exc:  # noqa: BLE001 - persist provider/proxy failures for review
            error = _error_summary(exc)
            metadata = {
                "proposal_id": proposal_id,
                "kind": "cold_start",
                "domain": domain,
                "base_version": None,
                "task_description": task_description_trunc,
                "model_id": effective_model,
                "created_at": created_at,
                "status": "parse_error",
                "files_changed": [],
                "files_added": [],
                "files_removed": [],
                "error": error,
                "raw_response": "",
            }
            return _write_proposal_dir(
                repo_root=root,
                proposal_id=proposal_id,
                metadata=metadata,
                prompt=prompt,
                raw_response="",
                proposed_files={},
            )
        try:
            proposed_files, removed = _proposal_from_llm_json(raw_response)
        except ValueError as exc:
            metadata = {
                "proposal_id": proposal_id,
                "kind": "cold_start",
                "domain": domain,
                "base_version": None,
                "task_description": task_description_trunc,
                "model_id": effective_model,
                "created_at": created_at,
                "status": "parse_error",
                "files_changed": [],
                "files_added": [],
                "files_removed": [],
                "error": str(exc),
                "raw_response": raw_response,
            }
            return _write_proposal_dir(
                repo_root=root,
                proposal_id=proposal_id,
                metadata=metadata,
                prompt=prompt,
                raw_response=raw_response,
                proposed_files={},
            )
        if removed:
            # Cold start has no base version to remove from; ignore silently.
            removed = []
    else:
        prompt = {
            "source": "direct_api",
            "kind": "cold_start",
            "domain": domain,
            "model_id": effective_model,
            "task_description": task_description_trunc,
            "files": sorted(proposed_files),
        }
        proposed_files = {
            _validate_md_filename(filename): _coerce_content(content, filename=filename)
            for filename, content in proposed_files.items()
        }
        raw_response = json.dumps(
            {
                "files": [
                    {"path": filename, "change": "added", "content": content}
                    for filename, content in sorted(proposed_files.items())
                ],
            },
            sort_keys=True,
        )

    if not proposed_files:
        raise ValueError("cold-start proposal produced no files")

    _, added, _ = _classify_changes_cold_start(proposed_files)
    metadata = {
        "proposal_id": proposal_id,
        "kind": "cold_start",
        "domain": domain,
        "base_version": None,
        "task_description": task_description_trunc,
        "model_id": effective_model,
        "created_at": created_at,
        "status": "pending",
        "files_changed": [],
        "files_added": added,
        "files_removed": [],
    }
    return _write_proposal_dir(
        repo_root=root,
        proposal_id=proposal_id,
        metadata=metadata,
        prompt=prompt,
        raw_response=raw_response,
        proposed_files=proposed_files,
    )


SME_TRUTH_POSITIVE_LABEL = "gen_ai"
SME_TRUTH_NEGATIVE_LABEL = "not_gen_ai"
DEFAULT_GROW_BATCH_SIZE = 20


def _stratified_batch_rows(
    records: list[dict[str, Any]],
    *,
    classes: tuple[str, ...],
    batch_index: int,
    batch_size: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Round-robin stratified batch of TRAIN misalignments across an area's L1 classes.

    Works for binary (``gen_ai``/``not_gen_ai``) and multiclass (MNIST digits
    ``0``..``9``): each class is sorted deterministically by ``image_id`` and
    windowed by ``batch_index``; any shortfall is filled from other classes'
    leftovers without repeats. Only train-split, non-``all_agree`` rows are
    eligible (the train-only discipline; ``all_agree`` never reaches the prompt,
    so counting it would inflate the reported batch size). Returns
    ``(rows, counts_by_class)``.
    """
    class_list = list(classes)
    eligible = [
        r for r in records
        if split_kind(r.get("split")) == "train"
        and r.get("misalignment_type") != "all_agree"
    ]
    by_class: dict[str, list[dict[str, Any]]] = {
        c: sorted(
            (r for r in eligible if r.get("sme_truth") == c),
            key=lambda r: str(r.get("image_id", "")),
        )
        for c in class_list
    }
    counts: dict[str, int] = {c: 0 for c in class_list}
    if not class_list:
        return [], counts

    # Interleave the classes round-robin into ONE deterministic ordering, then
    # page it by batch_index. Slicing a fixed ordering makes consecutive pages
    # disjoint by construction (no cross-page repeats even when a class is
    # exhausted mid-page) while keeping each page balanced across classes.
    ordering: list[tuple[dict[str, Any], str]] = []
    depth = 0
    while True:
        advanced = False
        for cls in class_list:
            if depth < len(by_class[cls]):
                ordering.append((by_class[cls][depth], cls))
                advanced = True
        if not advanced:
            break
        depth += 1

    start = batch_index * batch_size
    picked: list[dict[str, Any]] = []
    for row, cls in ordering[start : start + batch_size]:
        picked.append(row)
        counts[cls] += 1
    return picked, counts


def propose_growth_batch(
    *,
    repo_root: Path | str,
    run_id: str,
    base_version: str = "v0.1",
    domain: str = DOMAIN,
    batch_index: int = 0,
    batch_size: int = DEFAULT_GROW_BATCH_SIZE,
    model_id: str | None = None,
    chat_callable: ChatCallable | None = None,
    proposed_files: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Propose policy growth from a stratified 50/50 batch of misclassifications.

    Tests / internal callers may pass ``proposed_files`` directly to skip the
    LLM call. Parse failures persist as ``status: parse_error``.
    """
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("run_id is required")
    if not isinstance(batch_index, int) or batch_index < 0:
        raise ValueError("batch_index must be a non-negative integer")
    if not isinstance(batch_size, int) or batch_size < 2:
        raise ValueError("batch_size must be an integer >= 2")
    base_version = _validate_version(base_version)

    root = _repo_root(repo_root)
    base_dir = _version_dir(root, base_version, domain)
    effective_model = model_id or DEFAULT_POLICY_MODEL
    if effective_model not in ALLOWED_POLICY_MODELS:
        raise ValueError(f"unsupported policy proposal model_id: {effective_model}")

    run_dir = root / "data" / "runs" / run_id
    mis_path = run_dir / "scoring" / "misalignment.json"
    if not mis_path.exists() and _run_has_score_inputs(run_dir):
        try:
            from pipeline.scoring.run_scoring import run_scoring  # noqa: PLC0415

            run_scoring(run_id, root, runs_root=root / "data" / "runs")
        except Exception as exc:  # noqa: BLE001
            raise FileNotFoundError(
                f"missing scoring misalignment file and auto-scoring failed: "
                f"{mis_path}: {type(exc).__name__}: {exc}"
            ) from exc
    if not mis_path.exists():
        raise FileNotFoundError(f"missing scoring misalignment file: {mis_path}")

    misalignment = json.loads(mis_path.read_text(encoding="utf-8"))
    records = misalignment.get("records", []) or []
    classes = get_ontology(domain).l1_classes
    batch_rows, class_counts = _stratified_batch_rows(
        records, classes=classes, batch_index=batch_index, batch_size=batch_size
    )
    batch_size_actual = len(batch_rows)
    if batch_size_actual == 0:
        # Empty batch (e.g. a multiclass area whose truth labels don't match the
        # binary defaults, a holdout-only run, or a clean-on-train run). Fail
        # loud instead of prompting the drafter with zero misalignment evidence.
        raise ValueError(
            "no eligible train misalignments for a growth batch: need at least "
            f"one misaligned TRAIN image in {domain} across classes "
            f"{list(classes)} (batch_index={batch_index})."
        )

    bord_path = run_dir / "scoring" / "borderline.json"
    borderline = (
        json.loads(bord_path.read_text(encoding="utf-8"))
        if bord_path.exists()
        else None
    )
    inputs = PolicyIterationInputs(
        misalignment={"records": batch_rows},
        borderline=borderline,
        policy_markdown=load_policy_markdown(base_dir),
        policy_graph_version=f"{domain}.{base_version}",
    )

    proposal_id = _new_proposal_id()
    created_at = datetime.now(timezone.utc).isoformat()
    batch_meta: dict[str, Any] = {
        "batch_size_requested": batch_size,
        "batch_size_actual": batch_size_actual,
        "classes": list(classes),
        "per_class_counts": class_counts,
    }
    # Keep the binary fields for the GenAI area so existing readers/UI still work.
    if tuple(classes) == (SME_TRUTH_POSITIVE_LABEL, SME_TRUTH_NEGATIVE_LABEL):
        batch_meta["n_positives"] = class_counts.get(SME_TRUTH_POSITIVE_LABEL, 0)
        batch_meta["n_negatives"] = class_counts.get(SME_TRUTH_NEGATIVE_LABEL, 0)
        batch_meta["sme_truth_positive_label"] = SME_TRUTH_POSITIVE_LABEL
        batch_meta["sme_truth_negative_label"] = SME_TRUTH_NEGATIVE_LABEL

    if proposed_files is None:
        if chat_callable is None:
            chat_callable = _chat_callable_for(effective_model)
        # Build the user payload via the iterator helper (uses the batch only),
        # then annotate it with batch_context so the LLM sees the stratification.
        user_payload = build_user_prompt(
            inputs, max_rows=max(batch_size, 1), severity=("high", "medium", "low")
        )
        user_payload["batch_context"] = {
            "batch_index": batch_index,
            "batch_size_requested": batch_size,
            "batch_size_actual": batch_size_actual,
            "classes": list(classes),
            "per_class_counts": class_counts,
            "base_version": base_version,
        }
        prompt = {
            "messages": [
                {"role": "system", "content": _GROW_BATCH_SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(user_payload, indent=2)},
            ],
            "user_payload": user_payload,
        }
        try:
            raw_response = chat_callable(
                prompt["messages"], model_id=effective_model, reasoning_effort="high"
            )
        except Exception as exc:  # noqa: BLE001 - persist provider/proxy failures for review
            error = _error_summary(exc)
            metadata = {
                "proposal_id": proposal_id,
                "kind": "grow_batch",
                "base_version": base_version,
                "batch_index": batch_index,
                "batch": batch_meta,
                "run_id": run_id,
                "model_id": effective_model,
                "created_at": created_at,
                "status": "parse_error",
                "files_changed": [],
                "files_added": [],
                "files_removed": [],
                "error": error,
                "raw_response": "",
            }
            return _write_proposal_dir(
                repo_root=root,
                proposal_id=proposal_id,
                metadata=metadata,
                prompt=prompt,
                raw_response="",
                proposed_files={},
            )
        try:
            proposed_files, removed = _proposal_from_llm_json(raw_response)
        except ValueError as exc:
            metadata = {
                "proposal_id": proposal_id,
                "kind": "grow_batch",
                "base_version": base_version,
                "batch_index": batch_index,
                "batch": batch_meta,
                "run_id": run_id,
                "model_id": effective_model,
                "created_at": created_at,
                "status": "parse_error",
                "files_changed": [],
                "files_added": [],
                "files_removed": [],
                "error": str(exc),
                "raw_response": raw_response,
            }
            return _write_proposal_dir(
                repo_root=root,
                proposal_id=proposal_id,
                metadata=metadata,
                prompt=prompt,
                raw_response=raw_response,
                proposed_files={},
            )
        files_removed = removed
    else:
        prompt = {
            "source": "direct_api",
            "kind": "grow_batch",
            "run_id": run_id,
            "base_version": base_version,
            "batch_index": batch_index,
            "batch": batch_meta,
            "model_id": effective_model,
            "files": sorted(proposed_files),
        }
        proposed_files = {
            _validate_md_filename(filename): _coerce_content(
                content, filename=filename
            )
            for filename, content in proposed_files.items()
        }
        raw_response = json.dumps(
            {
                "files": [
                    {"path": filename, "change": "proposed", "content": content}
                    for filename, content in sorted(proposed_files.items())
                ],
            },
            sort_keys=True,
        )
        files_removed = []

    removed_list = [_validate_md_filename(f) for f in (files_removed or [])]
    changed, added, removed = _classify_changes(
        base_dir=base_dir,
        proposed_files=proposed_files,
        files_removed=removed_list,
    )
    metadata = {
        "proposal_id": proposal_id,
        "kind": "grow_batch",
        "base_version": base_version,
        "domain": domain,
        "batch_index": batch_index,
        "batch": batch_meta,
        "run_id": run_id,
        "model_id": effective_model,
        "created_at": created_at,
        "status": "pending",
        "files_changed": changed,
        "files_added": added,
        "files_removed": removed,
    }
    return _write_proposal_dir(
        repo_root=root,
        proposal_id=proposal_id,
        metadata=metadata,
        prompt=prompt,
        raw_response=raw_response,
        proposed_files=proposed_files,
    )


def list_policy_versions(*, repo_root: Path | str, domain: str = DOMAIN) -> dict[str, Any]:
    """Return available policy versions for the web API."""
    domain_dir = _policy_domain_dir(repo_root, domain)
    versions: list[dict[str, Any]] = []
    for path in sorted(domain_dir.iterdir() if domain_dir.exists() else []):
        if not path.is_dir() or not _VERSION_RE.match(path.name):
            continue
        file_count = len([p for p in path.glob("*.md") if p.is_file()])
        versions.append(
            {
                "version": path.name,
                "files": file_count,
                "complete": file_count > 0,
                "path": str(path.relative_to(_repo_root(repo_root))),
            }
        )
    versions.sort(key=lambda v: _version_key(v["version"]))
    complete_versions = [version for version in versions if version["complete"]]
    return {
        "domain": domain,
        "versions": versions,
        "current": complete_versions[-1]["version"] if complete_versions else None,
    }


def _version_key(version: str) -> tuple[int, int]:
    match = _VERSION_RE.match(version)
    if not match:
        raise ValueError(f"invalid policy version: {version!r}")
    return int(match.group(1)), int(match.group(2))


def _next_version(repo_root: Path | str, domain: str = DOMAIN) -> str:
    domain_dir = _policy_domain_dir(repo_root, domain)
    if not domain_dir.is_dir():
        return "v0.1"
    keys = [_version_key(p.name) for p in domain_dir.iterdir() if p.is_dir() and _VERSION_RE.match(p.name)]
    if not keys:
        return "v0.1"
    major, minor = max(keys)
    return f"v{major}.{minor + 1}"


def _latest_version(repo_root: Path | str, domain: str = DOMAIN) -> str | None:
    """Return the highest existing policy version dir name, or None if none."""
    domain_dir = _policy_domain_dir(repo_root, domain)
    if not domain_dir.is_dir():
        return None
    dirs = [p.name for p in domain_dir.iterdir() if p.is_dir() and _VERSION_RE.match(p.name)]
    if not dirs:
        return None
    return max(dirs, key=_version_key)


def _find_proposal_json(repo_root: Path | str, proposal_id: str) -> Path:
    active = _proposal_dir(repo_root, proposal_id) / "proposal.json"
    if active.exists():
        return active
    archived = _archive_dir(repo_root, proposal_id) / "proposal.json"
    if archived.exists():
        return archived
    raise FileNotFoundError(f"unknown proposal_id: {proposal_id}")


def list_proposals(
    *,
    repo_root: Path | str,
    include_errors: bool = False,
) -> dict[str, Any]:
    root = _proposal_root(repo_root)
    proposals: list[dict[str, Any]] = []
    if root.exists():
        for path in sorted(root.glob("*/proposal.json")):
            if path.parent.name == "_archive":
                continue
            proposals.append(_read_json(path))
        archive = root / "_archive"
        if archive.exists():
            for path in sorted(archive.glob("*/proposal.json")):
                proposals.append(_read_json(path))
    status_priority = {"pending": 3, "accepted": 2, "rejected": 1, "parse_error": 0}
    proposals.sort(
        key=lambda p: (
            p.get("created_at", ""),
            status_priority.get(str(p.get("status", "")), -1),
        ),
        reverse=True,
    )
    hidden_error_count = sum(1 for p in proposals if p.get("status") == "parse_error")
    if not include_errors:
        proposals = [p for p in proposals if p.get("status") != "parse_error"]
    return {
        "proposals": proposals,
        "hidden_error_count": 0 if include_errors else hidden_error_count,
        "include_errors": include_errors,
    }


def _diff_for_file(*, filename: str, before: str, after: str) -> str:
    return "".join(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=f"a/{filename}",
            tofile=f"b/{filename}",
        )
    )


def get_proposal(*, repo_root: Path | str, proposal_id: str) -> dict[str, Any]:
    proposal_json = _find_proposal_json(repo_root, proposal_id)
    prop_dir = proposal_json.parent
    meta = _read_json(proposal_json)
    base_version = meta.get("base_version")
    domain = meta.get("domain") or DOMAIN
    base_dir = _version_dir(repo_root, base_version, domain) if base_version else None
    diffs: list[dict[str, Any]] = []

    for filename in meta.get("files_changed", []):
        filename = _validate_md_filename(filename)
        if base_dir is None:
            # cold-start has no base; should never appear in files_changed.
            continue
        before = (base_dir / filename).read_text(encoding="utf-8")
        after = (prop_dir / "proposed" / filename).read_text(encoding="utf-8")
        diffs.append(
            {
                "path": filename,
                "change": "modified",
                "unified_diff": _diff_for_file(filename=filename, before=before, after=after),
                "before": before,
                "after": after,
            }
        )
    for filename in meta.get("files_added", []):
        filename = _validate_md_filename(filename)
        after = (prop_dir / "proposed" / filename).read_text(encoding="utf-8")
        diffs.append(
            {
                "path": filename,
                "change": "added",
                "unified_diff": _diff_for_file(filename=filename, before="", after=after),
                "before": "",
                "after": after,
            }
        )
    for filename in meta.get("files_removed", []):
        filename = _validate_md_filename(filename)
        if base_dir is None:
            continue
        before = (base_dir / filename).read_text(encoding="utf-8")
        diffs.append(
            {
                "path": filename,
                "change": "removed",
                "unified_diff": _diff_for_file(filename=filename, before=before, after=""),
                "before": before,
                "after": "",
            }
        )
    out = dict(meta)
    out["diffs"] = diffs
    return out


def candidate_contents(directory: Path) -> dict[str, bytes]:
    """Capture the exact policy content about to be sent for judging."""
    return {p.name: p.read_bytes() for p in directory.iterdir()
            if p.is_file() and (p.suffix == ".md" or p.name == "edges.json")}


def accept_proposal(
    *, repo_root: Path | str, proposal_id: str, allow_branch: bool = False,
    new_version: str | None = None,
    expected_candidate: dict[str, bytes] | None = None,
) -> dict[str, Any]:
    """Accept a pending proposal and create the next policy version.

    ``allow_branch=True`` (the experiment crank) skips the stale-base guard:
    every crank run starts from the SAME fixed baseline generator (k=0 is
    constant across run numbers), so accepted versions legitimately BRANCH
    from a non-latest base. Lineage is recorded per proposal/experiment;
    version names stay globally unique. The manual web flow keeps the guard:
    there, building from a stale base is always a silent revert.

    ``new_version`` names the minted version explicitly (the crank uses
    ``v<run_number>.<k>`` so a version reads as "run R accepted at cycle k").
    Must match ``vMAJOR.MINOR``; if the name is already taken the global
    ``_next_version`` fallback applies instead of failing the accept.

    Existing graphs are validated again from the staged proposal, even for
    manual approval. The worker also supplies the exact candidate it scored.
    """
    root = _repo_root(repo_root)
    prop_dir = _proposal_dir(root, proposal_id)
    proposal_json = prop_dir / "proposal.json"
    if not proposal_json.exists():
        raise FileNotFoundError(f"unknown active proposal_id: {proposal_id}")
    meta = _read_json(proposal_json)
    if meta.get("status") != "pending":
        raise ValueError(f"proposal is not pending: {meta.get('status')}")

    base_version = meta.get("base_version")
    domain = meta.get("domain") or DOMAIN
    if new_version is not None:
        if not _VERSION_RE.match(new_version):
            raise ValueError(f"new_version must match vMAJOR.MINOR: {new_version!r}")
        if (_policy_domain_dir(root, domain) / new_version).exists():
            # Name taken (e.g. a re-run of the same run number): fall back to
            # the global mint rather than failing a paid accept.
            new_version = _next_version(root, domain)
    else:
        new_version = _next_version(root, domain)
    new_dir = _policy_domain_dir(root, domain) / new_version
    if new_dir.exists():
        raise FileExistsError(f"policy version already exists: {new_version}")

    # Stale-base guard: the new version is copied from ``base_version`` but
    # numbered after the CURRENT latest. If a newer version was materialized
    # after this proposal was drafted, accepting would silently revert it.
    latest = _latest_version(root, domain)
    if base_version is None:
        if expected_candidate is not None:
            raise ValueError("Scored edits require an existing base policy")
        # Cold-start only makes sense on an empty graph — its accept path copies
        # ONLY files_added, so accepting it over an existing version would drop
        # every node the latest version has (same silent data loss as a stale base).
        if latest is not None:
            raise ValueError(
                f"cold-start proposal but policy {latest} already exists in "
                f"{domain}: accepting would build {new_version} from only the "
                f"seed files and drop {latest}'s nodes. Use a grow/diff proposal "
                f"against {latest} instead."
            )
    elif (
        not allow_branch
        and latest is not None
        and _version_key(base_version) != _version_key(latest)
    ):
        raise ValueError(
            f"proposal base {base_version} is stale: the current policy "
            f"version is {latest}. Accepting would build {new_version} from "
            f"{base_version} and silently drop {latest}'s changes. Regenerate "
            f"the proposal against {latest} first."
        )

    if base_version is None:
        # Cold-start path: there is no base version to copy from. Start with
        # an empty version dir and overlay only the proposed (added) files.
        new_dir.mkdir(parents=True, exist_ok=False)
        try:
            for filename in meta.get("files_added", []):
                filename = _validate_md_filename(filename)
                shutil.copyfile(prop_dir / "proposed" / filename, new_dir / filename)
            # files_changed and files_removed are not meaningful for cold start.
        except Exception:
            shutil.rmtree(new_dir, ignore_errors=True)
            raise
    else:
        from tempfile import TemporaryDirectory

        from pipeline.draft_validation import sync_declared_edges, validate_candidate

        base_dir = _version_dir(root, base_version, domain)
        # Read staged content once so the files we validate are the ones we
        # apply. A failed check must never expose a partial policy version.
        files = {}
        for name in meta.get("files_changed", []) + meta.get("files_added", []):
            source = prop_dir / "proposed" / _validate_md_filename(name)
            files[name] = source.read_bytes().decode("utf-8")
        removed = [_validate_md_filename(name) for name in meta.get("files_removed", [])]
        errors = validate_candidate(base_dir=base_dir, files=files, removed=removed)
        if errors:
            raise ValueError("Draft failed structural validation (" + ", ".join(errors) + ")")
        with TemporaryDirectory(dir=new_dir.parent) as tmp:
            built = Path(tmp) / "candidate"
            shutil.copytree(base_dir, built)
            for name, text in files.items():
                (built / name).write_bytes(text.encode("utf-8"))
            for filename in removed:
                target = built / filename
                if target.exists():
                    target.unlink()
            sync_declared_edges(base_dir=base_dir, out_dir=built, files=files)
            if expected_candidate is not None and candidate_contents(built) != expected_candidate:
                raise ValueError("Proposed policy differs from the scored candidate")
            built.rename(new_dir)

    meta["status"] = "accepted"
    meta["accepted_into_version"] = new_version
    if allow_branch:
        meta["accepted_as_branch"] = True  # parent = base_version, not latest
    _atomic_write_json(proposal_json, meta)
    return {"new_version": new_version, "path": str(new_dir.relative_to(root))}


def reject_proposal(*, repo_root: Path | str, proposal_id: str) -> dict[str, Any]:
    """Reject and archive an active proposal."""
    root = _repo_root(repo_root)
    prop_dir = _proposal_dir(root, proposal_id)
    if not prop_dir.exists():
        raise FileNotFoundError(f"unknown active proposal_id: {proposal_id}")
    proposal_json = prop_dir / "proposal.json"
    meta = _read_json(proposal_json)
    meta["status"] = "rejected"
    _atomic_write_json(proposal_json, meta)

    archive = _archive_dir(root, proposal_id)
    archive.parent.mkdir(parents=True, exist_ok=True)
    if archive.exists():
        raise FileExistsError(f"archived proposal already exists: {proposal_id}")
    shutil.move(str(prop_dir), str(archive))
    return {"proposal_id": proposal_id, "status": "rejected", "path": str(archive.relative_to(root))}


__all__ = [
    "ALLOWED_POLICY_MODELS",
    "DEFAULT_POLICY_MODEL",
    "ANTHROPIC_POLICY_MODEL",
    "SME_TRUTH_NEGATIVE_LABEL",
    "SME_TRUTH_POSITIVE_LABEL",
    "DEFAULT_GROW_BATCH_SIZE",
    "accept_proposal",
    "candidate_contents",
    "get_proposal",
    "list_policy_versions",
    "list_proposals",
    "propose_diff",
    "propose_growth_batch",
    "reject_proposal",
    "seed_cold_start_proposal",
]
