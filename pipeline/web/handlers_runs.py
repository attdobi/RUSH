"""JSON dispatcher for RUSH local API endpoints.

Dispatches:
* ``/api/health`` and ``/api/runs*`` (X1 — this module)
* ``/api/decision-quality`` and ``/api/insights`` (X2 — ``handlers_dq``)
* ``/api/policy/*`` (X3 — ``handlers_policy``)

Keeping a single dispatcher avoids duplicating the JSON envelope/error
plumbing per slice; per-feature handlers stay in their own modules.
"""
from __future__ import annotations

from collections.abc import Callable
import gzip
import json
import re
import sys
import traceback
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, urlsplit

from pipeline.thumbnails import thumbnail_rel_path_for_source, validate_source_repo_path

from . import change_images, handlers_dq, handlers_experiment, handlers_policy, handlers_tree, studies
from ._safety import (
    APIError,
    read_json_body,
    require_launch_code,
    validate_cascade_payload,
    validate_experiment_payload,
    validate_start_payload,
)
from .build_id import get_build_id
from .demo_area import area_from_query, policy_version_matches_area
from .run_registry import RunRegistry


# These call paid models. A study asks for its share of the day in studies.start.
_PAID = {"/api/runs/start", "/api/runs/start-cascade", "/api/experiments/start",
         "/api/policy/propose-diff", "/api/policy/cold-start", "/api/policy/grow-batch"}


def _host_folders(handler) -> list[tuple[str, str]]:
    """Folders of this host that must not appear in a response, longest first."""
    from pipeline.io_paths import REPO_ROOT

    pairs: dict[str, str] = {}
    for folder, stand_in in (
        (getattr(handler, "repo_root", None), "<repo>"),
        (REPO_ROOT, "<repo>"),
        (Path.home(), "~"),
    ):
        if folder is None:
            continue
        try:
            text = str(Path(folder).resolve())
        except OSError:
            continue
        # "/" or a one-level folder such as "/root" would match far too much.
        if len(Path(text).parts) < 3:
            continue
        pairs.setdefault(text, stand_in)
    return sorted(pairs.items(), key=lambda pair: len(pair[0]), reverse=True)


def public_text(handler, text: str) -> str:
    """Take this host's folders out of text that is about to leave the server.

    The site is public. Log tails, error messages and stored run files can
    name the checkout or the home folder of the machine that serves it, so
    every JSON response passes through here: the repository root becomes
    ``<repo>`` and the home folder ``~``.
    """
    for folder, stand_in in _host_folders(handler):
        # "RUSH" is no part of its neighbor "RUSH-ui", which the home folder's turn covers.
        for form in {folder, json.dumps(folder)[1:-1]}:
            text = re.sub(re.escape(form) + r"(?![\w-])", stand_in, text)
    return text


def gzipped(raw: bytes) -> bytes:
    return gzip.compress(raw, compresslevel=5, mtime=0)


def packed(handler, raw: bytes, squeeze: Callable[[bytes], bytes] = gzipped) -> tuple[bytes, dict[str, str]]:
    """The body as it goes out, and the headers that say so. Text shrinks to about a tenth, which
    counts when a study fills the line with images at the same time."""
    headers = {"Vary": "Accept-Encoding"}
    asked = handler.headers.get("Accept-Encoding") or ""
    if len(raw) > 1400 and re.search(r"\bgzip\b(?!\s*;\s*q=0(?:\.0*)?\s*(?:,|$))", asked):
        raw = squeeze(raw)
        headers["Content-Encoding"] = "gzip"
    return raw, {**headers, "Content-Length": str(len(raw))}


def send_json(handler, status: int, payload: dict[str, Any]) -> None:
    raw, headers = packed(handler, public_text(handler, json.dumps(payload, sort_keys=False)).encode("utf-8"))
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    for name, value in headers.items():
        handler.send_header(name, value)
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    handler.wfile.write(raw)


def send_api_error(handler, exc: APIError) -> None:
    send_json(handler, exc.status, exc.to_payload())


def _not_found(path: str) -> APIError:
    return APIError(404, "not_found", f"unknown endpoint: {path}")


def _redirect(handler, location: str) -> None:
    handler.send_response(302)
    handler.send_header("Location", location)
    handler.send_header("Content-Length", "0")
    # Never cache the redirect itself: the thumbnail-vs-source decision flips
    # as derived thumbnails get built, and a cached 302 pins the browser to
    # the multi-MB source image for an hour. The TARGET carries a ?v=build-id
    # cachebuster and stays cacheable — that is where the bytes are.
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()


def _judge_text(policy: str, area: str) -> str:
    """Everything a judge reads beside the images when a run grows its graph from ``v0.0``."""
    from pipeline.providers import kg_label

    rules_only = {"Generative_AI": kg_label.empty_start_prompt, "MNIST_Digits": kg_label.mnist_start_prompt,
                  "Flagged_Digits": kg_label.flag_start_prompt}
    try:
        rules_only[area](policy)
    except (KeyError, ValueError) as exc:
        raise APIError(404, "not_found", "the judges of this version read its files") from exc
    system, question = kg_label.brief_prompt(policy, area=area, examples=bool(kg_label.example_pictures(policy)))
    return f"Instructions\n\n{system}\n\nQuestion\n\n{question}\n"


def handle_policy_render(handler) -> None:
    """Serve a policy bundle render as browsable plain text.

    ``?area=<area>&version=<vX.Y>&render=full|compressed|judge`` — the compressed
    render IS the artifact a small production judge labels under (the
    deterministic structural digest), so the SME must be able to read exactly
    what shipped. ``judge`` is the whole text a judge gets in a run that starts
    from the question alone. A size header line makes the prompt-mass
    comparison one-glance.
    """
    import re as _re

    from pipeline.policy_diff import _version_dir
    from pipeline.policy_iterator import load_policy_markdown
    from pipeline.policy_render import compress_policy_markdown
    from pipeline.web.demo_area import normalize_policy_area

    query = parse_qs(urlsplit(handler.path).query, keep_blank_values=True)
    try:
        area = normalize_policy_area((query.get("area") or [None])[0])
    except ValueError as exc:
        raise APIError(400, "bad_request", str(exc)) from exc
    version = (query.get("version") or ["v0.1"])[0].strip() or "v0.1"
    if not _re.fullmatch(r"v[0-9][\w.\-]*", version):
        raise APIError(400, "bad_request", f"invalid policy version: {version!r}")
    render = (query.get("render") or ["compressed"])[0].strip() or "compressed"
    if render not in {"full", "compressed", "judge"}:
        raise APIError(400, "bad_request", "render must be full|compressed|judge")
    try:
        policy_dir = _version_dir(handler.repo_root, version, area)
    except (FileNotFoundError, ValueError) as exc:
        raise APIError(404, "not_found", f"no such policy version: {area}/{version}") from exc
    full = load_policy_markdown(policy_dir)
    text = {"full": lambda policy: policy, "compressed": compress_policy_markdown,
            "judge": lambda policy: _judge_text(policy, area)}[render](full)
    header = (
        f"# {area} {version} — {render} render · {len(text)} chars "
        f"(~{len(text) // 4} tokens)"
        + (f" · full render: {len(full)} chars (~{len(full) // 4} tokens)\n\n"
           if render == "compressed" else "\n\n")
    )
    raw = (header + text).encode("utf-8")
    handler.send_response(200)
    handler.send_header("Content-Type", "text/plain; charset=utf-8")
    handler.send_header("Content-Length", str(len(raw)))
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    handler.wfile.write(raw)


def handle_thumbnail(handler) -> None:
    query = parse_qs(urlsplit(handler.path).query, keep_blank_values=True)
    requested = (query.get("path") or [""])[0]
    if not requested:
        raise APIError(400, "bad_request", "path query parameter is required")
    try:
        source_rel = validate_source_repo_path(handler.repo_root, requested)
    except ValueError as exc:
        raise APIError(400, "bad_request", str(exc)) from exc

    thumbnail_rel = thumbnail_rel_path_for_source(source_rel)
    target_rel = thumbnail_rel if (handler.repo_root / thumbnail_rel).is_file() else source_rel
    location = "/" + quote(target_rel.as_posix(), safe="/")
    separator = "&" if "?" in location else "?"
    _redirect(handler, f"{location}{separator}v={get_build_id()}")


def _filter_runs_for_query(
    runs: list[dict[str, Any]], query: dict[str, list[str]]
) -> tuple[int, dict[str, Any]]:
    try:
        area = area_from_query(query)
    except ValueError as exc:
        return 400, {"error": str(exc)}
    return 200, {
        "runs": [
            row
            for row in runs
            if policy_version_matches_area(row.get("policy_graph_version"), area)
        ]
    }


def handle_api(handler, registry: RunRegistry, *, method: str) -> None:
    path = urlsplit(handler.path).path.rstrip("/") or "/"
    try:
        # Every POST writes or spends, so all of them need the launch code. One
        # check ahead of the routes means a new route cannot miss it.
        body_in: dict[str, Any] = {}
        if method == "POST":
            body_in = read_json_body(handler)
            require_launch_code(body_in)
            # Only an experiment can be rehearsed. The other routes know no "live" and would spend.
            rehearsal = path == "/api/experiments/start" and body_in.get("live") is False
            if path in _PAID and not rehearsal:
                studies.refuse_past_limit(handler.repo_root)

        if method == "GET" and path == "/api/training-traces":
            from . import training_traces
            training_traces.serve(handler)
            return

        if method == "GET" and path == "/api/health":
            send_json(
                handler,
                200,
                {
                    "status": "ok",
                    "server_version": handler.server_version_name,
                    "started_at": handler.started_at,
                },
            )
            return

        if method == "GET" and path == "/api/build-id":
            send_json(
                handler,
                200,
                {"build_id": get_build_id(), "started_at": handler.started_at},
            )
            return

        if method == "GET" and path == "/api/runs":
            query = parse_qs(urlsplit(handler.path).query, keep_blank_values=True)
            status, body = _filter_runs_for_query(registry.list_runs(), query)
            send_json(handler, status, body)
            return

        if method == "GET" and path == "/api/jobs":
            query = parse_qs(urlsplit(handler.path).query, keep_blank_values=True)
            running_only = (query.get("running") or [""])[0] in ("1", "true")
            send_json(handler, 200, {"jobs": registry.list_jobs(running_only=running_only)})
            return

        if method == "GET" and path == "/api/thumbnail":
            handle_thumbnail(handler)
            return

        if method == "POST" and path == "/api/runs/start":
            payload = validate_start_payload(body_in)
            state = registry.start_job(payload)
            run_token = state["job_id"]
            send_json(
                handler,
                202,
                {
                    "run_id": run_token,
                    "job_id": run_token,
                    "status_url": f"/api/runs/{run_token}/status",
                    "log_url": f"/api/runs/{run_token}/log",
                },
            )
            return

        if method == "POST" and path == "/api/runs/start-cascade":
            payload = validate_cascade_payload(body_in)
            state = registry.start_cascade_job(payload)
            run_token = state["job_id"]
            send_json(
                handler,
                202,
                {
                    "run_id": run_token,
                    "job_id": run_token,
                    "kind": "cascade",
                    "status_url": f"/api/runs/{run_token}/status",
                    "log_url": f"/api/runs/{run_token}/log",
                },
            )
            return

        # ----- experiment crank (seeded PPO iteration runs) ----------------
        if method == "GET" and path == "/api/experiments":
            status, body = handlers_experiment.handle_list_experiments(
                handler.repo_root, jobs_fn=registry.list_jobs
            )
            send_json(handler, status, body)
            return
        if method == "GET" and path == "/api/area-stats":
            query = parse_qs(urlsplit(handler.path).query, keep_blank_values=True)
            status, body = handlers_experiment.handle_area_stats(query)
            send_json(handler, status, body)
            return
        if method == "POST" and path == "/api/genai/splits/mint":
            status, body = handlers_experiment.handle_mint_splits(
                handler.repo_root, body_in, registry
            )
            send_json(handler, status, body)
            return
        if method == "GET" and path == "/api/adjudication":
            query = parse_qs(urlsplit(handler.path).query, keep_blank_values=True)
            status, body = handlers_experiment.handle_adjudication_queue(
                handler.repo_root, query
            )
            send_json(handler, status, body)
            return
        if method == "POST" and path == "/api/adjudication/review":
            status, body = handlers_experiment.handle_adjudication_review(
                handler.repo_root, body_in
            )
            send_json(handler, status, body)
            return
        if method == "POST" and path == "/api/experiments/start":
            payload = validate_experiment_payload(body_in)
            state = registry.start_experiment_job(payload)
            job_token = state["job_id"]
            send_json(
                handler,
                202,
                {
                    "run_id": job_token,
                    "job_id": job_token,
                    "kind": "experiment",
                    "status_url": f"/api/runs/{job_token}/status",
                    "log_url": f"/api/runs/{job_token}/log",
                },
            )
            return
        if method == "GET" and path == "/api/studies":
            send_json(handler, 200, studies.overview(handler.repo_root, registry))
            return
        if method == "GET" and path == "/api/spending":
            send_json(handler, 200, studies.all_time(handler.repo_root, handler.web_root))
            return
        if method == "GET" and path.startswith("/api/studies/readings/"):
            send_json(handler, 200, studies.reading(handler.repo_root, path.rsplit("/", 1)[1]))
            return
        if method == "POST" and path == "/api/studies/start":
            job_token = studies.start(body_in, registry)["job_id"]
            send_json(handler, 202, {
                "run_id": job_token, "job_id": job_token, "kind": "study",
                "status_url": f"/api/runs/{job_token}/status",
                "log_url": f"/api/runs/{job_token}/log",
            })
            return
        # ----- decision-tree runs (read-only) -------------------------------
        if method == "GET" and path == "/api/tree-forests":
            query = parse_qs(urlsplit(handler.path).query, keep_blank_values=True)
            status, body = handlers_tree.handle_list_tree_forests(handler.repo_root, query)
            send_json(handler, status, body)
            return
        forest_parts = path.split("/")
        if method == "GET" and len(forest_parts) == 4 and forest_parts[:3] == ["", "api", "tree-forests"]:
            status, body = handlers_tree.handle_get_tree_forest(handler.repo_root, forest_parts[3])
            send_json(handler, status, body)
            return
        if method == "GET" and path == "/api/tree-experiments":
            query = parse_qs(urlsplit(handler.path).query, keep_blank_values=True)
            status, body = handlers_tree.handle_list_tree_experiments(handler.repo_root, query)
            send_json(handler, status, body)
            return
        tree_parts = path.split("/")
        if method == "GET" and len(tree_parts) == 5 and tree_parts[:3] == ["", "api", "tree-experiments"] \
                and tree_parts[4] == "images":
            status, body = handlers_tree.handle_get_learned_images(handler.repo_root, tree_parts[3])
            send_json(handler, status, body)
            return
        if method == "GET" and len(tree_parts) == 6 and tree_parts[:3] == ["", "api", "tree-experiments"] \
                and tree_parts[4] == "images":
            query = parse_qs(urlsplit(handler.path).query, keep_blank_values=True)
            status, body = handlers_tree.handle_get_tree_images(
                handler.repo_root, tree_parts[3], tree_parts[5], some=query.get("some") == ["1"]
            )
            send_json(handler, status, body)
            return
        if (
            method == "GET"
            and len(tree_parts) == 4
            and tree_parts[:3] == ["", "api", "tree-experiments"]
        ):
            status, body = handlers_tree.handle_get_tree_experiment(
                handler.repo_root, tree_parts[3]
            )
            send_json(handler, status, body)
            return

        exp_parts = path.split("/")
        if len(exp_parts) >= 4 and exp_parts[:3] == ["", "api", "experiments"]:
            experiment_id = exp_parts[3]
            if method == "GET" and len(exp_parts) == 4:
                status, body = handlers_experiment.handle_get_experiment(
                    handler.repo_root, experiment_id, jobs_fn=registry.list_jobs
                )
                send_json(handler, status, body)
                return
            if method == "GET" and len(exp_parts) == 5 and exp_parts[4] == "images":
                send_json(handler, 200, change_images.changes(handler.repo_root, experiment_id))
                return
            if method == "GET" and len(exp_parts) == 7 and exp_parts[4] == "images":
                send_json(handler, 200, change_images.one(handler.repo_root, experiment_id, exp_parts[5], exp_parts[6]))
                return
            if method == "POST" and len(exp_parts) == 5 and exp_parts[4] == "review":
                status, body = handlers_experiment.handle_gate_review(
                    handler.repo_root, experiment_id, body_in
                )
                send_json(handler, status, body)
                return

        parts = path.split("/")
        if len(parts) == 5 and parts[:3] == ["", "api", "runs"]:
            token = parts[3]
            action = parts[4]
            if method == "GET" and action == "status":
                send_json(handler, 200, registry.status(token))
                return
            if method == "POST" and action in {"compute-now", "compute"}:
                send_json(handler, 200, registry.compute_now(token))
                return
            if method == "POST" and action == "score":
                send_json(handler, 200, registry.score(token))
                return
            if method == "POST" and action in {"cancel", "stop"}:
                send_json(handler, 200, registry.cancel_run(token))
                return

        # ----- X2: decision-quality / insights ---------------------------
        if method == "GET" and path == "/api/decision-quality":
            query = parse_qs(urlsplit(handler.path).query, keep_blank_values=True)
            status, body = handlers_dq.handle_decision_quality(query)
            send_json(handler, status, body)
            return
        if method == "GET" and path == "/api/insights":
            query = parse_qs(urlsplit(handler.path).query, keep_blank_values=True)
            status, body = handlers_dq.handle_insights(query)
            send_json(handler, status, body)
            return

        if method == "GET" and path == "/api/policy/render":
            handle_policy_render(handler)
            return

        # ----- X3: policy versions / proposals ---------------------------
        if method == "GET" and path == "/api/policy/versions":
            query = parse_qs(urlsplit(handler.path).query, keep_blank_values=True)
            status, body = handlers_policy.handle_policy_versions(
                handler.repo_root, (query.get("area") or [None])[0]
            )
            send_json(handler, status, body)
            return
        if method == "GET" and path == "/api/policy/images":
            query = parse_qs(urlsplit(handler.path).query, keep_blank_values=True)
            send_json(handler, 200, change_images.rules(
                handler.repo_root, (query.get("area") or [""])[0], (query.get("version") or [""])[0]))
            return
        if method == "GET" and path == "/api/policy/graph":
            query = parse_qs(urlsplit(handler.path).query, keep_blank_values=True)
            version = (query.get("version") or [None])[0]
            area = (query.get("area") or [None])[0]
            status, body = handlers_policy.handle_policy_graph(
                handler.repo_root, version, area
            )
            send_json(handler, status, body)
            return
        if method == "GET" and path == "/api/policy/proposals":
            query = parse_qs(urlsplit(handler.path).query, keep_blank_values=True)
            include_errors = str((query.get("include_errors") or [""])[0]).lower() in {
                "1",
                "true",
                "yes",
            }
            area = (query.get("area") or [None])[0]
            status, body = handlers_policy.handle_list_proposals(
                handler.repo_root, include_errors=include_errors, area=area
            )
            send_json(handler, status, body)
            return
        if method == "POST" and path == "/api/policy/propose-diff":
            query = parse_qs(urlsplit(handler.path).query, keep_blank_values=True)
            async_value = (query.get("async") or [body_in.get("async", "")])[0]
            async_requested = str(async_value).lower() in {"1", "true", "yes"}
            status, body = handlers_policy.handle_propose_diff(
                handler.repo_root, body_in, async_requested=async_requested
            )
            send_json(handler, status, body)
            return
        if method == "POST" and path == "/api/policy/cold-start":
            status, body = handlers_policy.handle_cold_start(
                handler.repo_root, body_in
            )
            send_json(handler, status, body)
            return
        if method == "POST" and path == "/api/policy/grow-batch":
            status, body = handlers_policy.handle_grow_batch(
                handler.repo_root, body_in
            )
            send_json(handler, status, body)
            return
        if method == "POST" and path == "/api/policy/build-pdf":
            status, body = handlers_policy.handle_build_pdf(
                handler.repo_root, body_in
            )
            send_json(handler, status, body)
            return
        # /api/policy/propose-diff/jobs/<id>
        if len(parts) == 6 and parts[:5] == ["", "api", "policy", "propose-diff", "jobs"]:
            if method == "GET":
                status, body = handlers_policy.handle_get_propose_diff_job(
                    handler.repo_root, parts[5]
                )
                send_json(handler, status, body)
                return

        # /api/policy/proposals/<id>(/accept|/reject)?
        if len(parts) >= 5 and parts[:4] == ["", "api", "policy", "proposals"]:
            proposal_id = parts[4]
            if not proposal_id:
                raise _not_found(path)
            if len(parts) == 5 and method == "GET":
                status, body = handlers_policy.handle_get_proposal(
                    handler.repo_root, proposal_id
                )
                send_json(handler, status, body)
                return
            if len(parts) == 6 and method == "POST":
                action = parts[5]
                if action == "accept":
                    status, body = handlers_policy.handle_accept_proposal(
                        handler.repo_root, proposal_id
                    )
                    send_json(handler, status, body)
                    return
                if action == "reject":
                    status, body = handlers_policy.handle_reject_proposal(
                        handler.repo_root, proposal_id
                    )
                    send_json(handler, status, body)
                    return

        raise _not_found(path)
    except APIError as exc:
        send_api_error(handler, exc)
    except Exception as exc:  # noqa: BLE001 — last line of defense for /api/*
        # Without this, a non-APIError (bad subprocess spawn, disk IO error,
        # a bug in a handler) would escape into BaseHTTPRequestHandler, print a
        # traceback, and drop the socket with no body — the client just sees a
        # failed fetch. Turn it into a clean JSON 500 and log the trace.
        traceback.print_exc(file=sys.stderr)
        send_api_error(
            handler,
            APIError(500, "internal_error", f"{type(exc).__name__}: {exc}"),
        )
