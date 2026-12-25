"""Stdlib HTTP server for the local RUSH web UI/API."""
from __future__ import annotations

from contextlib import suppress
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from queue import SimpleQueue
import re
import threading
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from . import covers
from ._safety import APIError, safe_static_path, utcnow_iso, whitelisted_static_prefix
from .build_id import get_build_id
from .handlers_runs import handle_api, packed, public_text, send_api_error
from .run_registry import RunRegistry

SERVER_VERSION = "rush-web-server-v1"


_LOCAL_ASSET_RE = re.compile(
    r"(<(?:script|link)\b[^>]*?\b(?:src|href)=)([\"'])([^\"']+)(\2)",
    re.IGNORECASE,
)


def _with_build_version(url: str, build_id: str) -> str:
    if not url or "://" in url or url.startswith("//") or url.startswith("#"):
        return url
    parts = urlsplit(url)
    query_pairs = [
        (key, value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
        if key != "v"
    ]
    query_pairs.append(("v", build_id))
    return urlunsplit(
        (parts.scheme, parts.netloc, parts.path, urlencode(query_pairs), parts.fragment)
    )


def _rewrite_index_html(raw: bytes, build_id: str) -> bytes:
    """Inject build metadata and version local script/link asset references."""
    html = raw.decode("utf-8")
    meta = f'<meta name="build-id" content="{build_id}">'
    if 'name="build-id"' not in html and "name='build-id'" not in html:
        charset = '<meta charset="utf-8" />'
        if charset in html:
            html = html.replace(charset, f"{charset}\n  {meta}", 1)

    def replace(match: re.Match[str]) -> str:
        prefix, quote, url, suffix = match.groups()
        return f"{prefix}{quote}{_with_build_version(url, build_id)}{suffix}"

    return _LOCAL_ASSET_RE.sub(replace, html).encode("utf-8")


class RushWebRequestHandler(SimpleHTTPRequestHandler):
    """Serve web-root static files and dispatch ``/api/*`` to JSON handlers."""

    server_version_name = SERVER_VERSION
    timeout = 10  # Seconds for a request to come in. A connection that says nothing must not keep a thread.

    def __init__(
        self,
        *args: Any,
        repo_root: Path,
        registry: RunRegistry,
        started_at: str,
        **kwargs: Any,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.web_root = self.repo_root / "web"
        self.registry = registry
        self.started_at = started_at
        super().__init__(*args, directory=str(self.web_root), **kwargs)

    def parse_request(self) -> bool:
        understood = super().parse_request()
        self.connection.settimeout(None)  # The answer takes as long as the visitor's line needs.
        return understood

    def version_string(self) -> str:  # pragma: no cover - cosmetic header only
        return self.server_version_name

    def translate_path(self, path: str) -> str:
        return str(safe_static_path(self.repo_root, self.web_root, path))

    def list_directory(self, path: str):  # noqa: ANN001 - inherited API
        self.send_error(404, "not_found")
        return None

    def end_headers(self) -> None:
        if not self.path.startswith("/api/") and not self.path.startswith("/download"):
            cache_control = getattr(self, "_cache_control_override", None)
            if cache_control is None:
                try:
                    is_whitelisted = whitelisted_static_prefix(self.path) is not None
                except APIError:
                    is_whitelisted = True
                cache_control = "no-store" if is_whitelisted else "public, max-age=300"
            self.send_header("Cache-Control", cache_control)
        super().end_headers()

    def _handle_download(self, *, method: str) -> bool:
        if not (self.path.startswith("/download/") or self.path == "/download"):
            return False
        try:
            from .download import handle_download_request
        except ImportError:
            pass
        else:
            if handle_download_request(self, method=method):
                return True
        self.send_error(404)
        return True

    def _is_index_request(self) -> bool:
        request_path = urlsplit(self.path).path
        return request_path in {"/", "/index.html", "/web/", "/web/index.html"}

    def _send_rewritten_index(self, *, head_only: bool = False) -> None:
        index_path = self.web_root / "index.html"
        if not index_path.is_file():
            self.send_error(404, "not_found")
            return
        raw, headers = packed(self, _rewrite_index_html(index_path.read_bytes(), get_build_id()))
        self._cache_control_override = "no-cache, must-revalidate"
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()
            if not head_only:
                self.wfile.write(raw)
        finally:
            if hasattr(self, "_cache_control_override"):
                delattr(self, "_cache_control_override")

    def send_head(self):  # noqa: ANN201 - inherited API
        """The parts of the page go out packed. A run's stored files can name folders of this host, so
        those leave as every API reply does."""
        path = Path(self.translate_path(self.path))
        if path.suffix in {".js", ".css", ".json"} and path.is_file() and path.is_relative_to(self.web_root.resolve()):
            return self._send_page_part(path)
        if path.is_file() and covers.is_covered(self.repo_root, path):
            return self._send_bytes(covers.blurred(path, path.stat().st_mtime_ns), "image/jpeg")
        if not (path.is_file() and path.is_relative_to(self.repo_root / "data/runs")):
            return super().send_head()
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:  # a picture
            return super().send_head()
        return self._send_bytes(public_text(self, text).encode(), self.guess_type(str(path)))

    def _send_bytes(self, raw: bytes, kind: str) -> BytesIO:
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        return BytesIO(raw)

    def _send_page_part(self, path: Path):  # noqa: ANN202 - what send_head returns
        raw, headers = packed(self, path.read_bytes())
        if "Content-Encoding" not in headers or "If-Modified-Since" in self.headers:
            return super().send_head()  # It knows when the visitor's copy is still good.
        self.send_response(200)
        self.send_header("Content-Type", self.guess_type(str(path)))
        for name, value in headers.items():
            self.send_header(name, value)
        self.send_header("Last-Modified", self.date_time_string(path.stat().st_mtime))
        self.end_headers()
        return BytesIO(raw)

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        if self._handle_download(method="GET"):
            return
        if self.path.startswith("/api/"):
            handle_api(self, self.registry, method="GET")
            return
        if self._is_index_request():
            self._send_rewritten_index()
            return
        try:
            super().do_GET()
        except APIError as exc:
            send_api_error(self, exc)

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        if self.path.startswith("/api/"):
            handle_api(self, self.registry, method="POST")
            return
        self.send_error(405, "Method not allowed")

    def do_HEAD(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        if self._handle_download(method="HEAD"):
            return
        if self.path.startswith("/api/"):
            self.send_error(405, "Method not allowed")
            return
        if self._is_index_request():
            self._send_rewritten_index(head_only=True)
            return
        try:
            super().do_HEAD()
        except APIError as exc:
            send_api_error(self, exc)


class RushHTTPServer(ThreadingHTTPServer):
    """Answers many visitors at once. One page opens a burst of connections, and macOS keeps no more than 128 of
    them waiting. Starting a thread for each is too slow for that, and the rest is lost. So the threads are there
    from the start, and a connection that finds none free waits in this process."""

    request_queue_size = 128
    threads = 64

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._waiting: SimpleQueue = SimpleQueue()
        super().__init__(*args, **kwargs)
        for _ in range(self.threads):
            threading.Thread(target=self._answer, daemon=True).start()

    def _answer(self) -> None:
        while connection := self._waiting.get():
            with suppress(SystemExit):  # It ends one answer, never the thread.
                self.process_request_thread(*connection)

    def process_request(self, request: Any, client_address: Any) -> None:
        self._waiting.put((request, client_address))

    def server_close(self) -> None:
        super().server_close()
        for _ in range(self.threads):
            self._waiting.put(None)


def _allow_open_files(wanted: int = 4096) -> None:
    """Make room for many visitors at once. Every request holds a connection and a file open,
    and macOS starts a service with room for 256 of both together."""
    try:
        import resource
    except ImportError:  # Windows has no such limit.
        return
    limits = resource.getrlimit(resource.RLIMIT_NOFILE)
    soft, hard = (wanted if limit == resource.RLIM_INFINITY else limit for limit in limits)
    if soft < min(wanted, hard):
        with suppress(OSError, ValueError):  # The site also runs with less room.
            resource.setrlimit(resource.RLIMIT_NOFILE, (min(wanted, hard), limits[1]))


def create_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8766,
    repo_root: str | Path,
    registry: RunRegistry | None = None,
) -> ThreadingHTTPServer:
    """Create a localhost-only ThreadingHTTPServer."""
    if host != "127.0.0.1":
        raise ValueError("RUSH web server refuses to bind anything except 127.0.0.1")
    root = Path(repo_root).resolve()
    active_registry = registry or RunRegistry(root)
    started_at = utcnow_iso()
    handler_cls = partial(
        RushWebRequestHandler,
        repo_root=root,
        registry=active_registry,
        started_at=started_at,
    )
    _allow_open_files()
    return RushHTTPServer((host, port), handler_cls)
