"""Stdlib HTTP server for the local RUSH web UI/API."""
from __future__ import annotations

from collections.abc import Callable, Hashable
from concurrent.futures import Future
from contextlib import suppress
from functools import lru_cache, partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import math
from pathlib import Path
import re
import socket
import threading
import time
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from . import covers
from ._safety import APIError, safe_static_path, utcnow_iso, whitelisted_static_prefix
from .build_id import get_build_id
from .handlers_runs import gzipped, handle_api, packed, public_text, send_api_error
from .run_registry import RunRegistry

SERVER_VERSION = "rush-web-server-v1"

# The page's own files are the same for every visitor.
_gzipped_once = lru_cache(maxsize=256)(gzipped)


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
    timeout = 30  # A visitor who says nothing for so many seconds is let go, because each one holds a thread.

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
        if self.command in {"GET", "HEAD"}:  # All is said. A slow line may take its time for the answer.
            self.connection.settimeout(600)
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
            self.send_header("Cache-Control", cache_control or self._may_be_kept())
        super().end_headers()

    def _may_be_kept(self) -> str:
        """How long the browser and the edge of the network may keep a file. A photo is asked for each time,
        because one that gets covered has to be blurred at once. A digit stays as it is, and its picture goes
        out so often that the edge should answer for it. So should it for a part of the page whose address
        names this build: the next one has another address."""
        try:
            folder = whitelisted_static_prefix(self.path)
        except APIError:
            return "no-store"
        found = self._status in {200, 304}
        if folder is None:
            of_this_build = f"v={get_build_id()}" in urlsplit(self.path).query.split("&")
            return "public, max-age=300, s-maxage=86400" if found and of_this_build else "public, max-age=300"
        digits = folder.startswith("/data/images/mnist-classification/") and not folder.endswith("/manifests/")
        return "public, max-age=86400" if found and digits else "no-store"

    def send_response(self, code: int, message: str | None = None) -> None:
        self._status = code
        if self.command == "POST":  # What it changed shows at once, also to a visitor who asks right after this reply.
            self.server.answers.forget()
        super().send_response(code, message)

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
        raw, headers = packed(self, _rewrite_index_html(index_path.read_bytes(), get_build_id()), _gzipped_once)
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
        """The parts of the page go out packed, and so do a run's stored files: the answers of 10,000 images are
        over 10 MB, and every page with digits asks for two such files. They can name folders of this host, so
        they leave as every API reply does."""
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
        raw, headers = packed(self, public_text(self, text).encode())
        return self._send_bytes(raw, self.guess_type(str(path)), headers)

    def _send_bytes(self, raw: bytes, kind: str, headers: dict[str, str] | None = None) -> BytesIO:
        self.send_response(200)
        self.send_header("Content-Type", kind)
        for name, value in (headers or {"Content-Length": str(len(raw))}).items():
            self.send_header(name, value)
        self.end_headers()
        return BytesIO(raw)

    def _send_page_part(self, path: Path):  # noqa: ANN202 - what send_head returns
        raw, headers = packed(self, path.read_bytes(), _gzipped_once)
        if "Content-Encoding" not in headers or "If-Modified-Since" in self.headers:
            return super().send_head()  # It knows when the visitor's copy is still good.
        headers["Last-Modified"] = self.date_time_string(path.stat().st_mtime)
        return self._send_bytes(raw, self.guess_type(str(path)), headers)

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        if self._handle_download(method="GET"):
            return
        if self.path.startswith("/api/"):
            self._send_api_answer()
            return
        if self._is_index_request():
            self._send_rewritten_index()
            return
        try:
            super().do_GET()
        except APIError as exc:
            send_api_error(self, exc)

    def _send_api_answer(self) -> None:
        if "Authorization" in self.headers:  # Such an answer is for this visitor alone.
            handle_api(self, self.registry, method="GET")
            return
        asked = self.path, self.request_version, self.headers.get("Accept-Encoding")
        answer, shared = self.server.answers.get(asked, self._api_answer)
        if shared:
            self.log_request(answer[9:12].decode("latin-1"))  # The status, as in "HTTP/1.0 200 OK".
        self.wfile.write(answer)

    def _api_answer(self) -> bytes:
        line, self.wfile = self.wfile, BytesIO()
        try:
            handle_api(self, self.registry, method="GET")
            return self.wfile.getvalue()
        finally:
            self.wfile = line

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        if self.path.startswith("/api/"):
            try:
                handle_api(self, self.registry, method="POST")
            finally:
                self.server.answers.forget()  # Also when it broke off without a reply.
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


class SharedAnswers:
    """What several visitors ask for at the same moment is worked out once. A page asks for some lists several
    times, and when several people open the site together, the server would do all of it again for each. Python
    does one thing at a time, so meanwhile it would take no new connection, and macOS drops all beyond 128."""

    seconds = 1.0  # An answer is handed on for this long after it is ready.

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._answers: dict[Hashable, list[Any]] = {}

    def get(self, asked: Hashable, work: Callable[[], bytes]) -> tuple[bytes, bool]:
        """The answer, and whether another visitor's request had it worked out."""
        with self._lock:
            now = time.monotonic()
            self._answers = {key: kept for key, kept in self._answers.items() if now < kept[1]}
            shared = asked in self._answers
            answer = self._answers.setdefault(asked, [Future(), math.inf])
        if not shared:
            try:
                answer[0].set_result(work())
                answer[1] = time.monotonic() + self.seconds
            except BaseException as exc:  # Whoever waits for it has to hear of it. The next one tries again.
                answer[0].set_exception(exc)
                answer[1] = 0.0
        return answer[0].result(), shared

    def forget(self) -> None:
        with self._lock:
            self._answers = {}


class RushHTTPServer(ThreadingHTTPServer):
    """Takes many connections at once. When several people open the site together, hundreds arrive at the same
    moment, and macOS drops what goes beyond the 128 that may wait. One thread that takes them all is too slow,
    because Python lets it work only in turns with those that answer. So every thread waits for a connection
    itself, and the system hands them out at once, however busy Python is."""

    request_queue_size = 128
    threads = 512

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.answers = SharedAnswers()
        self._over = threading.Event()
        super().__init__(*args, **kwargs)

    def serve_forever(self, poll_interval: float = 0.5) -> None:
        for _ in range(self.threads):
            threading.Thread(target=self._take_connections, daemon=True).start()
        self._over.wait()

    def _take_connections(self) -> None:
        while not self._over.is_set():
            try:
                self.process_request_thread(*self.socket.accept())
            except SystemExit:  # It ends one answer, never the thread.
                pass
            except OSError:  # The server ends, or too many files are open for a moment.
                self._over.wait(0.1)

    def shutdown(self) -> None:
        self._over.set()
        with suppress(OSError):  # Linux wakes the threads that wait now, macOS once the server closes.
            self.socket.shutdown(socket.SHUT_RDWR)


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
