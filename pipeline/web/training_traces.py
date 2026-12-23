"""Read-only training gallery. Data are never placed inside the public web root."""
from __future__ import annotations

import hmac
import os
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .download import _parse_basic_auth

TRACE_HOME = Path(__file__).resolve().parents[2] / "local-notes/tree-20261221"
FILES = {"genai": "kg-images-genai.json", "mnist": "kg-images-mnist.json", "tree": "tree-images-genai.json"}


def _allowed(header):
    user, password = (os.environ.get(k) for k in ("RUSH_DOWNLOAD_USER", "RUSH_DOWNLOAD_PASS"))
    credentials = _parse_basic_auth(header)
    if not user or not password or not credentials:
        return False
    matches_user = hmac.compare_digest(credentials[0].encode(), user.encode())
    matches_password = hmac.compare_digest(credentials[1].encode(), password.encode())
    return matches_user and matches_password


def serve(handler):
    def send(status, data=b'{}'):
        handler.send_response(status)
        handler.send_header("Content-Type", "application/json; charset=utf-8")
        handler.send_header("Cache-Control", "private, no-store")
        handler.send_header("Vary", "Authorization")
        handler.send_header("X-Content-Type-Options", "nosniff")
        handler.send_header("Cross-Origin-Resource-Policy", "same-origin")
        handler.send_header("Content-Length", str(len(data)))
        handler.end_headers()
        handler.wfile.write(data)

    if not _allowed(handler.headers.get("Authorization")):
        return send(401)
    query = parse_qs(urlsplit(handler.path).query, keep_blank_values=True)
    if set(query) != {"study"} or len(query["study"]) != 1 or query["study"][0] not in FILES:
        return send(400)
    file = TRACE_HOME / FILES[query["study"][0]]
    try:
        if file.is_symlink() or not file.is_file() or file.resolve().parent != TRACE_HOME.resolve():
            return send(404)
        data = file.read_bytes()
    except OSError:
        return send(404)
    send(200, data)
