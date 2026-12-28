"""Request gate for the local website.

Layers, all required (docs/V2_CONTRACT.md, plan Phase 6 hardening):
  * Host header must be exactly 127.0.0.1:<port> or localhost:<port>
    (blocks DNS rebinding: a hostile page that resolves its own name to
    127.0.0.1 still sends its own name as Host).
  * Only GET/HEAD/POST. GET never changes state.
  * Every POST needs Origin == http://<host> exactly, AND a CSRF token that
    matches the per-session cookie (HttpOnly, SameSite=Strict).
"""
from __future__ import annotations

import hmac
import re
import secrets

from fastapi import HTTPException, Request
from starlette.datastructures import FormData

HOST = "127.0.0.1"
CSRF_COOKIE = "lazyapply_csrf"
CSRF_FIELD = "csrf_token"
MAX_BODY = 64 * 1024
_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{43}$")


class LocalOnly:
    """Pure ASGI middleware: header checks only, never reads the body."""

    def __init__(self, app, port: int):
        self.app = app
        self.allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers: dict[str, str] = {}
        for k, v in scope.get("headers") or []:
            headers.setdefault(k.decode("latin-1").lower(), v.decode("latin-1"))
        host = headers.get("host", "")
        if host not in self.allowed_hosts:
            return await _plain(send, 400, "Host not allowed.")
        method = scope.get("method", "GET")
        if method not in ("GET", "HEAD", "POST"):
            return await _plain(send, 405, "Method not allowed.")
        if method == "POST":
            if headers.get("origin") != f"http://{host}":
                return await _plain(send, 403, "Cross-origin request refused.")
            try:
                length = int(headers.get("content-length") or 0)
            except ValueError:
                return await _plain(send, 400, "Bad Content-Length.")
            if length > MAX_BODY:
                return await _plain(send, 413, "Request too large.")
        return await self.app(scope, receive, send)


async def _plain(send, status: int, text: str) -> None:
    body = text.encode()
    await send({"type": "http.response.start", "status": status, "headers": [
        (b"content-type", b"text/plain; charset=utf-8"),
        (b"content-length", str(len(body)).encode()),
    ]})
    await send({"type": "http.response.body", "body": body})


def csrf_token(request: Request) -> str:
    """The session's token; mints one (to be set as a cookie) if absent."""
    tok = request.cookies.get(CSRF_COOKIE, "")
    if _TOKEN_RE.match(tok):
        return tok
    new = getattr(request.state, "new_csrf", None)
    if not new:
        new = secrets.token_urlsafe(32)
        request.state.new_csrf = new
    return new


def set_csrf_cookie(request: Request, response) -> None:
    new = getattr(request.state, "new_csrf", None)
    if new:
        response.set_cookie(CSRF_COOKIE, new, httponly=True, samesite="strict", path="/")


async def checked_form(request: Request) -> FormData:
    """Parse a POST body and verify its CSRF token against the cookie."""
    form = await request.form(max_files=0, max_fields=10)
    cookie = request.cookies.get(CSRF_COOKIE, "")
    sent = form.get(CSRF_FIELD)
    if (not _TOKEN_RE.match(cookie) or not isinstance(sent, str)
            or not hmac.compare_digest(cookie.encode(), sent.encode())):
        raise HTTPException(403, "Security token missing or out of date. Reload the page and try again.")
    return form
