"""Shared helpers for ATS source clients: HTTP, HTML->text, remote detection."""

from __future__ import annotations

import html
import re
import time

import httpx

USER_AGENT = "careerops/0.1 (personal job-search; +https://github.com/your-username/copy-everyone)"
# A browser-ish UA for sites that block obvious bots (aggregators / job boards).
BROWSER_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
TIMEOUT = 20.0


def get_json(url: str, params: dict | None = None, headers: dict | None = None):
    """GET and parse JSON. Raises httpx.HTTPError on network/HTTP failure."""
    h = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if headers:
        h.update(headers)
    r = httpx.get(url, params=params, headers=h, timeout=TIMEOUT, follow_redirects=True)
    r.raise_for_status()
    return r.json()


def post_json(url: str, json_body: dict, headers: dict | None = None):
    """POST a JSON body and parse the JSON response (used by search-API providers)."""
    h = {"User-Agent": USER_AGENT, "Accept": "application/json",
         "Content-Type": "application/json"}
    if headers:
        h.update(headers)
    r = httpx.post(url, json=json_body, headers=h, timeout=TIMEOUT, follow_redirects=True)
    r.raise_for_status()
    return r.json()


def get_text(url: str, params: dict | None = None, headers: dict | None = None,
             browser_ua: bool = False) -> str:
    """GET and return the raw text body (RSS/HTML). Raises on network/HTTP failure."""
    h = {"User-Agent": BROWSER_UA if browser_ua else USER_AGENT,
         "Accept": "text/html,application/xhtml+xml,application/xml,application/rss+xml"}
    if headers:
        h.update(headers)
    r = httpx.get(url, params=params, headers=h, timeout=TIMEOUT, follow_redirects=True)
    r.raise_for_status()
    return r.text


def polite_sleep(seconds: float) -> None:
    """Respectful inter-request delay for anti-automation sites. Isolated for tests."""
    if seconds > 0:
        time.sleep(seconds)


_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"[ \t]+")
_NL_RE = re.compile(r"\n{3,}")


def html_to_text(raw: str | None) -> str:
    """Strip HTML tags to readable plain text (JDs come as HTML from ATS APIs)."""
    if not raw:
        return ""
    # Some ATS (Greenhouse) entity-encode the whole HTML blob, so unescape FIRST
    # (turns &lt;div&gt; into <div>), then strip tags. Unescape twice to handle
    # double-encoding; harmless for already-plain text.
    text = html.unescape(html.unescape(raw))
    # Preserve some structure before stripping tags.
    text = re.sub(r"(?i)<br\s*/?>", "\n", text)
    text = re.sub(r"(?i)</(p|div|li|h[1-6])>", "\n", text)
    text = re.sub(r"(?i)<li[^>]*>", "- ", text)
    text = _TAG_RE.sub("", text)
    text = _WS_RE.sub(" ", text)
    text = _NL_RE.sub("\n\n", text)
    return text.strip()


REMOTE_RE = re.compile(r"\bremote\b", re.IGNORECASE)


def is_remote(location: str | None, *extra: str | None) -> bool:
    for s in (location, *extra):
        if s and REMOTE_RE.search(s):
            return True
    return False
