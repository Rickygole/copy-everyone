"""Is a posting still open? Checked before scoring, before tailoring and right
before submitting, so no work is spent on (and nothing is sent to) a closed job.

Two gates:
  * recency: the job was seen by a source run in the last ``max_age_days``
    (search.yaml ``liveness.max_age_days``, default 14);
  * the posting URL still answers: 404/410, or a redirect to an ATS error /
    board-root page, means closed. Network trouble is "unknown", not closed.
"""
from __future__ import annotations

import time
from typing import Any

import httpx

from . import config

_CLOSED_MARKERS = ("error=true", "/jobs?error", "couldn't find anything here",
                   "job you are looking for is no longer open", "this job is no longer available",
                   "position has been filled", "job not found")


def max_age_days() -> int:
    return int((config.search().get("liveness") or {}).get("max_age_days", 14))


def is_recent(job: Any, now: float | None = None) -> bool:
    last = job["last_seen"] if "last_seen" in job.keys() else None
    try:
        last = float(last)
    except (TypeError, ValueError):
        return False
    return (now or time.time()) - last <= max_age_days() * 86400


def check_url(url: str, timeout: float = 15.0) -> str:
    """'open' | 'closed' | 'unknown'."""
    if not url:
        return "unknown"
    try:
        with httpx.Client(follow_redirects=True, timeout=timeout,
                          headers={"User-Agent": "Mozilla/5.0 (Macintosh) careerops-liveness"}) as c:
            r = c.get(url)
    except httpx.HTTPError:
        return "unknown"
    if r.status_code in (404, 410):
        return "closed"
    if r.status_code >= 400:
        return "unknown"
    final = str(r.url).lower()
    body = r.text[:200000].lower()
    if any(m in final for m in ("error=true",)) or any(m in body for m in _CLOSED_MARKERS):
        return "closed"
    return "open"


def posting_open(job: Any) -> tuple[bool, str]:
    """(ok_to_proceed, reason). Closed or stale -> False."""
    if not is_recent(job):
        return False, f"posting not seen in the last {max_age_days()} days (likely closed)"
    state = check_url(job["url"])
    if state == "closed":
        return False, "posting closed (page gone)"
    return True, state
