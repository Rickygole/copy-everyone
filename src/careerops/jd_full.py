"""Make sure a job's stored description is the WHOLE posting before it is scored,
tailored or answered against.

ATS sources store full text, but aggregators, job-list READMEs and search
results often give only a snippet. When the stored text is short, fetch the
posting page and keep its text if it is longer. Page text is still untrusted
data: callers wrap it before it reaches Claude.
"""
from __future__ import annotations

from typing import Any

import httpx

from .sources.base import html_to_text

MIN_FULL_CHARS = 1500


def fetch_page_text(url: str, timeout: float = 20.0) -> str:
    try:
        with httpx.Client(follow_redirects=True, timeout=timeout,
                          headers={"User-Agent": "Mozilla/5.0 (Macintosh) careerops"}) as c:
            r = c.get(url)
    except Exception:  # noqa: BLE001 - httpx.InvalidURL etc. are not HTTPErrors
        return ""
    if r.status_code >= 400 or "html" not in r.headers.get("content-type", "html"):
        return ""
    return html_to_text(r.text)


def ensure(conn, job_id: int, job: Any) -> bool:
    """Replace a short description with the full page text. True if updated."""
    desc = str(job["description"] or "")
    url = job["url"] if "url" in job.keys() else None
    if len(desc) >= MIN_FULL_CHARS or not url:
        return False
    text = fetch_page_text(url)
    if len(text) <= len(desc) + 200:
        return False
    conn.execute("UPDATE jobs SET description = ? WHERE id = ?", (text[:100000], job_id))
    conn.commit()
    return True
