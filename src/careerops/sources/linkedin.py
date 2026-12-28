"""LinkedIn job SOURCING — best-effort, guest search only.

============================  READ THIS FIRST  ============================
SOURCING-ONLY. This module SURFACES listings; it is NEVER used to auto-apply.
LinkedIn is heavily anti-automation: the guest endpoint is aggressively
rate-limited, IP-throttled, A/B'd, and can return 429/999/challenge pages with
no warning. Auto-applying on LinkedIn violates their ToS and risks account/IP
bans, so the APPLY layer treats every LinkedIn posting as ``needs_human``
(see apply/linkedin.py). This file only pulls titles/companies/URLs so the human
can review them.

Because of the above it is:
  * OPT-IN (disabled by default via search.yaml `sources.linkedin`),
  * SMALL-CAP (a handful of results per query, not deep pagination),
  * RATE-LIMITED (a polite delay between page requests),
  * GRACEFUL (any non-200 / parse issue => [] , never raises up the run).

Endpoint (public, unauthenticated guest "see more jobs" fragment):
  https://www.linkedin.com/jobs-guest/jobs/api/seeMoreJobPostings/search
    ?keywords=<role>&location=<loc>&start=<n>
It returns an HTML fragment of <li> job cards which we parse with regex (no
headless browser, no login, no cookies).
==========================================================================
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from .base import get_text, html_to_text, is_remote, polite_sleep

log = logging.getLogger("careerops.linkedin")

GUEST_SEARCH = "https://www.linkedin.com/jobs-guest/jobs/api/seeMoreJobPostings/search"

# Conservative caps — this is sourcing, not scraping-at-scale.
DEFAULT_MAX_RESULTS = 25
PAGE_SIZE = 10          # LinkedIn returns ~10 cards per "start" page
REQUEST_DELAY = 2.0     # seconds between page requests (respectful)

# One <li> job card, then fields within it.
_CARD_RE = re.compile(r"<li>(.*?)</li>", re.DOTALL)
_FULL_LINK_RE = re.compile(r'base-card__full-link[^>]*href="([^"?]+)', re.IGNORECASE)
_TITLE_RE = re.compile(r'base-search-card__title">(.*?)</h3>', re.DOTALL | re.IGNORECASE)
_COMPANY_RE = re.compile(
    r'base-search-card__subtitle">.*?<a[^>]*>(.*?)</a>', re.DOTALL | re.IGNORECASE)
_LOCATION_RE = re.compile(
    r'job-search-card__location">(.*?)</span>', re.DOTALL | re.IGNORECASE)
_JOBID_RE = re.compile(r'jobPosting:(\d+)')


def parse_guest_html(html_fragment: str, limit: int | None = None) -> list[dict[str, Any]]:
    """Parse the LinkedIn guest 'see more jobs' HTML fragment. Pure / no network."""
    out: list[dict[str, Any]] = []
    for card in _CARD_RE.findall(html_fragment or ""):
        title = _clean(_first(_TITLE_RE, card))
        company = _clean(_first(_COMPANY_RE, card))
        location = _clean(_first(_LOCATION_RE, card))
        url = _first(_FULL_LINK_RE, card)
        job_id = _first(_JOBID_RE, card)
        if not title and not url:
            continue
        out.append({
            "source": "linkedin",
            "company": company or "(LinkedIn)",
            "company_token": None,
            "title": title,
            "location": location,
            "remote": is_remote(location, title),
            "url": url,
            # SOURCING-ONLY: apply_url is the public posting; apply layer routes
            # LinkedIn to needs_human and never auto-submits.
            "apply_url": url,
            "department": "",
            "description": "",
            "external_id": f"li-{job_id}" if job_id else url,
            "raw_json": json.dumps({"jobId": job_id, "url": url}),
        })
        if limit and len(out) >= limit:
            break
    return out


def search(keywords: str, location: str = "United States",
           max_results: int = DEFAULT_MAX_RESULTS,
           request_delay: float = REQUEST_DELAY) -> list[dict[str, Any]]:
    """Best-effort LinkedIn guest search. SOURCING-ONLY. [] on any failure."""
    results: list[dict[str, Any]] = []
    start = 0
    while len(results) < max_results:
        try:
            html_fragment = get_text(
                GUEST_SEARCH,
                params={"keywords": keywords, "location": location, "start": start},
                browser_ua=True,
            )
        except Exception as e:
            log.warning("LinkedIn guest search failed (keywords=%r start=%d): %s: %s",
                        keywords, start, type(e).__name__, e)
            break
        page = parse_guest_html(html_fragment)
        if not page:
            break
        results.extend(page)
        start += PAGE_SIZE
        if len(page) < PAGE_SIZE:
            break
        polite_sleep(request_delay)  # respectful pacing between pages
    return results[:max_results]


def fetch(queries: list[str] | None = None, location: str = "United States",
          limit: int | None = None) -> list[dict[str, Any]]:
    """Run a set of role queries through the guest search and dedup by URL.

    ``queries`` defaults to nothing; the caller (run_sources) supplies role
    families from search.yaml. Overall cap = ``limit`` (small by design).
    """
    if not queries:
        return []
    cap = limit or DEFAULT_MAX_RESULTS
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for q in queries:
        for rec in search(q, location=location, max_results=cap):
            key = rec.get("url") or rec.get("external_id") or ""
            if key in seen:
                continue
            seen.add(key)
            out.append(rec)
            if len(out) >= cap:
                return out
    return out


def _first(pat: re.Pattern[str], text: str) -> str:
    m = pat.search(text)
    return m.group(1).strip() if m else ""


def _clean(s: str) -> str:
    return html_to_text(s).strip()
