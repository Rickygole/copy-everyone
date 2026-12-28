"""Aggregator sources — broader-coverage job feeds beyond the seeded ATS boards.

Each function is ISOLATED and GRACEFUL: any network/parse failure is caught and
returns ``[]`` so one flaky aggregator never aborts a source run. All return the
same normalized record shape used by the ATS clients (see ``sources/__init__``)
so ``db.insert_jobs`` consumes them directly.

Real capabilities vs documented stubs
--------------------------------------
* ``ai_jobs_net``      REAL  — parses the ai-jobs.net RSS feed (RSS 2.0).
* ``hn_who_is_hiring`` REAL  — finds the latest "Ask HN: Who is hiring?" thread
                               via the public HN Algolia API and scrapes ATS
                               links + role lines out of the top-level comments.
* ``yc_work_at_a_startup`` STUB — Work at a Startup requires an authenticated
                               session (login-gated GraphQL); no usable public
                               endpoint, so it is a documented stub, NOT faked.
* ``wellfound``        STUB  — Wellfound (ex-AngelList) sits behind Cloudflare +
                               login-gated GraphQL; no stable public JSON/RSS, so
                               it is a documented stub, NOT faked.

Fixtures for the RSS/Algolia parsers live under tests/fixtures/; tests parse
those offline (no live network).
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any
from xml.etree import ElementTree as ET

from .base import get_json, get_text, html_to_text, is_remote

log = logging.getLogger("careerops.aggregators")

# ---------------------------------------------------------------------------
# ai-jobs.net  (RSS 2.0)  — REAL
# ---------------------------------------------------------------------------

AI_JOBS_RSS = "https://ai-jobs.net/feed/"


def parse_ai_jobs_rss(xml_text: str, limit: int | None = None) -> list[dict[str, Any]]:
    """Parse ai-jobs.net RSS 2.0 into normalized records. Pure / no network."""
    out: list[dict[str, Any]] = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return out
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        desc_raw = item.findtext("description") or ""
        # ai-jobs.net titles are usually "Company: Role" or "Role at Company".
        company, role = _split_company_role(title)
        # Location often appears in a <category> or inside the description.
        categories = [ (c.text or "").strip() for c in item.findall("category") ]
        location = _location_from_categories(categories) or _location_from_text(desc_raw)
        desc = html_to_text(desc_raw)
        if not role and not title:
            continue
        out.append({
            "source": "ai-jobs.net",
            "company": company or "ai-jobs.net",
            "company_token": None,
            "title": role or title,
            "location": location,
            "remote": is_remote(location, title, desc[:200]),
            "url": link,
            "apply_url": link,
            "department": "",
            "description": desc,
            "external_id": (item.findtext("guid") or link or title).strip(),
            "raw_json": json.dumps({"title": title, "link": link, "categories": categories}),
        })
        if limit and len(out) >= limit:
            break
    return out


def ai_jobs_net(limit: int | None = None) -> list[dict[str, Any]]:
    """Fetch + parse the ai-jobs.net RSS feed. Best-effort; [] on any failure.

    NOTE: ai-jobs.net (now aijobs.net) has historically served RSS at /feed/.
    Feed availability varies; on any error we degrade to [] rather than scrape.
    """
    try:
        xml_text = get_text(AI_JOBS_RSS, browser_ua=True)
    except Exception as e:
        log.warning("ai-jobs.net fetch failed: %s: %s", type(e).__name__, e)
        return []
    return parse_ai_jobs_rss(xml_text, limit=limit)


def _split_company_role(title: str) -> tuple[str, str]:
    if not title:
        return "", ""
    # "Company: Role"
    if ":" in title:
        left, right = title.split(":", 1)
        return left.strip(), right.strip()
    # "Role at Company"
    m = re.search(r"\bat\b", title)
    if m:
        role = title[:m.start()].strip()
        company = title[m.end():].strip()
        if role and company:
            return company, role
    return "", title.strip()


_LOC_HINT_RE = re.compile(
    r"\b(remote|hybrid|on-?site|united states|usa|new york|san francisco|london|"
    r"berlin|austin|boston|seattle|remote - us|remote \(us\))\b", re.IGNORECASE)


def _location_from_categories(categories: list[str]) -> str:
    for c in categories:
        if _LOC_HINT_RE.search(c):
            return c
    return ""


def _location_from_text(text: str) -> str:
    m = re.search(r"(?i)location[:\s]+([A-Za-z ,()/-]{2,40})", text)
    if m:
        return m.group(1).strip()
    m = _LOC_HINT_RE.search(text or "")
    return m.group(0) if m else ""


# ---------------------------------------------------------------------------
# HN "Ask HN: Who is hiring?"  via the public Algolia API  — REAL
# ---------------------------------------------------------------------------

HN_ALGOLIA_SEARCH = "https://hn.algolia.com/api/v1/search_by_date"
HN_ALGOLIA_ITEMS = "https://hn.algolia.com/api/v1/search"

# ATS links inside a hiring comment => a fetchable apply URL + inferred company.
_HN_ATS_RE = re.compile(
    r"https?://(?:job-boards\.|boards\.)?greenhouse\.io/[A-Za-z0-9_/-]+"
    r"|https?://jobs\.lever\.co/[A-Za-z0-9_/-]+"
    r"|https?://jobs\.ashbyhq\.com/[A-Za-z0-9_/-]+",
    re.IGNORECASE)


def find_latest_hiring_story_id(search_json: dict[str, Any]) -> str | None:
    """Given an Algolia story-search response, return the newest thread's id."""
    hits = (search_json or {}).get("hits") or []
    for h in hits:
        title = (h.get("title") or "")
        if "who is hiring" in title.lower():
            return str(h.get("objectID") or h.get("story_id") or "")
    return None


def parse_hn_comments(comments_json: dict[str, Any], limit: int | None = None
                     ) -> list[dict[str, Any]]:
    """Extract job leads from HN who-is-hiring comment hits. Pure / no network.

    A top-level comment typically starts with a "Company | Role | Location"
    header and links to an ATS board. We keep only comments that carry a
    recognizable ATS apply link so downstream apply stays on reliable rails.
    """
    out: list[dict[str, Any]] = []
    hits = (comments_json or {}).get("hits") or []
    for h in hits:
        raw = h.get("comment_text") or ""
        text = html_to_text(raw)
        m = _HN_ATS_RE.search(raw) or _HN_ATS_RE.search(text)
        if not m:
            continue
        apply_url = m.group(0)
        company, role, location = _parse_hn_header(text)
        out.append({
            "source": "hn-hiring",
            "company": company or (h.get("author") or "HN"),
            "company_token": None,
            "title": role or "(see HN post)",
            "location": location,
            "remote": is_remote(location, text[:200]),
            "url": f"https://news.ycombinator.com/item?id={h.get('objectID', '')}",
            "apply_url": apply_url,
            "department": "",
            "description": text[:2000],
            "external_id": f"hn-{h.get('objectID', '')}",
            "raw_json": json.dumps({"objectID": h.get("objectID"), "apply_url": apply_url}),
        })
        if limit and len(out) >= limit:
            break
    return out


def _parse_hn_header(text: str) -> tuple[str, str, str]:
    """Parse the conventional 'Company | Role | Location | ...' first line."""
    first = (text.strip().splitlines() or [""])[0]
    parts = [p.strip() for p in re.split(r"\s*[|｜]\s*", first) if p.strip()]
    company = parts[0] if parts else ""
    role = parts[1] if len(parts) > 1 else ""
    location = ""
    for p in parts[1:]:
        if _LOC_HINT_RE.search(p):
            location = p
            break
    return company, role, location


def hn_who_is_hiring(limit: int | None = None) -> list[dict[str, Any]]:
    """Fetch the latest HN 'Who is hiring?' thread and extract ATS-linked leads.

    Best-effort; [] on any failure. Uses only the public HN Algolia API.
    """
    try:
        search = get_json(HN_ALGOLIA_SEARCH,
                          params={"tags": "story,author_whoishiring",
                                  "query": "hiring", "hitsPerPage": "3"})
        story_id = find_latest_hiring_story_id(search)
        if not story_id:
            return []
        comments = get_json(HN_ALGOLIA_ITEMS,
                            params={"tags": f"comment,story_{story_id}",
                                    "hitsPerPage": str((limit or 50) + 20)})
    except Exception as e:
        log.warning("HN who-is-hiring fetch failed: %s: %s", type(e).__name__, e)
        return []
    return parse_hn_comments(comments, limit=limit)


# ---------------------------------------------------------------------------
# Y Combinator / Work at a Startup  — DOCUMENTED STUB
# ---------------------------------------------------------------------------

def yc_work_at_a_startup(limit: int | None = None) -> list[dict[str, Any]]:  # noqa: ARG001
    """STUB — Work at a Startup (workatastartup.com) has NO usable public feed.

    Its job data is served through a login-gated GraphQL API; the public pages
    are JS-rendered and rate-limited. Scraping it would be fragile and against
    ToS, so this returns [] rather than fabricating data. The HN who-is-hiring
    source above covers much of the YC-adjacent hiring surface via a real public
    API. Wire a real client here only if an authenticated session is provided.
    """
    return []


# ---------------------------------------------------------------------------
# Wellfound (ex-AngelList Talent)  — DOCUMENTED STUB
# ---------------------------------------------------------------------------

def wellfound(limit: int | None = None) -> list[dict[str, Any]]:  # noqa: ARG001
    """STUB — Wellfound sits behind Cloudflare + a login-gated GraphQL API.

    There is no stable public JSON/RSS endpoint; unauthenticated requests are
    challenged/blocked. Returning [] (documented stub) instead of fragile
    scraping keeps the source honest. Implement against the authenticated
    GraphQL API if/when credentials are available.
    """
    return []


AGGREGATORS = {
    "ai_jobs_net": ai_jobs_net,
    "hn_who_is_hiring": hn_who_is_hiring,
    "yc_work_at_a_startup": yc_work_at_a_startup,
    "wellfound": wellfound,
}

# Back-compat alias for any earlier reference to the stub registry.
STUBS = AGGREGATORS
