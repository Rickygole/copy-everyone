"""Indeed job SOURCING — DOCUMENTED STUB (no robust public path).

============================  READ THIS FIRST  ============================
SOURCING-ONLY. Even if enabled, Indeed listings are NEVER auto-applied; the
apply layer routes them to ``needs_human`` (see apply/linkedin.py, which covers
LinkedIn/Indeed assisted-only). This module surfaces listings for human review.

Why this is a STUB and not a scraper
------------------------------------
Indeed has NO usable public/guest job-search API:
  * Their public API (Publisher/Job Search) was shut down to new users.
  * The legacy RSS endpoint (https://www.indeed.com/rss?q=...&l=...) is
    deprecated and now returns Cloudflare challenges / 403 / empty for most
    unauthenticated clients.
  * The HTML SERP is behind aggressive anti-bot (Cloudflare Turnstile,
    per-request tokens, JS challenges) that blind HTTP scraping cannot pass
    reliably, and doing so risks IP bans and violates ToS.

Per the project rule "if a robust public path isn't available, provide a
documented stub rather than fragile scraping — do not fabricate results", this
returns [] and logs why. Two honest ways to make it real later:
  1. Use an Indeed data partner / official API with credentials.
  2. Use the attended claude-in-chrome / Indeed MCP tooling at review time
     (a human-driven browser that solves challenges), NEVER unattended HTTP.

The RSS URL builder + parser below are provided so that, IF a deployment has a
working RSS path (some regions/partners still do), enabling it is a one-liner —
but the default ``fetch`` stays a graceful no-op.
==========================================================================
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any
from urllib.parse import urlencode
from xml.etree import ElementTree as ET

from .base import html_to_text, is_remote

log = logging.getLogger("careerops.indeed")

RSS_BASE = "https://www.indeed.com/rss"


def build_rss_url(query: str, location: str = "United States") -> str:
    """Construct the (legacy) Indeed RSS URL for a query. Kept for the real path."""
    return f"{RSS_BASE}?{urlencode({'q': query, 'l': location})}"


_LOC_HINT_RE = re.compile(r"[-–—]\s*([A-Za-z ,]+)$")


def parse_indeed_rss(xml_text: str, limit: int | None = None) -> list[dict[str, Any]]:
    """Parse an Indeed RSS 2.0 payload into normalized records. Pure / no network.

    Only used if a deployment supplies a working RSS feed; tested against a
    saved fixture so the parser is verified even though the live path is stubbed.
    """
    out: list[dict[str, Any]] = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return out
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        source = (item.findtext("source") or "").strip()
        desc = html_to_text(item.findtext("description") or "")
        # Indeed RSS titles are often "Role - Company - Location".
        company, role, location = _split_indeed_title(title)
        out.append({
            "source": "indeed",
            "company": company or source or "(Indeed)",
            "company_token": None,
            "title": role or title,
            "location": location,
            "remote": is_remote(location, title, desc[:200]),
            "url": link,
            "apply_url": link,  # SOURCING-ONLY; apply layer -> needs_human
            "department": "",
            "description": desc,
            "external_id": (item.findtext("guid") or link).strip(),
            "raw_json": json.dumps({"title": title, "link": link, "source": source}),
        })
        if limit and len(out) >= limit:
            break
    return out


def _split_indeed_title(title: str) -> tuple[str, str, str]:
    parts = [p.strip() for p in title.split(" - ") if p.strip()]
    if len(parts) >= 3:
        return parts[1], parts[0], parts[-1]
    if len(parts) == 2:
        return parts[1], parts[0], ""
    return "", title, ""


def fetch(queries: list[str] | None = None, location: str = "United States",  # noqa: ARG001
          limit: int | None = None) -> list[dict[str, Any]]:  # noqa: ARG001
    """DOCUMENTED STUB: returns [] — no robust unauthenticated public path.

    See the module docstring. Does NOT scrape and does NOT fabricate results.
    """
    log.info("indeed source is a documented stub (no robust public API); returning []")
    return []
