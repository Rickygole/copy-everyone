"""Workable public job-board widget API.

    https://apply.workable.com/api/v1/widget/accounts/{token}?details=true

Returns ``{"name": ..., "jobs": [...]}``; ``details=true`` inlines the full
HTML job description per posting, avoiding a second request per job (same
trick as Greenhouse's ``content=true``).

SOURCING/DISCOVERY ONLY: Workable's apply form is not driver-hardened (see
``orchestrate.AUTO_APPLY_ATS``), so jobs from this source are surfaced in the
digest but never auto-applied.
"""

from __future__ import annotations

import json
from typing import Any

from .base import get_json, html_to_text, is_remote

API = "https://apply.workable.com/api/v1/widget/accounts/{token}"


def fetch(token: str, company_name: str, limit: int | None = None) -> list[dict[str, Any]]:
    data = get_json(API.format(token=token), params={"details": "true"})
    if not isinstance(data, dict):
        return []
    jobs = data.get("jobs") or []
    out: list[dict[str, Any]] = []
    for j in jobs:
        if not isinstance(j, dict):
            continue
        try:
            out.append(_normalize(j, token, company_name))
        except Exception:
            continue  # one malformed posting never kills the board
        if limit and len(out) >= limit:
            break
    return out


def _normalize(j: dict[str, Any], token: str, company_name: str) -> dict[str, Any]:
    city = j.get("city") or ""
    state = j.get("state") or ""
    country = j.get("country") or ""
    location = ", ".join(p for p in (city, state, country) if p)
    locations = j.get("locations") or []
    extra_loc = ", ".join(
        loc.get("city", "") for loc in locations if isinstance(loc, dict) and loc.get("city")
    )
    dept = j.get("department") or j.get("function") or ""
    desc = html_to_text(j.get("description"))
    # The widget API splits the posting: keep requirements + benefits too.
    for key, head in (("requirements", "Requirements"), ("benefits", "Benefits")):
        part = html_to_text(j.get(key))
        if part:
            desc += f"\n\n{head}\n{part}"
    shortcode = j.get("shortcode") or j.get("code") or ""
    url = j.get("url") or j.get("shortlink") or ""
    apply_url = j.get("application_url") or (
        f"https://apply.workable.com/{token}/j/{shortcode}/" if shortcode else url
    )
    remote_flag = bool(j.get("telecommuting")) or is_remote(location, extra_loc, j.get("title"))
    return {
        "source": "workable",
        "company": company_name,
        "company_token": token,
        "title": j.get("title", ""),
        "location": location or extra_loc,
        "remote": remote_flag,
        "url": url,
        "apply_url": apply_url,
        "department": dept,
        "description": desc,
        "external_id": str(shortcode),
        "raw_json": json.dumps(
            {"shortcode": shortcode, "title": j.get("title"), "location": location,
             "published_on": j.get("published_on")}
        ),
    }
