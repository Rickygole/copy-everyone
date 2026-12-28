"""Ashby public job-board API.

    https://api.ashbyhq.com/posting-api/job-board/{token}?includeCompensation=true

Full descriptions come as `descriptionHtml` (or `descriptionPlain`).
"""

from __future__ import annotations

import json
from typing import Any

from .base import get_json, html_to_text, is_remote

API = "https://api.ashbyhq.com/posting-api/job-board/{token}"


def fetch(token: str, company_name: str, limit: int | None = None) -> list[dict[str, Any]]:
    data = get_json(API.format(token=token), params={"includeCompensation": "true"})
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
    location = j.get("location") or ""
    secondary = ", ".join(
        loc.get("location", "") for loc in (j.get("secondaryLocations") or [])
        if isinstance(loc, dict) and loc.get("location")
    )
    dept = j.get("department") or j.get("team") or ""
    desc = j.get("descriptionPlain") or html_to_text(j.get("descriptionHtml"))
    url = j.get("jobUrl") or ""
    remote_flag = bool(j.get("isRemote")) or is_remote(location, secondary, j.get("title"))
    return {
        "source": "ashby",
        "company": company_name,
        "company_token": token,
        "title": j.get("title", ""),
        "location": location or secondary,
        "remote": remote_flag,
        "url": url,
        "apply_url": j.get("applyUrl") or url,
        "department": dept,
        "description": desc,
        "external_id": str(j.get("id", "")),
        "raw_json": json.dumps(
            {"id": j.get("id"), "title": j.get("title"), "location": location,
             "employmentType": j.get("employmentType"), "isRemote": j.get("isRemote"),
             "salary": annual_usd_salary(j.get("compensation"))}
        ),
    }


def annual_usd_salary(comp) -> dict | None:
    """The posted yearly USD base-salary band, {"min": .., "max": ..}, or None."""
    if not isinstance(comp, dict):
        return None
    for c in comp.get("summaryComponents") or []:
        if (str(c.get("compensationType", "")).lower() == "salary"
                and str(c.get("interval", "")).upper() == "1 YEAR"
                and (c.get("currencyCode") or "USD") == "USD"
                and c.get("minValue") and c.get("maxValue")):
            return {"min": int(c["minValue"]), "max": int(c["maxValue"])}
    return None

