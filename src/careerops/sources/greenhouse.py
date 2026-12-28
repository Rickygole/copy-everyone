"""Greenhouse public job-board API.

    https://boards-api.greenhouse.io/v1/boards/{token}/jobs?content=true

`content=true` returns the full HTML job description inline, avoiding a second
request per job.
"""

from __future__ import annotations

import json
from typing import Any

from .base import get_json, html_to_text, is_remote

API = "https://boards-api.greenhouse.io/v1/boards/{token}/jobs"


def fetch(token: str, company_name: str, limit: int | None = None) -> list[dict[str, Any]]:
    data = get_json(API.format(token=token), params={"content": "true"})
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
    location = (j.get("location") or {}).get("name") or ""
    offices = ", ".join(o.get("name", "") for o in (j.get("offices") or []) if o.get("name"))
    depts = ", ".join(d.get("name", "") for d in (j.get("departments") or []) if d.get("name"))
    desc = html_to_text(j.get("content"))
    url = j.get("absolute_url") or ""
    return {
        "source": "greenhouse",
        "company": company_name,
        "company_token": token,
        "title": j.get("title", ""),
        "location": location or offices,
        "remote": is_remote(location, offices, j.get("title")),
        "url": url,
        "apply_url": url,
        "department": depts,
        "description": desc,
        "external_id": str(j.get("id", "")),
        "raw_json": json.dumps(
            {"id": j.get("id"), "title": j.get("title"), "location": location,
             "updated_at": j.get("updated_at")}
        ),
    }
