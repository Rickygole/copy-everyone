"""Recruitee public offers API.

    https://{token}.recruitee.com/api/offers/

Returns ``{"offers": [...]}`` -- the whole open-postings list in one call, no
pagination needed in practice (boards observed live top out well under 100
offers), same shape as the Lever/Ashby clients.

SOURCING/DISCOVERY ONLY: Recruitee's apply form is not driver-hardened (see
``orchestrate.AUTO_APPLY_ATS``), so jobs from this source are surfaced in the
digest but never auto-applied.
"""

from __future__ import annotations

import json
from typing import Any

from .base import get_json, html_to_text, is_remote

API = "https://{token}.recruitee.com/api/offers/"


def fetch(token: str, company_name: str, limit: int | None = None) -> list[dict[str, Any]]:
    data = get_json(API.format(token=token))
    if not isinstance(data, dict):
        return []
    offers = data.get("offers") or []
    out: list[dict[str, Any]] = []
    for o in offers:
        if not isinstance(o, dict):
            continue
        try:
            out.append(_normalize(o, token, company_name))
        except Exception:
            continue  # one malformed posting never kills the board
        if limit and len(out) >= limit:
            break
    return out


def _normalize(o: dict[str, Any], token: str, company_name: str) -> dict[str, Any]:
    location = o.get("location") or ", ".join(
        p for p in (o.get("city"), o.get("state_name"), o.get("country")) if p
    )
    dept = o.get("department") or ""
    desc = html_to_text(o.get("description_html")) or html_to_text(o.get("description"))
    req = html_to_text(o.get("requirements_html")) or html_to_text(o.get("requirements"))
    if req:
        desc += f"\n\nRequirements\n{req}"
    url = o.get("careers_url") or ""
    apply_url = o.get("careers_apply_url") or url
    remote_flag = bool(o.get("remote")) or is_remote(location, o.get("title"))
    return {
        "source": "recruitee",
        "company": company_name,
        "company_token": token,
        "title": o.get("title", ""),
        "location": location,
        "remote": remote_flag,
        "url": url,
        "apply_url": apply_url,
        "department": dept,
        "description": desc,
        "external_id": str(o.get("id", "")),
        "raw_json": json.dumps(
            {"id": o.get("id"), "title": o.get("title"), "location": location,
             "published_at": o.get("published_at")}
        ),
    }
