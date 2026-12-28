"""Lever public postings API.

    https://api.lever.co/v0/postings/{token}?mode=json
"""

from __future__ import annotations

import json
from typing import Any

from .base import get_json, html_to_text, is_remote

API = "https://api.lever.co/v0/postings/{token}"


def fetch(token: str, company_name: str, limit: int | None = None) -> list[dict[str, Any]]:
    data = get_json(API.format(token=token), params={"mode": "json"})
    if not isinstance(data, list):
        return []
    out: list[dict[str, Any]] = []
    for j in data:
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
    cat = j.get("categories") or {}
    location = cat.get("location") or ""
    dept = cat.get("team") or cat.get("department") or ""
    commitment = cat.get("commitment") or ""
    # Description: prefer plain, fall back to HTML-stripped.
    desc = j.get("descriptionPlain") or html_to_text(j.get("description"))
    lists = j.get("lists") or []
    for block in lists:
        title = block.get("text", "")
        content = html_to_text(block.get("content"))
        if content:
            desc += f"\n\n{title}\n{content}"
    # Closing section (often salary, location rules, extra requirements).
    extra = j.get("additionalPlain") or html_to_text(j.get("additional"))
    if extra:
        desc += f"\n\n{extra}"
    url = j.get("hostedUrl") or ""
    return {
        "source": "lever",
        "company": company_name,
        "company_token": token,
        "title": j.get("text", ""),
        "location": location,
        "remote": is_remote(location, cat.get("allLocations") and " ".join(cat["allLocations"]),
                            commitment, j.get("workplaceType")),
        "url": url,
        "apply_url": j.get("applyUrl") or url,
        "department": dept,
        "description": desc.strip(),
        "external_id": str(j.get("id", "")),
        "raw_json": json.dumps(
            {"id": j.get("id"), "text": j.get("text"), "location": location,
             "createdAt": j.get("createdAt")}
        ),
    }
