"""SmartRecruiters public postings API.

    https://api.smartrecruiters.com/v1/companies/{token}/postings?limit=100

Returns ``{"content": [...], "totalFound": N, ...}``. The list endpoint is
capped at 100 postings per page (verified live: requesting a larger ``limit``
is silently clamped to 100), so a company with more open roles requires
``offset`` pagination -- bounded here by ``_MAX_PAGES`` so one ``fetch()``
call can never balloon into hundreds of requests for a huge board (e.g.
Bosch Group has 4000+ open postings).

The listing payload has no job description; the full text lives behind a
per-posting detail call (``.../postings/{id}``, field ``jobAd.sections``).
Detail is fetched opportunistically (bounded by ``_MAX_DETAIL_FETCHES``) --
cheap for a normal-sized board, but for very large boards most postings fall
back to a short/empty description built from title + location, which is
enough for sourcing (never fatal -- see ``_normalize``).

SOURCING/DISCOVERY ONLY: SmartRecruiters' apply form is not driver-hardened
(see ``orchestrate.AUTO_APPLY_ATS``), so jobs from this source are surfaced in
the digest but never auto-applied.
"""

from __future__ import annotations

import json
from typing import Any

from .base import get_json, html_to_text, is_remote

API_LIST = "https://api.smartrecruiters.com/v1/companies/{token}/postings"
API_DETAIL = "https://api.smartrecruiters.com/v1/companies/{token}/postings/{posting_id}"
PAGE_SIZE = 100
_MAX_PAGES = 10  # bounds one fetch() call to at most 1000 postings across pages
_MAX_DETAIL_FETCHES = 50  # per-job detail calls are best-effort/bounded, never unbounded


def fetch(token: str, company_name: str, limit: int | None = None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    detail_budget = _MAX_DETAIL_FETCHES
    offset = 0
    for _ in range(_MAX_PAGES):
        data = get_json(API_LIST.format(token=token), params={"limit": PAGE_SIZE, "offset": offset})
        if not isinstance(data, dict):
            break
        postings = data.get("content") or []
        if not postings:
            break
        for p in postings:
            if not isinstance(p, dict):
                continue
            use_detail = detail_budget > 0
            try:
                out.append(_normalize(p, token, company_name, fetch_detail=use_detail))
            except Exception:
                continue  # one malformed posting never kills the board
            if use_detail:
                detail_budget -= 1
            if limit and len(out) >= limit:
                return out
        offset += PAGE_SIZE
        total = data.get("totalFound") or 0
        if offset >= total:
            break
    return out


def _fetch_description(token: str, posting_id: str) -> str:
    try:
        detail = get_json(API_DETAIL.format(token=token, posting_id=posting_id))
    except Exception:
        return ""
    if not isinstance(detail, dict):
        return ""
    sections = ((detail.get("jobAd") or {}).get("sections")) or {}
    parts = []
    for section in sections.values():
        if isinstance(section, dict) and section.get("text"):
            parts.append(html_to_text(section["text"]))
    return "\n\n".join(parts)


def _normalize(p: dict[str, Any], token: str, company_name: str,
               fetch_detail: bool = False) -> dict[str, Any]:
    loc = p.get("location") or {}
    location = loc.get("fullLocation") or ", ".join(
        part for part in (loc.get("city"), loc.get("region"), loc.get("country")) if part
    )
    dept = (p.get("department") or {}).get("label") or (p.get("function") or {}).get("label") or ""
    posting_id = str(p.get("id", ""))
    desc = _fetch_description(token, posting_id) if fetch_detail and posting_id else ""
    url = f"https://jobs.smartrecruiters.com/{token}/{posting_id}"
    remote_flag = bool(loc.get("remote")) or is_remote(location, p.get("name"))
    return {
        "source": "smartrecruiters",
        "company": company_name,
        "company_token": token,
        "title": p.get("name", ""),
        "location": location,
        "remote": remote_flag,
        "url": url,
        "apply_url": url,
        "department": dept,
        "description": desc,
        "external_id": posting_id,
        "raw_json": json.dumps(
            {"id": posting_id, "name": p.get("name"), "location": location,
             "releasedDate": p.get("releasedDate")}
        ),
    }
