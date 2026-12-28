"""Job sources — multi-source & pluggable (NOT limited to Greenhouse).

SOURCING spans the whole web through several source kinds, all normalizing to a
common job record and flowing into SQLite via ``db.insert_jobs``:

  * ATS JSON APIs (reliable core): greenhouse / lever / ashby
  * ATS JSON APIs (sourcing/discovery only -- see ``orchestrate.AUTO_APPLY_ATS``,
    their apply forms are NOT driver-hardened so they are never auto-applied):
    workable / smartrecruiters / recruitee
  * Web-search company DISCOVERY: websearch + discover_companies (finds new ATS
    boards across the web and feeds them into the ATS clients above)
  * Aggregators: aggregators.py (ai-jobs.net, HN who-is-hiring; YC/Wellfound stubs)
  * LinkedIn / Indeed SEARCH (sourcing-only, never auto-apply)

Normalized job record (dict) fields:
    source, company, company_token, title, location, remote (bool),
    url, apply_url, department, description, external_id, raw_json (str)

Which sources run is controlled by the ``sources:`` toggle block in search.yaml.
Each source is isolated: one source's failure is reported and skipped, never
aborting the run.
"""

from __future__ import annotations

import logging
from typing import Any

from . import ashby, greenhouse, lever, recruitee, smartrecruiters, workable

log = logging.getLogger("careerops.sources")

# ATS clients keyed by the `ats` field on a company entry.
CLIENTS = {
    "greenhouse": greenhouse.fetch,
    "lever": lever.fetch,
    "ashby": ashby.fetch,
    # Sourcing/discovery only -- see orchestrate.AUTO_APPLY_ATS. Their apply
    # forms are not driver-hardened, so jobs from these are surfaced in the
    # digest but never auto-applied.
    "workable": workable.fetch,
    "smartrecruiters": smartrecruiters.fetch,
    "recruitee": recruitee.fetch,
}

ATS_SOURCES = ("greenhouse", "lever", "ashby", "workable", "smartrecruiters", "recruitee")


def fetch_company(company: dict[str, Any], limit: int | None = None) -> list[dict[str, Any]]:
    ats = company.get("ats")
    client = CLIENTS.get(ats)
    if client is None:
        return []
    return client(company["token"], company.get("name", company["token"]), limit=limit)


# ---------------------------------------------------------------------------
# Multi-source runner (used by `careerops source`).
# ---------------------------------------------------------------------------

def _report(reporter, msg: str) -> None:
    if reporter is not None:
        reporter(msg)
    else:
        log.info(msg)


def run_sources(limit: int | None = None, discover: bool = True,
                reporter=None) -> dict[str, Any]:
    """Pull open roles from every ENABLED source into the DB.

    Order:
      1. (optional) web-search discovery merges new ATS boards into companies.yaml
      2. ATS boards (greenhouse/lever/ashby) — the reliable core
      3. aggregators (ai-jobs.net, HN who-is-hiring)
      4. LinkedIn / Indeed search (sourcing-only)

    Every source is wrapped so a failure is isolated + reported, never aborting.
    Returns a summary dict. ``reporter`` is an optional callable(str) for output.
    """
    from .. import config, db

    enabled = config.sources_enabled()
    search_cfg = config.search()
    summary: dict[str, Any] = {"new": 0, "seen": 0, "errors": 0, "per_source": {},
                               "discovered": 0}

    merged = db.maintain()
    if merged:
        _report(reporter, f"deduped {merged} pre-existing duplicate job row(s)")

    # 1) Web-search DISCOVERY (widens the company list before we fetch ATS boards).
    if discover and enabled.get("websearch", False):
        try:
            from .. import discover_companies
            res = discover_companies.run_discovery(persist=True)
            summary["discovered"] = res["added"]
            _report(reporter,
                    f"websearch discovery: {res['found']} boards found, "
                    f"{res['added']} new merged into companies.yaml")
        except Exception as e:  # discovery never aborts sourcing
            summary["errors"] += 1
            _report(reporter, f"! websearch discovery: {type(e).__name__}: {e}")

    def _insert(name: str, jobs: list[dict[str, Any]]) -> None:
        try:
            res = db.insert_jobs(jobs)
        except Exception as e:
            summary["errors"] += 1
            _report(reporter, f"! {name} (db insert): {type(e).__name__}: {e}")
            return
        summary["new"] += res["new"]
        summary["seen"] += res["seen"]
        cur = summary["per_source"].setdefault(name, {"new": 0, "total": 0})
        cur["new"] += res["new"]
        cur["total"] += res["total"]

    # 2) ATS boards — the reliable core.
    companies = config.companies()
    for c in companies:
        ats = c.get("ats")
        if ats not in ATS_SOURCES or not enabled.get(ats, True):
            continue
        name = c.get("name") or c.get("token") or "?"
        try:
            jobs = fetch_company(c, limit=limit)
        except Exception as e:
            summary["errors"] += 1
            _report(reporter, f"! {name} ({ats}): {type(e).__name__}: {e}")
            continue
        _insert(ats, jobs)

    # 3) Aggregators.
    if enabled.get("aggregators", False):
        from . import aggregators
        for agg_name, fn in aggregators.AGGREGATORS.items():
            try:
                jobs = fn(limit=limit)
            except Exception as e:  # isolate each aggregator
                summary["errors"] += 1
                _report(reporter, f"! aggregator {agg_name}: {type(e).__name__}: {e}")
                continue
            if jobs:
                _insert(f"aggregator:{agg_name}", jobs)

    # 4) LinkedIn / Indeed search (sourcing-only, opt-in).
    queries = _search_queries(search_cfg)
    location = _primary_location(search_cfg)
    if enabled.get("linkedin", False):
        from . import linkedin
        try:
            jobs = linkedin.fetch(queries=queries, location=location, limit=limit)
            _insert("linkedin", jobs)
        except Exception as e:
            summary["errors"] += 1
            _report(reporter, f"! linkedin: {type(e).__name__}: {e}")
    if enabled.get("indeed", False):
        from . import indeed
        try:
            jobs = indeed.fetch(queries=queries, location=location, limit=limit)
            _insert("indeed", jobs)
        except Exception as e:
            summary["errors"] += 1
            _report(reporter, f"! indeed: {type(e).__name__}: {e}")

    return summary


def _search_queries(search_cfg: dict[str, Any]) -> list[str]:
    roles = search_cfg.get("role_families") or []
    return [str(r) for r in roles][:5]


def _primary_location(search_cfg: dict[str, Any]) -> str:
    loc = search_cfg.get("location") or {}
    countries = loc.get("countries_allowed") or ["United States"]
    for c in countries:
        if "United States" in str(c) or str(c) in ("US", "USA"):
            return "United States"
    return str(countries[0]) if countries else "United States"
