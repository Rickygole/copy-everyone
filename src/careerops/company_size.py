"""Small companies first; at most ``max_big_per_day`` big companies a day.

"Big" = in ``search.yaml company_size.big_companies`` (normalized names) or at
least ``big_if_open_postings_at_least`` postings seen in the last 14 days.
A big company "counts" for the day when one of its jobs is started (passes fit)
or submitted today; both are limited to ``max_big_per_day``.
"""
from __future__ import annotations

import re

from typing import Any

from . import config, pipeline


def _cfg() -> dict[str, Any]:
    return config.search().get("company_size") or {}


def max_big_per_day() -> int:
    return int(_cfg().get("max_big_per_day", 2))


def _big_names() -> set[str]:
    return {pipeline.company_norm(str(n)) for n in (_cfg().get("big_companies") or [])}


def is_big(conn, company: str | None) -> bool:
    cn = pipeline.company_norm(company)
    if not cn:
        return False
    if cn in _big_names():
        return True
    # A venture firm's talent board (e.g. "Embedding VC") lists openings for
    # all of its small portfolio startups, so its posting count says nothing
    # about the employer's size: never treat it as a big company by count.
    if re.search(r"(?:\bvc|ventures?|capital|partners)$", str(company or "").strip().lower()) \
            or cn.endswith("vc"):
        return False
    limit = int(_cfg().get("big_if_open_postings_at_least", 40))
    n = conn.execute(
        "SELECT COUNT(*) FROM jobs WHERE company = ? AND "
        "last_seen >= (SELECT MAX(last_seen) FROM jobs) - 14*86400", (company,)).fetchone()[0]
    return n >= limit


def _big_today(conn, kinds: tuple[str, ...]) -> int:
    marks = ",".join("?" * len(kinds))
    rows = conn.execute(
        f"SELECT DISTINCT j.company FROM events e JOIN jobs j ON j.id = e.job_id "
        f"WHERE e.kind IN ({marks}) AND date(e.ts, 'localtime') = date('now', 'localtime')",
        kinds).fetchall()
    return len({pipeline.company_norm(r["company"]) for r in rows if is_big(conn, r["company"])})


def big_started_today(conn) -> int:
    """Big companies with a job that passed fit (started) today."""
    return _big_today(conn, ("fit_scored",))


def big_submitted_today(conn) -> int:
    """Big companies with a submit click today."""
    return _big_today(conn, ("submit_clicked", "submitted"))


def can_start_big(conn) -> bool:
    return big_started_today(conn) < max_big_per_day()


def can_submit_big(conn) -> bool:
    return big_submitted_today(conn) < max_big_per_day()


def small_first(conn, rows: list[Any], company_key: str = "company") -> list[Any]:
    """Stable re-order: small companies first, big ones after (order kept inside each)."""
    return sorted(rows, key=lambda r: is_big(conn, r[company_key]))
