"""Local prescreen: skip ``found`` jobs the free rank score says Claude would not like.

Every Claude fit call costs a slot of the daily budget, and most calls come back
below the bar. ``rank.rank_score`` is free; this module learns, from the jobs
Claude already scored, how low a rank score can go before a posting is very
unlikely to reach ``positive_fit``.

* ``labels``     scored jobs, their rank score recomputed now, label = fit >= positive_fit.
* ``calibrate``  threshold = the (1-min_recall) quantile of positive rank scores
                 minus ``margin``; only ``eligible`` with enough labels and recall.
* ``verdict``    pass / skip / abstain for one row (abstain on a snippet-only
                 description or a missing similarity: the full page arrives later).
* shadow mode logs would-skips as ``prescreen`` events and never transitions;
  auto mode (and only while eligible) moves them to ``low_fit`` with fit_json NULL.
* every ``explore_every``-th Claude fit call the best would-skip is sent anyway,
  so the threshold keeps being audited; ``readmit`` undoes skips a recalibration
  no longer supports.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any

from . import config, rank

REASON_PREFIX = "local prescreen:"
DEFAULTS: dict[str, Any] = {
    "mode": "shadow", "positive_fit": 65, "min_labeled": 150, "min_positive": 30,
    "min_recall": 0.98, "margin": 5.0, "explore_every": 8,
}


def cfg() -> dict[str, Any]:
    """``prescreen:`` block of search.yaml over the defaults."""
    out = dict(DEFAULTS)
    out.update({k: v for k, v in (config.search().get("prescreen") or {}).items()
                if v is not None})
    return out


@dataclass
class Calibration:
    n: int = 0
    n_pos: int = 0
    threshold: float = -math.inf     # rank < threshold -> would skip
    recall: float = 1.0
    labeled_skip_rate: float = 0.0
    eligible: bool = False
    why: str = ""
    mode: str = "shadow"
    positive_fit: float = 65.0
    audit_misses: int = field(default=0)

    def as_dict(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        if not math.isfinite(d["threshold"]):
            d["threshold"] = None
        return d


def labels(conn, master: dict[str, Any] | None = None) -> list[tuple[int, float, float]]:
    """[(job_id, rank score now, fit score)] for every job Claude has scored and
    that has a stored similarity (rows without one are abstained on anyway)."""
    terms = rank.master_terms(master) if master is not None else rank.load_terms()
    rows = conn.execute(
        "SELECT p.job_id, p.fit_score, p.prefilter_score, j.title, j.description "
        "FROM pipeline p JOIN jobs j ON j.id = p.job_id "
        "WHERE p.fit_json IS NOT NULL AND p.fit_score IS NOT NULL "
        "AND p.prefilter_score IS NOT NULL").fetchall()
    return [(r["job_id"], rank.rank_score(r, terms).score, float(r["fit_score"])) for r in rows]


def calibrate_scores(data: list[tuple[float, bool]], c: dict[str, Any] | None = None) -> Calibration:
    """Pure calibration from [(rank score, is_positive)]."""
    c = c or cfg()
    n = len(data)
    pos = sorted(s for s, p in data if p)
    cal = Calibration(n=n, n_pos=len(pos), mode=str(c["mode"]),
                      positive_fit=float(c["positive_fit"]))
    if not pos:
        cal.why = "no positive labels"
        return cal
    allowed = math.floor((1.0 - float(c["min_recall"])) * len(pos) + 1e-9)
    cal.threshold = pos[allowed] - float(c["margin"])
    cal.recall = 1.0 - sum(1 for s in pos if s < cal.threshold) / len(pos)
    cal.labeled_skip_rate = sum(1 for s, _ in data if s < cal.threshold) / n
    problems = []
    if n < int(c["min_labeled"]):
        problems.append(f"n {n} < {c['min_labeled']}")
    if len(pos) < int(c["min_positive"]):
        problems.append(f"positives {len(pos)} < {c['min_positive']}")
    if cal.recall + 1e-9 < float(c["min_recall"]):
        problems.append(f"recall {cal.recall:.3f} < {c['min_recall']}")
    cal.eligible = not problems
    cal.why = "eligible" if cal.eligible else "; ".join(problems)
    return cal


def calibrate(conn, c: dict[str, Any] | None = None,
              master: dict[str, Any] | None = None) -> Calibration:
    c = c or cfg()
    pf = float(c["positive_fit"])
    cal = calibrate_scores([(s, f >= pf) for _, s, f in labels(conn, master)], c)
    cal.audit_misses = audit_misses(conn, cal, c)[1]
    return cal


def active(cal: Calibration, c: dict[str, Any] | None = None) -> bool:
    """Skips are only acted on in auto mode with an eligible calibration and no
    audited exploration pick that the threshold would have wrongly skipped."""
    return (c or cfg())["mode"] == "auto" and cal.eligible and cal.audit_misses == 0


def verdict(row: Any, rk: rank.Rank, cal: Calibration) -> str:
    """'pass' | 'skip' | 'abstain' for one ranked row."""
    desc = rank._get(row, "description") or ""
    if len(desc) < rank._SHORT_DESC or "similarity" not in rk.parts:
        return "abstain"   # snippet: jd_full.ensure fetches the whole page later
    return "skip" if rk.score < cal.threshold else "pass"


def reason(rk: rank.Rank, cal: Calibration) -> str:
    return (f"{REASON_PREFIX} rank {rk.score:.1f} < {cal.threshold:.1f} "
            f"(n={cal.n}, pos={cal.n_pos}, recall {cal.recall:.3f})")


def explore_due(conn, c: dict[str, Any] | None = None) -> bool:
    """True on every ``explore_every``-th Claude fit call (counting from zero)."""
    every = int((c or cfg())["explore_every"])
    if every <= 0:
        return False
    try:
        n = conn.execute("SELECT COUNT(*) FROM claude_calls WHERE purpose = 'fit'").fetchone()[0]
    except Exception:  # noqa: BLE001 - table absent in a bare DB
        return False
    return n % every == 0


def readmit(conn, cal: Calibration, job_id: int | None = None, everything: bool = False) -> int:
    """Auto-skipped ``low_fit`` rows whose stored rank is at/above the current
    threshold (or all of them / one job) go back to ``found``. Returns the count."""
    from . import pipeline
    sql = ("SELECT job_id, local_score FROM pipeline WHERE stage = 'low_fit' "
           "AND reason LIKE ?")
    args: list[Any] = [REASON_PREFIX + "%"]
    if job_id is not None:
        sql += " AND job_id = ?"
        args.append(job_id)
    n = 0
    for r in conn.execute(sql, args).fetchall():
        if everything or job_id is not None or not active(cal) or r["local_score"] is None \
                or r["local_score"] >= cal.threshold:
            pipeline.transition(conn, r["job_id"], "found", "re-admitted: local prescreen lifted")
            n += 1
    return n


def audit_misses(conn, cal: Calibration, c: dict[str, Any] | None = None) -> tuple[int, int]:
    """(audited, misses): exploration picks Claude scored, and how many of them were
    positives the threshold would have skipped."""
    pf = float((c or cfg())["positive_fit"])
    rows = conn.execute(
        "SELECT p.fit_score, p.local_score FROM events e JOIN pipeline p ON p.job_id = e.job_id "
        "WHERE e.kind = 'prescreen_audit' AND p.fit_score IS NOT NULL "
        "GROUP BY e.job_id").fetchall()
    miss = sum(1 for r in rows if r["fit_score"] >= pf and r["local_score"] is not None
               and r["local_score"] < cal.threshold)
    return len(rows), miss


def write_calibration(path, cal: Calibration, extra: dict[str, Any] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**cal.as_dict(), **(extra or {})}, indent=2) + "\n",
                    encoding="utf-8")
