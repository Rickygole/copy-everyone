"""Read-only queries for the website. Everything tolerates missing JSON,
missing pipeline rows and an empty DB: other v2 modules fill these tables."""
from __future__ import annotations

import datetime as dt
import json
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

from .. import paths

BOARD_STAGES = ("found", "fit_scored", "tailoring", "awaiting_approval", "ready",
                "applying", "submitted", "needs_review")
OFF_BOARD = ("low_fit", "flagged", "tailor_failed", "failed", "skipped")
OUTCOME_LANES = ("interview", "assessment", "rejected", "no_reply")
CALIBRATION_N = 20
COLUMN_LIMIT = 60

LABELS = {
    "found": "Found", "low_fit": "Low fit", "flagged": "Flagged", "fit_scored": "Fit scored",
    "tailoring": "Tailoring", "tailor_failed": "Tailor failed",
    "awaiting_approval": "Awaiting approval", "ready": "Ready", "applying": "Applying",
    "submitted": "Submitted", "needs_review": "Needs review", "failed": "Failed",
    "skipped": "Skipped", "interview": "Interview", "assessment": "Assessment",
    "rejected": "Rejected", "no_reply": "No reply", "other": "Other reply",
}
# One tone per meaning, used everywhere a status appears. The label text is
# always printed too, so colour is never the only signal.
TONES = {
    "found": "neutral", "fit_scored": "neutral", "tailoring": "progress",
    "awaiting_approval": "attention", "ready": "progress", "applying": "progress",
    "submitted": "success", "needs_review": "attention", "tailor_failed": "attention",
    "low_fit": "muted", "skipped": "muted", "flagged": "danger", "failed": "danger",
    "interview": "success", "assessment": "info", "rejected": "danger",
    "no_reply": "muted", "other": "neutral",
}


def label(stage: str | None) -> str:
    return LABELS.get(stage or "", (stage or "unknown").replace("_", " "))


def tone(stage: str | None) -> str:
    return TONES.get(stage or "", "neutral")


def load_json(raw: Any) -> Any:
    if not raw or not isinstance(raw, (str, bytes)):
        return None
    try:
        return json.loads(raw)
    except (ValueError, TypeError):
        return None


def norm_company(name: str | None) -> str:
    return re.sub(r"[^a-z0-9]", "", (name or "").lower())


def safe_url(url: Any) -> str | None:
    """Only http(s) URLs become links; anything else renders as text."""
    if not isinstance(url, str):
        return None
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return None
    return url.strip() if parts.scheme in ("http", "https") and parts.netloc else None


def file_areas() -> dict[str, Path]:
    return {"resumes": paths.RESUMES_DIR, "screenshots": paths.LOGS_DIR / "screenshots"}


def file_url(raw: Any) -> str | None:
    """URL for a stored artifact path, or None if it lives outside the
    allowed folders (the file route re-checks; this just avoids dead links)."""
    if not raw or not isinstance(raw, str):
        return None
    try:
        p = Path(raw).expanduser().resolve()
    except (OSError, RuntimeError):
        return None
    for area, base in file_areas().items():
        try:
            rel = p.relative_to(base.resolve())
        except ValueError:
            continue
        return f"/files/{area}/{quote(rel.as_posix())}"
    return None


def ago(ts: Any) -> str:
    """'3d' style age from an epoch float or a SQLite datetime string."""
    t = epoch(ts) if ts not in (None, "") else None
    if t is None:
        return ""
    s = max(0, time.time() - t)
    for unit, n in (("d", 86400), ("h", 3600), ("m", 60)):
        if s >= n:
            return f"{int(s // n)}{unit}"
    return "now"


def epoch(ts: Any) -> float | None:
    """Epoch seconds from an epoch float or a SQLite UTC datetime string."""
    try:
        return float(ts)
    except (TypeError, ValueError):
        pass
    try:
        return dt.datetime.fromisoformat(str(ts)).replace(tzinfo=dt.timezone.utc).timestamp()
    except ValueError:
        return None


def when(ts: Any) -> str:
    """Absolute local time for tables."""
    t = epoch(ts) if ts not in (None, "") else None
    if t is None:
        return str(ts or "")[:16]
    try:
        return dt.datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M")
    except (OverflowError, OSError, ValueError):
        return str(ts)[:16]


def priority(row: Any) -> float:
    """Mirrors fit.priority's ordering from stored columns: fit score, a
    startup boost, and a freshness boost."""
    fit = row["fit_score"] if row["fit_score"] is not None else row["prefilter_score"]
    p = float(fit or 0)
    fj = load_json(row["fit_json"])
    if isinstance(fj, dict) and fj.get("startup"):
        p += 8
    try:
        age = time.time() - float(row["first_seen"])
        p += 6 if age < 48 * 3600 else 3 if age < 7 * 86400 else 0
    except (TypeError, ValueError):
        pass
    return p


def _has_table(conn, name: str) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                        (name,)).fetchone() is not None


# --------------------------------------------------------------------------
# outcomes
# --------------------------------------------------------------------------
_RANK = {"interview": 4, "assessment": 3, "rejected": 2, "other": 1}


def norm_outcome(lbl: str | None) -> str:
    s = (lbl or "").strip().lower()
    if s.startswith("interview"):
        return "interview"
    if s.startswith("assess"):
        return "assessment"
    if s.startswith("reject"):
        return "rejected"
    return "other"


class OutcomeIndex:
    def __init__(self, conn):
        self.by_job: dict[int, list] = {}
        self.by_company: dict[str, list] = {}
        if not _has_table(conn, "outcomes"):
            return
        for r in conn.execute("SELECT * FROM outcomes ORDER BY received_at"):
            if r["job_id"] is not None:
                self.by_job.setdefault(int(r["job_id"]), []).append(r)
            elif r["company_norm"]:
                self.by_company.setdefault(norm_company(r["company_norm"]), []).append(r)

    def for_job(self, job_id: int, *companies: str | None) -> list:
        rows = list(self.by_job.get(int(job_id), []))
        for c in {norm_company(c) for c in companies if c}:
            rows += self.by_company.get(c, [])
        return rows

    def lane(self, job_id: int, *companies: str | None) -> str:
        best = ""
        for r in self.for_job(job_id, *companies):
            lbl = norm_outcome(r["label"])
            if _RANK[lbl] > _RANK.get(best, 0):
                best = lbl
        if not best:
            return "no_reply"
        return best if best in OUTCOME_LANES else "other"


def submitted_jobs(conn) -> list[dict[str, Any]]:
    """Every job with a real submit: legacy live applications + v2 pipeline."""
    out: dict[int, dict[str, Any]] = {}
    rows = conn.execute(
        "SELECT j.id, j.company, j.title, j.source, j.first_seen, MIN(a.created_at) AS at "
        "FROM applications a JOIN jobs j ON j.id = a.job_id "
        "WHERE a.status = 'submitted' AND a.dry_run = 0 GROUP BY j.id").fetchall()
    rows += conn.execute(
        "SELECT j.id, j.company, j.title, j.source, j.first_seen, "
        "CAST(strftime('%s', p.updated_at) AS REAL) AS at, p.company_norm "
        "FROM pipeline p JOIN jobs j ON j.id = p.job_id WHERE p.stage = 'submitted'").fetchall()
    for r in rows:
        d = dict(r)
        out.setdefault(d["id"], d)
    return list(out.values())


# --------------------------------------------------------------------------
# board
# --------------------------------------------------------------------------
_BOARD_SQL = """
SELECT p.*, j.company, j.title, j.source, j.location, j.first_seen
FROM pipeline p LEFT JOIN jobs j ON j.id = p.job_id
"""


def sources(conn) -> list[str]:
    return [r[0] for r in conn.execute(
        "SELECT DISTINCT j.source FROM pipeline p JOIN jobs j ON j.id = p.job_id "
        "UNION SELECT DISTINCT j.source FROM applications a JOIN jobs j ON j.id = a.job_id "
        "WHERE a.status = 'submitted' AND a.dry_run = 0 ORDER BY 1")]


def _matches(d: dict, company: str, source: str, since_ts: float | None) -> bool:
    if company and company.lower() not in (d.get("company") or "").lower():
        return False
    if source and d.get("source") != source:
        return False
    if since_ts is not None:
        try:
            if float(d.get("first_seen") or 0) < since_ts:
                return False
        except (TypeError, ValueError):
            return False
    return True


def parse_since(since: str) -> float | None:
    try:
        return dt.datetime.strptime(since, "%Y-%m-%d").timestamp()
    except (TypeError, ValueError):
        return None


def board(conn, company: str = "", source: str = "", since: str = "") -> dict[str, Any]:
    since_ts = parse_since(since)
    cols: dict[str, list] = {s: [] for s in BOARD_STAGES + OFF_BOARD}
    for r in conn.execute(_BOARD_SQL):
        d = dict(r)
        if not _matches(d, company, source, since_ts):
            continue
        d["priority"] = priority(r)
        cols.setdefault(d["stage"], []).append(d)
    for rows in cols.values():
        rows.sort(key=lambda d: (-d["priority"], d["job_id"]))
    idx = OutcomeIndex(conn)
    lanes: dict[str, list] = {k: [] for k in OUTCOME_LANES}
    for d in submitted_jobs(conn):
        if not _matches(d, company, source, since_ts):
            continue
        lane = idx.lane(d["id"], d["company"], d.get("company_norm"))
        if lane in lanes:
            lanes[lane].append(d)
    for rows in lanes.values():
        rows.sort(key=lambda d: -(d.get("at") or 0))
    total = sum(len(v) for v in cols.values())
    off = list(OFF_BOARD) + sorted(s for s in cols if s not in BOARD_STAGES + OFF_BOARD)
    return {"columns": cols, "off_board": off, "lanes": lanes, "total": total,
            "submitted_total": sum(len(v) for v in lanes.values())}


# --------------------------------------------------------------------------
# job detail
# --------------------------------------------------------------------------
def job_detail(conn, job_id: int) -> dict[str, Any] | None:
    job = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    if job is None:
        return None
    pipe = conn.execute("SELECT * FROM pipeline WHERE job_id = ?", (job_id,)).fetchone()
    apps = conn.execute("SELECT * FROM applications WHERE job_id = ? ORDER BY created_at DESC, id DESC",
                        (job_id,)).fetchall()
    events = conn.execute("SELECT * FROM events WHERE job_id = ? ORDER BY ts, id",
                          (job_id,)).fetchall()
    outreach = conn.execute("SELECT * FROM outreach WHERE job_id = ? ORDER BY created_at",
                            (job_id,)).fetchall()
    idx = OutcomeIndex(conn)
    outcomes = idx.for_job(job_id, job["company"], pipe["company_norm"] if pipe else None)
    fit = load_json(pipe["fit_json"]) if pipe else None
    tailor = load_json(pipe["tailor_json"]) if pipe else None
    # The attempt worth showing: the live submit if there was one, else the newest.
    latest = next((a for a in apps if a["status"] == "submitted" and not a["dry_run"]),
                  apps[0] if apps else None)
    resume = (pipe["resume_pdf"] if pipe and pipe["resume_pdf"] else None) or \
        (latest["resume_path"] if latest else None)
    answers = load_json(latest["answers_json"]) if latest else None
    filled = load_json(latest["filled_fields_json"]) if latest else None
    shot = next((a["screenshot"] for a in apps if a["screenshot"]), None)
    timeline = [{"at": epoch(e["ts"]) or 0, "kind": e["kind"], "detail": e["detail"]} for e in events]
    timeline += [{"at": epoch(a["created_at"]) or 0, "kind": f"application {a['status']}",
                  "detail": "dry run" if a["dry_run"] else ""} for a in apps]
    timeline.sort(key=lambda t: t["at"])
    return {
        "job": job, "pipe": pipe, "apps": apps, "latest": latest, "timeline": timeline,
        "outreach": outreach, "outcomes": outcomes,
        "fit": fit if isinstance(fit, dict) else None,
        "fit_raw": pipe["fit_json"] if pipe else None,
        "tailor": tailor, "tailor_raw": pipe["tailor_json"] if pipe else None,
        "resume": resume, "resume_url": file_url(resume),
        "cover_url": file_url(pipe["cover_pdf"]) if pipe else None,
        "answers": answers if isinstance(answers, dict) else None,
        "filled": filled if isinstance(filled, dict) else None,
        "screenshot": shot, "screenshot_url": file_url(shot),
    }


def fit_requirements(fit: dict | None) -> list[dict[str, str]]:
    if not fit:
        return []
    reqs = fit.get("requirements") or fit.get("evidence") or []
    out = []
    for r in reqs if isinstance(reqs, list) else []:
        if not isinstance(r, dict):
            continue
        out.append({
            "req": str(r.get("req") or r.get("requirement") or ""),
            "met": str(r.get("met") or r.get("status") or "").lower(),
            "entry": str(r.get("evidence_entry") or r.get("entry") or ""),
            "quote": str(r.get("evidence_quote") or r.get("evidence") or r.get("quote") or ""),
        })
    return out


# --------------------------------------------------------------------------
# approvals / needs you
# --------------------------------------------------------------------------
def approvals(conn) -> dict[str, Any]:
    rows = []
    for r in conn.execute(_BOARD_SQL + " WHERE p.stage = 'awaiting_approval'"):
        d = dict(r)
        d["priority"] = priority(r)
        d["resume_url"] = file_url(d.get("resume_pdf"))
        d["tailor"] = load_json(d.get("tailor_json"))
        rows.append(d)
    rows.sort(key=lambda d: (-d["priority"], d["job_id"]))
    approved = conn.execute("SELECT COUNT(*) FROM pipeline WHERE approval = 'approved'").fetchone()[0]
    return {"rows": rows, "approved": approved, "target": CALIBRATION_N}


_UNKNOWN_Q = re.compile(r"^\s*unknown[ _-]?question\s*[:\-]\s*(?P<label>.+)$", re.I | re.S)
_HUMAN_STEP = re.compile(r"captcha|\bsms\b|phone (code|verification)|verification code|login[ _-]?wall|log ?in required", re.I)


def classify_reason(reason: str | None) -> tuple[str, str]:
    """-> (kind, question label). kind: question | human_step | other."""
    m = _UNKNOWN_Q.match(reason or "")
    if m:
        return "question", m.group("label").strip()
    if _HUMAN_STEP.search(reason or ""):
        return "human_step", ""
    return "other", ""


def apply_myself(conn) -> list[dict[str, Any]]:
    """Jobs that cannot be auto-applied (own site, Workday, login): the applicant applies by hand."""
    rows = []
    for r in conn.execute(
            "SELECT p.job_id, p.stage, p.fit_score, p.reason, p.updated_at, j.company, j.title, j.location, "
            "j.url, j.apply_url FROM pipeline p LEFT JOIN jobs j ON j.id = p.job_id "
            "WHERE j.source = 'manual' AND p.stage IN ('needs_review', 'fit_scored', 'tailoring', "
            "'ready', 'tailor_failed') AND (p.stage != 'needs_review' OR p.reason LIKE 'apply myself:%') "
            "ORDER BY p.fit_score DESC, p.updated_at DESC"):
        d = dict(r)
        d["posting"] = safe_url(d.get("apply_url")) or safe_url(d.get("url"))
        rows.append(d)
    return rows


def needs_you(conn) -> list[dict[str, Any]]:
    from .profile_store import forbidden_label
    rows = []
    for r in conn.execute(
            "SELECT p.*, j.company, j.title, j.source, j.url, j.apply_url, j.first_seen "
            "FROM pipeline p LEFT JOIN jobs j ON j.id = p.job_id "
            "WHERE p.stage IN ('needs_review', 'tailor_failed') "
            "AND COALESCE(p.reason, '') NOT LIKE 'apply myself:%' ORDER BY p.updated_at DESC"):
        d = dict(r)
        kind, q = classify_reason(d.get("reason"))
        if d["stage"] != "needs_review" and kind == "question":
            kind = "other"
        d["kind"], d["question"] = kind, q
        d["forbidden"] = bool(q) and forbidden_label(q)
        d["posting"] = safe_url(d.get("apply_url")) or safe_url(d.get("url"))
        rows.append(d)
    return rows


# --------------------------------------------------------------------------
# stats
# --------------------------------------------------------------------------
_FAMILIES = (
    ("Data scientist", re.compile(r"data scien", re.I)),
    ("Applied scientist", re.compile(r"applied scien", re.I)),
    ("Research scientist", re.compile(r"research scien|\bscientist\b", re.I)),
    ("Research engineer", re.compile(r"research engineer", re.I)),
    ("ML / AI engineer", re.compile(r"machine learning|\bml\b|\bai\b|deep learning|\bllm|\bnlp\b|"
                                    r"computer vision|perception", re.I)),
    ("Software engineer", re.compile(r"software|engineer|developer", re.I)),
)


def role_family(title: str | None) -> str:
    for name, rx in _FAMILIES:
        if rx.search(title or ""):
            return name
    return "Other"


def _rate(n: int, d: int) -> str:
    return f"{100 * n / d:.1f}%" if d else "–"


def stats(conn) -> dict[str, Any]:
    idx = OutcomeIndex(conn)
    subs = submitted_jobs(conn)
    totals = {k: 0 for k in OUTCOME_LANES + ("other",)}
    groups: dict[str, dict[str, dict[str, int]]] = {"company": {}, "family": {}, "source": {}}
    for d in subs:
        lane = idx.lane(d["id"], d["company"], d.get("company_norm"))
        totals[lane] += 1
        keys = {"company": d["company"] or "(unknown)", "family": role_family(d["title"]),
                "source": d["source"] or "(unknown)"}
        for g, key in keys.items():
            b = groups[g].setdefault(key, {"submitted": 0, "replied": 0, "callbacks": 0})
            b["submitted"] += 1
            b["replied"] += lane != "no_reply"
            b["callbacks"] += lane in ("interview", "assessment")
    tables = {}
    for g, buckets in groups.items():
        rows = [{"key": k, **v, "rate": _rate(v["callbacks"], v["submitted"])}
                for k, v in buckets.items()]
        rows.sort(key=lambda r: (-r["submitted"], -r["callbacks"], r["key"].lower()))
        tables[g] = rows
    n = len(subs)
    callbacks = totals["interview"] + totals["assessment"]
    replied = n - totals["no_reply"]

    from .. import claude_cli
    try:
        budget = claude_cli.daily_budget()
    except Exception:  # bad config should not take the page down
        budget = None
    calls = claude_cli.calls_today(conn)
    by_purpose = conn.execute(
        "SELECT purpose, COUNT(*) AS n, SUM(ok = 0) AS failed FROM claude_calls "
        "WHERE date(ts) = date('now') GROUP BY purpose ORDER BY n DESC").fetchall()
    return {
        "submitted": n, "replied": replied, "callbacks": callbacks, "totals": totals,
        "reply_rate": _rate(replied, n), "callback_rate": _rate(callbacks, n),
        "tables": tables, "calls": calls, "budget": budget, "by_purpose": by_purpose,
    }


def nav_counts(conn) -> dict[str, int]:
    row = conn.execute(
        "SELECT SUM(stage = 'awaiting_approval'), "
        "SUM(stage IN ('needs_review', 'tailor_failed') AND COALESCE(reason, '') NOT LIKE 'apply myself:%'), "
        "(SELECT COUNT(*) FROM pipeline p2 JOIN jobs j2 ON j2.id = p2.job_id WHERE j2.source = 'manual' "
        " AND p2.stage IN ('needs_review', 'fit_scored', 'tailoring', 'ready', 'tailor_failed') "
        " AND (p2.stage != 'needs_review' OR p2.reason LIKE 'apply myself:%')) "
        "FROM pipeline").fetchone()
    o = conn.execute("SELECT COUNT(*) FROM outreach WHERE kind = 'initial' "
                     "AND status = 'awaiting_approval'").fetchone()
    return {"approvals": int(row[0] or 0), "needs": int(row[1] or 0), "mine": int(row[2] or 0), "outreach": int(o[0] or 0)}
