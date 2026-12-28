"""What the automation is doing right now, for the website's live banner.

next-job writes one small JSON file as it moves a job through its steps; the
website reads it. A file older than STALE_MIN minutes (a crashed run) is ignored.
"""
from __future__ import annotations

import json
import plistlib
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from . import paths

STALE_MIN = 45
STEP_TEXT = {
    "pick": "Choosing the next job",
    "score": "Scoring fit against your CV",
    "tailor": "Tailoring your resume",
    "submit": "Submitting the application",
}
_PLISTS = {"cycle": "com.example.lazyapply.v2.plist",
           "chrome": "com.example.lazyapply.chrome.plist"}


def _path() -> Path:
    return paths.DATA_DIR / "now.json"


def set_step(step: str, job: Any = None) -> None:
    d = {"step": step, "since": time.time()}
    if job is not None:
        keys = job.keys() if hasattr(job, "keys") else []
        d.update({"job_id": job["job_id"] if "job_id" in keys else job["id"],
                  "company": job["company"] if "company" in keys else "",
                  "title": job["title"] if "title" in keys else ""})
    p = _path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d))
    tmp.replace(p)


def clear() -> None:
    try:
        _path().unlink()
    except FileNotFoundError:
        pass


def read() -> dict | None:
    try:
        d = json.loads(_path().read_text())
    except (OSError, ValueError):
        return None
    age = time.time() - float(d.get("since", 0))
    if age > STALE_MIN * 60:
        return None
    d["text"] = STEP_TEXT.get(d.get("step", ""), d.get("step", ""))
    d["minutes"] = int(age // 60)
    return d


def next_run(kind: str, now: datetime | None = None) -> str | None:
    """Next scheduled time ('2:30 PM') of the cycle or chrome launchd job."""
    p = Path.home() / "Library" / "LaunchAgents" / _PLISTS[kind]
    try:
        slots = plistlib.loads(p.read_bytes()).get("StartCalendarInterval") or []
    except (OSError, ValueError, plistlib.InvalidFileException):
        return None
    if isinstance(slots, dict):
        slots = [slots]
    now = now or datetime.now()
    best = None
    for s in slots:
        t = now.replace(hour=int(s.get("Hour", 0)), minute=int(s.get("Minute", 0)),
                        second=0, microsecond=0)
        if t <= now:
            t += timedelta(days=1)
        best = t if best is None or t < best else best
    return best.strftime("%-I:%M %p") if best else None


def submitted_today(conn) -> list[dict]:
    rows = conn.execute(
        "SELECT p.job_id, j.company, j.title FROM pipeline p JOIN jobs j ON j.id = p.job_id "
        "WHERE p.stage = 'submitted' AND date(p.updated_at, 'localtime') = date('now', 'localtime') "
        "ORDER BY p.updated_at DESC").fetchall()
    return [dict(r) for r in rows]
