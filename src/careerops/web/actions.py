"""The website's only state changes. Each is a conditional UPDATE (the row
must still be in the expected stage) plus an ``events`` row, so a double
click or a concurrent pipeline run can't apply it twice."""
from __future__ import annotations

import datetime as dt
from pathlib import Path

from .. import paths, pipeline
from . import data
from .profile_store import ProfileError, add_custom_answer, forbidden_label

NOTE_MAX = 1000


class ActionError(ValueError):
    """Shown to the user as-is."""


def _lock_row(conn, job_id: int, expect: str):
    """Take the DB write lock, then check the row is still where the page
    said it was. Raising afterwards rolls back (db.connect skips commit)."""
    conn.execute("BEGIN IMMEDIATE")
    row = pipeline.get(conn, job_id)
    if row is None or row["stage"] != expect:
        return None
    return row


def _note(raw) -> str:
    note = (raw if isinstance(raw, str) else "").replace("\r\n", "\n").strip()
    if len(note) > NOTE_MAX:
        raise ActionError(f"The note is longer than {NOTE_MAX} characters.")
    return note


def decide(conn, job_id: int, decision: str, raw_note) -> str:
    note = _note(raw_note)
    if decision not in ("approve", "reject"):
        raise ActionError("Unknown decision.")
    if decision == "reject" and not note:
        raise ActionError("Say what's wrong with this resume. The note is how the next one gets better.")
    row = _lock_row(conn, job_id, "awaiting_approval")
    if row is None:
        raise ActionError("This job is no longer waiting for approval. The page was out of date.")
    if decision == "approve":
        if not _resume_ok(row["resume_pdf"]):
            raise ActionError("There's no resume PDF in data/resumes for this job, so it can't be "
                              "approved. Reject it with a note so it gets re-tailored.")
        pipeline.transition(conn, job_id, "ready", None,
                            approval="approved", approval_note=note or None)
        pipeline.log_event(conn, job_id, "approved", "on web" + (f": {note}" if note else ""))
    else:
        pipeline.transition(conn, job_id, "tailor_failed", f"rejected at approval: {note[:200]}",
                            approval="rejected", approval_note=note)
        pipeline.log_event(conn, job_id, "rejected", f"on web: {note}")
    return decision


def _resume_ok(raw) -> bool:
    url = data.file_url(raw)
    return bool(url and url.startswith("/files/resumes/") and url.endswith(".pdf")
                and Path(raw).expanduser().resolve().is_file())


def answer_and_requeue(conn, job_id: int, raw_answer) -> str:
    """Save the answer to the question named in the row's reason (never a
    label sent by the browser), then move needs_review -> ready."""
    row = _lock_row(conn, job_id, "needs_review")
    if row is None:
        raise ActionError("This job isn't waiting on an answer any more.")
    kind, label = data.classify_reason(row["reason"])
    if kind != "question":
        raise ActionError("This job isn't waiting on a screener question.")
    if forbidden_label(label):
        raise ActionError("Work authorization, sponsorship, citizenship and clearance answers "
                          "can't be set from the website. Edit config/profile.yaml by hand.")
    if pipeline.job_has_submit_click(conn, job_id):
        raise ActionError("A submit may already have gone through for this job, so it won't be "
                          "re-queued. Check Gmail, then record the result from the CLI.")
    try:
        add_custom_answer(label, raw_answer)
    except ProfileError as e:
        raise ActionError(str(e)) from e
    pipeline.transition(conn, job_id, "ready", None)
    pipeline.log_event(conn, job_id, "answered", f"on web: {label}")
    return label


def stop() -> bool:
    """Create the STOP file. Returns False if it already existed. Clearing it
    is deliberately CLI-only."""
    path = paths.KILL_SWITCH
    try:
        with open(path, "x", encoding="utf-8") as f:
            f.write(f"set from the website at {dt.datetime.now().isoformat(timespec='seconds')}\n")
    except FileExistsError:
        return False
    return True
