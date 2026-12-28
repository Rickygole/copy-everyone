"""SQLite state: jobs, applications, and dedup helpers.

Schema
------
jobs           one row per sourced posting, deduped by content hash
applications   one row per apply attempt (status, dry_run flag, artifacts)

Dedup key: sha256 of normalized (company | title), where normalization
case-folds and collapses all whitespace. The URL is deliberately excluded so a
role reposted under a new req id / URL, or with trivial title whitespace, still
dedupes. Re-running the pipeline therefore skips postings already seen, and
applications are keyed to a job so a job is applied to at most once.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

from . import paths

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    dedup_hash    TEXT UNIQUE NOT NULL,
    source        TEXT NOT NULL,          -- greenhouse | lever | ashby | ...
    company       TEXT NOT NULL,
    company_token TEXT,
    title         TEXT NOT NULL,
    location      TEXT,
    remote        INTEGER DEFAULT 0,      -- 1 if remote-friendly
    url           TEXT,
    apply_url     TEXT,
    department    TEXT,
    description   TEXT,                   -- plain-ish text of the JD
    external_id   TEXT,                   -- ATS-native posting id
    raw_json      TEXT,                   -- original normalized record (json)
    score         REAL,                   -- 0..100 after match.py, NULL if unscored
    score_reason  TEXT,
    status        TEXT NOT NULL DEFAULT 'sourced',
                  -- sourced -> scored -> filtered_out | eligible -> applied | failed
    first_seen    REAL NOT NULL,
    last_seen     REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_jobs_status  ON jobs(status);
CREATE INDEX IF NOT EXISTS idx_jobs_company ON jobs(company);

CREATE TABLE IF NOT EXISTS applications (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id        INTEGER NOT NULL REFERENCES jobs(id),
    dry_run       INTEGER NOT NULL DEFAULT 1,
    status        TEXT NOT NULL,          -- prepared | filled | submitted | failed | needs_human
    resume_path   TEXT,
    cover_path    TEXT,
    answers_json  TEXT,                   -- screener Q/A used
    filled_fields_json TEXT,              -- every other field the driver filled (label -> value)
    note          TEXT,
    outcome       TEXT,                   -- pipeline outcome label (see orchestrate.OUTCOMES)
    screenshot    TEXT,                   -- path to a captured screenshot, if any
    created_at    REAL NOT NULL,
    applied_date  TEXT,                   -- YYYY-MM-DD (local) for daily caps/digest
    verified            INTEGER DEFAULT 0, -- 1 once a confirmation email was matched
    verify_note         TEXT,              -- human-readable verification note (msgid/conf/subject)
    confirmation_msgid  TEXT,              -- Message-ID of the matched confirmation email
    hard_block          TEXT,              -- 'captcha' | 'login_wall' if classify.py flagged one
    attempts            INTEGER DEFAULT 1, -- total apply attempts (retries included) for this row
    -- 1 iff this row was created via mark_submit_clicked and later resolved by
    -- finalize_application (i.e. a real LIVE submit button was CLICKED for
    -- this attempt, whatever the final status). See already_applied's
    -- docstring: combined with status == 'needs_human' this is the
    -- cross-run double-submit guard for "submit clicked, no confirmation
    -- signal" -- an ambiguous outcome that must NOT be silently re-clicked
    -- on a later run. 0/NULL for every row inserted directly via
    -- record_application (never wrote a write-ahead marker).
    resolved_from_marker INTEGER DEFAULT 0,
    -- Pre-submit abstention gate (Phase 1: shadow mode -- see
    -- apply/abstention.py and apply/_driver.py's drive_form). NULL for every
    -- row the gate never reached (dry-run / pre-live-gate outcomes).
    abstain_score          REAL,           -- risk score in [0,1], NULL if the gate errored
    abstain_features_json  TEXT,           -- json.dumps(features) used to compute the score
    abstain_would_block    INTEGER,        -- 1/0: would the enforce branch have blocked this?
    abstain_mode           TEXT,           -- 'shadow' | 'enforce' at the time of this apply
    abstain_ats            TEXT,           -- ATS name, for later per-ATS conformal calibration
    -- Weak PROXY label Y for the abstention gate's future conformal
    -- calibration (X = abstain_features_json above). NULL until derived (see
    -- orchestrate._apply_with_retries callers / mark_verified) or set. 'accepted'
    -- means the ATS ACCEPTED the submit (a confirmation email was matched) --
    -- NOT that the answer content was correct; true content-correctness needs
    -- a human's manual judgment (see the `careerops abstain-label` CLI, which
    -- OVERWRITES this with a human-verified 'accepted'/'bad_fill').
    -- 'bad_fill' means the driver itself gave up (needs_human) or the attempt
    -- failed. A live 'submitted' row with no confirmation (yet) stays NULL --
    -- held-out, not silently labeled either way. See db.derive_abstain_label.
    abstain_label           TEXT
);

CREATE INDEX IF NOT EXISTS idx_app_job  ON applications(job_id);
CREATE INDEX IF NOT EXISTS idx_app_date ON applications(applied_date);
"""
# NOTE: idx_app_abstain_ats is created in _migrate (below), NOT here. On a
# brand-new DB the table above already has the column, but on an EXISTING
# (pre-Phase-1) DB this executescript() runs BEFORE _migrate's ALTER TABLE
# adds abstain_ats -- an index statement here would fail with "no such
# column" on that migration path.


_WS_RE = re.compile(r"\s+")


def _norm_text(s: str | None) -> str:
    """Case-fold + collapse ALL whitespace runs (incl. tabs, newlines, NBSP) to
    a single space, then strip. So 'Senior  ML  Engineer ' and 'Senior ML
    Engineer' (and a trailing-space variant) normalize identically."""
    if not s:
        return ""
    # NBSP and other unicode spaces -> normal space before collapsing.
    s = s.replace(" ", " ").replace("​", "")
    s = _WS_RE.sub(" ", s).strip()
    return s.casefold()


def dedup_hash(company: str, title: str, url: str = "") -> str:  # noqa: ARG001
    """Dedup key = normalized (company, title).

    The URL is intentionally NOT part of the key: the same role is frequently
    reposted under a new ATS req id (a different URL) or with trivial title
    whitespace, and this is an auto-apply tool whose invariant is "apply to a
    given role at a given company at most once". Keying on company+title collapses
    those trivial duplicates (e.g. 'Senior ML Engineer' vs 'Senior ML Engineer '
    with different Greenhouse job ids). The `url` arg is retained for backward
    compatibility with existing callers.
    """
    key = f"{_norm_text(company)}|{_norm_text(title)}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _canonical_url(url: str) -> str:
    """Normalize a URL (scheme/www/query/fragment/trailing-slash) for comparison.

    Retained as a utility (used by dashboards/exports and available to callers);
    no longer part of the dedup key. See dedup_hash for why."""
    if not url:
        return ""
    u = _WS_RE.sub("", url).lower()
    # Normalize scheme + host so http/https and www/non-www variants dedupe.
    for scheme in ("https://", "http://", "//"):
        if u.startswith(scheme):
            u = u[len(scheme):]
            break
    if u.startswith("www."):
        u = u[4:]
    # Drop query/fragment and trailing slash for stable dedup.
    for sep in ("?", "#"):
        if sep in u:
            u = u.split(sep, 1)[0]
    return u.rstrip("/")


# How long (ms) a connection will wait for another connection's write lock to
# clear before raising "database is locked". A live batch run legitimately has
# MULTIPLE short-lived connections in flight at once (the orchestrator's own
# per-job connection plus the apply driver's separate write-ahead-marker
# connection -- see apply/_driver.py:_mark_submit_clicked), so a connection
# that finds the DB momentarily busy should retry for a bit rather than fail
# immediately. This is a defense-in-depth belt: the primary fix is that no
# caller holds a write transaction open across another connection's write
# (see orchestrate.py's per-job connection scoping).
_BUSY_TIMEOUT_MS = 30000  # long tailor/outreach runs share the DB overnight


@contextmanager
def connect(db_path=None) -> Iterator[sqlite3.Connection]:
    paths.ensure_dirs()
    target = Path(db_path or paths.DB_PATH)
    if os.environ.get("PYTEST_CURRENT_TEST") and target.resolve() == (paths.ROOT / "data" / "career.db").resolve():
        raise RuntimeError("refusing to open the REAL data/career.db under pytest (isolation bypassed)")
    conn = sqlite3.connect(str(target))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MS}")
    # WAL (instead of the default rollback-journal/"delete" mode) lets one
    # connection's write proceed concurrently with another connection's read
    # instead of the two blocking each other until busy_timeout elapses (or
    # erroring "database is locked" if it does) -- this matters here because a
    # live batch run legitimately has multiple short-lived connections in
    # flight at once (the orchestrator's own per-job connection, the apply
    # driver's separate write-ahead-marker connection, and a concurrent digest
    # read -- see _BUSY_TIMEOUT_MS above). journal_mode is a per-DATABASE-FILE
    # (not per-connection) setting persisted in the file itself, so this is
    # idempotent: harmless to re-set on every connect() once it's already WAL.
    conn.execute("PRAGMA journal_mode = WAL")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def _table_columns(conn, table: str) -> set[str]:
    return {r["name"] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}


def _migrate(conn) -> None:
    """Add columns introduced after the original schema (idempotent)."""
    if not conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='applications'"
    ).fetchone():
        return
    cols = _table_columns(conn, "applications")
    for col in ("outcome", "screenshot", "verify_note", "confirmation_msgid", "hard_block",
                "filled_fields_json", "abstain_features_json", "abstain_mode", "abstain_ats",
                "abstain_label"):
        if col not in cols:
            conn.execute(f"ALTER TABLE applications ADD COLUMN {col} TEXT")
    if "verified" not in cols:
        conn.execute("ALTER TABLE applications ADD COLUMN verified INTEGER DEFAULT 0")
    if "attempts" not in cols:
        conn.execute("ALTER TABLE applications ADD COLUMN attempts INTEGER DEFAULT 1")
    if "abstain_score" not in cols:
        conn.execute("ALTER TABLE applications ADD COLUMN abstain_score REAL")
    if "abstain_would_block" not in cols:
        conn.execute("ALTER TABLE applications ADD COLUMN abstain_would_block INTEGER")
    if "resolved_from_marker" not in cols:
        conn.execute(
            "ALTER TABLE applications ADD COLUMN resolved_from_marker INTEGER DEFAULT 0"
        )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_app_abstain_ats ON applications(abstain_ats)")
    conn.executescript(V2_SCHEMA)
    # claude_calls is created by V2_SCHEMA, so its added columns must come AFTER it
    # (on a fresh DB the table does not exist before this point).
    ccols = _table_columns(conn, "claude_calls")
    for col, typ in (("cost_usd", "REAL"), ("cache_read", "INTEGER"),
                     ("cache_write", "INTEGER"), ("model", "TEXT")):
        if col not in ccols:
            conn.execute(f"ALTER TABLE claude_calls ADD COLUMN {col} {typ}")
    # Recruiter outreach send queue lives in the existing `outreach` table
    # (person/role/message = recipient name/title/body); see outreach_queue.py.
    ocols = _table_columns(conn, "outreach")
    for col, typ in (("kind", "TEXT"), ("subject", "TEXT"), ("company_norm", "TEXT"),
                     ("send_after", "TEXT"), ("sent_at", "TEXT"), ("drafted_at", "TEXT"), ("approved_at", "TEXT"),
                     ("message_id", "TEXT"), ("attachment_path", "TEXT"),
                     ("parent_id", "INTEGER"), ("email_source", "TEXT"),
                     ("evidence", "TEXT"), ("error", "TEXT")):
        if col not in ocols:
            try:
                conn.execute(f"ALTER TABLE outreach ADD COLUMN {col} {typ}")
            except sqlite3.OperationalError as e:
                if "duplicate column name" not in str(e):
                    raise
    # kind is NULL for legacy draft rows (NULLs never collide); queue rows are
    # 'initial' | 'followup'. One row per (address, kind): overlapping prepare
    # runs cannot double-queue the same recipient.
    _outreach_indexes(conn)
    # Local (free) prefilter state: rank score + cached extraction (see prescreen.py).
    pcols = _table_columns(conn, "pipeline")
    for col, typ in (("local_score", "REAL"), ("local_json", "TEXT")):
        if col not in pcols:
            try:
                conn.execute(f"ALTER TABLE pipeline ADD COLUMN {col} {typ}")
            except sqlite3.OperationalError as e:   # a concurrent first run added it
                if "duplicate column name" not in str(e):
                    raise


def _outreach_indexes(conn) -> None:
    """Unique indexes on the outreach queue. Existing data never makes a migration fail:
    rows that would collide are parked (kind 'initial_dup' / 'followup_dup', oldest kept)
    and an index that still cannot be built is logged and skipped."""
    # Already built: no writes at all. init_db runs on every Claude call, and these
    # UPDATEs took the write lock each time ("database is locked" killed the
    # 2026-12-19 overnight outreach-prepare runs while sourcing held the DB).
    have = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='index' AND name IN "
        "('uq_outreach_email_kind','uq_outreach_job_initial','idx_outreach_status')")}
    if len(have) == 3:
        return
    for kind in ("initial", "followup"):
        conn.execute(
            f"UPDATE outreach SET kind = '{kind}_dup' WHERE kind = '{kind}' AND email IS NOT NULL "
            "AND id NOT IN (SELECT MIN(id) FROM outreach WHERE kind = ? GROUP BY lower(email))", (kind,))
    conn.execute(
        "UPDATE outreach SET kind = 'initial_dup' WHERE kind = 'initial' AND id NOT IN "
        "(SELECT MIN(id) FROM outreach WHERE kind = 'initial' GROUP BY job_id)")
    for sql in ("CREATE UNIQUE INDEX IF NOT EXISTS uq_outreach_email_kind ON outreach(lower(email), kind)",
                "CREATE UNIQUE INDEX IF NOT EXISTS uq_outreach_job_initial "
                "ON outreach(job_id) WHERE kind = 'initial'",
                "CREATE INDEX IF NOT EXISTS idx_outreach_status ON outreach(status, send_after)"):
        try:
            conn.execute(sql)
        except sqlite3.DatabaseError as e:      # never let a migration kill the pipeline
            import logging
            logging.getLogger("careerops.db").error("outreach index skipped (%s): %s", sql[:60], e)


# ---------------------------------------------------------------------------
# v2 pipeline tables (see docs/V2_CONTRACT.md). Additive only: the legacy
# jobs/applications tables keep working; v2 stages live in `pipeline`.
# ---------------------------------------------------------------------------
V2_SCHEMA = """
CREATE TABLE IF NOT EXISTS pipeline (
    job_id          INTEGER PRIMARY KEY REFERENCES jobs(id),
    stage           TEXT NOT NULL,
    reason          TEXT,
    company_norm    TEXT,
    prefilter_score REAL,
    fit_score       REAL,
    fit_json        TEXT,
    years_asked     INTEGER,
    ai_ban          INTEGER DEFAULT 0,
    tailor_json     TEXT,
    resume_pdf      TEXT,
    cover_pdf       TEXT,
    screen_score    REAL,
    approval        TEXT,
    approval_note   TEXT,
    route           TEXT,
    claimed_by      TEXT,
    claimed_at      TEXT,
    local_score     REAL,
    local_json      TEXT,
    created_at      TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at      TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_pipeline_stage ON pipeline(stage);
CREATE INDEX IF NOT EXISTS idx_pipeline_company ON pipeline(company_norm);

CREATE TABLE IF NOT EXISTS events (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id  INTEGER,
    ts      TEXT NOT NULL DEFAULT (datetime('now')),
    kind    TEXT NOT NULL,
    detail  TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_job ON events(job_id);

CREATE TABLE IF NOT EXISTS outcomes (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    msg_id       TEXT UNIQUE NOT NULL,
    job_id       INTEGER,
    company_norm TEXT,
    received_at  TEXT,
    sender       TEXT,
    subject      TEXT,
    label        TEXT NOT NULL,
    confidence   REAL,
    method       TEXT
);
CREATE INDEX IF NOT EXISTS idx_outcomes_job ON outcomes(job_id);

CREATE TABLE IF NOT EXISTS outcome_attempts (
    msg_id   TEXT PRIMARY KEY,
    attempts INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS claude_calls (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    ts       TEXT NOT NULL DEFAULT (datetime('now')),
    purpose  TEXT NOT NULL,
    job_id   INTEGER,
    ok       INTEGER,
    seconds  REAL
);

CREATE TABLE IF NOT EXISTS outreach (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id      INTEGER NOT NULL,
    person      TEXT,
    role        TEXT,
    source_url  TEXT,
    email       TEXT,
    message     TEXT,
    draft_id    TEXT,
    status      TEXT DEFAULT 'drafted',
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Permanent suppression list for recruiter outreach (outreach_queue.py): never
-- email these again; survives retention pruning. email = '' with reason
-- 'pattern_bad' blocks inferred addresses at that domain.
CREATE TABLE IF NOT EXISTS outreach_suppress (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    email   TEXT NOT NULL DEFAULT '',
    domain  TEXT NOT NULL DEFAULT '',
    reason  TEXT NOT NULL,
    at      TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_os_email ON outreach_suppress(email);
CREATE INDEX IF NOT EXISTS idx_os_domain ON outreach_suppress(domain);
"""

# v2 stages, in pipeline order. Owned by docs/V2_CONTRACT.md.
V2_STAGES = (
    "found",            # sourced, not yet scored
    "low_fit",          # dropped by prefilter or Claude fit (reason says why)
    "flagged",          # hard gate (clearance/citizenship/AI ban/already applied)
    "fit_scored",       # passed fit, waiting to tailor
    "tailoring",        # claimed by tailor-batch
    "tailor_failed",    # gates failed after retries -> needs_review view
    "awaiting_approval",# first-20 calibration
    "ready",            # resume approved/auto-approved; route decided
    "applying",         # claimed by a submitter (python or chrome)
    "submitted",
    "needs_review",     # a human step is required (reason says which)
    "failed",
    "skipped",
)


_INIT_DONE: set = set()


def init_db(db_path=None) -> None:
    key = str(Path(db_path or paths.DB_PATH).resolve())
    if key in _INIT_DONE and not os.environ.get("PYTEST_CURRENT_TEST"):
        return   # once per process: repeat calls only contend for the write lock
    with connect(db_path) as conn:
        conn.executescript(SCHEMA)
        _migrate(conn)
    _INIT_DONE.add(key)


def maintain(db_path=None) -> int:
    """Run schema migration + dedup backfill once. Call at pipeline entry points
    (do_source / run_pipeline), not on every init_db. Returns rows merged."""
    init_db(db_path)
    with connect(db_path) as conn:
        return backfill_dedup(conn)


def backfill_dedup(conn) -> int:
    """Recompute dedup hashes with the current normalization and merge any jobs
    that now collide (e.g. a trailing-space / double-space duplicate created
    before the normalization was tightened).

    The lowest-id row is kept; applications on dup rows are repointed to it and
    the dup job rows deleted. Returns the number of duplicate rows merged away.
    """
    rows = conn.execute("SELECT id, company, title, url, dedup_hash FROM jobs").fetchall()
    # canonical hash -> keeper id
    keeper: dict[str, int] = {}
    merged = 0
    for r in sorted(rows, key=lambda x: x["id"]):
        h = dedup_hash(r["company"] or "", r["title"] or "", r["url"] or "")
        if h in keeper:
            keep_id = keeper[h]
            dup_id = r["id"]
            conn.execute("UPDATE applications SET job_id = ? WHERE job_id = ?",
                         (keep_id, dup_id))
            conn.execute("DELETE FROM jobs WHERE id = ?", (dup_id,))
            merged += 1
        else:
            keeper[h] = r["id"]
            # Repair a stale stored hash so future upserts match. Guarded: a
            # legacy hash on an as-yet-unprocessed row could theoretically clash.
            if r["dedup_hash"] != h:
                try:
                    conn.execute("UPDATE jobs SET dedup_hash = ? WHERE id = ?", (h, r["id"]))
                except sqlite3.IntegrityError:
                    pass
    return merged


def upsert_job(conn: sqlite3.Connection, job: dict[str, Any]) -> tuple[int, bool]:
    """Insert a normalized job or update last_seen if already present.

    Returns (job_id, is_new).
    """
    h = job.get("dedup_hash") or dedup_hash(
        job.get("company", ""), job.get("title", ""), job.get("url", "")
    )
    now = time.time()
    row = conn.execute("SELECT id FROM jobs WHERE dedup_hash = ?", (h,)).fetchone()
    if not row and (job.get("url") or "").strip():
        # Same posting URL = same job even if the company name was corrected
        # later (Sunset -> Replay 2026-12-19 came back as a "new" job).
        row = conn.execute("SELECT id FROM jobs WHERE url = ? ORDER BY id LIMIT 1",
                           (job["url"].strip(),)).fetchone()
    if row:
        conn.execute("UPDATE jobs SET last_seen = ? WHERE id = ?", (now, row["id"]))
        return row["id"], False

    cur = conn.execute(
        """
        INSERT INTO jobs (dedup_hash, source, company, company_token, title, location,
            remote, url, apply_url, department, description, external_id, raw_json,
            status, first_seen, last_seen)
        VALUES (:dedup_hash, :source, :company, :company_token, :title, :location,
            :remote, :url, :apply_url, :department, :description, :external_id, :raw_json,
            'sourced', :first_seen, :last_seen)
        """,
        {
            "dedup_hash": h,
            "source": job.get("source", ""),
            "company": job.get("company", ""),
            "company_token": job.get("company_token"),
            "title": job.get("title", ""),
            "location": job.get("location"),
            "remote": 1 if job.get("remote") else 0,
            "url": job.get("url"),
            "apply_url": job.get("apply_url"),
            "department": job.get("department"),
            "description": job.get("description"),
            "external_id": job.get("external_id"),
            "raw_json": job.get("raw_json"),
            "first_seen": now,
            "last_seen": now,
        },
    )
    return int(cur.lastrowid), True


def set_score(conn, job_id: int, score: float, reason: str, status: str) -> None:
    conn.execute(
        "UPDATE jobs SET score = ?, score_reason = ?, status = ? WHERE id = ?",
        (score, reason, status, job_id),
    )


def set_status(conn, job_id: int, status: str) -> None:
    conn.execute("UPDATE jobs SET status = ? WHERE id = ?", (status, job_id))


def jobs_by_status(conn, status: str) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM jobs WHERE status = ? ORDER BY score DESC NULLS LAST, id", (status,)
    ).fetchall()


def get_job(conn, job_id: int) -> Optional[sqlite3.Row]:
    return conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()


def record_application(conn, app: dict[str, Any]) -> int:
    cur = conn.execute(
        """
        INSERT INTO applications (job_id, dry_run, status, resume_path, cover_path,
            answers_json, filled_fields_json, note, outcome, screenshot, created_at,
            applied_date, hard_block, attempts, abstain_score, abstain_features_json,
            abstain_would_block, abstain_mode, abstain_ats, abstain_label)
        VALUES (:job_id, :dry_run, :status, :resume_path, :cover_path,
            :answers_json, :filled_fields_json, :note, :outcome, :screenshot, :created_at,
            :applied_date, :hard_block, :attempts, :abstain_score, :abstain_features_json,
            :abstain_would_block, :abstain_mode, :abstain_ats, :abstain_label)
        """,
        {
            "job_id": app["job_id"],
            "dry_run": 1 if app.get("dry_run", True) else 0,
            "status": app.get("status", "prepared"),
            "resume_path": app.get("resume_path"),
            "cover_path": app.get("cover_path"),
            "answers_json": app.get("answers_json"),
            "filled_fields_json": app.get("filled_fields_json"),
            "note": app.get("note"),
            "outcome": app.get("outcome"),
            "screenshot": app.get("screenshot"),
            "created_at": time.time(),
            "applied_date": app.get("applied_date"),
            "hard_block": app.get("hard_block"),
            "attempts": app.get("attempts", 1),
            "abstain_score": app.get("abstain_score"),
            "abstain_features_json": app.get("abstain_features_json"),
            "abstain_would_block": app.get("abstain_would_block"),
            "abstain_mode": app.get("abstain_mode"),
            "abstain_ats": app.get("abstain_ats"),
            "abstain_label": app.get("abstain_label"),
        },
    )
    return int(cur.lastrowid)


def already_applied(conn, job_id: int, include_dry_run: bool = False) -> bool:
    """True if a real (submitted) application exists for this job, OR a live
    submit was CLICKED but never resolved to a final outcome (an open
    write-ahead marker -- see :func:`mark_submit_clicked`), OR a live submit
    was CLICKED and resolved (via :func:`finalize_application`) to
    ``needs_human`` with no confirmation ever received.

    The open-marker check is the double-submit guard: if a prior run crashed
    between clicking submit and recording the final result, we cannot be sure
    the ATS did not actually receive it, so we refuse to click submit again
    until a human resolves (or ``finalize_application`` resolves) the marker.

    The ``resolved_from_marker AND status == 'needs_human'`` check is the
    CROSS-RUN counterpart of the same guard: a resolved marker whose final
    status is ``needs_human`` means the submit button really was clicked but
    the site never confirmed it -- an ATS may have accepted it anyway, so this
    is exactly as ambiguous as an open marker and must keep blocking a later
    run's re-apply (previously it did not: once finalized to ANY non-open
    status the job silently became re-eligible, so a later run could click
    submit a second time on an application that may have already gone
    through). A marker resolved to ``failed`` is deliberately NOT included
    here -- ``failed`` means the driver itself determined nothing was
    actually submitted (e.g. a validation error caught right after the
    click), which is unambiguous and safe to retry; see
    ``test_mark_submit_clicked_blocks_reapply_until_finalized``. A
    ``needs_human`` row with NO marker at all (the pre-submit gate blocked it
    before ever clicking) is also NOT included -- nothing was clicked, so
    there is nothing ambiguous to guard against; it stays freely re-runnable.

    By default dry-run rows do NOT count as applied, so dry-runs are repeatable.
    """
    if include_dry_run:
        row = conn.execute(
            "SELECT 1 FROM applications WHERE job_id = ? LIMIT 1", (job_id,)
        ).fetchone()
    else:
        row = conn.execute(
            "SELECT 1 FROM applications WHERE job_id = ? AND dry_run = 0 "
            "AND (status IN ('submitted', 'submit_clicked') "
            "OR (status = 'needs_human' AND resolved_from_marker = 1)) LIMIT 1",
            (job_id,),
        ).fetchone()
    return row is not None


def submit_clicked_marker_id(conn, job_id: int) -> Optional[int]:
    """Return the id of an OPEN (unresolved) write-ahead ``submit_clicked``
    marker row for ``job_id``, or ``None`` if there isn't one.

    Mirrors the exact status check :func:`already_applied` uses to detect an
    unresolved marker (see :func:`mark_submit_clicked`) -- deliberately NOT
    scoped by ``applied_date``, same as ``already_applied``, since an open
    marker blocks re-applying regardless of which day it was written on --
    but returns the row's id itself (instead of a bool) so a caller (the
    timeout double-submit guard in ``orchestrate._apply_with_retries``) can
    finalize THAT exact row via :func:`finalize_application` rather than
    leaving it orphaned or inserting a second row for the same attempt. If
    more than one open marker somehow exists for the same job, the most
    recently written one is returned.
    """
    row = conn.execute(
        "SELECT id FROM applications WHERE job_id = ? AND status = 'submit_clicked' "
        "ORDER BY created_at DESC LIMIT 1",
        (job_id,),
    ).fetchone()
    return int(row["id"]) if row else None


def has_submit_clicked_marker(conn, job_id: int) -> bool:
    """True if ``job_id`` has an OPEN (unresolved) write-ahead
    ``submit_clicked`` marker row. See :func:`submit_clicked_marker_id`."""
    return submit_clicked_marker_id(conn, job_id) is not None


def mark_submit_clicked(conn, job_id: int) -> int:
    """Write-ahead marker: record that a LIVE submit button was just clicked for
    ``job_id``, BEFORE the real outcome is known.

    Called by the apply driver immediately before ``btn.click()``. Returns the
    new application row's id; the caller finalizes it later via
    :func:`finalize_application` once the true outcome (submitted / failed /
    needs_human) is known. Until finalized, this row's ``status ==
    'submit_clicked'`` makes :func:`already_applied` refuse to re-submit the
    job -- the core anti-double-submit invariant for a crash mid-flight.
    """
    today = _dt.date.today().isoformat()
    cur = conn.execute(
        """
        INSERT INTO applications (job_id, dry_run, status, outcome, note,
            created_at, applied_date)
        VALUES (?, 0, 'submit_clicked', 'submit_clicked',
            'write-ahead: submit button clicked, outcome not yet recorded', ?, ?)
        """,
        (job_id, time.time(), today),
    )
    return int(cur.lastrowid)


def finalize_application(conn, app_id: int, fields: dict[str, Any]) -> None:
    """Resolve a write-ahead ``submit_clicked`` marker row (see
    :func:`mark_submit_clicked`) into its FINAL outcome, in place.

    Used instead of :func:`record_application` when the driver already wrote a
    marker row for this attempt, so the apply produces exactly ONE application
    row (never a stray extra 'submit_clicked' row left counting against caps /
    dedup once the true outcome is known).

    Always stamps ``resolved_from_marker = 1`` -- unconditionally, regardless
    of what ``fields`` contains -- since this function is ONLY ever called on
    a row that started life as a :func:`mark_submit_clicked` write-ahead
    marker (a real submit click actually happened for this row). See
    :func:`already_applied` for why that flag matters cross-run.
    """
    cols = ("status", "note", "outcome", "screenshot", "resume_path",
            "cover_path", "answers_json", "filled_fields_json", "applied_date",
            "hard_block", "attempts", "abstain_score", "abstain_features_json",
            "abstain_would_block", "abstain_mode", "abstain_ats", "abstain_label")
    sets = [c for c in cols if c in fields]
    assignments = [f"{c} = ?" for c in sets] + ["resolved_from_marker = 1"]
    values = [fields[c] for c in sets] + [app_id]
    conn.execute(
        f"UPDATE applications SET {', '.join(assignments)} WHERE id = ?", values
    )


def count_applied_on(conn, date_str: str, dry_run: Optional[bool] = None) -> int:
    q = "SELECT COUNT(*) AS n FROM applications WHERE applied_date = ?"
    params: list[Any] = [date_str]
    if dry_run is not None:
        q += " AND dry_run = ?"
        params.append(1 if dry_run else 0)
    return conn.execute(q, params).fetchone()["n"]


def count_applied_company_on(conn, company: str, date_str: str,
                             dry_run: Optional[bool] = None) -> int:
    """Applications recorded for ``company`` on ``date_str``.

    ``dry_run`` mirrors :func:`count_applied_on`: pass ``True``/``False`` to
    count only dry-run or only live rows (so dry-runs never consume the live
    per-company cap budget), or leave it ``None`` to count both (back-compat).

    When ``dry_run`` is ``False`` (the LIVE per-company cap check --
    :func:`careerops.guardrails.company_room`), only rows with status
    ``'submitted'`` or the open write-ahead marker ``'submit_clicked'`` count
    toward the cap -- a ``failed``/``needs_human`` attempt never actually
    reached the ATS, so it must not consume budget that should be available
    for a genuine first submit. Without this filter, 2 failed/needs_human
    attempts to a company (e.g. a flaky form) would silently block a
    legitimate first real submit for the rest of the day (a proven bug).
    The ``dry_run=True``/``None`` counts are unaffected -- a dry-run's cap has
    always counted every dry-run status (there is no real submit to be
    ambiguous about), and ``None`` stays back-compat (counts everything).
    """
    q = """
        SELECT COUNT(*) AS n FROM applications a
        JOIN jobs j ON j.id = a.job_id
        WHERE a.applied_date = ? AND j.company = ?
        """
    params: list[Any] = [date_str, company]
    if dry_run is not None:
        q += " AND a.dry_run = ?"
        params.append(1 if dry_run else 0)
        if not dry_run:
            q += " AND a.status IN ('submitted', 'submit_clicked')"
    return conn.execute(q, params).fetchone()["n"]


def count_applied_company_alltime(conn, company: str,
                                  dry_run: Optional[bool] = None) -> int:
    """ALL-TIME applications to ``company`` (no date filter).

    Same status/dry_run semantics as :func:`count_applied_company_on`, but
    counts across every date so the per-company cap means "N from this company
    EVER", not "N per calendar day". Without this, a multi-day run that crosses
    midnight silently resets the per-company budget and can exceed the owner's
    "only 2 from one company" rule (a real incident: a company crossing midnight
    received 4 live submits). Live (``dry_run=False``) counts only genuine
    ``'submitted'``/open-marker ``'submit_clicked'`` rows toward the cap, so a
    ``failed``/``needs_human`` attempt never consumes a real-submit slot.
    """
    q = """
        SELECT COUNT(*) AS n FROM applications a
        JOIN jobs j ON j.id = a.job_id
        WHERE j.company = ?
        """
    params: list[Any] = [company]
    if dry_run is not None:
        q += " AND a.dry_run = ?"
        params.append(1 if dry_run else 0)
        if not dry_run:
            q += " AND a.status IN ('submitted', 'submit_clicked')"
    return conn.execute(q, params).fetchone()["n"]


def applications_on(conn, date_str: str) -> list[sqlite3.Row]:
    return conn.execute(
        """
        SELECT a.*, j.company, j.title, j.url, j.location, j.score, j.source
        FROM applications a JOIN jobs j ON j.id = a.job_id
        WHERE a.applied_date = ?
        ORDER BY a.created_at
        """,
        (date_str,),
    ).fetchall()


def counts_by_status(conn) -> dict[str, int]:
    rows = conn.execute("SELECT status, COUNT(*) AS n FROM jobs GROUP BY status").fetchall()
    return {r["status"]: r["n"] for r in rows}


def get_application(conn, app_id: int) -> Optional[sqlite3.Row]:
    return conn.execute("SELECT * FROM applications WHERE id = ?", (app_id,)).fetchone()


def applications_needing_verification(
    conn, since_days: int = 14, today_str: str | None = None
) -> list[sqlite3.Row]:
    """LIVE, submitted, not-yet-verified applications applied within the last N days.

    Dry-run rows and non-'submitted' outcomes (failed / needs_human / dry-run
    fills) are excluded: only real submissions can be confirmed by email. Rows
    already flagged verified=1 are skipped so the pass is idempotent.

    ``since_days`` defaults to 14 (was 2): a confirmation email can take days
    to arrive or be matched, and a too-short window meant a submitted row that
    was not yet verified when it aged out of the window was NEVER re-checked
    again -- it stayed ``verified=0`` forever even once the pass was re-run.
    Widening the lookback keeps re-checking a genuinely unverified submission
    for a couple of weeks instead of abandoning it after 2 days.
    """
    today_str = today_str or _dt.date.today().isoformat()
    try:
        cutoff = (_dt.date.fromisoformat(today_str) - _dt.timedelta(days=since_days)).isoformat()
    except ValueError:
        cutoff = today_str
    return conn.execute(
        """
        SELECT a.*, j.company, j.title, j.url
        FROM applications a JOIN jobs j ON j.id = a.job_id
        WHERE a.dry_run = 0
          AND a.status = 'submitted'
          AND COALESCE(a.verified, 0) = 0
          AND a.applied_date IS NOT NULL
          AND a.applied_date >= ?
        ORDER BY a.created_at
        """,
        (cutoff,),
    ).fetchall()


def marker_resolved_needing_reclassification(
    conn, since_days: int = 14, today_str: str | None = None
) -> list[sqlite3.Row]:
    """LIVE application rows where a submit button was truly CLICKED
    (``resolved_from_marker = 1``) but the driver finalized the row to
    ``needs_human`` or ``failed`` -- and no confirmation email has matched it
    yet -- applied within the last ``since_days`` days.

    These are candidates for RECLASSIFICATION, not just verification (see
    :func:`applications_needing_verification` for the existing 'submitted'-row
    path, which this is a companion to): a real submit click can go through at
    the ATS even though the driver's on-page confirmation check missed the
    signal, and the confirmation email is the only after-the-fact proof. See
    ``orchestrate.verify_submissions``, which -- ONLY on a genuine,
    company-bound confirmation found to have arrived AFTER this row's own
    submit-click timestamp, and never reusing a Message-ID already consumed by
    another verified row -- flips such a row's status to ``submitted`` and
    ``verified = 1``.

    ``resolved_from_marker = 1`` is the hard gate: a ``needs_human`` row where
    the PRE-submit abstention/validation gate refused to even click submit
    (``resolved_from_marker`` 0/NULL) is never a candidate here -- nothing was
    clicked, so there is no ATS-side outcome a confirmation email could ever
    be evidence of. Mirrors :func:`already_applied`'s identical distinction.
    """
    today_str = today_str or _dt.date.today().isoformat()
    try:
        cutoff = (_dt.date.fromisoformat(today_str) - _dt.timedelta(days=since_days)).isoformat()
    except ValueError:
        cutoff = today_str
    return conn.execute(
        """
        SELECT a.*, j.company, j.title, j.url
        FROM applications a JOIN jobs j ON j.id = a.job_id
        WHERE a.dry_run = 0
          AND a.status IN ('needs_human', 'failed')
          AND a.resolved_from_marker = 1
          AND COALESCE(a.verified, 0) = 0
          AND a.applied_date IS NOT NULL
          AND a.applied_date >= ?
        ORDER BY a.created_at
        """,
        (cutoff,),
    ).fetchall()


def used_confirmation_msgids(conn) -> set[str]:
    """Every confirmation Message-ID already consumed by a POSITIVELY verified
    application row, across all history (not scoped to any lookback window).

    A confirmation email is bound to the COMPANY, not to any one job (e.g. a
    Greenhouse "Thank you for applying to <Company>" carries no job/req id),
    so the SAME message can never be allowed to verify a second application --
    this is the persisted half of that dedup guard (the in-run half is the
    ``consumed`` set built by the caller; see ``verify_code``'s identical
    same-company registry pattern). Used by
    ``orchestrate.verify_submissions``'s reclassification pass so a msgid that
    already verified one row (in this run OR a past one) is never re-applied
    to a different needs_human/failed row.
    """
    rows = conn.execute(
        "SELECT confirmation_msgid FROM applications "
        "WHERE COALESCE(verified, 0) = 1 AND confirmation_msgid IS NOT NULL "
        "AND confirmation_msgid != ''"
    ).fetchall()
    return {r["confirmation_msgid"] for r in rows}


def reclassify_verified_submission(
    conn, app_id: int, note: str | None = None, msgid: str | None = None
) -> None:
    """Flip a marker-resolved ``needs_human``/``failed`` row to ``submitted``
    on discovery of a genuine, attributable confirmation email (see
    :func:`marker_resolved_needing_reclassification`).

    Unlike :func:`mark_verified` (which only ever toggles ``verified`` /
    ``verify_note`` on a row that is ALREADY ``status = 'submitted'``), this
    is the one path allowed to change ``status`` itself -- callers must only
    ever invoke it on a row selected via
    :func:`marker_resolved_needing_reclassification` (i.e.
    ``resolved_from_marker = 1``: a real submit click truly happened). Also
    stamps ``abstain_label = 'accepted'``, same as a positive
    :func:`mark_verified` call -- the ATS DID accept this submission, evidenced
    by the confirmation email, regardless of what the driver itself concluded.
    """
    conn.execute(
        "UPDATE applications SET status = 'submitted', verified = 1, "
        "verify_note = ?, confirmation_msgid = ?, abstain_label = 'accepted' "
        "WHERE id = ?",
        (note, msgid, app_id),
    )


# Hard-blocks whose cause is NOT fill quality: a CAPTCHA/login wall or SMS-code
# requirement blocks a perfectly-good fill, and 'abstention' is the gate's own
# decision -- labeling any of these 'bad_fill' would poison (and, for
# 'abstention', make circular) the Phase-2 calibration Y. 'posting_closed' and
# 'url_unreachable' are EXTERNAL dead-ends (the posting was taken down / the
# host does not resolve) -- the fill never even ran, so they must not count as
# a bad fill either.
_NON_FILL_HARD_BLOCKS = frozenset({"captcha", "login_wall", "sms_verification",
                                   "abstention", "posting_closed",
                                   "url_unreachable"})


def derive_abstain_label(status: str, hard_block: str | None = None) -> str | None:
    """Weak PROXY label Y for the abstention gate's future per-ATS conformal
    calibration (X = the features already logged in abstain_features_json --
    see apply/abstention.py's module docstring).

    NOT a content-correctness judgment: 'bad_fill' only means the driver
    itself gave up (``needs_human``) or the ATS/attempt failed
    (``failed``) -- it says nothing about whether any individual answer was
    actually right or wrong. A ``submitted`` status returns ``None`` here
    deliberately: whether it becomes 'accepted' is decided later, once (if
    ever) a confirmation email is matched -- see :func:`mark_verified`, which
    stamps 'accepted' on a positive match and otherwise leaves it ``None``
    (held-out / pending), never guessing either way. Every other status
    (``filled``/``prepared``, i.e. dry-run or pre-live-gate outcomes) also
    returns ``None`` -- there is no real submit to have a Y for yet.
    """
    if status in ("needs_human", "failed"):
        # A block unrelated to fill quality (CAPTCHA / login wall / SMS code /
        # the abstention gate itself) is held-out (None), not 'bad_fill' -- the
        # fill was not the problem, so it must not become a false negative in Y.
        if hard_block in _NON_FILL_HARD_BLOCKS:
            return None
        return "bad_fill"
    return None


def mark_verified(
    conn,
    app_id: int,
    verified: bool = True,
    note: str | None = None,
    msgid: str | None = None,
) -> None:
    """Set (or clear) the verification state of a single application row.

    On a POSITIVE verification (``verified=True``) this also stamps
    ``abstain_label = 'accepted'`` (see :func:`derive_abstain_label` / the
    ``abstain_label`` column doc in ``SCHEMA``) -- 'accepted' means the ATS
    accepted the submission (a confirmation email was matched), NOT that the
    answer content was correct; a human can still override it via the
    ``careerops abstain-label`` CLI (:func:`set_abstain_label`) after actually
    reviewing what was submitted. ``verified=False`` leaves ``abstain_label``
    untouched (``NULL``) -- "submitted but unverified" stays held-out rather
    than being silently labeled either way.
    """
    if verified:
        conn.execute(
            "UPDATE applications SET verified = ?, verify_note = ?, "
            "confirmation_msgid = ?, abstain_label = 'accepted' WHERE id = ?",
            (1, note, msgid, app_id),
        )
    else:
        conn.execute(
            "UPDATE applications SET verified = ?, verify_note = ?, "
            "confirmation_msgid = ? WHERE id = ?",
            (0, note, msgid, app_id),
        )


def latest_application_for_job(conn, job_id: int) -> Optional[sqlite3.Row]:
    """Most recently created REAL (non-dry-run) application row for ``job_id``,
    or ``None`` if none exists yet. Used by the ``careerops abstain-label`` CLI
    to find the row a human wants to manually label (see
    :func:`set_abstain_label`). Dry-run rows are excluded so a manual label
    lands on the actual submitted attempt, never on a later dry-run re-test."""
    return conn.execute(
        "SELECT * FROM applications WHERE job_id = ? AND dry_run = 0 "
        "ORDER BY created_at DESC LIMIT 1",
        (job_id,),
    ).fetchone()


def set_abstain_label(conn, app_id: int, label: str) -> None:
    """Manual ground-truth override for ``abstain_label`` (see the
    ``careerops abstain-label`` CLI). Unlike the auto-derived proxy
    (:func:`derive_abstain_label` / :func:`mark_verified`'s 'accepted' stamp
    on a matched confirmation email), this is a human's actual judgment of
    the submitted content, so it always wins -- it simply overwrites whatever
    was there.
    """
    conn.execute("UPDATE applications SET abstain_label = ? WHERE id = ?", (label, app_id))


def abstain_calibration_rows(conn) -> list[dict[str, Any]]:
    """Every row usable as (X, Y) for the Phase-2 conformal calibration (see
    ``apply/conformal.py``'s ``calibrate()``): X = the parsed
    ``abstain_features_json`` blob, Y = ``abstain_label``, plus the ATS name
    for Mondrian stratification.

    Only rows with BOTH a features blob and a label are returned -- rows
    never reaching the gate (``abstain_features_json IS NULL``, e.g. dry-run
    or pre-live-gate outcomes) and rows still held-out
    (``abstain_label IS NULL``, e.g. a live 'submitted' row with no
    confirmation match yet) are excluded, same held-out-until-resolved
    semantics as :func:`derive_abstain_label`. A row whose
    ``abstain_features_json`` fails to parse as JSON (should not happen --
    it is always ``json.dumps`` of a plain dict -- but defensive since this
    reads arbitrary historical data) is silently skipped rather than raising,
    since it cannot contribute a usable X. No schema change: this is a pure
    read/reshape over existing columns.
    """
    rows = conn.execute(
        "SELECT abstain_features_json, abstain_label, abstain_ats FROM applications "
        "WHERE abstain_features_json IS NOT NULL AND abstain_label IS NOT NULL"
    ).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        try:
            features = json.loads(r["abstain_features_json"])
        except (TypeError, ValueError):
            continue
        if not isinstance(features, dict):
            continue
        ats = r["abstain_ats"] or features.get("ats") or "unknown"
        out.append({"features": features, "label": r["abstain_label"], "ats": str(ats)})
    return out


def find_reconcilable_markers(
    conn, stale_days: int = 1, purge_company: str | None = None
) -> list[sqlite3.Row]:
    """Application rows eligible for :func:`reconcile` removal.

    An OPEN write-ahead ``submit_clicked`` marker (see
    :func:`mark_submit_clicked`) is eligible when it is either:

      * **stale** -- older than ``stale_days`` day(s). A legitimate marker is
        finalized (via :func:`finalize_application`) within the same
        ``drive_form`` call, seconds after being written, so one still open
        after a full day is almost certainly an orphan: a crashed/killed run,
        or (the incident this exists for) a test that wrote directly against
        the real DB without isolating ``paths.DB_PATH``. A FRESH open marker
        (< ``stale_days`` old) is left alone even here -- it may be a
        currently in-flight live run, and touching it would defeat the
        anti-double-submit guard (:func:`already_applied`).
      * **for a named company** (``purge_company``, case-insensitive exact
        match) -- a targeted purge for a KNOWN-bad incident regardless of
        age, e.g. purging the bogus rows left against a real Anthropic job by
        an unisolated test run.

    A ``submit_clicked`` row always has a NULL ``resume_path`` until
    finalized, so the NULL/empty check is a defensive belt-and-suspenders
    guard: it ensures reconcile can never remove a row that -- however it got
    into this status -- already carries real submission artifacts.

    Never touches ``jobs`` rows or any application row that isn't an OPEN
    ``submit_clicked`` marker (submitted / failed / needs_human / dry-run
    rows are all left untouched, regardless of age or company).
    """
    cutoff = time.time() - max(0, stale_days) * 86400
    base = """
        SELECT a.*, j.company, j.title FROM applications a
        JOIN jobs j ON j.id = a.job_id
        WHERE a.status = 'submit_clicked'
          AND (a.resume_path IS NULL OR a.resume_path = '')
        """
    if purge_company:
        return conn.execute(
            base + " AND (a.created_at < ? OR lower(j.company) = lower(?)) ORDER BY a.id",
            (cutoff, purge_company),
        ).fetchall()
    return conn.execute(
        base + " AND a.created_at < ? ORDER BY a.id", (cutoff,)
    ).fetchall()


def reconcile(
    conn, stale_days: int = 1, purge_company: str | None = None
) -> dict[str, Any]:
    """Delete orphan/test-artifact ``submit_clicked`` application rows.

    See :func:`find_reconcilable_markers` for the exact selection criteria.
    Idempotent (running it again once nothing matches is a safe no-op) and
    conservative: only ever deletes rows from ``applications``, never
    ``jobs``, and never a row that has moved past the open
    ``submit_clicked`` marker state.

    Returns ``{"removed": n, "rows": [{"id", "job_id", "company", "title",
    "created_at", "applied_date"}, ...]}`` -- the caller (the CLI) prints this
    as the operator-facing summary.
    """
    rows = find_reconcilable_markers(conn, stale_days=stale_days,
                                     purge_company=purge_company)
    removed = []
    for r in rows:
        conn.execute("DELETE FROM applications WHERE id = ?", (r["id"],))
        removed.append({
            "id": r["id"], "job_id": r["job_id"], "company": r["company"],
            "title": r["title"], "created_at": r["created_at"],
            "applied_date": r["applied_date"],
        })
    return {"removed": len(removed), "rows": removed}


def insert_jobs(jobs: Iterable[dict[str, Any]], db_path=None) -> dict[str, int]:
    """Bulk upsert. Returns {'new': x, 'seen': y, 'total': z}."""
    init_db(db_path)
    new = seen = 0
    with connect(db_path) as conn:
        for job in jobs:
            _, is_new = upsert_job(conn, job)
            if is_new:
                new += 1
            else:
                seen += 1
    return {"new": new, "seen": seen, "total": new + seen}
