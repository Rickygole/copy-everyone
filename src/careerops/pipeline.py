"""v2 pipeline state machine: stage transitions, atomic claims, company dedup,
stale-claim recovery and the submit circuit breaker.

Everything here works on the ``pipeline`` / ``events`` tables from
``db.V2_SCHEMA`` (see docs/V2_CONTRACT.md) plus the legacy ``applications``
table, so a single set of rules decides "have we already applied to this
company?" for every submit path (Python Greenhouse run and Chrome applier).
"""

from __future__ import annotations

import re
import sqlite3
import unicodedata
from typing import Any, Optional

from . import config, db, paths, verify_email

# --------------------------------------------------------------------------- #
# Company normalisation
# --------------------------------------------------------------------------- #

# Trailing words that are corporate filler, not identity. Starts from
# verify_email's legal-suffix set (inc/llc/labs/ai/technologies/...) and adds
# the other fillers real company names carry.
_SUFFIX_WORDS = set(verify_email._LEGAL_SUFFIX_WORDS) | {
    "platforms", "group", "holdings", "systems", "software", "pbc", "gmbh",
    "plc", "lp", "llp", "technology",
}

_WORD_RE = re.compile(r"[a-z0-9]+")
_PAREN_RE = re.compile(r"\([^)]*\)")


def _words(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text or "")
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = _PAREN_RE.sub(" ", text.lower().replace("&", " and "))
    return _WORD_RE.findall(text)


def company_norm(name: str | None, ats_slug: str | None = None) -> str:
    """Canonical, comparison-only key for a company.

    "Scale AI" / "Scale" -> "scale"; "Google DeepMind" / "DeepMind" ->
    "deepmind"; "Meta Platforms" / "Meta" -> "meta". Uses
    ``verify_email``'s parent-brand logic (a leading Google/Meta/Amazon/
    Microsoft word is dropped only when what remains is distinctive, so
    "Google Cloud" stays distinct from any other "Cloud" company) plus
    trailing-suffix stripping. ``ats_slug`` (e.g. a Greenhouse board token)
    is the fallback when the name is empty. Never reduces a name to nothing.
    """
    words = _words(name or "")
    if not words:
        words = _words((ats_slug or "").replace("-", " ").replace("_", " "))
    if not words:
        return ""
    # Strip trailing filler (keep at least one word).
    while len(words) > 1 and words[-1] in _SUFFIX_WORDS:
        words.pop()
    # Strip a leading parent-brand word when the leftover is distinctive.
    if (len(words) >= 2 and words[0] in verify_email._PARENT_BRAND_PREFIX_WORDS
            and verify_email._leftover_is_distinctive(" ".join(words[1:]))):
        words = words[1:]
    return "".join(words)


# --------------------------------------------------------------------------- #
# Events + transitions
# --------------------------------------------------------------------------- #

_PIPELINE_FIELDS = {
    "prefilter_score", "fit_score", "fit_json", "years_asked", "ai_ban",
    "tailor_json", "resume_pdf", "cover_pdf", "screen_score", "approval",
    "approval_note", "route", "claimed_by", "claimed_at", "company_norm",
    "local_score", "local_json",
}
_CLAIM_STAGES = ("tailoring", "applying")
# from_stage -> claimed stage
_CLAIM_MAP = {"fit_scored": "tailoring", "ready": "applying"}


def log_event(conn, job_id: int | None, kind: str, detail: str | None = None) -> None:
    conn.execute("INSERT INTO events (job_id, kind, detail) VALUES (?, ?, ?)",
                 (job_id, kind, detail))


def get(conn, job_id: int) -> Optional[sqlite3.Row]:
    return conn.execute("SELECT * FROM pipeline WHERE job_id = ?", (job_id,)).fetchone()


def _job_company_norm(conn, job_id: int) -> str:
    j = conn.execute("SELECT company, company_token FROM jobs WHERE id = ?",
                     (job_id,)).fetchone()
    if j is None:
        return ""
    return company_norm(j["company"], j["company_token"])


def decide_route(conn, job_id: int) -> str:
    """Where a ``ready`` job gets submitted: Greenhouse jobs by the Python
    driver; other ATSes by the Chrome agent only when fit clears
    ``fit.chrome_min_fit`` (usage budget); everything else by hand from the
    "needs you" queue."""
    job = conn.execute("SELECT source FROM jobs WHERE id = ?", (job_id,)).fetchone()
    if job and (job["source"] or "").lower() == "greenhouse":
        return "greenhouse_python"
    row = conn.execute("SELECT fit_score FROM pipeline WHERE job_id = ?", (job_id,)).fetchone()
    fit = row["fit_score"] if row and row["fit_score"] is not None else 0
    from . import fit as _fit
    chrome_min = float(_fit.fit_cfg().get("chrome_min_fit", 80))
    return "chrome" if fit >= chrome_min else "manual"


def transition(conn, job_id: int, stage: str, reason: str | None = None,
               **fields: Any) -> None:
    """Move ``job_id`` to ``stage`` (creating its pipeline row if needed) and
    write an ``events`` row (kind = new stage, detail = reason). Extra
    ``fields`` must be pipeline columns. Leaving a claimed stage clears the
    claim. A move OUT of ``applying`` also logs a ``submit_result`` event,
    which is what the circuit breaker counts. Does not commit."""
    if stage not in db.V2_STAGES:
        raise ValueError(f"unknown pipeline stage {stage!r}")
    bad = set(fields) - _PIPELINE_FIELDS
    if bad:
        raise ValueError(f"unknown pipeline field(s): {sorted(bad)}")
    prev = get(conn, job_id)
    if stage == "ready" and not fields.get("route"):
        fields["route"] = decide_route(conn, job_id)
    if prev is None:
        fields.setdefault("company_norm", _job_company_norm(conn, job_id))
        conn.execute("INSERT INTO pipeline (job_id, stage, reason) VALUES (?, ?, ?)",
                     (job_id, stage, reason))
    if stage not in _CLAIM_STAGES:
        fields.setdefault("claimed_by", None)
        fields.setdefault("claimed_at", None)
    sets = ["stage = ?", "reason = ?", "updated_at = datetime('now')"]
    vals: list[Any] = [stage, reason]
    for k, v in fields.items():
        sets.append(f"{k} = ?")
        vals.append(v)
    vals.append(job_id)
    conn.execute(f"UPDATE pipeline SET {', '.join(sets)} WHERE job_id = ?", vals)
    log_event(conn, job_id, stage, reason)
    if prev is not None and prev["stage"] == "applying" and stage != "applying":
        log_event(conn, job_id, "submit_result", stage)


def claim(conn, job_id: int, from_stage: str, worker: str) -> bool:
    """Atomically move a job ``fit_scored -> tailoring`` or ``ready ->
    applying`` for ``worker``. Returns True only for the single caller that
    wins; losers (and jobs whose company was already applied to) get False.

    Uses ``BEGIN IMMEDIATE`` so the company check + the conditional UPDATE are
    one write transaction, and checks ``rowcount``. Any pending work on the
    connection is committed first (a write transaction cannot nest)."""
    to_stage = _CLAIM_MAP.get(from_stage)
    if to_stage is None:
        raise ValueError(f"cannot claim from stage {from_stage!r}")
    if conn.in_transaction:
        conn.commit()
    conn.execute("BEGIN IMMEDIATE")
    try:
        row = get(conn, job_id)
        if row is None or row["stage"] != from_stage:
            conn.rollback()
            return False
        if to_stage == "applying":
            cn = row["company_norm"] or _job_company_norm(conn, job_id)
            why = already_applied_company(conn, cn, exclude_job_id=job_id)
            if why:
                conn.execute(
                    "UPDATE pipeline SET stage='flagged', reason=?, claimed_by=NULL, "
                    "claimed_at=NULL, updated_at=datetime('now') WHERE job_id=? AND stage=?",
                    (f"already applied to {cn} ({why})", job_id, from_stage))
                log_event(conn, job_id, "flagged", f"already applied to {cn} ({why})")
                conn.commit()
                return False
        cur = conn.execute(
            "UPDATE pipeline SET stage=?, claimed_by=?, claimed_at=datetime('now'), "
            "updated_at=datetime('now') WHERE job_id=? AND stage=?",
            (to_stage, worker, job_id, from_stage))
        if cur.rowcount != 1:
            conn.rollback()
            return False
        log_event(conn, job_id, to_stage, f"claimed by {worker}")
        conn.commit()
        return True
    except BaseException:
        if conn.in_transaction:
            conn.rollback()
        raise


def release_stale(conn, minutes: int = 60) -> list[tuple[int, str]]:
    """Recover claims left behind by a crash or usage-limit stop. A job stuck
    in ``applying`` goes to ``needs_review`` (a submit may have gone through --
    never auto-retried); one stuck in ``tailoring`` goes back to
    ``fit_scored``. Returns ``[(job_id, old_stage), ...]``."""
    rows = conn.execute(
        "SELECT job_id, stage FROM pipeline WHERE stage IN ('applying','tailoring') "
        "AND (claimed_at IS NULL OR claimed_at <= datetime('now', ?))",
        (f"-{int(minutes)} minutes",)).fetchall()
    out: list[tuple[int, str]] = []
    for r in rows:
        if r["stage"] == "applying":
            transition(conn, r["job_id"], "needs_review",
                       "crashed mid-submit; check confirmation before retrying")
        else:
            transition(conn, r["job_id"], "fit_scored",
                       "released stale tailoring claim")
        out.append((r["job_id"], r["stage"]))
    return out


# --------------------------------------------------------------------------- #
# Duplicate detection
# --------------------------------------------------------------------------- #

# A live application row means "we (may have) applied" when it is submitted /
# has an open write-ahead marker / was resolved from a marker as needs_human,
# OR any non-failed live row whose note says the submit button was clicked
# (legacy rows: needs_human + "submit clicked but NO confirmation ..."). A
# 'failed' row means nothing went out (db.already_applied documents this).
_LIVE_APPLIED_SQL = """
    a.dry_run = 0 AND (
        a.status IN ('submitted', 'submit_clicked')
        OR (a.status = 'needs_human' AND a.resolved_from_marker = 1)
        OR (a.status != 'failed' AND (lower(a.note) LIKE '%submit clicked%'
                                      OR lower(a.note) LIKE '%submit_clicked%'))
    )
"""


def job_has_submit_click(conn, job_id: int) -> Optional[str]:
    """Why we believe a submit was clicked for this JOB (legacy marker/row or a
    v2 ``submit_clicked`` event), else None."""
    r = conn.execute(f"SELECT a.id, a.status FROM applications a "
                     f"WHERE a.job_id = ? AND {_LIVE_APPLIED_SQL} LIMIT 1",
                     (job_id,)).fetchone()
    if r:
        return f"application #{r['id']} ({r['status']}) records a submit click"
    e = conn.execute("SELECT id FROM events WHERE job_id = ? AND kind = 'submit_clicked' "
                     "LIMIT 1", (job_id,)).fetchone()
    if e:
        return "submit_clicked event recorded"
    return None


def already_applied_company(conn, company_norm_: str,
                            exclude_job_id: int | None = None) -> Optional[str]:
    """Reason string (truthy) if ``company_norm_`` was already applied to, else
    None. Checks live applications (see ``_LIVE_APPLIED_SQL``), pipeline rows in
    ``applying``/``submitted``, and the ``outcomes`` table."""
    if exclude_job_id is not None:
        # A Gmail confirmation naming this exact job title blocks it whatever the cap.
        j = conn.execute("SELECT company, title FROM jobs WHERE id = ?",
                         (exclude_job_id,)).fetchone()
        if j:
            why_title = prior_confirmation_for_job(conn, company_norm_, j["title"])
            if why_title:
                return why_title
    hits = applied_company_jobs(conn, company_norm_, exclude_job_id)
    cap = per_company_cap()
    if len(hits) >= cap:
        return f"{len(hits)} application(s) already, limit {cap}: " + "; ".join(hits[:3])
    return None


def _title_key(s: str | None) -> str:
    return " " + " ".join(re.findall(r"[a-z0-9]+", (s or "").casefold())) + " "


def prior_confirmation_for_job(conn, company_norm_: str, title: str | None) -> Optional[str]:
    """Reason string if a stored email confirmation for this company names this
    job TITLE in its subject (conservative: normalized title contained in the
    normalized subject, title of at least 4 chars), else None. Ignores the cap."""
    key = _title_key(title)
    if not company_norm_ or len(key.strip()) < 4:
        return None
    try:
        rows = conn.execute("SELECT subject, received_at FROM outcomes WHERE company_norm = ? "
                            "AND label = 'confirmation'", (company_norm_,)).fetchall()
    except Exception:  # noqa: BLE001 - outcomes table absent
        return None
    for r in rows:
        if key in _title_key(r["subject"]):
            return (f"email confirmation for this role already on record "
                    f"({(r['received_at'] or '')[:10]}: {(r['subject'] or '')[:80]!r})")
    return None


def per_company_cap() -> int:
    """Most applications ever sent to one (normalized) company. the applicant's rule:
    no more than two jobs from the same company."""
    return max(1, int((config.search().get("caps") or {}).get("per_company_cap", 2)))


def applied_company_jobs(conn, company_norm_: str,
                         exclude_job_id: int | None = None) -> list[str]:
    """Every reason the company counts as applied (one string per source)."""
    if not company_norm_:
        return []
    why: list[str] = []
    seen_jobs: set[int] = set()
    for r in conn.execute(
            f"SELECT a.job_id, a.status, j.company, j.company_token FROM applications a "
            f"JOIN jobs j ON j.id = a.job_id WHERE {_LIVE_APPLIED_SQL}"):
        if r["job_id"] == exclude_job_id:
            continue
        # one entry per application ROW (the cap counts attempts, not jobs)
        if company_norm(r["company"], r["company_token"]) == company_norm_:
            seen_jobs.add(r["job_id"])
            why.append(f"application for job {r['job_id']} ({r['status']})")
    for r in conn.execute(
            "SELECT job_id, stage FROM pipeline WHERE company_norm = ? "
            "AND stage IN ('applying','submitted')", (company_norm_,)):
        if r["job_id"] == exclude_job_id or r["job_id"] in seen_jobs:
            continue
        seen_jobs.add(r["job_id"])
        why.append(f"pipeline job {r['job_id']} is {r['stage']}")
    # Gmail confirmations count too: applications sent outside lazy-apply (or
    # whose rows were lost) only show up there (Ramp/Harvey/Decagon,
    # 2026-12-18). Each distinct confirmation email is one application; take
    # max(DB count, email count) so a DB row and its own email never count twice.
    try:
        confs = conn.execute(
            "SELECT job_id, subject, received_at FROM outcomes WHERE company_norm = ? "
            "AND label = 'confirmation' ORDER BY received_at DESC", (company_norm_,)).fetchall()
    except Exception:  # noqa: BLE001 - outcomes table absent
        confs = []
    confs = [c for c in confs if c["job_id"] is None or c["job_id"] != exclude_job_id]
    for c in confs[len(why):]:
        why.append(f"Gmail confirmation {(c['received_at'] or '')[:10]} "
                   f"({(c['subject'] or '')[:60]!r})")
    if not why:
        o = conn.execute("SELECT label, job_id FROM outcomes WHERE company_norm = ? "
                         "AND label != 'other' LIMIT 1", (company_norm_,)).fetchone()
        if o and (o["job_id"] is None or o["job_id"] != exclude_job_id):
            why.append(f"email outcome '{o['label']}' on record")
    return why


def gmail_title_applied(conn, company_norm_: str, title: str | None) -> Optional[str]:
    """Reason string if a Gmail confirmation from this company names this job
    TITLE in its BODY (the subject is often just "Thank you for applying to
    X!"). Reads only the company's stored confirmation messages, read-only.
    None when there are none, the title is too short, or Gmail is unreachable
    (the DB and subject checks still apply)."""
    key = _title_key(title)
    if not company_norm_ or len(key.strip()) < 4:
        return None
    try:
        rows = conn.execute("SELECT msg_id, received_at FROM outcomes WHERE company_norm = ? "
                            "AND label = 'confirmation'", (company_norm_,)).fetchall()
    except Exception:  # noqa: BLE001
        return None
    if not rows:
        return None
    from . import verify_email
    for r in rows:
        body = verify_email.message_text(r["msg_id"])
        if body and key in _title_key(body):
            return (f"Gmail confirmation for this exact role on "
                    f"{(r['received_at'] or '')[:10]}")
    return None


# --------------------------------------------------------------------------- #
# Circuit breaker
# --------------------------------------------------------------------------- #

CIRCUIT_WINDOW = 5


def circuit_open(conn) -> bool:
    """True when submits must stop: a STOP file exists, or the last 5 submit
    attempts (``submit_result`` events, logged whenever a job leaves
    ``applying``) all ended non-submitted since the last ``circuit_reset``."""
    if paths.KILL_SWITCH.exists():
        return True
    reset = conn.execute("SELECT COALESCE(MAX(id), 0) AS m FROM events "
                         "WHERE kind = 'circuit_reset'").fetchone()["m"]
    rows = conn.execute("SELECT detail FROM events WHERE kind = 'submit_result' "
                        "AND id > ? ORDER BY id DESC LIMIT ?",
                        (reset, CIRCUIT_WINDOW)).fetchall()
    return len(rows) >= CIRCUIT_WINDOW and all(r["detail"] != "submitted" for r in rows)


def reset_circuit(conn, note: str = "manual reset") -> None:
    """Forget earlier failures so submits can resume (deliberate human act)."""
    log_event(conn, None, "circuit_reset", note)


# --------------------------------------------------------------------------- #
# Sync from legacy jobs
# --------------------------------------------------------------------------- #

def sync_from_jobs(conn) -> dict[str, int]:
    """Create ``found`` pipeline rows for eligible/sourced jobs not yet in the
    pipeline. Companies already applied to are inserted as ``flagged``."""
    rows = conn.execute(
        "SELECT j.id, j.company, j.company_token FROM jobs j "
        "WHERE j.status IN ('eligible', 'sourced') "
        "AND NOT EXISTS (SELECT 1 FROM pipeline p WHERE p.job_id = j.id) "
        "ORDER BY j.id").fetchall()
    counts = {"found": 0, "flagged": 0}
    for r in rows:
        cn = company_norm(r["company"], r["company_token"])
        why = already_applied_company(conn, cn, exclude_job_id=r["id"])
        if why:
            transition(conn, r["id"], "flagged", f"already applied to {r['company']}",
                       company_norm=cn)
            counts["flagged"] += 1
        else:
            transition(conn, r["id"], "found", None, company_norm=cn)
            counts["found"] += 1
    return counts


# --------------------------------------------------------------------------- #
# Per-company trim: a company never has more live candidates than it has
# application slots left (limit minus applications already sent).
# --------------------------------------------------------------------------- #
_ACTIVE_STAGES = ("applying", "ready", "awaiting_approval", "tailoring", "fit_scored", "found")
_STAGE_RANK = {s: i for i, s in enumerate(_ACTIVE_STAGES)}


_TRIM_REASON = "company limit:"


def trim_per_company(conn, readmit: bool = False) -> dict[str, int]:
    """Skip the extra jobs of any company with more live jobs than slots left.
    In-flight jobs (applying/ready/awaiting/tailoring) are kept before new ones;
    then higher fit, then the higher local rank score (title family, CV-term
    overlap, years/PhD gates -- see rank.py), then higher prefilter, then most
    recently seen. Without the rank score, a company with dozens of new postings
    kept whichever two were seen last.

    ``readmit=True`` also reconsiders jobs an earlier trim skipped (never scored,
    posting still recent): where one now outranks a kept ``found`` job, the two
    swap. The per-company limit is unchanged."""
    from . import liveness, match, rank
    cap = per_company_cap()
    marks = ",".join("?" * len(_ACTIVE_STAGES))
    cols = ("p.job_id, p.stage, p.company_norm, p.fit_score, p.prefilter_score, j.last_seen, "
            "j.title, j.description, j.company, j.location, j.remote "
            "FROM pipeline p JOIN jobs j ON j.id = p.job_id")
    rows = conn.execute(f"SELECT {cols} WHERE p.stage IN ({marks})", _ACTIVE_STAGES).fetchall()
    if readmit:
        rows += [r for r in conn.execute(
            f"SELECT {cols} WHERE p.stage = 'skipped' AND p.fit_score IS NULL "
            "AND p.reason LIKE ?", (_TRIM_REASON + "%",)).fetchall() if liveness.is_recent(r)]
    terms: list[str] | None = None
    search: dict[str, Any] = {}
    by_co: dict[str, list] = {}
    for r in rows:
        if r["company_norm"]:
            by_co.setdefault(r["company_norm"], []).append(r)
    skipped = readmitted = 0
    for cn, jobs in by_co.items():
        applied = len(applied_company_jobs(conn, cn))
        slots = max(0, cap - applied)
        live = [r for r in jobs if r["stage"] != "skipped"]
        if len(live) <= slots and len(live) == len(jobs):
            continue
        if terms is None:
            terms, search = rank.load_terms(), config.search()
        local = {r["job_id"]: rank.rank_score(r, terms, use_similarity=False).score for r in jobs}
        # A job the prefilter's title/location rules will drop must not hold a slot.
        dead = {r["job_id"] for r in jobs if not match.hard_filter(
            {"title": r["title"], "company": r["company"], "location": r["location"],
             "remote": r["remote"], "description": r["description"]}, search).passed}
        stage_rank = {**_STAGE_RANK, "skipped": _STAGE_RANK["found"]}
        jobs.sort(key=lambda r: (stage_rank[r["stage"]], -(r["fit_score"] or 0),
                                 r["job_id"] in dead, -local[r["job_id"]],
                                 -(r["prefilter_score"] or 0),
                                 -(r["last_seen"] or 0)))
        for r in jobs[:slots]:
            if r["stage"] == "skipped" and r["job_id"] not in dead:
                transition(conn, r["job_id"], "found",
                           "re-admitted: ranks above the jobs kept for this company")
                readmitted += 1
        for r in jobs[slots:]:
            if r["stage"] in ("applying", "skipped"):
                continue  # never yank a job mid-submit; skipped stays skipped
            transition(conn, r["job_id"], "skipped",
                       f"{_TRIM_REASON} {applied} applied, {slots} slot(s) left, "
                       "better-fitting jobs kept")
            skipped += 1
    out = {"companies": len(by_co), "skipped": skipped}
    if readmit:
        out["readmitted"] = readmitted
    return out
