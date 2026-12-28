"""Safety guardrails: kill switch, live-submit gating, daily + per-company caps.

The whole system is dry-run by default. A real submit is permitted only when
ALL of these hold (checked by submit_allowed):
  1. dry_run is False (caller explicitly asked to go live), AND
  2. env CAREEROPS_ALLOW_LIVE_SUBMIT == "true", AND
  3. the kill-switch file (STOP at repo root) does NOT exist.
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import fcntl
import os
import random
import re
import time
import urllib.parse
from pathlib import Path

from . import config, db, paths, pipeline, verify_email

# ATSes whose apply flow is driver-hardened (apply/*.py has a real form-fill +
# submit implementation): the ONLY sources ever auto-applied to. Workable,
# SmartRecruiters, and Recruitee (see sources/*.py) are sourced, scored, and
# surfaced in the digest like any other job, but their apply forms have not
# been hardened, so blindly auto-submitting to them would just produce
# broken/needs_human attempts -- can_apply refuses them below ("recommend-only:
# ..."), same as a blocklisted company, so they're recommended but never
# auto-submitted. Extend this set only once a real apply driver exists.
AUTO_APPLY_ATS = {"greenhouse", "lever", "ashby"}

# Fallback host->ats hints for job_ats, used only if a job row's `source`
# column is somehow blank (every sources/*.py normalizer sets it, so this is
# a defensive backstop, not the primary path).
_ATS_HOST_HINTS = {
    "greenhouse.io": "greenhouse",
    "lever.co": "lever",
    "ashbyhq.com": "ashby",
    "workable.com": "workable",
    "smartrecruiters.com": "smartrecruiters",
    "recruitee.com": "recruitee",
}


def job_ats(job_row) -> str:
    """Best-effort ATS/source identifier for a job row.

    Prefers the `source` column (set by every sources/*.py normalizer);
    falls back to sniffing the apply_url host (e.g. for a row sourced before
    a `source` value was recorded).
    """
    keys = job_row.keys()
    source = ((job_row["source"] if "source" in keys else "") or "").strip().lower()
    if source:
        return source
    apply_url = (job_row["apply_url"] if "apply_url" in keys else "") or ""
    host = urllib.parse.urlparse(apply_url).netloc.lower()
    for hint, ats in _ATS_HOST_HINTS.items():
        if hint in host:
            return ats
    return ""


def today() -> str:
    return _dt.date.today().isoformat()


def kill_switch_active() -> bool:
    return paths.KILL_SWITCH.exists()


def live_submit_enabled() -> bool:
    val = (config.env("CAREEROPS_ALLOW_LIVE_SUBMIT", "false") or "false").strip().lower()
    return val in ("1", "true", "yes", "on")


def submit_allowed(dry_run: bool) -> tuple[bool, str]:
    """Return (allowed, reason). Conservative: any doubt -> not allowed."""
    if dry_run:
        return False, "dry-run mode"
    if kill_switch_active():
        return False, f"kill switch active ({paths.KILL_SWITCH.name} exists)"
    if not live_submit_enabled():
        return False, "CAREEROPS_ALLOW_LIVE_SUBMIT is not 'true'"
    return True, "live submit permitted"


def caps() -> dict[str, int]:
    c = config.search().get("caps", {})
    return {
        "daily_cap": int(c.get("daily_cap", 50)),
        "per_company_cap": int(c.get("per_company_cap", 2)),
    }


def daily_room(conn, date_str: str | None = None, dry_run: bool = True) -> int:
    """How many more applications are allowed today under the daily cap.

    Dry-runs and live submits are counted separately so a day of dry-runs does
    not consume the live daily budget.
    """
    date_str = date_str or today()
    used = db.count_applied_on(conn, date_str, dry_run=dry_run)
    return max(0, caps()["daily_cap"] - used)


def company_room(conn, company: str, date_str: str | None = None,
                 dry_run: bool = True) -> int:
    """How many more applications to ``company`` are allowed under the
    per-company cap.

    The cap is ALL-TIME and keyed on the NORMALIZED company
    (:func:`pipeline.company_norm`, so "Scale AI" and "Scale" are one company)
    -- the owner rule is now ONE application per company, ever. Live counts
    come from :func:`pipeline.applied_company_jobs` (submitted / open marker /
    needs_human-with-"submit clicked" rows, pipeline applying/submitted rows,
    and email outcomes). Dry-runs are still counted separately via
    :func:`db.count_applied_company_alltime` so a dry-run never consumes the
    live budget. ``date_str`` is accepted for signature back-compat only."""
    if dry_run:
        used = db.count_applied_company_alltime(conn, company, dry_run=True)
    else:
        used = len(pipeline.applied_company_jobs(conn, pipeline.company_norm(company)))
    return max(0, caps()["per_company_cap"] - used)


def blocklisted_companies() -> set[str]:
    return {c.strip().lower() for c in (config.search().get("company_blocklist") or [])}


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(s: str) -> set[str]:
    """Lowercase alnum tokens of `s`, each normalized via
    verify_email._alnum (the same punctuation/whitespace-insensitive
    normalizer verify_email.company_signal uses to bind a confirmation email
    to a company)."""
    return {verify_email._alnum(t) for t in _TOKEN_RE.findall((s or "").lower())}


def is_blocklisted(company: str) -> bool:
    """True if `company` matches -- or CONTAINS -- a blocklisted company name.

    Token-aware, not a brittle exact-string match: "Meta Platforms", "Apple
    Inc.", "Microsoft Corporation", and "Anthropic PBC" are all caught even
    though config/search.yaml's company_blocklist just lists the bare "Meta"/
    "Apple"/"Microsoft"/"Anthropic". A blocklisted entry matches when EVERY
    one of its words appears as a whole token in the company name (so "Apple"
    matches "Apple Inc." but never a merged/compound word like "Applecart" or
    an unrelated "Metabase").
    """
    comp = (company or "").strip().lower()
    if not comp:
        return False
    comp_tokens = _tokens(comp)
    for blocked in blocklisted_companies():
        if not blocked:
            continue
        if comp == blocked:
            return True
        blocked_tokens = _tokens(blocked)
        if blocked_tokens and blocked_tokens <= comp_tokens:
            return True
    return False


def can_apply(conn, job_row, date_str: str | None = None, dry_run: bool = True) -> tuple[bool, str]:
    """Full pre-apply gate for a single job. Returns (ok, reason).

    This is the SINGLE authority for every guardrail: called from apply_one AND
    run_pipeline (and any future caller), so no code path can bypass the
    company blocklist, dedup, or caps by calling apply differently.
    """
    date_str = date_str or today()
    if kill_switch_active():
        return False, "kill switch active"
    # Company blocklist (e.g. Anthropic): checked here, not just in the
    # run_pipeline loop, so EVERY apply path (apply_one included) refuses it.
    if is_blocklisted(job_row["company"]):
        return False, f"company blocklisted: {job_row['company']}"
    # Auto-apply gate: only ATSes with a driver-hardened apply flow
    # (AUTO_APPLY_ATS) are ever auto-applied. Checked here (not just in the
    # run_pipeline loop) so EVERY apply path (apply_one included) refuses a
    # job whose ATS's apply form isn't hardened yet -- see AUTO_APPLY_ATS.
    ats = job_ats(job_row)
    if ats not in AUTO_APPLY_ATS:
        return False, f"recommend-only: {ats or 'unknown'} apply not yet supported"
    # Dedup: never re-submit a live application for the same job, and never
    # re-click submit on a job with an OPEN (unresolved) write-ahead marker --
    # see db.mark_submit_clicked / db.already_applied.
    if db.already_applied(conn, job_row["id"], include_dry_run=False):
        return False, "already applied (live) to this job"
    # Legacy rows: needs_human + note "submit clicked ..." (no marker flag)
    # were really submitted and must never be retried.
    click = pipeline.job_has_submit_click(conn, job_row["id"])
    if click:
        return False, f"already applied (live) to this job: {click}"
    if daily_room(conn, date_str, dry_run=dry_run) <= 0:
        return False, f"daily cap reached ({caps()['daily_cap']})"
    if company_room(conn, job_row["company"], date_str, dry_run=dry_run) <= 0:
        return False, f"per-company cap reached ({caps()['per_company_cap']} for {job_row['company']})"
    # Never re-apply to a company (normalized), whatever the cap or dry-run
    # mode: live applications, in-flight pipeline jobs and email outcomes.
    cn = pipeline.company_norm(job_row["company"],
                               job_row["company_token"] if "company_token" in job_row.keys() else None)
    why = pipeline.already_applied_company(conn, cn, exclude_job_id=job_row["id"])
    if why:
        return False, f"already applied to company {job_row['company']} ({why})"
    if not dry_run:
        from . import company_size
        if company_size.is_big(conn, job_row["company"]) and not company_size.can_submit_big(conn):
            return False, (f"wait: {company_size.max_big_per_day()} big companies already "
                           "submitted today")
    return True, "ok"


# --------------------------------------------------------------------------- #
# Double-submit prevention: a single exclusive filesystem lock held for the
# whole duration of run_pipeline / apply_one. Non-blocking: a second concurrent
# run aborts immediately rather than queuing and later double-submitting.
# --------------------------------------------------------------------------- #

class RunLocked(RuntimeError):
    """Raised when another careerops run already holds the pipeline lock."""


@contextlib.contextmanager
def run_lock(lock_path=None, wait: float = 0):
    """Exclusive, non-blocking filesystem lock (``fcntl.flock``) preventing two
    careerops runs (``run_pipeline`` / ``apply_one``) from executing concurrently.

    Raises :class:`RunLocked` immediately if another process already holds it
    -- this is the primary defense against a second run applying to (and
    double-submitting) the same job while a first run is still in flight.
    ``wait`` (seconds, default 0 = fail immediately) lets the short-lived
    ``careerops`` v2 commands (claim / record-result) queue briefly behind
    another process instead of failing; flock works across processes.
    """
    path = Path(lock_path) if lock_path else (paths.DATA_DIR / ".run.lock")
    paths.ensure_dirs()
    fh = open(path, "a+")
    deadline = time.monotonic() + max(0.0, wait)
    try:
        while True:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.25)
    except OSError as e:
        fh.close()
        raise RunLocked(
            f"another careerops run already holds the lock ({path}); aborting "
            "to avoid a concurrent double-submit"
        ) from e
    try:
        fh.seek(0)
        fh.truncate()
        fh.write(str(os.getpid()))
        fh.flush()
        yield
    finally:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except Exception:
            pass
        fh.close()


# --------------------------------------------------------------------------- #
# Submit jitter (anti-automation-detection): a randomized delay BETWEEN live
# submits only. Off for dry-run always; toggle for live via env.
# --------------------------------------------------------------------------- #

_JITTER_RANGE_S = (30.0, 180.0)


def apply_jitter_enabled() -> bool:
    val = (config.env("CAREEROPS_APPLY_JITTER", "true") or "true").strip().lower()
    return val in ("1", "true", "yes", "on")


def apply_jitter_seconds(rng: random.Random | None = None) -> float:
    """A random inter-application delay (seconds), LIVE submits only.

    Default range is 30 to 180 seconds (anti-ban: avoid a burst of
    back-to-back submissions that looks automated). The min/max may be
    overridden via ``CAREEROPS_JITTER_MIN`` / ``CAREEROPS_JITTER_MAX`` (e.g.
    for a large user-requested catch-up batch) -- kept meaningful spacing, not
    a burst. Disable entirely via ``CAREEROPS_APPLY_JITTER=false``. ``rng`` is
    injectable for tests.
    """
    lo, hi = _JITTER_RANGE_S
    try:
        lo = float(config.env("CAREEROPS_JITTER_MIN", "") or lo)
        hi = float(config.env("CAREEROPS_JITTER_MAX", "") or hi)
    except (TypeError, ValueError):
        lo, hi = _JITTER_RANGE_S
    if lo < 0 or hi < lo:
        lo, hi = _JITTER_RANGE_S
    return (rng or random).uniform(lo, hi)
