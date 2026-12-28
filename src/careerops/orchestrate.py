"""The main pipeline: source -> match -> tailor -> render -> apply (dry-run).

Every stage is idempotent and resumable via SQLite state, so re-runs skip work
that is already done. The default run is dry-run: it fills forms and records an
application row with dry_run=1 but never submits.
"""

from __future__ import annotations

import datetime as _dt
import json
import threading
import time

from rich.console import Console

from . import config, db, digest, guardrails, match, pipeline, render, tailor, verify_code, verify_email
from . import sources as src

console = Console()

# Canonical per-application outcome labels (stored in applications.outcome) and
# run-level skip labels. Kept here as the single source of truth for reporting.
OUTCOMES = {
    "submitted": "submitted (LIVE)",
    "needs_human": "needs human",
    "failed": "failed",
    "filled": "filled (dry-run)",
    "prepared": "prepared",
}
SKIPS = {
    "skipped_blocklisted": "skipped (blocklisted)",
    "skipped_cap": "skipped (cap reached)",
    "skipped_already": "skipped (already applied)",
    "skipped_guardrail": "skipped (guardrail)",
    "skipped_run_timeout": "skipped (run timeout)",
    "skipped_recommend_only": "skipped (recommend-only, apply not supported)",
}

# ATSes whose apply flow is driver-hardened (apply/*.py has a real form-fill +
# submit implementation): the ONLY sources ever auto-applied to. Workable,
# SmartRecruiters, and Recruitee are sourced/scored/surfaced in the digest like
# any other job, but their apply forms have not been hardened, so blindly
# auto-submitting to them would just produce broken/needs_human attempts --
# jobs from those sources are always recommend-only. Re-exported from
# guardrails (the single guardrail authority -- see guardrails.can_apply) so
# both run_pipeline and apply_one enforce the SAME gate; extend
# guardrails.AUTO_APPLY_ATS only once a real apply driver exists for a new ATS.
AUTO_APPLY_ATS = guardrails.AUTO_APPLY_ATS


# Statuses eligible for a retry attempt at all (a "submitted" or dry-run
# "filled"/"prepared" outcome is final on the first try -- nothing to retry).
_RETRYABLE_STATUSES = {"failed", "needs_human"}

# Extra seconds ALWAYS added on top of code_timeout when computing the
# effective per-attempt wall-clock budget (see _apply_with_retries). Root
# cause of a real incident: a Greenhouse "email security code" job's
# code_timeout (240s) equalled config.job_timeout_seconds() (also 240s), so
# _run_with_timeout abandoned the attempt the INSTANT the code arrived --
# before drive_form could type it in, resubmit, and confirm -- and the
# abandoned/retried attempt then made the site email a FRESH code every time
# (4 emails, 5 orphaned submit_clicked markers). This buffer covers the
# fill/submit/confirm work that must still happen AFTER the code shows up.
_CODE_WAIT_BUFFER_S = 180


def _run_with_timeout(fn, timeout_s: float):
    """Run ``fn()`` on a daemon thread; return its result if it completes
    within ``timeout_s`` seconds.

    Otherwise (a hung Playwright/Ollama/network call inside ``fn``) the caller
    is handed back an ``ApplyResult(status="failed", ...)`` describing the
    timeout WITHOUT waiting any longer -- the worker thread is abandoned
    (daemon=True; Python cannot forcibly kill a thread) so a single stuck job
    never hangs the whole scheduled run (see config.job_timeout_seconds).
    A crash raised inside ``fn`` is caught the same way ``apply_to`` crashes
    always have been -- turned into a ``failed`` ApplyResult, never propagated.
    """
    from .apply.base import ApplyResult

    box: list = []
    err: list = []

    def _target():
        try:
            box.append(fn())
        except Exception as e:  # noqa: BLE001 -- never crash the run
            err.append(e)

    th = threading.Thread(target=_target, daemon=True)
    th.start()
    th.join(timeout_s)
    if th.is_alive():
        return ApplyResult(
            status="failed",
            note=(f"apply timed out after {timeout_s:.0f}s (job abandoned; "
                  "a hung Playwright/Ollama/network call was still running)"),
        )
    if err:
        e = err[0]
        return ApplyResult(status="failed",
                           note=f"apply crashed: {type(e).__name__}: {e}")
    if box:
        return box[0]
    return ApplyResult(status="failed", note="apply produced no result (unexpected)")


def _apply_with_retries(job: dict, tailored, resume_path, cover_path, dry_run: bool,
                        code_timeout: int | None = None):
    """Call ``apply_to``, retrying a RECOVERABLE failure up to ``config.retry_max()``
    TOTAL attempts (the first try counts as attempt 1).

    RECOVERABLE means the result status is ``failed`` or ``needs_human`` AND
    neither of the two conditions below holds -- those are NEVER retried,
    regardless of remaining budget:

      * ``result.marker_id`` is set: the driver already wrote its write-ahead
        ``submit_clicked`` DB marker, meaning the real submit button was
        already clicked for this attempt. Re-opening the job and trying again
        could click submit a SECOND time on an ATS that may have already
        received the first one -- so we stop and finalize honestly instead.
      * ``result.hard_block`` is set: ``apply/classify.py`` detected a
        CAPTCHA or a login/account-required wall. Retrying would just serve
        the job another challenge and leave more automated-traffic signal --
        it goes straight to the digest's "needs you" queue instead.

    Any exception raised by ``apply_to`` itself (a genuine crash, e.g. a bug in
    the ATS flow) is treated the same as a recoverable ``failed`` result --
    caught, turned into an ``ApplyResult(status="failed")``, and eligible for
    the same retry budget -- so a single transient crash never aborts the run.

    The per-attempt wall-clock budget passed to ``_run_with_timeout`` is
    ``max(config.job_timeout_seconds(), (code_timeout or 0) +
    _CODE_WAIT_BUFFER_S)`` -- NEVER the raw config value alone -- so a job
    that waits for an emailed security code always gets ``_CODE_WAIT_BUFFER_S``
    extra seconds to type it in, resubmit, and confirm, regardless of what
    ``search.yaml`` sets ``job_timeout_seconds`` to. See ``_CODE_WAIT_BUFFER_S``.

    A timed-out attempt's ``result`` is SYNTHETIC (see ``_run_with_timeout``)
    and never carries ``marker_id``, even if the abandoned worker thread
    actually reached (and wrote a write-ahead ``submit_clicked`` marker for)
    the real submit click before being abandoned. So before ever retrying a
    marker-less recoverable result, the DB itself is checked for an open
    marker on this job; if one exists, the loop stops and finalizes as
    ``needs_human`` referencing that marker instead of re-clicking submit.

    Returns ``(result, attempts)`` where ``attempts`` is the total number of
    ``apply_to`` calls made (>= 1), so the caller can record it and the digest
    can report "failed after N retries".

    ``code_timeout`` is forwarded to ``apply_to`` only when explicitly given
    (not ``None``) -- ``run_pipeline`` historically never passed it (relying on
    ``apply_to``'s own default), and callers/tests with a minimal
    ``apply_to(job, tailored, resume_path, cover_path=None, dry_run=True)``
    stub must keep working unchanged.
    """
    from .apply import apply_to
    from .apply.base import ApplyResult

    limit = config.retry_max()
    # See _CODE_WAIT_BUFFER_S: the effective budget always exceeds the code
    # wait by a fill/submit/confirm buffer, regardless of search.yaml.
    effective_job_timeout = max(
        config.job_timeout_seconds(), (code_timeout or 0) + _CODE_WAIT_BUFFER_S
    )
    attempts = 0
    result = None
    kwargs: dict = {"dry_run": dry_run}
    if code_timeout is not None:
        kwargs["code_timeout"] = code_timeout
    # A DB check for an orphaned write-ahead marker happens inside the loop
    # below (only reached for a marker-less recoverable result) -- make sure
    # the schema exists first, exactly like every other entry point that
    # touches the DB (do_match / apply_one / run_pipeline all call this).
    db.init_db()
    while True:
        attempts += 1
        # Bounded per-attempt wall-clock budget: a hung Playwright/Ollama/
        # network call inside apply_to is abandoned after effective_job_timeout
        # seconds rather than hanging this whole run indefinitely (see
        # config.job_timeout_seconds / _CODE_WAIT_BUFFER_S / _run_with_timeout).
        result = _run_with_timeout(
            lambda: apply_to(job, tailored, resume_path, cover_path, **kwargs),
            effective_job_timeout,
        )

        if result.status not in _RETRYABLE_STATUSES:
            break  # submitted / filled / prepared -- final on the first try

        if not getattr(result, "marker_id", None):
            # This result carries no marker_id -- but for a TIMED-OUT attempt
            # that is synthetic (_run_with_timeout never learns what the
            # abandoned worker thread actually did) and does NOT mean submit
            # was never clicked. Check the DB itself before retrying: if an
            # open write-ahead marker already exists for this job, the real
            # submit button may already have been clicked -- re-opening the
            # job and retrying could click it a SECOND time on an ATS that
            # may already have received the first one (the exact Greenhouse
            # incident this guards against: a re-submit makes the site email
            # a brand-new security code every time). Stop and finalize
            # honestly as needs_human, referencing the existing marker so the
            # caller resolves that row instead of leaving it orphaned.
            with db.connect() as conn:
                open_marker_id = db.submit_clicked_marker_id(conn, job["id"])
            if open_marker_id is not None:
                # abstain_* is genuinely NOT carried onto this synthetic
                # result. The real ApplyResult (with its computed abstain_*
                # fields) exists only inside the abandoned worker thread's
                # local `box` in _run_with_timeout -- by design that thread is
                # never waited on again once its budget expires (see
                # _run_with_timeout's docstring: "the worker thread is
                # abandoned ... Python cannot forcibly kill a thread"), so
                # there is no safe point at which this thread could read it
                # back without either blocking again (defeating the timeout)
                # or racing a thread that may still be mid-flight through
                # Playwright/browser teardown. The abstention score for
                # whatever this abandoned attempt actually did is lost along
                # with the rest of that thread's state -- acceptable here
                # since this branch is itself a rare double-submit-guard edge
                # case (a timeout landing exactly after the click but before
                # confirmation), not the common path abstention calibration
                # depends on.
                result = ApplyResult(
                    status="needs_human",
                    note=("submit was clicked but the attempt timed out before "
                          "the site confirmed it; not retried to avoid a "
                          "duplicate submit -- finish manually."),
                    marker_id=open_marker_id,
                )
                break

        if getattr(result, "marker_id", None):
            break  # submit already clicked -- never re-click, finalize as-is
        if getattr(result, "hard_block", None):
            break  # CAPTCHA/login wall -- straight to the needs-you queue
        if (result.status == "needs_human"
                and getattr(result, "missing_fields", None)):
            # DETERMINISTIC needs_human: a truthfully-unanswerable required field
            # is IDENTICALLY empty on every retry (the profile has no value and
            # the LLM is guarded against inventing one), so retrying only
            # re-launches the browser and re-runs the whole fill/LLM pass to the
            # same dead end -- up to `limit`x wasted wall-clock, the dominant
            # cost in the failure population. Worse, each retry re-rolls the
            # NON-deterministic LLM free-text answers, so a field honestly left
            # blank on attempt 1 could be filled on a later attempt and then
            # SUBMIT the application the required-field gate just refused (the
            # same non-determinism hazard the abstention gate guards against).
            # So this is terminal. Keyed strictly on `missing_fields` (already
            # carried on ApplyResult) to keep the blast radius to the retry
            # decision ONLY -- unlike hard_block, which also feeds abstain-label
            # and digest routing. A "submit button not found" / "no fillable code
            # input" needs_human carries NO missing_fields, so a genuinely
            # transient slow-render case keeps its full retry budget.
            break
        if attempts >= limit:
            break  # retry budget exhausted -- finalize the last outcome
        console.print(
            f"  [dim]retry {attempts}/{limit} for {job.get('company','?')} :: "
            f"{(job.get('title') or '')[:40]} ({result.status}: "
            f"{(result.note or '')[:70]})[/dim]"
        )
    return result, attempts


def _note_with_attempts(note: str, attempts: int) -> str:
    """Append the attempt count to a note when a job was retried (>1 attempt)."""
    if attempts <= 1:
        return note
    return f"{note} [after {attempts} attempt(s)]"


def _notify_application(job: dict, status: str, note: str, dry_run: bool, *,
                        resume_path=None, answers: dict | None = None,
                        filled_fields: dict | None = None) -> None:
    """Best-effort per-application email the moment THIS application finishes
    (see digest.send_application_email) -- company/title/outcome + every
    question asked and answer entered (filled_fields merged with screener
    answers) + the tailored résumé attached.

    LIVE applications only (dry-run never emails); honors the
    ``per_application_email`` config toggle. Never raises -- the application
    outcome is already recorded by the caller, so a notification bug or SMTP
    outage must never fail the apply/run itself.

    ALWAYS prints exactly one visible line about what happened to the email
    ("email sent" vs "email skipped: <reason>"), including when SMTP is not
    configured (digest._creds_ready() is False). A real incident is why this
    is no longer silent: a LIVE apply-one run recorded needs_human/failed
    applications with no per-application email and no diagnostic of any kind
    in the run output, because a prior version of this function specifically
    suppressed the "SMTP app password not set" reason from being printed --
    so there was no way to tell, from the run output alone, whether the email
    was skipped for a legitimate config reason or silently failing for some
    other one. Every outcome is now surfaced so a misconfigured .env (or any
    other silent failure) is immediately diagnosable from `apply-one`'s
    stdout instead of only being noticed later as a missing inbox message.
    """
    if dry_run:
        return
    if not config.per_application_email():
        console.print("[dim]per-application email skipped: "
                      "per_application_email is off in search.yaml[/dim]")
        return
    try:
        result_info = digest.send_application_email({
            "company": job.get("company"), "title": job.get("title"),
            "url": job.get("apply_url") or job.get("url"),
            "status": status, "note": note,
            "resume_path": str(resume_path) if resume_path else None,
            "answers": answers or {}, "filled_fields": filled_fields or {},
        })
        if result_info.get("sent"):
            console.print(f"[green]per-application email sent[/green] "
                          f"({result_info.get('attachments', 0)} attachment(s)) "
                          f"for {job.get('company','?')} :: {job.get('title','?')}")
        else:
            console.print(f"[yellow]per-application email skipped: "
                          f"{result_info.get('reason') or 'unknown reason'}[/yellow]")
    except Exception as e:  # noqa: BLE001 -- never let a notification crash the apply
        console.print(f"[yellow]per-application email skipped: "
                      f"{type(e).__name__}: {e}[/yellow]")


def do_source(limit: int | None = None) -> dict[str, int]:
    """Pull open roles from every configured company board into the DB.

    A single failing board never aborts the sweep; it is reported and skipped.
    """
    merged = db.maintain()
    if merged:
        console.print(f"[dim]deduped {merged} pre-existing duplicate job row(s)[/dim]")
    companies = config.companies()
    total_new = total_seen = 0
    errors = 0
    for c in companies:
        name = c.get("name") or c.get("token") or "?"
        try:
            jobs = src.fetch_company(c, limit=limit)
        except Exception as e:
            errors += 1
            console.print(f"[yellow]! {name} ({c.get('ats')}): {type(e).__name__}: {e}[/yellow]")
            continue
        try:
            res = db.insert_jobs(jobs)
        except Exception as e:
            errors += 1
            console.print(f"[yellow]! {name} (db insert): {type(e).__name__}: {e}[/yellow]")
            continue
        total_new += res["new"]
        total_seen += res["seen"]
        console.print(f"  {name:22.22} {res['new']:4d} new / {res['total']:4d} total")
    tail = f", {errors} board error(s)" if errors else ""
    console.print(f"[green]Sourced: {total_new} new, {total_seen} already seen{tail}[/green]")
    return {"new": total_new, "seen": total_seen, "errors": errors}


def do_match(use_llm: bool = True) -> dict[str, int]:
    """Score every 'sourced' job and mark eligible / filtered_out.

    A single job that blows up scoring is filtered out with the error recorded,
    never crashing the batch.
    """
    db.init_db()
    search = config.search()
    eligible = filtered = errored = 0
    with db.connect() as conn:
        rows = db.jobs_by_status(conn, "sourced")
        conn.commit()
        for i, row in enumerate(rows):
            # Commit as we go: one transaction across thousands of (slow, LLM)
            # scores held the write lock for hours and stalled every applier.
            if i and i % 20 == 0:
                conn.commit()
            job = dict(row)
            try:
                result = match.score_job(job, search, use_llm=use_llm)
            except Exception as e:
                errored += 1
                db.set_score(conn, row["id"], 0.0, f"scoring error: {type(e).__name__}: {e}",
                             "filtered_out")
                filtered += 1
                continue
            db.set_score(conn, row["id"], result["score"], result["reason"], result["status"])
            if result["status"] == "eligible":
                eligible += 1
            else:
                filtered += 1
    tail = f" ({errored} scoring error(s))" if errored else ""
    console.print(f"[green]Matched: {eligible} newly eligible, {filtered} filtered out{tail}[/green]")
    return {"eligible": eligible, "filtered": filtered, "errored": errored}


def _print_summary(summary: dict) -> None:
    mode = summary["mode"]
    console.rule(f"run summary [{mode}]")
    console.print(
        f"Sourced      : {summary['sourced_new']} new, {summary['sourced_seen']} already seen"
        + (f", {summary['sourced_errors']} board error(s)" if summary.get("sourced_errors") else "")
    )
    console.print(
        f"Scored (new) : {summary['scored_eligible']} eligible, "
        f"{summary['scored_filtered']} filtered out"
    )
    console.print(
        f"Eligible pool: {summary['eligible_pool']} "
        f"(not yet applied) -> attempted {summary['attempted']} this run"
    )
    outcomes = summary["outcomes"]
    skips = summary["skips"]
    if outcomes:
        console.print("[bold]Outcomes:[/bold]")
        for key, label in OUTCOMES.items():
            if outcomes.get(key):
                console.print(f"    {label:22} {outcomes[key]}")
    if skips:
        console.print("[bold]Skipped:[/bold]")
        for key, label in SKIPS.items():
            if skips.get(key):
                console.print(f"    {label:22} {skips[key]}")
    console.print(f"[green]Total attempted {summary['attempted']}, "
                  f"total skipped {sum(skips.values())} ({mode}).[/green]")


def apply_one(job_id: int, dry_run: bool = True, code_timeout: int = 180) -> dict:
    """Apply to a single job by id: tailor + render + apply + record.

    Honors guardrails (kill switch, blocklist, dedup, caps, live gating), and
    holds the cross-process run lock (guardrails.run_lock) for the whole call
    so this never races a concurrent run_pipeline / apply_one on the same job.
    Returns a dict:
        {ok, reason, status, note, screenshot, needs_code, code_file, job}
    `ok` is False when a guardrail (or the lock) blocked the attempt (nothing
    was applied).
    """
    from . import paths  # noqa: F401  (paths used for code file)

    mode = "DRY-RUN" if dry_run else "LIVE"
    result_info: dict = {
        "ok": False, "reason": "", "status": None, "note": "",
        "screenshot": None, "needs_code": False,
        "code_file": str(paths.VERIFICATION_CODE_FILE), "job": None,
    }

    try:
        with guardrails.run_lock():
            result_info = _apply_one_locked(job_id, dry_run, code_timeout, result_info)
    except guardrails.RunLocked as e:
        result_info["reason"] = str(e)
        return result_info

    console.print(f"[dim]apply-one [{mode}] job {job_id}: {result_info['status']}[/dim]")
    return result_info


def _apply_one_locked(job_id: int, dry_run: bool, code_timeout: int,
                      result_info: dict) -> dict:
    db.init_db()
    date_str = guardrails.today()
    with db.connect() as conn:
        row = db.get_job(conn, job_id)
        if row is None:
            result_info["reason"] = f"no job with id={job_id} in the DB"
            return result_info
        job = dict(row)
        result_info["job"] = {"id": job.get("id"), "company": job.get("company"),
                              "title": job.get("title"), "source": job.get("source")}

        ok, why = guardrails.can_apply(conn, row, date_str, dry_run=dry_run)
        if not ok:
            result_info["reason"] = why
            return result_info

        # Tailor + render (failure recorded + surfaced, never crashes the caller).
        try:
            t = tailor.tailor_resume(job, job_id=row["id"])
            resume_path = render.render_resume(t)
            cover = tailor.cover_letter(job)
            cover_path = render.render_cover_letter(cover, job["company"], job["title"], row["id"])
        except Exception as e:
            note = f"tailor/render failed: {type(e).__name__}: {e}"
            db.set_status(conn, row["id"], "failed")
            db.record_application(conn, {
                "job_id": row["id"], "dry_run": dry_run, "status": "failed",
                "note": note, "outcome": "failed", "applied_date": date_str,
            })
            _notify_application(job, "failed", note, dry_run)
            result_info.update(ok=True, status="failed", note=note)
            return result_info

        # Apply, retrying RECOVERABLE failures up to config.retry_max() TOTAL
        # attempts. Never retries once a submit was already clicked
        # (marker_id set) or a CAPTCHA/login wall was detected (hard_block
        # set) -- see _apply_with_retries.
        result, attempts = _apply_with_retries(job, t, resume_path, cover_path,
                                               dry_run, code_timeout)

        outcome = result.status if result.status in OUTCOMES else "prepared"
        note = _note_with_attempts(result.note, attempts)
        app_fields = {
            "job_id": row["id"], "dry_run": dry_run, "status": result.status,
            "resume_path": str(resume_path), "cover_path": str(cover_path),
            "answers_json": json.dumps(result.answers),
            "filled_fields_json": json.dumps(result.filled_fields), "note": note,
            "outcome": outcome, "screenshot": getattr(result, "screenshot", None),
            "applied_date": date_str, "hard_block": getattr(result, "hard_block", None),
            "attempts": attempts,
            "abstain_score": getattr(result, "abstain_score", None),
            "abstain_features_json": getattr(result, "abstain_features_json", None),
            "abstain_would_block": getattr(result, "abstain_would_block", None),
            "abstain_mode": getattr(result, "abstain_mode", None),
            "abstain_ats": getattr(result, "abstain_ats", None),
            # PROXY label Y for the abstention gate's future calibration (see
            # db.derive_abstain_label). Dry-run has no real submit to have a Y
            # for, so it is left None even on a needs_human/failed dry-run row.
            "abstain_label": (db.derive_abstain_label(
                result.status, getattr(result, "hard_block", None))
                if not dry_run else None),
        }
        marker_id = getattr(result, "marker_id", None)
        if marker_id:
            # The driver already wrote a write-ahead marker before clicking
            # submit; resolve THAT row instead of inserting a second one.
            db.finalize_application(conn, marker_id, app_fields)
        else:
            db.record_application(conn, app_fields)
        if result.status == "submitted":
            db.set_status(conn, row["id"], "applied")

        _notify_application(job, result.status, note, dry_run, resume_path=resume_path,
                           answers=result.answers, filled_fields=result.filled_fields)

        needs_code = ("verification code" in (result.note or "").lower())
        result_info.update(
            ok=True, status=result.status, note=note,
            screenshot=getattr(result, "screenshot", None),
            needs_code=needs_code,
        )
    return result_info


def _since_dt_for(app: dict):
    """Best available 'search email since' date for an application row."""
    ad = app.get("applied_date")
    if ad:
        try:
            return _dt.date.fromisoformat(ad)
        except ValueError:
            pass
    created = app.get("created_at")
    if created:
        try:
            return _dt.datetime.fromtimestamp(float(created)).date()
        except Exception:
            pass
    return _dt.date.today()


def _click_dt_for(row: dict):
    """The submit-CLICK timestamp of a marker-resolved row, as an aware UTC
    datetime -- ``created_at`` is stamped by :func:`db.mark_submit_clicked`
    (write-ahead, BEFORE the click) and never touched again by
    :func:`db.finalize_application`, so it is the row's actual click time.
    Falls back to "now" (never attributable) if somehow missing/unparseable,
    which -- via the "email must arrive after the click" check in
    :func:`verify_submissions` -- fails closed rather than open.
    """
    created = row.get("created_at")
    try:
        return _dt.datetime.fromtimestamp(float(created), tz=_dt.timezone.utc)
    except (TypeError, ValueError, OSError):
        return _dt.datetime.now(_dt.timezone.utc)


def verify_submissions(since_days: int = 14, wait: int = 0) -> dict:
    """Confirmation-email verification pass.

    Two passes over the same IMAP connection:

      1. For each recent LIVE (submitted, not dry-run) application not yet
         verified, search the personal Gmail INBOX for its confirmation email
         and mark it verified (storing the Message-ID + confidence in the
         note) or leave it unverified. Unchanged behavior from before.

      2. RECLASSIFICATION: a live submit can genuinely go through at the ATS
         even when the driver's on-page confirmation check misses the signal,
         finalizing the row to ``needs_human``/``failed`` even though
         ``resolved_from_marker = 1`` recorded that the submit button was
         truly clicked (see :func:`db.marker_resolved_needing_reclassification`).
         Such a row is flipped to ``status = 'submitted'``, ``verified = 1``
         ONLY when a confirmation email is genuinely attributable to it:

           * it passes the same company-bound anti-spoof match as pass 1
             (:func:`verify_email.is_confirmation_email` /
             ``company_signal``), AND
           * it arrived strictly AFTER that row's own submit-click timestamp
             (a confirmation that predates the click cannot be evidence for
             it), AND
           * its Message-ID has not already verified another application --
             ever (:func:`db.used_confirmation_msgids`) or earlier in this
             very pass -- since one confirmation email is bound to the
             COMPANY, never a specific job, and so can attribute to AT MOST
             ONE application. When two marker-resolved rows at the same
             company both match the SAME confirmation, only the row whose
             click is CLOSEST (in time) to that email wins; the other is left
             ``needs_human`` -- an honest under-report over a false
             'verified'.

    Never touches dry-run rows. Idempotent: already-verified/-reclassified
    rows are skipped, so it is safe to run repeatedly (e.g. before the daily
    digest).

    Returns {checked, verified, unverified, reclassified, error, results:[...]}.
    """
    db.init_db()
    with db.connect() as conn:
        pending = [dict(r) for r in db.applications_needing_verification(
            conn, since_days, today_str=guardrails.today())]
        reclass_candidates = [dict(r) for r in db.marker_resolved_needing_reclassification(
            conn, since_days, today_str=guardrails.today())]
        used_msgids = db.used_confirmation_msgids(conn)

    summary = {"checked": len(pending) + len(reclass_candidates), "verified": 0,
               "unverified": 0, "reclassified": 0, "error": None, "results": []}

    if not pending and not reclass_candidates:
        console.print(f"[green]No LIVE unverified applications in the last "
                      f"{since_days} day(s). Nothing to verify.[/green]")
        return summary

    imap, err = verify_email.connect()
    if imap is None:
        summary["error"] = err
        console.print(f"[yellow]Cannot verify: {err}[/yellow]")
        console.print("[dim]Applications left unverified; re-run once IMAP is "
                      "reachable.[/dim]")
        return summary

    from rich.table import Table
    table = Table(title=f"careerops verify — last {since_days} day(s)")
    table.add_column("Company", overflow="fold")
    table.add_column("Title", overflow="fold")
    table.add_column("State")
    table.add_column("Matched subject", overflow="fold")

    # Cross-row, cross-company-loop dedup registry for THIS pass, seeded with
    # every msgid already consumed by a past run (or pass 1, above) -- see
    # db.used_confirmation_msgids' docstring for why a msgid can never verify
    # more than one application.
    consumed_msgids: set[str] = set(used_msgids)

    try:
        with db.connect() as conn:
            # ---- Pass 1: existing 'submitted' verification path (unchanged
            # behavior) except it now also feeds the shared dedup registry. ----
            for app in pending:
                company = app.get("company") or ""
                since_dt = _since_dt_for(app)
                match_hit = verify_email.find_confirmation(
                    company, since_dt, timeout_s=wait, imap=imap
                )
                if match_hit:
                    msgid = match_hit.get("message_id")
                    conf = match_hit.get("confidence", 0.0)
                    subj = (match_hit.get("subject") or "").strip()
                    note = (f"verified conf={conf:.2f} via "
                            f"{match_hit.get('from','?')}: {subj[:80]}")
                    db.mark_verified(conn, app["id"], True, note, msgid)
                    if msgid:
                        consumed_msgids.add(msgid)
                    summary["verified"] += 1
                    table.add_row(company, app.get("title") or "",
                                  "[green]VERIFIED[/green]", subj[:60])
                else:
                    summary["unverified"] += 1
                    table.add_row(company, app.get("title") or "",
                                  "[yellow]UNVERIFIED[/yellow]", "")
                summary["results"].append({
                    "company": company, "title": app.get("title"),
                    "verified": bool(match_hit),
                    "subject": (match_hit or {}).get("subject", ""),
                })

            # ---- Pass 2: marker-resolved reclassification, grouped by
            # company so a single (company-bound, not job-specific)
            # confirmation email can never reclassify more than one row. ----
            by_company: dict[str, list[dict]] = {}
            for row in reclass_candidates:
                key = (row.get("company") or "").strip().lower()
                by_company.setdefault(key, []).append(row)
            reclassified_ids: set[int] = set()

            for rows in by_company.values():
                company = rows[0].get("company") or ""
                # For every candidate row at this company, independently
                # search for its own confirmation and keep it only if it is
                # unconsumed AND post-dates that row's own submit-click.
                attributable: list[tuple[dict, dict, str, float]] = []
                for row in rows:
                    since_dt = _since_dt_for(row)
                    match_hit = verify_email.find_confirmation(
                        company, since_dt, timeout_s=wait, imap=imap
                    )
                    if not match_hit:
                        continue
                    msgid = match_hit.get("message_id")
                    if not msgid or msgid in consumed_msgids:
                        continue
                    email_dt = verify_email.parse_email_date(match_hit.get("date"))
                    if email_dt is None:
                        continue  # undated -- cannot prove it postdates the click
                    click_dt = _click_dt_for(row)
                    delta = (email_dt - click_dt).total_seconds()
                    if delta < 0:
                        continue  # predates the submit click -- cannot be its evidence
                    attributable.append((row, match_hit, msgid, delta))

                # Group by msgid: AT MOST ONE row per confirmation email, the
                # one whose click is closest (smallest non-negative delta) to
                # it. Any other row sharing that msgid is left untouched.
                by_msgid: dict[str, list[tuple[dict, dict, str, float]]] = {}
                for cand in attributable:
                    by_msgid.setdefault(cand[2], []).append(cand)

                for msgid, group in by_msgid.items():
                    if msgid in consumed_msgids:
                        continue  # claimed by another company-mate above
                    row, match_hit, _msgid, _delta = min(group, key=lambda c: c[3])
                    conf = match_hit.get("confidence", 0.0)
                    subj = (match_hit.get("subject") or "").strip()
                    note = (f"reclassified {row['status']}->submitted conf={conf:.2f} "
                            f"via {match_hit.get('from','?')}: {subj[:80]}")
                    db.reclassify_verified_submission(conn, row["id"], note, msgid)
                    db.set_status(conn, row["job_id"], "applied")
                    consumed_msgids.add(msgid)
                    reclassified_ids.add(row["id"])
                    summary["reclassified"] += 1
                    summary["verified"] += 1
                    table.add_row(row.get("company") or "", row.get("title") or "",
                                  "[green]RECLASSIFIED[/green]", subj[:60])
                    summary["results"].append({
                        "company": row.get("company"), "title": row.get("title"),
                        "verified": True, "reclassified": True,
                        "subject": subj,
                    })

            # Every marker-resolved candidate NOT reclassified above (no
            # attributable confirmation found, or it lost the same-company
            # tie-break) stays honestly needs_human/failed -- untouched in the
            # DB -- but is still surfaced in the report so `checked` reconciles
            # with `verified + unverified`.
            for row in reclass_candidates:
                if row["id"] in reclassified_ids:
                    continue
                summary["unverified"] += 1
                table.add_row(row.get("company") or "", row.get("title") or "",
                              f"[yellow]{row['status'].upper()}[/yellow]", "")
                summary["results"].append({
                    "company": row.get("company"), "title": row.get("title"),
                    "verified": False, "reclassified": False,
                    "subject": "",
                })
    finally:
        try:
            imap.logout()
        except Exception:
            pass

    console.print(table)
    console.print(f"[green]Verified {summary['verified']}[/green] "
                  f"(reclassified {summary['reclassified']}) / "
                  f"[yellow]{summary['unverified']} still unverified[/yellow] "
                  f"of {summary['checked']} checked.")
    return summary


def _apply_jitter(idx: int, total: int, dry_run: bool) -> None:
    """Randomized delay BETWEEN LIVE submit attempts only (anti-automation-
    detection -- avoids a burst of back-to-back submissions).

    No-op for dry-run (keeps the test suite and manual dry-runs fast
    regardless of the env toggle) and a no-op after the LAST attempt (nothing
    left to space out). Toggle via ``CAREEROPS_APPLY_JITTER`` (default on).
    """
    if dry_run or idx >= total - 1:
        return
    if not guardrails.apply_jitter_enabled():
        return
    delay = guardrails.apply_jitter_seconds()
    console.print(f"[dim]jitter: sleeping {delay:.0f}s before the next live submit...[/dim]")
    time.sleep(delay)


def run_pipeline(dry_run: bool = True, cap_override: int | None = None,
                 use_llm: bool = True) -> dict:
    """Full pipeline. Dry-run by default (never submits).

    Holds the cross-process run lock (guardrails.run_lock) for the whole apply
    phase so this never races a concurrent run_pipeline / apply_one.

    Returns a structured summary suitable for reporting:
        {mode, sourced_new/seen/errors, scored_eligible/filtered,
         eligible_pool, attempted, outcomes{...}, skips{...}}
    """
    mode = "DRY-RUN" if dry_run else "LIVE"
    console.rule(f"careerops run [{mode}]")

    # Fresh start for the same-company cross-application code-dedup registry
    # (see verify_code.reset_consumed_code_ids's docstring) -- this run's jobs
    # get their own scope, never inheriting a "consumed" identity from a
    # previous run_pipeline call in a long-lived process (e.g. a scheduler
    # that imports and re-invokes this without restarting the interpreter).
    verify_code.reset_consumed_code_ids()

    outcomes: dict[str, int] = {k: 0 for k in OUTCOMES}
    skips: dict[str, int] = {k: 0 for k in SKIPS}
    summary = {
        "mode": mode, "sourced_new": 0, "sourced_seen": 0, "sourced_errors": 0,
        "scored_eligible": 0, "scored_filtered": 0, "eligible_pool": 0,
        "attempted": 0, "outcomes": outcomes, "skips": skips,
    }

    try:
        with guardrails.run_lock():
            _run_pipeline_locked(dry_run, cap_override, use_llm, summary, outcomes, skips)
    except guardrails.RunLocked as e:
        console.print(f"[red]{e}[/red]")

    _print_summary(summary)
    return summary


def _run_pipeline_locked(dry_run: bool, cap_override: int | None, use_llm: bool,
                         summary: dict, outcomes: dict, skips: dict) -> None:
    if guardrails.kill_switch_active():
        console.print("[red]Kill switch active (STOP file present). Aborting.[/red]")
        return

    sourced = do_source()
    summary["sourced_new"] = sourced.get("new", 0)
    summary["sourced_seen"] = sourced.get("seen", 0)
    summary["sourced_errors"] = sourced.get("errors", 0)

    matched = do_match(use_llm=use_llm)
    summary["scored_eligible"] = matched.get("eligible", 0)
    summary["scored_filtered"] = matched.get("filtered", 0)

    date_str = guardrails.today()
    daily_cap = cap_override if cap_override is not None else guardrails.caps()["daily_cap"]
    attempted = 0
    run_deadline = time.monotonic() + config.run_timeout_seconds()

    db.init_db()
    # Fetch the eligible pool in ONE short-lived connection (closed/committed
    # immediately below) -- the loop below then opens a FRESH short-lived
    # connection per DB operation, never one held open across the apply_to()
    # call for a job. This is the fix for a real incident: the outer
    # `with db.connect()` used to wrap the WHOLE loop, so once job 1's
    # record_application/set_status wrote (starting an uncommitted write
    # transaction that was not committed until the entire loop finished), the
    # apply driver's OWN separate db.connect() for job 2+'s write-ahead
    # `submit_clicked` marker (apply/_driver.py:_mark_submit_clicked) hit
    # "database is locked", was swallowed by a bare except, and returned
    # marker_id=None -- silently turning OFF the double-submit guard for
    # every job after the first in a live batch. Never hold a write
    # transaction open across another connection's write.
    with db.connect() as conn:
        rows = db.jobs_by_status(conn, "eligible")
    summary["eligible_pool"] = len(rows)

    for idx, row in enumerate(rows):
        if attempted >= daily_cap:
            # Remaining eligible rows are all cap-skipped.
            remaining = len(rows) - idx
            skips["skipped_cap"] += remaining
            console.print(f"[yellow]Daily cap {daily_cap} reached; "
                          f"{remaining} eligible job(s) deferred.[/yellow]")
            break

        if time.monotonic() >= run_deadline:
            # Overall run ceiling reached (config.run_timeout_seconds). Root
            # cause of a real incident: a hung Playwright/Ollama/network call
            # inside one job held guardrails.run_lock (and the DB) for hours.
            # Remaining eligible rows are deferred to the next scheduled run
            # instead of letting this run continue indefinitely.
            remaining = len(rows) - idx
            skips["skipped_run_timeout"] += remaining
            console.print(f"[yellow]Run timeout ({config.run_timeout_seconds()}s) reached; "
                          f"{remaining} eligible job(s) deferred.[/yellow]")
            break

        # Single guardrail authority (kill switch, BLOCKLIST, AUTO-APPLY ATS
        # allowlist, dedup/open write-ahead markers, caps) -- apply_one relies
        # on the exact same check, so no path can bypass the blocklist (or the
        # auto-apply gate) by calling apply differently. Short-lived
        # connection: read-only, committed/closed immediately, never held open
        # across the apply_to() call below.
        with db.connect() as conn:
            ok, why = guardrails.can_apply(conn, row, date_str, dry_run=dry_run)
        if not ok:
            if "blocklist" in why:
                skips["skipped_blocklisted"] += 1
            elif "recommend-only" in why:
                skips["skipped_recommend_only"] += 1
            elif "already applied" in why:
                skips["skipped_already"] += 1
            elif "cap" in why:
                skips["skipped_cap"] += 1
            else:
                skips["skipped_guardrail"] += 1
            console.print(f"  [dim](skip: {why}) {row['company']} :: "
                          f"{(row['title'] or '')[:40]}[/dim]")
            continue

        job = dict(row)
        # Tailor + render. A failure here is recorded as a failed application
        # so it surfaces in the digest, and never aborts the whole run.
        try:
            t = tailor.tailor_resume(job, job_id=row["id"])
            resume_path = render.render_resume(t)
            cover = tailor.cover_letter(job)
            cover_path = render.render_cover_letter(cover, job["company"], job["title"], row["id"])
        except Exception as e:
            note = f"tailor/render failed: {type(e).__name__}: {e}"
            console.print(f"[red]tailor/render failed for {job.get('title','?')}: "
                          f"{type(e).__name__}: {e}[/red]")
            with db.connect() as conn:
                db.set_status(conn, row["id"], "failed")
                db.record_application(conn, {
                    "job_id": row["id"], "dry_run": dry_run, "status": "failed",
                    "note": note, "outcome": "failed", "applied_date": date_str,
                })
            _notify_application(job, "failed", note, dry_run)
            outcomes["failed"] += 1
            attempted += 1
            _apply_jitter(idx, len(rows), dry_run)
            continue

        # Apply (dry-run fills form, never submits), retrying RECOVERABLE
        # failures up to config.retry_max() TOTAL attempts, each bounded by
        # config.job_timeout_seconds() (see _run_with_timeout). Never retried
        # once a submit was already clicked (marker_id set) or a
        # CAPTCHA/login wall was detected (hard_block set) -- see
        # _apply_with_retries. A crash inside the ATS flow is treated as a
        # recoverable failure and shares the same retry budget.
        #
        # Deliberately NO db.connect() is held open here -- the write-ahead
        # marker (db.mark_submit_clicked, live path only) opens its own
        # connection inside the driver and must be able to acquire the write
        # lock immediately, for every job in the batch.
        result, attempts = _apply_with_retries(job, t, resume_path, cover_path, dry_run)

        outcome = result.status if result.status in OUTCOMES else "prepared"
        note = _note_with_attempts(result.note, attempts)
        app_fields = {
            "job_id": row["id"],
            "dry_run": dry_run,
            "status": result.status,
            "resume_path": str(resume_path),
            "cover_path": str(cover_path),
            "answers_json": json.dumps(result.answers),
            "filled_fields_json": json.dumps(result.filled_fields),
            "note": note,
            "outcome": outcome,
            "screenshot": getattr(result, "screenshot", None),
            "applied_date": date_str,
            "hard_block": getattr(result, "hard_block", None),
            "attempts": attempts,
            "abstain_score": getattr(result, "abstain_score", None),
            "abstain_features_json": getattr(result, "abstain_features_json", None),
            "abstain_would_block": getattr(result, "abstain_would_block", None),
            "abstain_mode": getattr(result, "abstain_mode", None),
            "abstain_ats": getattr(result, "abstain_ats", None),
            # PROXY label Y for the abstention gate's future calibration (see
            # db.derive_abstain_label). Dry-run has no real submit to have a Y
            # for, so it is left None even on a needs_human/failed dry-run row.
            "abstain_label": (db.derive_abstain_label(
                result.status, getattr(result, "hard_block", None))
                if not dry_run else None),
        }
        marker_id = getattr(result, "marker_id", None)
        with db.connect() as conn:
            if marker_id:
                # The driver already wrote a write-ahead marker before
                # clicking submit; resolve THAT row instead of a new insert.
                db.finalize_application(conn, marker_id, app_fields)
            else:
                db.record_application(conn, app_fields)
            if result.status == "submitted":
                db.set_status(conn, row["id"], "applied")
        outcomes[outcome] = outcomes.get(outcome, 0) + 1
        attempted += 1
        console.print(f"  ({result.status}) {job['company']} :: {(job['title'] or '')[:50]}")
        _notify_application(job, result.status, note, dry_run, resume_path=resume_path,
                           answers=result.answers, filled_fields=result.filled_fields)
        _apply_jitter(idx, len(rows), dry_run)

    summary["attempted"] = attempted


# --------------------------------------------------------------------------- #
# v2: Greenhouse python live path driven by the ``pipeline`` table.
# --------------------------------------------------------------------------- #

def _gmail_confirmation(company: str) -> bool | None:
    """True/False if Gmail does/doesn't hold a confirmation for ``company``
    received today; None when Gmail can't be checked (callers fail closed)."""
    M, _err = verify_email.connect()
    if M is None:
        return None
    try:
        return verify_email.find_confirmation(company, _dt.date.today(), imap=M) is not None
    except Exception:  # noqa: BLE001
        return None
    finally:
        try:
            M.logout()
        except Exception:
            pass


def _route_after_driver_failure(conn, job_id: int, company: str, result) -> tuple[str, str | None, dict]:
    """Decide where a failed/needs_human Greenhouse driver result goes.

    Returns ``(stage, reason, fields)``. It may be re-queued for the Chrome
    applier (``ready`` + route ``chrome``) ONLY when nothing indicates the form
    went out: no submit_clicked marker/event/row for this job (including the
    driver's own ``result.marker_id``) and no Gmail confirmation for the
    company. If Gmail can't be checked we fail closed -> needs_review."""
    note = (getattr(result, "note", "") or "")[:300]
    clicked = pipeline.job_has_submit_click(conn, job_id) or (
        "submit_clicked marker" if getattr(result, "marker_id", None) else None)
    if clicked:
        return "needs_review", f"submit was clicked ({clicked}); confirm in Gmail before any retry. {note}", {}
    confirmed = _gmail_confirmation(company)
    if confirmed is None:
        return "needs_review", f"could not check Gmail for a confirmation; not re-queued. {note}", {}
    if confirmed:
        return "needs_review", f"Gmail already holds a confirmation for {company}; not re-queued. {note}", {}
    return "ready", f"python driver {result.status}: {note}", {"route": "chrome"}


def run_ready_greenhouse(dry_run: bool = True, cap_override: int | None = None,
                         only_job_id: int | None = None) -> dict:
    """Apply to pipeline jobs at stage ``ready`` with route
    ``greenhouse_python``. Holds the cross-process run lock for the whole
    batch; every job is claimed atomically (``pipeline.claim``) before the
    driver runs. Dry-run never claims or moves a stage (it only fills forms
    and records dry-run application rows)."""
    summary = {"mode": "DRY-RUN" if dry_run else "LIVE", "attempted": 0,
               "submitted": 0, "rerouted_chrome": 0, "needs_review": 0,
               "skipped": 0, "skip_reasons": []}
    try:
        with guardrails.run_lock():
            _run_ready_greenhouse_locked(dry_run, cap_override, summary, only_job_id)
    except guardrails.RunLocked as e:
        summary["skip_reasons"].append(str(e))
    return summary


def _run_ready_greenhouse_locked(dry_run: bool, cap_override: int | None, summary: dict,
                                 only_job_id: int | None = None) -> None:
    db.init_db()
    date_str = guardrails.today()
    if not dry_run:
        ok, why = guardrails.submit_allowed(False)
        if not ok:
            summary["skip_reasons"].append(why)
            return
    with db.connect() as conn:
        pipeline.release_stale(conn)
        if not dry_run and pipeline.circuit_open(conn):
            summary["skip_reasons"].append("circuit breaker open")
            return
        ids = [r["job_id"] for r in conn.execute(
            "SELECT job_id FROM pipeline WHERE stage = 'ready' AND route = 'greenhouse_python' "
            "AND resume_pdf IS NOT NULL ORDER BY COALESCE(fit_score, 0) DESC, job_id").fetchall()]
        if only_job_id is not None:
            ids = [i for i in ids if i == only_job_id]
    cap = cap_override if cap_override is not None else guardrails.caps()["daily_cap"]
    deadline = time.monotonic() + config.run_timeout_seconds()

    for idx, job_id in enumerate(ids):
        if summary["attempted"] >= cap or time.monotonic() >= deadline:
            summary["skipped"] += len(ids) - idx
            break
        with db.connect() as conn:
            row = db.get_job(conn, job_id)
            p = pipeline.get(conn, job_id)
            if row is None or p is None:
                continue
            ok, why = guardrails.can_apply(conn, row, date_str, dry_run=dry_run)
            if not ok:
                if not dry_run and not why.startswith("wait:"):
                    pipeline.transition(conn, job_id, "flagged" if "already applied" in why else "needs_review", why)
                summary["skipped"] += 1
                summary["skip_reasons"].append(f"job {job_id}: {why}")
                continue
            if not dry_run and not pipeline.claim(conn, job_id, "ready", "greenhouse_python"):
                summary["skipped"] += 1
                summary["skip_reasons"].append(f"job {job_id}: claim lost")
                continue
        job = dict(row)
        try:
            tailored = json.loads(p["tailor_json"]) if p["tailor_json"] else {}
        except ValueError:
            tailored = {}
        result, attempts = _apply_with_retries(job, tailored, p["resume_pdf"], p["cover_pdf"], dry_run)
        summary["attempted"] += 1
        note = _note_with_attempts(result.note, attempts)
        outcome = result.status if result.status in OUTCOMES else "prepared"
        app_fields = {
            "job_id": job_id, "dry_run": dry_run, "status": result.status,
            "resume_path": p["resume_pdf"], "cover_path": p["cover_pdf"],
            "answers_json": json.dumps(result.answers),
            "filled_fields_json": json.dumps(result.filled_fields), "note": note,
            "outcome": outcome, "screenshot": getattr(result, "screenshot", None),
            "applied_date": date_str, "hard_block": getattr(result, "hard_block", None),
            "attempts": attempts,
            "abstain_score": getattr(result, "abstain_score", None),
            "abstain_features_json": getattr(result, "abstain_features_json", None),
            "abstain_would_block": getattr(result, "abstain_would_block", None),
            "abstain_mode": getattr(result, "abstain_mode", None),
            "abstain_ats": getattr(result, "abstain_ats", None),
            "abstain_label": (db.derive_abstain_label(result.status, getattr(result, "hard_block", None))
                              if not dry_run else None),
        }
        marker_id = getattr(result, "marker_id", None)
        with db.connect() as conn:
            if marker_id:
                db.finalize_application(conn, marker_id, app_fields)
            else:
                db.record_application(conn, app_fields)
            if dry_run:
                continue
            if marker_id:
                pipeline.log_event(conn, job_id, "submit_clicked", f"python driver marker={marker_id}")
            if result.status == "submitted":
                db.set_status(conn, job_id, "applied")
                pipeline.transition(conn, job_id, "submitted", note)
                summary["submitted"] += 1
            else:
                stage, reason, extra = _route_after_driver_failure(conn, job_id, job["company"], result)
                pipeline.transition(conn, job_id, stage, reason, **extra)
                summary["rerouted_chrome" if stage == "ready" else "needs_review"] += 1
        console.print(f"  ({result.status}) {job['company']} :: {(job['title'] or '')[:50]}")
        if not dry_run:
            _apply_jitter(idx, len(ids), dry_run)
