"""Tests for run_pipeline outcome accounting + run summary.

The network (source), scoring (match), tailoring, rendering and the ATS apply
flow are all stubbed so the test exercises the orchestration/accounting logic
against a temp DB.
"""

import datetime as _dt
import email.utils as _email_utils
import os
import tempfile

import pytest

from careerops import db, guardrails, orchestrate, paths
from careerops.apply.base import ApplyResult


@pytest.fixture()
def tmpdb(monkeypatch):
    path = os.path.join(tempfile.mkdtemp(), "test.db")
    monkeypatch.setattr(paths, "DB_PATH", path)
    db.init_db(path)
    return path


def _seed_eligible(path, jobs):
    ids = []
    with db.connect(path) as conn:
        for j in jobs:
            jid, _ = db.upsert_job(conn, j)
            db.set_status(conn, jid, "eligible")
            ids.append(jid)
    return ids


def _stub_pipeline(monkeypatch, apply_result_by_company):
    """Stub source/match/tailor/render + apply_to.

    apply_result_by_company: {company_name: ApplyResult}. A missing entry raises
    (to exercise the crash path).
    """
    monkeypatch.setattr(orchestrate, "do_source",
                        lambda *a, **k: {"new": 0, "seen": 0, "errors": 0})
    monkeypatch.setattr(orchestrate, "do_match",
                        lambda *a, **k: {"eligible": 0, "filtered": 0, "errored": 0})
    monkeypatch.setattr(orchestrate.tailor, "tailor_resume", lambda job, **k: {"stub": True})
    monkeypatch.setattr(orchestrate.tailor, "cover_letter", lambda job, **k: "cover")
    monkeypatch.setattr(orchestrate.render, "render_resume", lambda t, **k: "/tmp/resume.pdf")
    monkeypatch.setattr(orchestrate.render, "render_cover_letter",
                        lambda *a, **k: "/tmp/cover.pdf")

    def fake_apply(job, tailored, resume_path, cover_path=None, dry_run=True):
        res = apply_result_by_company.get(job["company"])
        if res is None:
            raise RuntimeError("boom in ATS flow")
        return res

    import careerops.apply as apply_mod
    monkeypatch.setattr(apply_mod, "apply_to", fake_apply)


def test_outcome_accounting_mixed(tmpdb, monkeypatch):
    _seed_eligible(tmpdb, [
        {"source": "greenhouse", "company": "FilledCo", "title": "ML Engineer", "url": "u1"},
        {"source": "lever", "company": "HumanCo", "title": "Research Engineer", "url": "u2"},
        {"source": "greenhouse", "company": "CrashCo", "title": "Applied Scientist", "url": "u3"},
    ])
    _stub_pipeline(monkeypatch, {
        "FilledCo": ApplyResult(status="filled", note="dry filled",
                                screenshot="/tmp/f.png"),
        "HumanCo": ApplyResult(status="needs_human", note="captcha"),
        # CrashCo missing -> fake_apply raises -> failed outcome
    })

    summary = orchestrate.run_pipeline(dry_run=True, cap_override=10, use_llm=False)

    assert summary["mode"] == "DRY-RUN"
    assert summary["eligible_pool"] == 3
    assert summary["attempted"] == 3
    assert summary["outcomes"]["filled"] == 1
    assert summary["outcomes"]["needs_human"] == 1
    assert summary["outcomes"]["failed"] == 1

    # Application rows recorded with outcome + screenshot for the filled one.
    with db.connect(tmpdb) as conn:
        rows = {r["company"]: dict(r) for r in db.applications_on(conn, guardrails.today())}
    assert rows["FilledCo"]["outcome"] == "filled"
    assert rows["FilledCo"]["screenshot"] == "/tmp/f.png"
    assert rows["HumanCo"]["outcome"] == "needs_human"
    assert rows["CrashCo"]["outcome"] == "failed"


def test_daily_cap_defers_remaining(tmpdb, monkeypatch):
    _seed_eligible(tmpdb, [
        {"source": "greenhouse", "company": "A", "title": "ML Engineer", "url": "u1"},
        {"source": "greenhouse", "company": "B", "title": "ML Engineer", "url": "u2"},
        {"source": "greenhouse", "company": "C", "title": "ML Engineer", "url": "u3"},
    ])
    _stub_pipeline(monkeypatch, {
        "A": ApplyResult(status="filled"),
        "B": ApplyResult(status="filled"),
        "C": ApplyResult(status="filled"),
    })
    summary = orchestrate.run_pipeline(dry_run=True, cap_override=1, use_llm=False)
    assert summary["attempted"] == 1
    assert summary["skips"]["skipped_cap"] == 2


def test_blocklist_skips(tmpdb, monkeypatch):
    # Anthropic is on the real config blocklist.
    _seed_eligible(tmpdb, [
        {"source": "greenhouse", "company": "Anthropic", "title": "Research Engineer", "url": "u1"},
        {"source": "greenhouse", "company": "OtherCo", "title": "ML Engineer", "url": "u2"},
    ])
    _stub_pipeline(monkeypatch, {"OtherCo": ApplyResult(status="filled")})
    summary = orchestrate.run_pipeline(dry_run=True, cap_override=10, use_llm=False)
    assert summary["skips"]["skipped_blocklisted"] == 1
    assert summary["attempted"] == 1
    assert summary["outcomes"]["filled"] == 1


def test_recommend_only_ats_never_auto_applied(tmpdb, monkeypatch):
    """Workable/SmartRecruiters/Recruitee are sourced + scored like any other
    job, but their apply forms are not driver-hardened -- they must be
    skipped (recommend-only), never auto-applied, while a greenhouse job in
    the same eligible pool still is."""
    _seed_eligible(tmpdb, [
        {"source": "workable", "company": "WorkableCo", "title": "ML Engineer", "url": "u1"},
        {"source": "smartrecruiters", "company": "SmartCo", "title": "ML Engineer", "url": "u2"},
        {"source": "recruitee", "company": "RecruiteeCo", "title": "ML Engineer", "url": "u3"},
        {"source": "greenhouse", "company": "GreenhouseCo", "title": "ML Engineer", "url": "u4"},
    ])
    _stub_pipeline(monkeypatch, {"GreenhouseCo": ApplyResult(status="filled")})
    summary = orchestrate.run_pipeline(dry_run=True, cap_override=10, use_llm=False)
    assert summary["skips"]["skipped_recommend_only"] == 3
    assert summary["attempted"] == 1
    assert summary["outcomes"]["filled"] == 1


def test_kill_switch_aborts(tmpdb, monkeypatch):
    monkeypatch.setattr(orchestrate.guardrails, "kill_switch_active", lambda: True)
    summary = orchestrate.run_pipeline(dry_run=True, use_llm=False)
    assert summary["attempted"] == 0


def test_run_pipeline_aborts_when_lock_held(tmpdb, monkeypatch):
    """A concurrent run holding the lock must abort this run immediately
    rather than double-processing the same eligible jobs."""
    _seed_eligible(tmpdb, [
        {"source": "greenhouse", "company": "A", "title": "ML Engineer", "url": "u1"},
    ])
    _stub_pipeline(monkeypatch, {"A": ApplyResult(status="filled")})

    import contextlib

    @contextlib.contextmanager
    def fake_locked(*a, **k):
        raise guardrails.RunLocked("another run holds the lock")
        yield  # pragma: no cover -- unreachable, keeps this a generator

    monkeypatch.setattr(orchestrate.guardrails, "run_lock", fake_locked)
    summary = orchestrate.run_pipeline(dry_run=True, cap_override=10, use_llm=False)
    assert summary["attempted"] == 0
    # do_source/do_match were never even reached (lock acquired first).
    assert summary["sourced_new"] == 0


def test_live_jitter_sleeps_between_submits_not_after_last(tmpdb, monkeypatch):
    # This test exercises LIVE (dry_run=False) "submitted" outcomes but has
    # nothing to do with the per-application email -- disable it explicitly
    # (belt-and-suspenders on top of the global conftest SMTP block) so a
    # jitter-timing test can never turn into a real-email-send test again.
    monkeypatch.setattr(orchestrate.config, "per_application_email", lambda: False)
    _seed_eligible(tmpdb, [
        {"source": "greenhouse", "company": "A", "title": "ML Engineer", "url": "u1"},
        {"source": "greenhouse", "company": "B", "title": "ML Engineer", "url": "u2"},
    ])
    _stub_pipeline(monkeypatch, {
        "A": ApplyResult(status="submitted"),
        "B": ApplyResult(status="submitted"),
    })
    monkeypatch.setattr(guardrails, "apply_jitter_enabled", lambda: True)
    monkeypatch.setattr(guardrails, "apply_jitter_seconds", lambda: 0.01)
    slept = []
    monkeypatch.setattr(orchestrate.time, "sleep", lambda s: slept.append(s))

    summary = orchestrate.run_pipeline(dry_run=False, cap_override=10, use_llm=False)

    assert summary["attempted"] == 2
    # Exactly ONE jitter pause between the two live submits, none after the last.
    assert slept == [0.01]


def test_dry_run_never_jitters(tmpdb, monkeypatch):
    _seed_eligible(tmpdb, [
        {"source": "greenhouse", "company": "A", "title": "ML Engineer", "url": "u1"},
        {"source": "greenhouse", "company": "B", "title": "ML Engineer", "url": "u2"},
    ])
    _stub_pipeline(monkeypatch, {
        "A": ApplyResult(status="filled"),
        "B": ApplyResult(status="filled"),
    })
    monkeypatch.setattr(guardrails, "apply_jitter_enabled", lambda: True)
    slept = []
    monkeypatch.setattr(orchestrate.time, "sleep", lambda s: slept.append(s))

    orchestrate.run_pipeline(dry_run=True, cap_override=10, use_llm=False)
    assert slept == []  # dry-run never jitters, regardless of the env toggle


def test_jitter_disabled_via_env_helper(tmpdb, monkeypatch):
    # Same rationale as test_live_jitter_sleeps_between_submits_not_after_last
    # above: LIVE "submitted" outcomes here are incidental to what this test
    # checks (jitter), so the per-application email is explicitly off.
    monkeypatch.setattr(orchestrate.config, "per_application_email", lambda: False)
    _seed_eligible(tmpdb, [
        {"source": "greenhouse", "company": "A", "title": "ML Engineer", "url": "u1"},
        {"source": "greenhouse", "company": "B", "title": "ML Engineer", "url": "u2"},
    ])
    _stub_pipeline(monkeypatch, {
        "A": ApplyResult(status="submitted"),
        "B": ApplyResult(status="submitted"),
    })
    monkeypatch.setattr(guardrails, "apply_jitter_enabled", lambda: False)
    slept = []
    monkeypatch.setattr(orchestrate.time, "sleep", lambda s: slept.append(s))

    orchestrate.run_pipeline(dry_run=False, cap_override=10, use_llm=False)
    assert slept == []


def test_write_ahead_marker_finalized_not_double_inserted(tmpdb, monkeypatch):
    """When the driver already wrote a write-ahead 'submit_clicked' marker
    (result.marker_id), run_pipeline must UPDATE that row, never insert a
    second application row for the same attempt."""
    # LIVE "submitted" outcome is incidental to what this test checks (the
    # write-ahead marker is finalized in place, not double-inserted) -- the
    # per-application email is explicitly off, same as the jitter tests above.
    monkeypatch.setattr(orchestrate.config, "per_application_email", lambda: False)
    ids = _seed_eligible(tmpdb, [
        {"source": "greenhouse", "company": "A", "title": "ML Engineer", "url": "u1"},
    ])
    monkeypatch.setattr(orchestrate, "do_source",
                        lambda *a, **k: {"new": 0, "seen": 0, "errors": 0})
    monkeypatch.setattr(orchestrate, "do_match",
                        lambda *a, **k: {"eligible": 0, "filtered": 0, "errored": 0})
    monkeypatch.setattr(orchestrate.tailor, "tailor_resume", lambda job, **k: {"stub": True})
    monkeypatch.setattr(orchestrate.tailor, "cover_letter", lambda job, **k: "cover")
    monkeypatch.setattr(orchestrate.render, "render_resume", lambda t, **k: "/tmp/resume.pdf")
    monkeypatch.setattr(orchestrate.render, "render_cover_letter",
                        lambda *a, **k: "/tmp/cover.pdf")

    def fake_apply(job, tailored, resume_path, cover_path=None, dry_run=True):
        # Simulate the real driver: the write-ahead marker is written INSIDE
        # the apply call, immediately before the (simulated) submit click --
        # it does not exist yet when guardrails.can_apply checked this job.
        with db.connect(tmpdb) as conn:
            marker_id = db.mark_submit_clicked(conn, job["id"])
        return ApplyResult(status="submitted", marker_id=marker_id)

    import careerops.apply as apply_mod
    monkeypatch.setattr(apply_mod, "apply_to", fake_apply)

    summary = orchestrate.run_pipeline(dry_run=False, cap_override=10, use_llm=False)
    assert summary["outcomes"]["submitted"] == 1
    with db.connect(tmpdb) as conn:
        rows = conn.execute(
            "SELECT * FROM applications WHERE job_id = ?", (ids[0],)
        ).fetchall()
    assert len(rows) == 1  # resolved in place, not a second insert
    assert rows[0]["status"] == "submitted"


# --------------------------------------------------------------------------- #
# Regression: the write-ahead marker self-defeat bug. The outer run_pipeline
# loop used to hold ONE db.connect() write transaction open across the WHOLE
# apply loop; once job 1 wrote an application row (an uncommitted write not
# released until the entire loop finished), the driver's OWN separate
# db.connect() for job 2+'s write-ahead 'submit_clicked' marker
# (apply/_driver.py:_mark_submit_clicked) hit "database is locked", was
# swallowed by a bare except, and returned marker_id=None -- silently turning
# OFF the double-submit guard for every job after the first in a live batch.
# --------------------------------------------------------------------------- #

def test_batch_live_submit_markers_survive_across_jobs(tmpdb, monkeypatch):
    # LIVE "submitted" outcomes here are incidental to what this test checks
    # (write-ahead markers survive across jobs in one batch) -- per-application
    # email explicitly off, same rationale as the tests above.
    monkeypatch.setattr(orchestrate.config, "per_application_email", lambda: False)
    _seed_eligible(tmpdb, [
        {"source": "greenhouse", "company": "A", "title": "ML Engineer", "url": "u1"},
        {"source": "greenhouse", "company": "B", "title": "ML Engineer", "url": "u2"},
    ])
    monkeypatch.setattr(orchestrate, "do_source",
                        lambda *a, **k: {"new": 0, "seen": 0, "errors": 0})
    monkeypatch.setattr(orchestrate, "do_match",
                        lambda *a, **k: {"eligible": 0, "filtered": 0, "errored": 0})
    monkeypatch.setattr(orchestrate.tailor, "tailor_resume", lambda job, **k: {"stub": True})
    monkeypatch.setattr(orchestrate.tailor, "cover_letter", lambda job, **k: "cover")
    monkeypatch.setattr(orchestrate.render, "render_resume", lambda t, **k: "/tmp/resume.pdf")
    monkeypatch.setattr(orchestrate.render, "render_cover_letter",
                        lambda *a, **k: "/tmp/cover.pdf")
    monkeypatch.setattr(guardrails, "apply_jitter_enabled", lambda: False)

    from careerops.apply._driver import _mark_submit_clicked as real_mark_submit_clicked

    def fake_apply(job, tailored, resume_path, cover_path=None, dry_run=True):
        # Simulate the REAL driver: the write-ahead marker is written via its
        # OWN separate db.connect() (exactly like apply/_driver.py does),
        # immediately "before" the (simulated) submit click.
        marker_id = real_mark_submit_clicked(job)
        assert marker_id is not None, (
            f"write-ahead marker was NOT durably written for {job['company']} "
            "-- the double-submit guard was silently OFF for this job"
        )
        return ApplyResult(status="submitted", note="ok", marker_id=marker_id)

    import careerops.apply as apply_mod
    monkeypatch.setattr(apply_mod, "apply_to", fake_apply)

    summary = orchestrate.run_pipeline(dry_run=False, cap_override=10, use_llm=False)

    assert summary["attempted"] == 2
    assert summary["outcomes"]["submitted"] == 2
    with db.connect(tmpdb) as conn:
        rows = {r["company"]: dict(r) for r in db.applications_on(conn, guardrails.today())}
    assert rows["A"]["status"] == "submitted"
    assert rows["B"]["status"] == "submitted"
    # Exactly one application row per job (marker finalized in place, no
    # stray extra 'submit_clicked' row left counting against caps/dedup).
    with db.connect(tmpdb) as conn:
        all_rows = conn.execute(
            "SELECT job_id, COUNT(*) AS n FROM applications GROUP BY job_id"
        ).fetchall()
    assert all(r["n"] == 1 for r in all_rows)


# --------------------------------------------------------------------------- #
# Per-job wall-clock timeout: a hung apply_to() call must be abandoned after
# config.job_timeout_seconds() rather than hanging the whole run.
# --------------------------------------------------------------------------- #

def test_job_timeout_abandons_hung_apply(tmpdb, monkeypatch):
    _seed_eligible(tmpdb, [
        {"source": "greenhouse", "company": "HangCo", "title": "ML Engineer", "url": "u1"},
    ])
    monkeypatch.setattr(orchestrate, "do_source",
                        lambda *a, **k: {"new": 0, "seen": 0, "errors": 0})
    monkeypatch.setattr(orchestrate, "do_match",
                        lambda *a, **k: {"eligible": 0, "filtered": 0, "errored": 0})
    monkeypatch.setattr(orchestrate.tailor, "tailor_resume", lambda job, **k: {"stub": True})
    monkeypatch.setattr(orchestrate.tailor, "cover_letter", lambda job, **k: "cover")
    monkeypatch.setattr(orchestrate.render, "render_resume", lambda t, **k: "/tmp/resume.pdf")
    monkeypatch.setattr(orchestrate.render, "render_cover_letter",
                        lambda *a, **k: "/tmp/cover.pdf")
    monkeypatch.setattr(orchestrate.config, "job_timeout_seconds", lambda: 0.2)
    monkeypatch.setattr(orchestrate.config, "retry_max", lambda: 1)
    # This test isolates the config.job_timeout_seconds() mechanism itself;
    # zero out the code-wait buffer/floor (see _CODE_WAIT_BUFFER_S and
    # test_effective_timeout_exceeds_code_timeout in tests/test_retry.py for
    # dedicated coverage of that floor) so 0.2s is really the effective budget.
    monkeypatch.setattr(orchestrate, "_CODE_WAIT_BUFFER_S", 0)

    import time as _time

    def fake_apply(job, tailored, resume_path, cover_path=None, dry_run=True):
        _time.sleep(2)  # simulate a hung Playwright/Ollama/network call
        return ApplyResult(status="submitted")  # pragma: no cover -- never reached

    import careerops.apply as apply_mod
    monkeypatch.setattr(apply_mod, "apply_to", fake_apply)

    start = _time.monotonic()
    summary = orchestrate.run_pipeline(dry_run=True, cap_override=10, use_llm=False)
    elapsed = _time.monotonic() - start

    assert elapsed < 1.5, f"job timeout was not honored (took {elapsed:.2f}s)"
    assert summary["outcomes"]["failed"] == 1
    with db.connect(tmpdb) as conn:
        rows = db.applications_on(conn, guardrails.today())
    assert "timed out" in (rows[0]["note"] or "").lower()


# --------------------------------------------------------------------------- #
# Overall run ceiling: once config.run_timeout_seconds() elapses, remaining
# eligible jobs are deferred so a run always finishes and releases the lock.
# --------------------------------------------------------------------------- #

def test_run_timeout_ceiling_defers_remaining_jobs(tmpdb, monkeypatch):
    _seed_eligible(tmpdb, [
        {"source": "greenhouse", "company": "A", "title": "ML Engineer", "url": "u1"},
        {"source": "greenhouse", "company": "B", "title": "ML Engineer", "url": "u2"},
        {"source": "greenhouse", "company": "C", "title": "ML Engineer", "url": "u3"},
    ])
    monkeypatch.setattr(orchestrate, "do_source",
                        lambda *a, **k: {"new": 0, "seen": 0, "errors": 0})
    monkeypatch.setattr(orchestrate, "do_match",
                        lambda *a, **k: {"eligible": 0, "filtered": 0, "errored": 0})
    monkeypatch.setattr(orchestrate.tailor, "tailor_resume", lambda job, **k: {"stub": True})
    monkeypatch.setattr(orchestrate.tailor, "cover_letter", lambda job, **k: "cover")
    monkeypatch.setattr(orchestrate.render, "render_resume", lambda t, **k: "/tmp/resume.pdf")
    monkeypatch.setattr(orchestrate.render, "render_cover_letter",
                        lambda *a, **k: "/tmp/cover.pdf")
    # Ceiling reached before even the first job starts.
    monkeypatch.setattr(orchestrate.config, "run_timeout_seconds", lambda: 0)

    def fake_apply(job, tailored, resume_path, cover_path=None, dry_run=True):
        return ApplyResult(status="filled")  # pragma: no cover -- never reached

    import careerops.apply as apply_mod
    monkeypatch.setattr(apply_mod, "apply_to", fake_apply)

    summary = orchestrate.run_pipeline(dry_run=True, cap_override=10, use_llm=False)
    assert summary["attempted"] == 0
    assert summary["skips"]["skipped_run_timeout"] == 3


# --------------------------------------------------------------------------- #
# Verification window widened (2 -> 14 days default).
# --------------------------------------------------------------------------- #

def test_verify_submissions_default_window_widened():
    import inspect
    sig = inspect.signature(orchestrate.verify_submissions)
    assert sig.parameters["since_days"].default == 14


def test_verify_submissions_picks_up_five_day_old_row_by_default(tmpdb, monkeypatch):
    with db.connect(tmpdb) as conn:
        jid, _ = db.upsert_job(conn, {"source": "greenhouse", "company": "OldCo",
                                     "title": "RE", "url": "u1"})
        db.record_application(conn, {
            "job_id": jid, "dry_run": False, "status": "submitted",
            "outcome": "submitted", "applied_date": "2026-07-17",
        })

    monkeypatch.setattr(orchestrate.verify_email, "connect", lambda: (object(), None))
    monkeypatch.setattr(orchestrate.verify_email, "find_confirmation", lambda *a, **k: None)
    monkeypatch.setattr(orchestrate.guardrails, "today", lambda: "2026-07-22")

    summary = orchestrate.verify_submissions()  # no since_days override -> new 14-day default
    assert summary["checked"] == 1


# --------------------------------------------------------------------------- #
# Reclassification: a submit that was genuinely CLICKED (resolved_from_marker
# = 1) but finalized to needs_human/failed because the driver missed the
# on-page confirmation signal auto-recovers to 'submitted' once a genuine,
# attributable confirmation email is found (the Truveta job_id 10542 bug).
# --------------------------------------------------------------------------- #

def _rfc822(dt):
    return _email_utils.format_datetime(dt)


def _seed_marker_resolved(path, company, title, status, click_dt, applied_date, url=None):
    """A LIVE application row whose write-ahead submit marker was resolved
    (resolved_from_marker=1, i.e. a real submit button was truly clicked) to
    ``status``, with its click timestamp precisely controlled for the
    post-submit-time attribution check."""
    with db.connect(path) as conn:
        jid, _ = db.upsert_job(conn, {"source": "greenhouse", "company": company,
                                      "title": title, "url": url or f"u-{company}-{title}"})
        app_id = db.record_application(conn, {
            "job_id": jid, "dry_run": False, "status": status,
            "outcome": status, "applied_date": applied_date,
        })
        conn.execute(
            "UPDATE applications SET resolved_from_marker = 1, created_at = ? WHERE id = ?",
            (click_dt.timestamp(), app_id),
        )
    return jid, app_id


def _match_hit(msgid, dt, subject="Thank you for applying to Truveta",
              sender="jobs@greenhouse.io", confidence=0.9):
    return {"from": sender, "subject": subject, "date": _rfc822(dt),
            "message_id": msgid, "confidence": confidence}


def test_reclassify_marker_resolved_needs_human_with_post_submit_confirmation(tmpdb, monkeypatch):
    """(a) needs_human + resolved_from_marker=1 + a matching, post-submit
    confirmation email -> becomes submitted+verified."""
    click_dt = _dt.datetime(2026, 7, 26, 12, 0, 0, tzinfo=_dt.timezone.utc)
    email_dt = click_dt + _dt.timedelta(hours=1)
    jid, app_id = _seed_marker_resolved(tmpdb, "Truveta", "ML Engineer", "needs_human",
                                        click_dt, "2026-07-26")

    hit = _match_hit("<truveta-1@greenhouse-mail.io>", email_dt)
    monkeypatch.setattr(orchestrate.verify_email, "connect", lambda: (object(), None))
    monkeypatch.setattr(orchestrate.verify_email, "find_confirmation", lambda *a, **k: hit)
    monkeypatch.setattr(orchestrate.guardrails, "today", lambda: "2026-07-27")

    summary = orchestrate.verify_submissions()
    assert summary["reclassified"] == 1
    assert summary["verified"] == 1

    with db.connect(tmpdb) as conn:
        row = db.get_application(conn, app_id)
        assert row["status"] == "submitted"
        assert row["verified"] == 1
        assert row["confirmation_msgid"] == "<truveta-1@greenhouse-mail.io>"
        assert "reclassified" in (row["verify_note"] or "")
        job = db.get_job(conn, jid)
        assert job["status"] == "applied"


def test_reclassify_never_touches_needs_human_without_marker(tmpdb, monkeypatch):
    """(b) needs_human WITHOUT a write-ahead marker (resolved_from_marker=0 --
    the pre-submit gate blocked it before ever clicking submit) is never
    reclassified, even with a perfectly matching confirmation sitting in the
    inbox."""
    with db.connect(tmpdb) as conn:
        jid, _ = db.upsert_job(conn, {"source": "greenhouse", "company": "Truveta",
                                      "title": "ML Engineer", "url": "u-noclick"})
        app_id = db.record_application(conn, {
            "job_id": jid, "dry_run": False, "status": "needs_human",
            "outcome": "needs_human", "applied_date": "2026-07-26",
        })
        # resolved_from_marker left at its default (0) -- never clicked.

    email_dt = _dt.datetime(2026, 7, 26, 13, 0, 0, tzinfo=_dt.timezone.utc)
    hit = _match_hit("<truveta-2@greenhouse-mail.io>", email_dt)
    monkeypatch.setattr(orchestrate.verify_email, "connect", lambda: (object(), None))
    monkeypatch.setattr(orchestrate.verify_email, "find_confirmation", lambda *a, **k: hit)
    monkeypatch.setattr(orchestrate.guardrails, "today", lambda: "2026-07-27")

    summary = orchestrate.verify_submissions()
    assert summary["reclassified"] == 0

    with db.connect(tmpdb) as conn:
        row = db.get_application(conn, app_id)
        assert row["status"] == "needs_human"
        assert row["verified"] == 0


def test_reclassify_ignores_confirmation_predating_the_submit_click(tmpdb, monkeypatch):
    """(c) a confirmation email that arrived BEFORE the submit click cannot be
    evidence for it -- left needs_human."""
    click_dt = _dt.datetime(2026, 7, 26, 12, 0, 0, tzinfo=_dt.timezone.utc)
    stale_email_dt = click_dt - _dt.timedelta(hours=2)  # predates the click
    jid, app_id = _seed_marker_resolved(tmpdb, "Truveta", "ML Engineer", "needs_human",
                                        click_dt, "2026-07-26")

    hit = _match_hit("<truveta-3@greenhouse-mail.io>", stale_email_dt)
    monkeypatch.setattr(orchestrate.verify_email, "connect", lambda: (object(), None))
    monkeypatch.setattr(orchestrate.verify_email, "find_confirmation", lambda *a, **k: hit)
    monkeypatch.setattr(orchestrate.guardrails, "today", lambda: "2026-07-27")

    summary = orchestrate.verify_submissions()
    assert summary["reclassified"] == 0

    with db.connect(tmpdb) as conn:
        row = db.get_application(conn, app_id)
        assert row["status"] == "needs_human"
        assert row["verified"] == 0


def test_reclassify_same_company_ambiguity_verifies_at_most_one(tmpdb, monkeypatch):
    """(d) two same-company marker-resolved rows, only ONE confirmation
    msgid exists -> exactly ONE row is reclassified (the closer-in-time
    click), the other stays needs_human, and the msgid is not reused."""
    click_a = _dt.datetime(2026, 7, 26, 12, 0, 0, tzinfo=_dt.timezone.utc)
    click_b = _dt.datetime(2026, 7, 26, 9, 0, 0, tzinfo=_dt.timezone.utc)  # earlier click
    email_dt = click_a + _dt.timedelta(minutes=5)  # much closer to click_a

    jid_a, app_a = _seed_marker_resolved(tmpdb, "Anduril", "Engineer A", "needs_human",
                                        click_a, "2026-07-26", url="u-a")
    jid_b, app_b = _seed_marker_resolved(tmpdb, "Anduril", "Engineer B", "needs_human",
                                        click_b, "2026-07-26", url="u-b")

    hit = _match_hit("<anduril-1@greenhouse-mail.io>", email_dt, subject="Thank you for applying to Anduril")
    monkeypatch.setattr(orchestrate.verify_email, "connect", lambda: (object(), None))
    monkeypatch.setattr(orchestrate.verify_email, "find_confirmation", lambda *a, **k: hit)
    monkeypatch.setattr(orchestrate.guardrails, "today", lambda: "2026-07-27")

    summary = orchestrate.verify_submissions()
    assert summary["reclassified"] == 1

    with db.connect(tmpdb) as conn:
        row_a = db.get_application(conn, app_a)
        row_b = db.get_application(conn, app_b)
        statuses = {row_a["status"], row_b["status"]}
        assert statuses == {"submitted", "needs_human"}
        verified_rows = [r for r in (row_a, row_b) if r["verified"] == 1]
        assert len(verified_rows) == 1
        assert verified_rows[0]["id"] == app_a  # closer-in-time click wins
        # The msgid was consumed by exactly one row, never both.
        msgids = [r["confirmation_msgid"] for r in (row_a, row_b) if r["confirmation_msgid"]]
        assert msgids == ["<anduril-1@greenhouse-mail.io>"]


def test_reclassify_never_reuses_a_msgid_already_verified_on_another_row(tmpdb, monkeypatch):
    """(e) a confirmation msgid already stored on a VERIFIED row (from a past
    run) is never reused to reclassify a different application."""
    # A prior run already verified a 'submitted' row with this exact msgid.
    with db.connect(tmpdb) as conn:
        jid_prev, _ = db.upsert_job(conn, {"source": "greenhouse", "company": "Truveta",
                                           "title": "Prior Role", "url": "u-prior"})
        prev_id = db.record_application(conn, {
            "job_id": jid_prev, "dry_run": False, "status": "submitted",
            "outcome": "submitted", "applied_date": "2026-07-20",
        })
        db.mark_verified(conn, prev_id, True, note="already verified",
                         msgid="<truveta-shared@greenhouse-mail.io>")

    click_dt = _dt.datetime(2026, 7, 26, 12, 0, 0, tzinfo=_dt.timezone.utc)
    email_dt = click_dt + _dt.timedelta(hours=1)
    jid, app_id = _seed_marker_resolved(tmpdb, "Truveta", "New Role", "needs_human",
                                        click_dt, "2026-07-26", url="u-new")

    hit = _match_hit("<truveta-shared@greenhouse-mail.io>", email_dt)
    monkeypatch.setattr(orchestrate.verify_email, "connect", lambda: (object(), None))
    monkeypatch.setattr(orchestrate.verify_email, "find_confirmation", lambda *a, **k: hit)
    monkeypatch.setattr(orchestrate.guardrails, "today", lambda: "2026-07-27")

    summary = orchestrate.verify_submissions()
    assert summary["reclassified"] == 0

    with db.connect(tmpdb) as conn:
        row = db.get_application(conn, app_id)
        assert row["status"] == "needs_human"
        assert row["verified"] == 0


# --------------------------------------------------------------------------- #
# Per-application email: fires exactly once per LIVE application, carries the
# merged Q&A + resume attachment, and never crashes the apply on failure.
# --------------------------------------------------------------------------- #

def _setup_send_creds(monkeypatch):
    monkeypatch.setenv("SMTP_USERNAME", "you@example.com")
    monkeypatch.setenv("SMTP_APP_PASSWORD", "fake-app-password")
    monkeypatch.setenv("DIGEST_TO", "jane.doe@example.edu")


class _FakeSMTP:
    instances: list["_FakeSMTP"] = []

    def __init__(self, *args, **kwargs):
        self.sent = None
        _FakeSMTP.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def starttls(self, context=None):
        pass

    def login(self, user, pw):
        pass

    def send_message(self, msg):
        self.sent = msg


def test_run_pipeline_live_apply_sends_per_application_email(tmpdb, monkeypatch, tmp_path):
    _setup_send_creds(monkeypatch)
    _FakeSMTP.instances = []
    monkeypatch.setattr(orchestrate.digest.smtplib, "SMTP", _FakeSMTP)

    resume = tmp_path / "resume.pdf"
    resume.write_bytes(b"%PDF-1.4 resume")

    _seed_eligible(tmpdb, [
        {"source": "greenhouse", "company": "Acme", "title": "Research Engineer", "url": "u1"},
    ])
    monkeypatch.setattr(orchestrate, "do_source",
                        lambda *a, **k: {"new": 0, "seen": 0, "errors": 0})
    monkeypatch.setattr(orchestrate, "do_match",
                        lambda *a, **k: {"eligible": 0, "filtered": 0, "errored": 0})
    monkeypatch.setattr(orchestrate.tailor, "tailor_resume", lambda job, **k: {"stub": True})
    monkeypatch.setattr(orchestrate.tailor, "cover_letter", lambda job, **k: "cover")
    monkeypatch.setattr(orchestrate.render, "render_resume", lambda t, **k: str(resume))
    monkeypatch.setattr(orchestrate.render, "render_cover_letter",
                        lambda *a, **k: "/tmp/cover.pdf")

    def fake_apply(job, tailored, resume_path, cover_path=None, dry_run=True):
        return ApplyResult(
            status="submitted",
            answers={"Why do you want to work here?": "Great mission fit."},
            filled_fields={"First Name": "Jane", "Email": "jane@example.com"},
        )

    import careerops.apply as apply_mod
    monkeypatch.setattr(apply_mod, "apply_to", fake_apply)

    summary = orchestrate.run_pipeline(dry_run=False, cap_override=10, use_llm=False)
    assert summary["outcomes"]["submitted"] == 1

    assert len(_FakeSMTP.instances) == 1
    msg = _FakeSMTP.instances[0].sent
    assert msg["Subject"] == "Applied: Acme - Research Engineer"
    text_part = next(p for p in msg.walk() if p.get_content_type() == "text/plain")
    body = text_part.get_payload(decode=True).decode()
    assert "First Name -> Jane" in body
    assert "Why do you want to work here? -> Great mission fit." in body
    pdf_parts = [p for p in msg.walk() if p.get_content_type() == "application/pdf"]
    assert len(pdf_parts) == 1


def test_run_pipeline_dry_run_sends_no_email(tmpdb, monkeypatch, tmp_path):
    _setup_send_creds(monkeypatch)
    _FakeSMTP.instances = []
    monkeypatch.setattr(orchestrate.digest.smtplib, "SMTP", _FakeSMTP)

    _seed_eligible(tmpdb, [
        {"source": "greenhouse", "company": "Acme", "title": "Research Engineer", "url": "u1"},
    ])
    _stub_pipeline(monkeypatch, {"Acme": ApplyResult(status="filled")})

    orchestrate.run_pipeline(dry_run=True, cap_override=10, use_llm=False)
    assert _FakeSMTP.instances == []


def test_run_pipeline_feature_off_sends_no_email(tmpdb, monkeypatch, tmp_path):
    _setup_send_creds(monkeypatch)
    _FakeSMTP.instances = []
    monkeypatch.setattr(orchestrate.digest.smtplib, "SMTP", _FakeSMTP)
    monkeypatch.setattr(orchestrate.config, "per_application_email", lambda: False)

    _seed_eligible(tmpdb, [
        {"source": "greenhouse", "company": "Acme", "title": "Research Engineer", "url": "u1"},
    ])
    _stub_pipeline(monkeypatch, {"Acme": ApplyResult(status="submitted")})

    orchestrate.run_pipeline(dry_run=False, cap_override=10, use_llm=False)
    assert _FakeSMTP.instances == []


def test_run_pipeline_email_smtp_failure_does_not_crash_apply(tmpdb, monkeypatch):
    _setup_send_creds(monkeypatch)

    class _BoomSMTP:
        def __init__(self, *a, **k):
            raise OSError("network down")

    monkeypatch.setattr(orchestrate.digest.smtplib, "SMTP", _BoomSMTP)

    _seed_eligible(tmpdb, [
        {"source": "greenhouse", "company": "Acme", "title": "Research Engineer", "url": "u1"},
    ])
    _stub_pipeline(monkeypatch, {"Acme": ApplyResult(status="submitted")})

    summary = orchestrate.run_pipeline(dry_run=False, cap_override=10, use_llm=False)
    # The apply itself still succeeded and was recorded, despite the SMTP outage.
    assert summary["outcomes"]["submitted"] == 1


def test_apply_one_live_sends_per_application_email(tmpdb, monkeypatch, tmp_path):
    _setup_send_creds(monkeypatch)
    _FakeSMTP.instances = []
    monkeypatch.setattr(orchestrate.digest.smtplib, "SMTP", _FakeSMTP)

    resume = tmp_path / "resume.pdf"
    resume.write_bytes(b"%PDF-1.4 resume")

    ids = _seed_eligible(tmpdb, [
        {"source": "greenhouse", "company": "Acme", "title": "Research Engineer", "url": "u1"},
    ])
    monkeypatch.setattr(orchestrate.tailor, "tailor_resume", lambda job, **k: {"stub": True})
    monkeypatch.setattr(orchestrate.tailor, "cover_letter", lambda job, **k: "cover")
    monkeypatch.setattr(orchestrate.render, "render_resume", lambda t, **k: str(resume))
    monkeypatch.setattr(orchestrate.render, "render_cover_letter",
                        lambda *a, **k: "/tmp/cover.pdf")

    def fake_apply(job, tailored, resume_path, cover_path=None, dry_run=True,
                  code_timeout=180):
        return ApplyResult(
            status="submitted",
            answers={"Sponsorship required?": "No"},
            filled_fields={"Email": "jane@example.com"},
        )

    import careerops.apply as apply_mod
    monkeypatch.setattr(apply_mod, "apply_to", fake_apply)

    info = orchestrate.apply_one(ids[0], dry_run=False)
    assert info["ok"] is True and info["status"] == "submitted"
    assert len(_FakeSMTP.instances) == 1
    msg = _FakeSMTP.instances[0].sent
    assert msg["Subject"] == "Applied: Acme - Research Engineer"


def test_apply_one_dry_run_sends_no_email(tmpdb, monkeypatch, tmp_path):
    _setup_send_creds(monkeypatch)
    _FakeSMTP.instances = []
    monkeypatch.setattr(orchestrate.digest.smtplib, "SMTP", _FakeSMTP)

    resume = tmp_path / "resume.pdf"
    resume.write_bytes(b"%PDF-1.4 resume")

    ids = _seed_eligible(tmpdb, [
        {"source": "greenhouse", "company": "Acme", "title": "Research Engineer", "url": "u1"},
    ])
    monkeypatch.setattr(orchestrate.tailor, "tailor_resume", lambda job, **k: {"stub": True})
    monkeypatch.setattr(orchestrate.tailor, "cover_letter", lambda job, **k: "cover")
    monkeypatch.setattr(orchestrate.render, "render_resume", lambda t, **k: str(resume))
    monkeypatch.setattr(orchestrate.render, "render_cover_letter",
                        lambda *a, **k: "/tmp/cover.pdf")

    def fake_apply(job, tailored, resume_path, cover_path=None, dry_run=True,
                  code_timeout=180):
        return ApplyResult(status="filled")

    import careerops.apply as apply_mod
    monkeypatch.setattr(apply_mod, "apply_to", fake_apply)

    info = orchestrate.apply_one(ids[0], dry_run=True)
    assert info["ok"] is True
    assert _FakeSMTP.instances == []


def test_apply_one_live_needs_human_sends_email(tmpdb, monkeypatch, tmp_path):
    """Bug 2 regression: a LIVE apply-one that ends needs_human (e.g. submit
    clicked but no confirmation signal, or submit button never found) must
    still send exactly one per-application email -- not just the submitted
    outcome."""
    _setup_send_creds(monkeypatch)
    _FakeSMTP.instances = []
    monkeypatch.setattr(orchestrate.digest.smtplib, "SMTP", _FakeSMTP)

    resume = tmp_path / "resume.pdf"
    resume.write_bytes(b"%PDF-1.4 resume")

    ids = _seed_eligible(tmpdb, [
        {"source": "greenhouse", "company": "Cohere", "title": "Research Engineer", "url": "u1"},
    ])
    monkeypatch.setattr(orchestrate.tailor, "tailor_resume", lambda job, **k: {"stub": True})
    monkeypatch.setattr(orchestrate.tailor, "cover_letter", lambda job, **k: "cover")
    monkeypatch.setattr(orchestrate.render, "render_resume", lambda t, **k: str(resume))
    monkeypatch.setattr(orchestrate.render, "render_cover_letter",
                        lambda *a, **k: "/tmp/cover.pdf")

    def fake_apply(job, tailored, resume_path, cover_path=None, dry_run=True,
                  code_timeout=180):
        return ApplyResult(
            status="needs_human",
            note="submit clicked but NO confirmation signal detected",
            marker_id=None,
        )

    import careerops.apply as apply_mod
    monkeypatch.setattr(apply_mod, "apply_to", fake_apply)

    info = orchestrate.apply_one(ids[0], dry_run=False)
    assert info["ok"] is True and info["status"] == "needs_human"
    assert len(_FakeSMTP.instances) == 1
    msg = _FakeSMTP.instances[0].sent
    assert msg["Subject"] == "NOT submitted - needs you: Cohere - Research Engineer"


def test_apply_one_live_failed_sends_email(tmpdb, monkeypatch, tmp_path):
    """Bug 2 regression: a LIVE apply-one that ends failed (retry budget
    exhausted / validation errors) must still send exactly one
    per-application email."""
    _setup_send_creds(monkeypatch)
    _FakeSMTP.instances = []
    monkeypatch.setattr(orchestrate.digest.smtplib, "SMTP", _FakeSMTP)

    resume = tmp_path / "resume.pdf"
    resume.write_bytes(b"%PDF-1.4 resume")

    ids = _seed_eligible(tmpdb, [
        {"source": "greenhouse", "company": "Harvey", "title": "Research Engineer", "url": "u1"},
    ])
    monkeypatch.setattr(orchestrate.tailor, "tailor_resume", lambda job, **k: {"stub": True})
    monkeypatch.setattr(orchestrate.tailor, "cover_letter", lambda job, **k: "cover")
    monkeypatch.setattr(orchestrate.render, "render_resume", lambda t, **k: str(resume))
    monkeypatch.setattr(orchestrate.render, "render_cover_letter",
                        lambda *a, **k: "/tmp/cover.pdf")
    monkeypatch.setattr(orchestrate.config, "retry_max", lambda: 1)

    def fake_apply(job, tailored, resume_path, cover_path=None, dry_run=True,
                  code_timeout=180):
        return ApplyResult(
            status="failed",
            note="submit attempted but validation errors detected: please provide",
        )

    import careerops.apply as apply_mod
    monkeypatch.setattr(apply_mod, "apply_to", fake_apply)

    info = orchestrate.apply_one(ids[0], dry_run=False)
    assert info["ok"] is True and info["status"] == "failed"
    assert len(_FakeSMTP.instances) == 1
    msg = _FakeSMTP.instances[0].sent
    assert msg["Subject"] == "NOT submitted - failed: Harvey - Research Engineer"


def test_apply_one_feature_off_sends_no_email(tmpdb, monkeypatch, tmp_path):
    _setup_send_creds(monkeypatch)
    _FakeSMTP.instances = []
    monkeypatch.setattr(orchestrate.digest.smtplib, "SMTP", _FakeSMTP)
    monkeypatch.setattr(orchestrate.config, "per_application_email", lambda: False)

    resume = tmp_path / "resume.pdf"
    resume.write_bytes(b"%PDF-1.4 resume")

    ids = _seed_eligible(tmpdb, [
        {"source": "greenhouse", "company": "Acme", "title": "Research Engineer", "url": "u1"},
    ])
    monkeypatch.setattr(orchestrate.tailor, "tailor_resume", lambda job, **k: {"stub": True})
    monkeypatch.setattr(orchestrate.tailor, "cover_letter", lambda job, **k: "cover")
    monkeypatch.setattr(orchestrate.render, "render_resume", lambda t, **k: str(resume))
    monkeypatch.setattr(orchestrate.render, "render_cover_letter",
                        lambda *a, **k: "/tmp/cover.pdf")

    def fake_apply(job, tailored, resume_path, cover_path=None, dry_run=True,
                  code_timeout=180):
        return ApplyResult(status="submitted")

    import careerops.apply as apply_mod
    monkeypatch.setattr(apply_mod, "apply_to", fake_apply)

    info = orchestrate.apply_one(ids[0], dry_run=False)
    assert info["ok"] is True and info["status"] == "submitted"
    assert _FakeSMTP.instances == []


def test_notify_application_prints_visible_status_sent(monkeypatch):
    """Bug 2 diagnosability: a successful send prints a visible confirmation
    line (previously nothing was printed on success at all)."""
    monkeypatch.setattr(orchestrate.config, "per_application_email", lambda: True)
    monkeypatch.setattr(orchestrate.digest, "send_application_email",
                        lambda app: {"sent": True, "reason": None, "attachments": 1})
    out = []
    monkeypatch.setattr(orchestrate.console, "print", lambda *a, **k: out.append(str(a)))
    orchestrate._notify_application({"company": "Acme", "title": "RE"}, "submitted", "", False)
    assert any("email sent" in line for line in out)


def test_notify_application_prints_visible_status_skipped(monkeypatch):
    """Bug 2 diagnosability: a skip for ANY reason (including SMTP creds not
    configured) is now always printed -- a prior version specifically
    suppressed exactly the 'SMTP app password not set' reason, which is what
    made a real misconfigured .env indistinguishable from a silent bug."""
    monkeypatch.setattr(orchestrate.config, "per_application_email", lambda: True)
    monkeypatch.setattr(
        orchestrate.digest, "send_application_email",
        lambda app: {"sent": False,
                     "reason": "SMTP app password not set (TODO in .env)",
                     "attachments": 0},
    )
    out = []
    monkeypatch.setattr(orchestrate.console, "print", lambda *a, **k: out.append(str(a)))
    orchestrate._notify_application({"company": "Acme", "title": "RE"}, "submitted", "", False)
    assert any("email skipped" in line and "SMTP app password not set" in line for line in out)


def test_tailor_failure_still_notifies_when_live(tmpdb, monkeypatch):
    """Even a live application that fails before ever reaching apply_to (a
    tailor/render crash) is a recorded application and gets notified."""
    _setup_send_creds(monkeypatch)
    _FakeSMTP.instances = []
    monkeypatch.setattr(orchestrate.digest.smtplib, "SMTP", _FakeSMTP)

    _seed_eligible(tmpdb, [
        {"source": "greenhouse", "company": "BadRender", "title": "ML Engineer", "url": "u1"},
    ])
    monkeypatch.setattr(orchestrate, "do_source",
                        lambda *a, **k: {"new": 0, "seen": 0, "errors": 0})
    monkeypatch.setattr(orchestrate, "do_match",
                        lambda *a, **k: {"eligible": 0, "filtered": 0, "errored": 0})
    monkeypatch.setattr(orchestrate.tailor, "tailor_resume", lambda job, **k: {"stub": True})
    monkeypatch.setattr(orchestrate.tailor, "cover_letter", lambda job, **k: "cover")

    def boom(*a, **k):
        raise ValueError("no PDF engine")
    monkeypatch.setattr(orchestrate.render, "render_resume", boom)

    summary = orchestrate.run_pipeline(dry_run=False, cap_override=10, use_llm=False)
    assert summary["outcomes"]["failed"] == 1
    assert len(_FakeSMTP.instances) == 1
    msg = _FakeSMTP.instances[0].sent
    assert msg["Subject"] == "NOT submitted - failed: BadRender - ML Engineer"


def test_tailor_failure_recorded_not_crashing(tmpdb, monkeypatch):
    _seed_eligible(tmpdb, [
        {"source": "greenhouse", "company": "BadRender", "title": "ML Engineer", "url": "u1"},
    ])
    _stub_pipeline(monkeypatch, {"BadRender": ApplyResult(status="filled")})

    def boom(*a, **k):
        raise ValueError("no PDF engine")
    monkeypatch.setattr(orchestrate.render, "render_resume", boom)

    summary = orchestrate.run_pipeline(dry_run=True, cap_override=10, use_llm=False)
    assert summary["outcomes"]["failed"] == 1
    assert summary["attempted"] == 1
    with db.connect(tmpdb) as conn:
        row = conn.execute("SELECT status, outcome, note FROM applications").fetchone()
    assert row["status"] == "failed" and row["outcome"] == "failed"
    assert "no PDF engine" in row["note"]
