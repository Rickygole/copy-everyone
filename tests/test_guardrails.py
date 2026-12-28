"""Tests for the submit-gating safety logic."""

import os
import tempfile

import pytest

from careerops import db, guardrails, paths


def test_dry_run_never_allows_submit():
    allowed, reason = guardrails.submit_allowed(dry_run=True)
    assert allowed is False and "dry-run" in reason


def test_live_blocked_without_env(monkeypatch):
    monkeypatch.setattr(guardrails, "kill_switch_active", lambda: False)
    monkeypatch.setattr(guardrails, "live_submit_enabled", lambda: False)
    allowed, reason = guardrails.submit_allowed(dry_run=False)
    assert allowed is False and "ALLOW_LIVE_SUBMIT" in reason


def test_kill_switch_blocks_even_when_enabled(monkeypatch):
    monkeypatch.setattr(guardrails, "kill_switch_active", lambda: True)
    monkeypatch.setattr(guardrails, "live_submit_enabled", lambda: True)
    allowed, reason = guardrails.submit_allowed(dry_run=False)
    assert allowed is False and "kill switch" in reason


def test_live_allowed_when_all_conditions_met(monkeypatch):
    monkeypatch.setattr(guardrails, "kill_switch_active", lambda: False)
    monkeypatch.setattr(guardrails, "live_submit_enabled", lambda: True)
    allowed, _ = guardrails.submit_allowed(dry_run=False)
    assert allowed is True


# --------------------------------------------------------------------------- #
# can_apply: company blocklist is the SINGLE authority (fix: apply_one used to
# bypass it entirely -- it only lived in run_pipeline's loop).
# --------------------------------------------------------------------------- #

@pytest.fixture()
def tmpdb(monkeypatch):
    d = tempfile.mkdtemp()
    monkeypatch.setenv("CAREEROPS_ROOT", d)
    path = os.path.join(d, "test.db")
    db.init_db(path)
    return path


def test_is_blocklisted_matches_real_config():
    # Anthropic is on the real config/search.yaml blocklist.
    assert guardrails.is_blocklisted("Anthropic") is True
    assert guardrails.is_blocklisted("anthropic") is True  # case-insensitive
    assert guardrails.is_blocklisted("OtherCo") is False


# --------------------------------------------------------------------------- #
# is_blocklisted must be token/substring/alnum-aware, not a brittle exact
# match -- a real ATS often lists the FULL legal entity name ("Meta
# Platforms", "Apple Inc.", "Microsoft Corporation", "Anthropic PBC"), not the
# bare blocklisted name.
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("company", [
    "Meta Platforms",
    "Meta Platforms, Inc.",
    "Apple Inc.",
    "Apple Inc",
    "Microsoft Corporation",
    "MICROSOFT CORPORATION",
    "Anthropic PBC",
    "Anthropic, PBC",
])
def test_is_blocklisted_matches_legal_entity_variants(company):
    assert guardrails.is_blocklisted(company) is True


@pytest.mark.parametrize("company", [
    "Metabase",       # unrelated company -- must NOT false-positive on "meta"
    "Applecart",      # unrelated -- must NOT false-positive on "apple"
    "Microsofting Co",  # unrelated compound word
    "OtherCo",
    "",
])
def test_is_blocklisted_does_not_false_positive_on_compound_words(company):
    assert guardrails.is_blocklisted(company) is False


def test_drive_form_refuses_blocklisted_company_even_called_directly(tmp_path, monkeypatch):
    """Defense-in-depth: drive_form itself must refuse to click submit for a
    blocklisted company, even if called directly (bypassing guardrails.can_apply
    upstream)."""
    pytest.importorskip("playwright")
    from playwright.sync_api import sync_playwright

    try:
        with sync_playwright() as pw:
            b = pw.chromium.launch(headless=True)
            b.close()
    except Exception:
        pytest.skip("Playwright/Chromium not available")

    from pathlib import Path as _Path

    from careerops.apply._driver import FormSpec, drive_form

    fix = _Path(__file__).parent / "fixtures" / "apply" / "greenhouse_form.html"
    url = fix.resolve().as_uri()
    resume = tmp_path / "resume.pdf"
    resume.write_bytes(b"%PDF-1.4\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF\n")

    monkeypatch.setenv("CAREEROPS_ALLOW_LIVE_SUBMIT", "true")
    spec = FormSpec(ats="greenhouse", resume_input="input[type=file]",
                    submit_button="#submit_app, button[type=submit]",
                    success_selector="#confirmation")
    # Anthropic is on the real config/search.yaml blocklist -- this must
    # refuse to submit even though CAREEROPS_ALLOW_LIVE_SUBMIT=true and no
    # upstream guardrails.can_apply call happened at all.
    job = {"company": "Anthropic PBC", "external_id": "blocklist-guard",
          "apply_url": url}
    res = drive_form(job, spec, resume, dry_run=False)
    assert res.status != "submitted"
    assert "blocklist" in (res.note or "").lower()


def test_can_apply_refuses_blocklisted_company(tmpdb):
    with db.connect(tmpdb) as conn:
        jid, _ = db.upsert_job(conn, {"source": "greenhouse", "company": "Anthropic",
                                     "title": "Research Engineer", "url": "u1"})
        row = db.get_job(conn, jid)
        ok, why = guardrails.can_apply(conn, row, dry_run=True)
        assert ok is False
        assert "blocklist" in why.lower()


def test_can_apply_allows_non_blocklisted_company(tmpdb):
    with db.connect(tmpdb) as conn:
        jid, _ = db.upsert_job(conn, {"source": "greenhouse", "company": "OtherCo",
                                     "title": "Research Engineer", "url": "u1"})
        row = db.get_job(conn, jid)
        ok, _ = guardrails.can_apply(conn, row, dry_run=True)
        assert ok is True


# --------------------------------------------------------------------------- #
# Auto-apply gate: only driver-hardened ATSes (AUTO_APPLY_ATS) are ever
# auto-applied. Workable/SmartRecruiters/Recruitee are sourcing/discovery
# only (their apply forms are not driver-hardened) -- can_apply refuses them,
# same authority that refuses a blocklisted company, so no path (apply_one
# included) can bypass this by calling apply differently.
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("ats", ["workable", "smartrecruiters", "recruitee"])
def test_can_apply_refuses_unsupported_ats(tmpdb, ats):
    with db.connect(tmpdb) as conn:
        jid, _ = db.upsert_job(conn, {"source": ats, "company": "OtherCo",
                                     "title": "Research Engineer", "url": "u1"})
        row = db.get_job(conn, jid)
        ok, why = guardrails.can_apply(conn, row, dry_run=True)
        assert ok is False
        assert "recommend-only" in why
        assert ats in why


@pytest.mark.parametrize("ats", ["greenhouse", "lever", "ashby"])
def test_can_apply_allows_supported_ats(tmpdb, ats):
    with db.connect(tmpdb) as conn:
        jid, _ = db.upsert_job(conn, {"source": ats, "company": "OtherCo",
                                     "title": "Research Engineer", "url": "u1"})
        row = db.get_job(conn, jid)
        ok, _ = guardrails.can_apply(conn, row, dry_run=True)
        assert ok is True


def test_job_ats_prefers_source_column(tmpdb):
    with db.connect(tmpdb) as conn:
        jid, _ = db.upsert_job(conn, {"source": "workable", "company": "OtherCo",
                                     "title": "RE", "url": "u1",
                                     "apply_url": "https://boards.greenhouse.io/x"})
        row = db.get_job(conn, jid)
        assert guardrails.job_ats(row) == "workable"


def test_job_ats_falls_back_to_apply_url_host_when_source_blank(tmpdb):
    with db.connect(tmpdb) as conn:
        jid, _ = db.upsert_job(conn, {"source": "", "company": "OtherCo", "title": "RE",
                                     "url": "u1",
                                     "apply_url": "https://apply.workable.com/acme/j/1/apply"})
        row = db.get_job(conn, jid)
        assert guardrails.job_ats(row) == "workable"


def test_can_apply_refuses_open_submit_clicked_marker(tmpdb):
    """A LIVE submit that was clicked but never resolved (crash) must block a
    re-apply, not just a fully 'submitted' row."""
    with db.connect(tmpdb) as conn:
        jid, _ = db.upsert_job(conn, {"source": "greenhouse", "company": "OtherCo",
                                     "title": "RE", "url": "u1"})
        db.mark_submit_clicked(conn, jid)
        row = db.get_job(conn, jid)
        ok, why = guardrails.can_apply(conn, row, dry_run=False)
        assert ok is False
        assert "already applied" in why


# --------------------------------------------------------------------------- #
# company_room: dry-runs must not consume the LIVE per-company cap budget.
# --------------------------------------------------------------------------- #

def test_company_room_dry_run_does_not_consume_live_budget(tmpdb, monkeypatch):
    monkeypatch.setattr(guardrails, "caps", lambda: {"daily_cap": 50, "per_company_cap": 2})
    with db.connect(tmpdb) as conn:
        jid, _ = db.upsert_job(conn, {"source": "s", "company": "A", "title": "T", "url": "u"})
        date_str = guardrails.today()
        for _ in range(5):
            db.record_application(conn, {"job_id": jid, "dry_run": True, "status": "filled",
                                         "applied_date": date_str})
        # 5 dry-run rows exist, but the LIVE per-company room is unaffected.
        assert guardrails.company_room(conn, "A", date_str, dry_run=False) == 2
        assert guardrails.company_room(conn, "A", date_str, dry_run=True) == 0


def test_company_room_is_all_time_not_per_day(tmpdb, monkeypatch):
    """The per-company cap is 2 TOTAL, ever -- NOT 2 per calendar day. A run
    that crosses midnight must not get a fresh budget for a company already at
    the cap on a prior date (a real incident: one company received 4 live
    submits when a run crossed midnight)."""
    monkeypatch.setattr(guardrails, "caps", lambda: {"daily_cap": 50, "per_company_cap": 2})
    with db.connect(tmpdb) as conn:
        jid, _ = db.upsert_job(conn, {"source": "s", "company": "A", "title": "T", "url": "u"})
        # Two genuine LIVE submits YESTERDAY exhaust the all-time budget.
        for _ in range(2):
            db.record_application(conn, {"job_id": jid, "dry_run": False, "status": "submitted",
                                         "applied_date": "2026-08-05"})
        # TODAY (a different date) there is NO remaining room -- the cap is all-time.
        assert guardrails.company_room(conn, "A", "2026-08-06", dry_run=False) == 0
        # A brand-new company still has the full budget today.
        db.upsert_job(conn, {"source": "s", "company": "B", "title": "T", "url": "u2"})
        assert guardrails.company_room(conn, "B", "2026-08-06", dry_run=False) == 2


# --------------------------------------------------------------------------- #
# run_lock: exclusive, non-blocking, fail-fast double-submit guard.
# --------------------------------------------------------------------------- #

def test_run_lock_blocks_concurrent_acquisition(tmp_path):
    lock_path = tmp_path / ".run.lock"
    with guardrails.run_lock(lock_path):
        with pytest.raises(guardrails.RunLocked):
            with guardrails.run_lock(lock_path):
                pass  # pragma: no cover -- must never get here


def test_run_lock_releases_and_can_be_reacquired(tmp_path):
    lock_path = tmp_path / ".run.lock"
    with guardrails.run_lock(lock_path):
        pass
    # Released on exit -> a second (sequential) acquisition succeeds.
    with guardrails.run_lock(lock_path):
        pass


def test_run_lock_default_path_under_data_dir():
    # No explicit path -> DATA_DIR/.run.lock, and it is released after use.
    with guardrails.run_lock():
        assert (paths.DATA_DIR / ".run.lock").exists()
    with guardrails.run_lock():
        pass


# --------------------------------------------------------------------------- #
# Submit jitter: LIVE-only, env-toggleable, injectable range.
# --------------------------------------------------------------------------- #

def test_apply_jitter_enabled_defaults_on(monkeypatch):
    monkeypatch.delenv("CAREEROPS_APPLY_JITTER", raising=False)
    assert guardrails.apply_jitter_enabled() is True


def test_apply_jitter_can_be_disabled(monkeypatch):
    monkeypatch.setenv("CAREEROPS_APPLY_JITTER", "false")
    assert guardrails.apply_jitter_enabled() is False


def test_apply_jitter_seconds_within_range():
    import random as _random
    rng = _random.Random(42)
    for _ in range(20):
        s = guardrails.apply_jitter_seconds(rng)
        assert 30.0 <= s <= 180.0
