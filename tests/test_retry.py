"""Tests for the RETRY layer: orchestrate._apply_with_retries.

Covers the retry-count budget, the two hard "never retry" rules (a
write-ahead submit_clicked marker already set; a CAPTCHA/login-wall hard
block detected), and config.retry_max()'s back-compat default.
"""

import os
import tempfile

import pytest

from careerops import config, db, guardrails, orchestrate, paths
from careerops.apply.base import ApplyResult


@pytest.fixture()
def tmpdb(monkeypatch):
    path = os.path.join(tempfile.mkdtemp(), "test.db")
    monkeypatch.setattr(paths, "DB_PATH", path)
    db.init_db(path)
    return path


def _job(company="Acme"):
    return {"id": 1, "company": company, "title": "ML Engineer", "source": "greenhouse"}


# --------------------------------------------------------------------------- #
# config.retry_max()
# --------------------------------------------------------------------------- #

def test_retry_max_reads_search_yaml_key(monkeypatch):
    monkeypatch.setattr(config, "search", lambda: {"retry_max": 3})
    assert config.retry_max() == 3


def test_retry_max_defaults_to_5_when_key_absent(monkeypatch):
    # Back-compat: an existing search.yaml without `retry_max:` must not break.
    monkeypatch.setattr(config, "search", lambda: {})
    assert config.retry_max() == 5


def test_retry_max_never_below_1(monkeypatch):
    monkeypatch.setattr(config, "search", lambda: {"retry_max": 0})
    assert config.retry_max() >= 1


# --------------------------------------------------------------------------- #
# _apply_with_retries: the retry budget itself.
# --------------------------------------------------------------------------- #

def test_retries_recoverable_failure_up_to_limit(monkeypatch):
    monkeypatch.setattr(orchestrate.config, "retry_max", lambda: 3)
    calls = {"n": 0}

    def fake_apply(job, tailored, resume_path, cover_path=None, dry_run=True,
                  code_timeout=180):
        calls["n"] += 1
        return ApplyResult(status="needs_human", note="not submitted: fields empty")

    import careerops.apply as apply_mod
    monkeypatch.setattr(apply_mod, "apply_to", fake_apply)

    result, attempts = orchestrate._apply_with_retries(
        _job(), {}, "/tmp/r.pdf", None, dry_run=True)

    assert attempts == 3
    assert calls["n"] == 3
    assert result.status == "needs_human"


def test_deterministic_needs_human_with_missing_fields_not_retried(monkeypatch):
    # A needs_human carrying `missing_fields` is DETERMINISTIC -- a truthfully-
    # unanswerable required field is identically empty on every retry -- so it
    # must NOT consume the retry budget (up to 5x wasted wall-clock), and must
    # not get a chance to re-roll the LLM into filling+submitting a field that
    # was honestly left blank. Attempts == 1.
    monkeypatch.setattr(orchestrate.config, "retry_max", lambda: 5)
    calls = {"n": 0}

    def fake_apply(job, tailored, resume_path, cover_path=None, dry_run=True,
                  code_timeout=180):
        calls["n"] += 1
        return ApplyResult(
            status="needs_human",
            note="not submitted: required fields empty after fill: Languages*",
            missing_fields=["Languages*"])

    import careerops.apply as apply_mod
    monkeypatch.setattr(apply_mod, "apply_to", fake_apply)
    result, attempts = orchestrate._apply_with_retries(
        _job(), {}, "/tmp/r.pdf", None, dry_run=True)
    assert attempts == 1, "deterministic needs_human must not be retried"
    assert calls["n"] == 1
    assert result.status == "needs_human"


def test_stops_retrying_once_recovered(monkeypatch):
    monkeypatch.setattr(orchestrate.config, "retry_max", lambda: 5)
    calls = {"n": 0}

    def fake_apply(job, tailored, resume_path, cover_path=None, dry_run=True,
                  code_timeout=180):
        calls["n"] += 1
        if calls["n"] < 3:
            return ApplyResult(status="failed", note="transient DOM error")
        return ApplyResult(status="submitted", note="submitted (verified)")

    import careerops.apply as apply_mod
    monkeypatch.setattr(apply_mod, "apply_to", fake_apply)

    result, attempts = orchestrate._apply_with_retries(
        _job(), {}, "/tmp/r.pdf", None, dry_run=False)

    assert attempts == 3  # stopped as soon as it succeeded, not the full budget
    assert result.status == "submitted"


def test_no_retry_once_submit_clicked_marker_set(monkeypatch):
    """The write-ahead marker (submit already clicked) must NEVER be retried,
    even though the final status is a retryable-looking failed/needs_human --
    re-opening the job and clicking submit again risks a double submit."""
    monkeypatch.setattr(orchestrate.config, "retry_max", lambda: 5)
    calls = {"n": 0}

    def fake_apply(job, tailored, resume_path, cover_path=None, dry_run=True,
                  code_timeout=180):
        calls["n"] += 1
        # Simulates the driver: marker written, click succeeded, but no
        # confirmation signal was detected afterwards -> unverified needs_human.
        return ApplyResult(status="needs_human",
                           note="submit clicked but NO confirmation signal detected",
                           marker_id=42)

    import careerops.apply as apply_mod
    monkeypatch.setattr(apply_mod, "apply_to", fake_apply)

    result, attempts = orchestrate._apply_with_retries(
        _job(), {}, "/tmp/r.pdf", None, dry_run=False)

    assert attempts == 1
    assert calls["n"] == 1
    assert result.marker_id == 42


def test_no_retry_on_captcha_hard_block(monkeypatch):
    """A CAPTCHA/login-wall hard block goes straight to the needs-you queue --
    retrying only serves the job another challenge and more bot signal."""
    monkeypatch.setattr(orchestrate.config, "retry_max", lambda: 5)
    calls = {"n": 0}

    def fake_apply(job, tailored, resume_path, cover_path=None, dry_run=True,
                  code_timeout=180):
        calls["n"] += 1
        return ApplyResult(status="needs_human",
                           note="CAPTCHA — human 10-second step required",
                           hard_block="captcha")

    import careerops.apply as apply_mod
    monkeypatch.setattr(apply_mod, "apply_to", fake_apply)

    result, attempts = orchestrate._apply_with_retries(
        _job(), {}, "/tmp/r.pdf", None, dry_run=True)

    assert attempts == 1
    assert calls["n"] == 1
    assert result.hard_block == "captcha"


def test_no_retry_on_closed_posting_or_url_unreachable_hard_block(monkeypatch):
    """FIX 13: a closed posting / DNS-unreachable URL is a deterministically
    dead, terminal outcome (status='failed', hard_block='posting_closed' or
    'url_unreachable') -- it must NEVER burn the full retry budget, exactly
    like a CAPTCHA/login-wall hard block, even though the status itself is
    'failed' rather than 'needs_human'."""
    monkeypatch.setattr(orchestrate.config, "retry_max", lambda: 5)
    for tag in ("posting_closed", "url_unreachable"):
        calls = {"n": 0}

        def fake_apply(job, tailored, resume_path, cover_path=None, dry_run=True,
                      code_timeout=180, _tag=tag):
            calls["n"] += 1
            return ApplyResult(status="failed", note=f"terminal: {_tag}",
                               hard_block=_tag)

        import careerops.apply as apply_mod
        monkeypatch.setattr(apply_mod, "apply_to", fake_apply)

        result, attempts = orchestrate._apply_with_retries(
            _job(), {}, "/tmp/r.pdf", None, dry_run=True)

        assert attempts == 1, tag
        assert calls["n"] == 1, tag
        assert result.hard_block == tag


def test_first_try_success_never_retries(monkeypatch):
    monkeypatch.setattr(orchestrate.config, "retry_max", lambda: 5)
    calls = {"n": 0}

    def fake_apply(job, tailored, resume_path, cover_path=None, dry_run=True,
                  code_timeout=180):
        calls["n"] += 1
        return ApplyResult(status="filled", note="dry filled")

    import careerops.apply as apply_mod
    monkeypatch.setattr(apply_mod, "apply_to", fake_apply)

    result, attempts = orchestrate._apply_with_retries(
        _job(), {}, "/tmp/r.pdf", None, dry_run=True)
    assert attempts == 1
    assert calls["n"] == 1


def test_exception_from_apply_to_is_treated_as_recoverable_failure(monkeypatch):
    monkeypatch.setattr(orchestrate.config, "retry_max", lambda: 2)

    def boom(*a, **k):
        raise RuntimeError("boom in ATS flow")

    import careerops.apply as apply_mod
    monkeypatch.setattr(apply_mod, "apply_to", boom)

    result, attempts = orchestrate._apply_with_retries(
        _job(), {}, "/tmp/r.pdf", None, dry_run=True)
    assert attempts == 2
    assert result.status == "failed"
    assert "boom in ATS flow" in result.note


# --------------------------------------------------------------------------- #
# Effective per-attempt timeout: must ALWAYS exceed code_timeout by
# _CODE_WAIT_BUFFER_S, regardless of config.job_timeout_seconds() -- root
# cause of the Greenhouse "email security code" incident (see orchestrate.py).
# --------------------------------------------------------------------------- #

def test_effective_timeout_exceeds_code_timeout(monkeypatch):
    # config.job_timeout_seconds() alone (240) equals a live code_timeout
    # (240) -- exactly the incident condition. The effective timeout passed
    # to _run_with_timeout must still be >= code_timeout + 180 (420).
    monkeypatch.setattr(orchestrate.config, "job_timeout_seconds", lambda: 240)
    monkeypatch.setattr(orchestrate.config, "retry_max", lambda: 5)

    captured: dict = {}

    def fake_run_with_timeout(fn, timeout_s):
        captured["timeout_s"] = timeout_s
        return ApplyResult(status="submitted", note="submitted (verified)")

    monkeypatch.setattr(orchestrate, "_run_with_timeout", fake_run_with_timeout)

    result, attempts = orchestrate._apply_with_retries(
        _job(), {}, "/tmp/r.pdf", None, dry_run=False, code_timeout=240)

    assert attempts == 1
    assert result.status == "submitted"
    assert captured["timeout_s"] >= 420, (
        f"effective timeout {captured['timeout_s']} must be >= code_timeout "
        "(240) + _CODE_WAIT_BUFFER_S (180) = 420"
    )


def test_effective_timeout_still_honors_a_generous_config_value(monkeypatch):
    # When config.job_timeout_seconds() is ALREADY generous (well above
    # code_timeout + buffer), the max() must not shrink it back down.
    monkeypatch.setattr(orchestrate.config, "job_timeout_seconds", lambda: 900)
    monkeypatch.setattr(orchestrate.config, "retry_max", lambda: 5)

    captured: dict = {}

    def fake_run_with_timeout(fn, timeout_s):
        captured["timeout_s"] = timeout_s
        return ApplyResult(status="submitted", note="submitted (verified)")

    monkeypatch.setattr(orchestrate, "_run_with_timeout", fake_run_with_timeout)

    orchestrate._apply_with_retries(
        _job(), {}, "/tmp/r.pdf", None, dry_run=False, code_timeout=30)

    assert captured["timeout_s"] == 900


# --------------------------------------------------------------------------- #
# Timeout double-submit guard: a timed-out attempt's result is synthetic and
# never carries marker_id, even if the abandoned worker thread had already
# clicked submit and written a write-ahead marker. Must never retry in that
# case -- must finalize as needs_human referencing the existing marker.
# --------------------------------------------------------------------------- #

def test_timeout_with_existing_marker_finalizes_needs_human_no_retry(tmpdb, monkeypatch):
    monkeypatch.setattr(orchestrate.config, "retry_max", lambda: 5)
    monkeypatch.setattr(orchestrate.config, "job_timeout_seconds", lambda: 240)

    with db.connect(tmpdb) as conn:
        jid, _ = db.upsert_job(conn, {"source": "greenhouse", "company": "Recursion",
                                      "title": "ML Engineer", "url": "u1"})
        marker_id = db.mark_submit_clicked(conn, jid)

    job = _job("Recursion")
    job["id"] = jid

    calls = {"n": 0}

    def fake_run_with_timeout(fn, timeout_s):
        # Exactly what _run_with_timeout returns on a real timeout: a
        # SYNTHETIC failed result with no marker_id -- even though (as
        # simulated above) the abandoned thread already wrote the marker.
        calls["n"] += 1
        return ApplyResult(status="failed",
                           note=f"apply timed out after {timeout_s:.0f}s")

    monkeypatch.setattr(orchestrate, "_run_with_timeout", fake_run_with_timeout)

    result, attempts = orchestrate._apply_with_retries(
        job, {}, "/tmp/r.pdf", None, dry_run=False, code_timeout=240)

    assert attempts == 1  # never retried -- no second _run_with_timeout call
    assert calls["n"] == 1
    assert result.status == "needs_human"
    assert result.marker_id == marker_id
    assert "not retried" in result.note.lower()
    assert "duplicate submit" in result.note.lower()
    # abstain_score is genuinely None on this synthetic result (see the
    # comment at this exact branch in orchestrate._apply_with_retries): the
    # real ApplyResult (with its computed abstain_* fields) only ever existed
    # inside the abandoned worker thread, which is never read back once its
    # timeout budget expires. Documented here so this is a known, intentional
    # gap rather than a silent one.
    assert result.abstain_score is None

    with db.connect(tmpdb) as conn:
        # The existing marker row is still open (caller finalizes it, not
        # _apply_with_retries itself) and no second application row exists.
        assert db.has_submit_clicked_marker(conn, jid) is True
        rows = conn.execute(
            "SELECT COUNT(*) AS n FROM applications WHERE job_id = ?", (jid,)
        ).fetchone()
        assert rows["n"] == 1


# --------------------------------------------------------------------------- #
# End-to-end via run_pipeline: attempts recorded on the DB row + note.
# --------------------------------------------------------------------------- #

def _seed_eligible(path, jobs):
    ids = []
    with db.connect(path) as conn:
        for j in jobs:
            jid, _ = db.upsert_job(conn, j)
            db.set_status(conn, jid, "eligible")
            ids.append(jid)
    return ids


def _stub_common(monkeypatch):
    monkeypatch.setattr(orchestrate, "do_source",
                        lambda *a, **k: {"new": 0, "seen": 0, "errors": 0})
    monkeypatch.setattr(orchestrate, "do_match",
                        lambda *a, **k: {"eligible": 0, "filtered": 0, "errored": 0})
    monkeypatch.setattr(orchestrate.tailor, "tailor_resume", lambda job, **k: {"stub": True})
    monkeypatch.setattr(orchestrate.tailor, "cover_letter", lambda job, **k: "cover")
    monkeypatch.setattr(orchestrate.render, "render_resume", lambda t, **k: "/tmp/resume.pdf")
    monkeypatch.setattr(orchestrate.render, "render_cover_letter",
                        lambda *a, **k: "/tmp/cover.pdf")


def test_run_pipeline_records_attempts_and_note_after_retries(tmpdb, monkeypatch):
    _seed_eligible(tmpdb, [
        {"source": "greenhouse", "company": "FlakyCo", "title": "ML Engineer", "url": "u1"},
    ])
    _stub_common(monkeypatch)
    monkeypatch.setattr(orchestrate.config, "retry_max", lambda: 3)
    calls = {"n": 0}

    def fake_apply(job, tailored, resume_path, cover_path=None, dry_run=True,
                  code_timeout=180):
        calls["n"] += 1
        return ApplyResult(status="failed", note="transient DOM error")

    import careerops.apply as apply_mod
    monkeypatch.setattr(apply_mod, "apply_to", fake_apply)

    summary = orchestrate.run_pipeline(dry_run=True, cap_override=10, use_llm=False)
    assert summary["outcomes"]["failed"] == 1
    assert calls["n"] == 3

    with db.connect(tmpdb) as conn:
        row = dict(db.applications_on(conn, guardrails.today())[0])
    assert row["attempts"] == 3
    assert "3 attempt" in row["note"]


def test_run_pipeline_hard_block_recorded_no_retry(tmpdb, monkeypatch):
    _seed_eligible(tmpdb, [
        {"source": "greenhouse", "company": "GateCo", "title": "ML Engineer", "url": "u1"},
    ])
    _stub_common(monkeypatch)
    monkeypatch.setattr(orchestrate.config, "retry_max", lambda: 5)
    calls = {"n": 0}

    def fake_apply(job, tailored, resume_path, cover_path=None, dry_run=True,
                  code_timeout=180):
        calls["n"] += 1
        return ApplyResult(status="needs_human", note="login/account wall detected",
                           hard_block="login_wall", screenshot="/tmp/shot.png",
                           url="https://gateco.example/apply")

    import careerops.apply as apply_mod
    monkeypatch.setattr(apply_mod, "apply_to", fake_apply)

    summary = orchestrate.run_pipeline(dry_run=True, cap_override=10, use_llm=False)
    assert summary["outcomes"]["needs_human"] == 1
    assert calls["n"] == 1  # never retried

    with db.connect(tmpdb) as conn:
        row = dict(db.applications_on(conn, guardrails.today())[0])
    assert row["hard_block"] == "login_wall"
    assert row["attempts"] == 1
