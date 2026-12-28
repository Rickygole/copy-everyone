"""Browser integration tests for the verification-code handoff in the driver.

Uses ONLY a local static HTML fixture over file:// (never a real employer site).
Skipped automatically if Playwright/Chromium can't launch here.
"""

from pathlib import Path

import pytest

from careerops.apply._driver import FormSpec, drive_form

FIX = Path(__file__).parent / "fixtures" / "apply"


def _chromium_ok() -> bool:
    try:
        from playwright.sync_api import sync_playwright
    except Exception:
        return False
    try:
        with sync_playwright() as pw:
            b = pw.chromium.launch(headless=True)
            b.close()
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _chromium_ok(),
                                reason="Playwright/Chromium not available")


def _url(name: str) -> str:
    return (FIX / name).resolve().as_uri()


def _resume(tmp_path: Path) -> Path:
    p = tmp_path / "resume.pdf"
    p.write_bytes(b"%PDF-1.4\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF\n")
    return p


SPEC = FormSpec(ats="test", resume_input="input[type=file]",
                submit_button="#submit_app, button[type=submit]",
                success_selector="#confirmation")


def test_code_supplied_completes_submission(tmp_path, monkeypatch):
    """A code written to the handoff file is filled and the flow verifies."""
    monkeypatch.setenv("CAREEROPS_ALLOW_LIVE_SUBMIT", "true")
    code_file = tmp_path / "verification_code.txt"
    code_file.write_text("739215\n")
    job = {"company": "TestCo", "external_id": "vc-ok",
           "apply_url": _url("verification_code_form.html")}
    res = drive_form(job, SPEC, _resume(tmp_path), dry_run=False,
                     code_timeout=10, code_file=code_file)
    assert res.status == "submitted", res.note
    assert res.filled_fields.get("_verification_code") == "739215"
    # The code was consumed from the handoff file.
    assert not code_file.exists()


def test_no_code_supplied_needs_human(tmp_path, monkeypatch):
    """No code within the timeout -> needs_human with the waiting note."""
    monkeypatch.setenv("CAREEROPS_ALLOW_LIVE_SUBMIT", "true")
    code_file = tmp_path / "verification_code.txt"  # never written
    job = {"company": "TestCo", "external_id": "vc-timeout",
           "apply_url": _url("verification_code_form.html")}
    res = drive_form(job, SPEC, _resume(tmp_path), dry_run=False,
                     code_timeout=1, code_file=code_file)
    assert res.status == "needs_human"
    assert "verification code" in res.note.lower()
    assert res.screenshot and Path(res.screenshot).exists()


def test_sms_code_required_returns_needs_human_immediately(tmp_path, monkeypatch):
    """An SMS/phone verification step is never polled -- this pipeline only
    auto-fetches EMAIL codes, so it bails out immediately as a hard block
    instead of waiting out `code_timeout` seconds for a code that can never
    arrive via the file handoff or IMAP."""
    import time

    monkeypatch.setenv("CAREEROPS_ALLOW_LIVE_SUBMIT", "true")
    job = {"company": "TestCo", "external_id": "sms-1",
           "apply_url": _url("sms_verification_form.html")}
    start = time.monotonic()
    res = drive_form(job, SPEC, _resume(tmp_path), dry_run=False,
                     code_timeout=30, code_file=tmp_path / "verification_code.txt")
    elapsed = time.monotonic() - start
    assert res.status == "needs_human", res.note
    assert res.hard_block == "sms_verification"
    assert "email-only" in res.note.lower()
    assert res.screenshot and Path(res.screenshot).exists()
    # Must return promptly -- nowhere near the 30s poll timeout.
    assert elapsed < 15, f"drive_form hung waiting for an SMS code ({elapsed:.1f}s)"


def test_greenhouse_security_code_page_completes_not_failed(tmp_path, monkeypatch):
    """Regression for the live 5-job bug: a Greenhouse-shaped security-code
    page (code field detected + emailed code auto-serviced) must complete as
    'submitted' via the thank-you page -- NEVER 'failed' on the code prompt's
    own instructional copy ("please provide the security code we emailed
    you") or its pristine per-field "*" required markers / "* indicates a
    required field" legend, which the original (hidden, not removed) form
    keeps in the DOM throughout the code step.
    """
    monkeypatch.setenv("CAREEROPS_ALLOW_LIVE_SUBMIT", "true")
    code_file = tmp_path / "verification_code.txt"
    code_file.write_text("482910\n")  # pre-written handoff -> no real IMAP hit
    gh_spec = FormSpec(ats="greenhouse", resume_input="input[type=file]",
                       submit_button="#submit_app, button[type=submit]",
                       success_selector="#confirmation")
    job = {"company": "Reddit", "external_id": "gh-code-1",
           "apply_url": _url("greenhouse_security_code_form.html")}
    res = drive_form(job, gh_spec, _resume(tmp_path), dry_run=False,
                     code_timeout=10, code_file=code_file)
    assert res.status == "submitted", res.note
    assert res.filled_fields.get("_verification_code") == "482910"
    assert not code_file.exists()  # consumed


def test_no_code_form_still_works(tmp_path, monkeypatch):
    """A form with no code step is unaffected (happy path preserved)."""
    monkeypatch.setenv("CAREEROPS_ALLOW_LIVE_SUBMIT", "true")
    gh_spec = FormSpec(ats="greenhouse", resume_input="input[type=file]",
                       submit_button="#submit_app, button[type=submit]",
                       success_selector="#confirmation")
    job = {"company": "TestCo", "external_id": "gh-nocode",
           "apply_url": _url("greenhouse_form.html")}
    res = drive_form(job, gh_spec, _resume(tmp_path), dry_run=False,
                     code_timeout=1)
    assert res.status == "submitted", res.note
    assert "_verification_code" not in res.filled_fields


def test_greenhouse_segmented_otp_autoadvance_completes(tmp_path, monkeypatch):
    """The real Greenhouse blocker: a SEGMENTED / multi-box OTP field (one
    single-character input per box, auto-advancing focus on input) must have
    the full emailed code entered box-by-box -- not dropped into a single
    field -- and the application must reach the thank-you page."""
    monkeypatch.setenv("CAREEROPS_ALLOW_LIVE_SUBMIT", "true")
    code_file = tmp_path / "verification_code.txt"
    code_file.write_text("uI6Gb7m6\n")  # mixed-case alphanumeric, like real emailed codes
    gh_spec = FormSpec(ats="greenhouse", resume_input="input[type=file]",
                       submit_button="#submit_app, button[type=submit]",
                       success_selector="#confirmation")
    job = {"company": "Cresta", "external_id": "gh-otp-1",
           "apply_url": _url("greenhouse_otp_code_form.html")}
    res = drive_form(job, gh_spec, _resume(tmp_path), dry_run=False,
                     code_timeout=10, code_file=code_file)
    assert res.status == "submitted", res.note
    assert res.filled_fields.get("_verification_code") == "uI6Gb7m6"
    assert not code_file.exists()  # consumed


def test_greenhouse_segmented_otp_no_autoadvance_falls_back_per_box(tmp_path, monkeypatch):
    """When the segmented OTP widget does NOT auto-advance focus on input,
    the per-box fallback (`fill` each box directly) must still get the whole
    code entered correctly."""
    monkeypatch.setenv("CAREEROPS_ALLOW_LIVE_SUBMIT", "true")
    code_file = tmp_path / "verification_code.txt"
    code_file.write_text("uI6Gb7m6\n")
    gh_spec = FormSpec(ats="greenhouse", resume_input="input[type=file]",
                       submit_button="#submit_app, button[type=submit]",
                       success_selector="#confirmation")
    job = {"company": "Cresta", "external_id": "gh-otp-2",
           "apply_url": _url("greenhouse_otp_code_form_no_autoadvance.html")}
    res = drive_form(job, gh_spec, _resume(tmp_path), dry_run=False,
                     code_timeout=10, code_file=code_file)
    assert res.status == "submitted", res.note
    assert res.filled_fields.get("_verification_code") == "uI6Gb7m6"
    assert not code_file.exists()


def test_genuine_validation_error_with_no_code_step_still_fails(tmp_path, monkeypatch):
    """A REAL validation error (no code step at all) must still be reported,
    NOT swallowed by the fix for the false-'failed' code-page bug.

    Its error markup happens to be present in the DOM from initial page load
    (behind display:none, revealed by the onsubmit handler) -- so the
    deterministic hard-correctness gate (Fix A -- see
    apply/abstention.deterministic_block) now catches it pre-submit, same as
    the plain validation_error.html fixture in test_apply_driver.py: never
    clicked, needs_human, hard_block='broken_form'."""
    monkeypatch.setenv("CAREEROPS_ALLOW_LIVE_SUBMIT", "true")
    gh_spec = FormSpec(ats="greenhouse", resume_input="input[type=file]",
                       submit_button="#submit_app, button[type=submit]",
                       success_selector="#confirmation")
    job = {"company": "TestCo", "external_id": "gh-real-error",
           "apply_url": _url("genuine_validation_error_form.html")}
    res = drive_form(job, gh_spec, _resume(tmp_path), dry_run=False,
                     code_timeout=1)
    assert res.status == "needs_human", res.note
    assert res.hard_block == "broken_form"
    assert res.marker_id is None
    assert "validation error" in res.note.lower()
