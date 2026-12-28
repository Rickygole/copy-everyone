"""Integration tests for the browser driver, using ONLY local static HTML
fixtures served over file:// — never a real employer site.

They exercise the honesty guarantees end to end:
  * dry-run fills + screenshots + stops (status 'filled'),
  * a live submit that reaches a thank-you page is verified ('submitted'),
  * a live submit with no confirmation is NOT reported as submitted
    ('needs_human'),
  * a live submit that surfaces validation errors -> 'failed'.

Skipped automatically if Playwright/Chromium can't launch in this environment.
"""

import os
import tempfile
from pathlib import Path

import pytest

from careerops import config, db, paths
from careerops.apply import _driver, conformal
from careerops.apply._driver import (
    FormSpec, drive_form, _normalize_greenhouse_apply_url)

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
    # A minimal valid-enough PDF header; content is irrelevant for file upload.
    p.write_bytes(b"%PDF-1.4\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF\n")
    return p


GH_SPEC = FormSpec(
    ats="greenhouse",
    resume_input="input[type=file]",
    submit_button="#submit_app, button[type=submit]",
    success_selector="#confirmation",
)


def _write_certified_greenhouse_model(epsilon: float = 0.99) -> None:
    """Write a REAL, CERTIFIED conformal model for ats="greenhouse" whose
    threshold (tau=0.0) is guaranteed to be met/exceeded by ANY score
    (score_features() is always >= 0) -- used by the Phase-2 (Option A)
    driver tests below to deterministically exercise the calibrated-and-
    certified codepath end to end, instead of the old Phase-1
    provisional_threshold=0.0 trick (which only worked against the now-
    superseded naive score>=threshold fallback -- see
    apply/abstention.py's _soft_decision / apply/conformal.py's module
    docstring for why an UNCERTIFIED stratum can no longer drive a block).
    """
    clean_features = {
        "n_required": 1, "missing_required_count": 0, "n_fields_filled": 1,
        "n_answers": 0, "n_answers_deterministic": 0, "n_answers_llm": 0,
        "frac_llm_answers": 0.0, "n_answers_empty": 0,
        "n_no_answer_demographic": 0, "resume_uploaded": True,
        "resume_required": False, "n_validation_errors_pre": 0,
    }
    rows = [{"features": clean_features, "label": "bad_fill", "ats": "greenhouse"}
            for _ in range(5)]
    model = conformal.calibrate(rows, epsilon=epsilon, created_at=0.0)
    stratum = model.strata["ats:greenhouse"]
    assert stratum.certified and stratum.tau == 0.0, stratum  # sanity on the helper itself

    paths.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    paths.MODEL_PATH.write_text(model.to_json(), encoding="utf-8")
    conformal.load_model.cache_clear()


def test_normalize_greenhouse_apply_url_repairs_company_hosted_pages():
    # A company-hosted Greenhouse page (JD page with no form, or an iframe-
    # embedded form) is rewritten to the direct embed application form so
    # drive_form has a fillable/submittable top-level form. Proven live:
    # Pinterest ("submit button not found") and Nuro ("no confirmation signal").
    p = _normalize_greenhouse_apply_url(
        {"external_id": "6121450", "company_token": "pinterest"},
        "https://www.pinterestcareers.com/jobs/?gh_jid=6121450")
    assert p == "https://job-boards.greenhouse.io/embed/job_app?for=pinterest&token=6121450"
    # gh_jid recovered from the URL query when external_id is absent.
    n = _normalize_greenhouse_apply_url(
        {"company_token": "nuro"},
        "https://nuro.ai/careersitem?gh_jid=5416913")
    assert n == "https://job-boards.greenhouse.io/embed/job_app?for=nuro&token=5416913"
    # No company token on file -> classic token-only embed.
    t = _normalize_greenhouse_apply_url(
        {"external_id": "999"}, "https://acme.com/careers?gh_jid=999")
    assert t == "https://boards.greenhouse.io/embed/job_app?token=999"


def test_normalize_greenhouse_apply_url_leaves_working_urls_untouched():
    # A URL already on *.greenhouse.io works today (e.g. Gusto) and must NOT be
    # rewritten -- only company-hosted pages are repaired.
    for u in ("https://job-boards.greenhouse.io/gusto/jobs/7656216",
              "https://boards.greenhouse.io/embed/job_app?token=123"):
        assert _normalize_greenhouse_apply_url(
            {"external_id": "7656216", "company_token": "gusto"}, u) == u
    # No resolvable gh_jid -> original URL returned unchanged.
    assert _normalize_greenhouse_apply_url(
        {}, "https://acme.com/careers/some-role") == "https://acme.com/careers/some-role"


def test_dry_run_fills_and_screenshots(tmp_path):
    job = {"company": "TestCo", "external_id": "gh-dry", "apply_url": _url("greenhouse_form.html")}
    res = drive_form(job, GH_SPEC, _resume(tmp_path), dry_run=True)
    assert res.status == "filled"
    # Known fields were filled from the profile.
    assert any("Jane" == v for v in res.filled_fields.values())
    assert res.filled_fields.get("_resume")
    # Screenshot proof exists on disk.
    assert res.screenshot and Path(res.screenshot).exists()


def test_dry_run_duplicate_esignature_labels_both_filled_with_real_name(tmp_path):
    """Regression for the real GRVTY incident: 'required fields empty after
    fill: Affirmation, Authorization and Acknowledgement'. TWO separate
    e-signature text fields share the bare label "Affirmation" (and another
    two share "Authorization and Acknowledgement") -- the label-collision
    de-dup guard in `_fill_text_fields` used to treat the SECOND occurrence of
    each as "already handled" and leave it blank. Both must now be filled,
    and with the candidate's real name (never the 'why interested' essay)."""
    job = {"company": "GRVTY", "external_id": "gh-esig",
           "apply_url": _url("greenhouse_esignature_form.html")}
    res = drive_form(job, GH_SPEC, _resume(tmp_path), dry_run=True)
    assert res.status == "filled", res.note
    assert not res.missing_fields, res.missing_fields
    values = list(res.filled_fields.values())
    # Both "Affirmation" controls AND both "Authorization and Acknowledgement"
    # controls got a real value -- never the essay bio.
    assert sum(1 for v in values if v == "Jane Doe") == 4


def test_dry_run_edu_year_number_fields_filled_with_real_dates(tmp_path):
    """Regression for the real Appier incident: 'required fields empty after
    fill: Start date year, End date year'. Both are `type="number"` inputs --
    the generic essay/free-text answer is non-numeric and silently rejected
    by the browser at every fill strategy, leaving them empty. Must be filled
    with the candidate's REAL degree years (never a guess, never the bio)."""
    job = {"company": "Appier", "external_id": "gh-edu-years",
           "apply_url": _url("greenhouse_edu_years_form.html")}
    res = drive_form(job, GH_SPEC, _resume(tmp_path), dry_run=True)
    assert res.status == "filled", res.note
    assert not res.missing_fields, res.missing_fields
    assert res.filled_fields.get("Start date year") == "2025"
    assert res.filled_fields.get("End date year") == "2026"


def test_dry_run_reference_fields_never_reuse_applicants_own_contact_info(tmp_path, monkeypatch):
    """Numbered reference CONTACT fields ("Reference 1/2 Name/Email/Phone")
    are text inputs filled by `_fill_text_fields`, which calls
    `map_label_to_value` DIRECTLY (not via `answer_for_field`) -- a plain
    label like "Reference 1 Phone" matches the GENERIC `phone` LABEL_HINT, so
    without the reference-slot guard in `_fill_text_fields` this would
    silently fill the applicant's OWN phone number into a DIFFERENT named
    person's contact field. Hermetic: force `references: []` (the real,
    git-ignored profile now carries real referees -- exercised by the sibling
    test below), so here every reference field must be left genuinely BLANK
    (-> needs_human), never Jane's own contact info."""
    monkeypatch.setattr(config, "profile", lambda: {
        "identity": {"full_name": "Jane Doe", "first_name": "Jane",
                     "last_name": "Doe", "email": "you@example.com",
                     "phone": "(555) 010-0100"},
        "address": {}, "links": {}, "work_authorization": {}, "eeo": {},
        "compensation": {}, "screener_defaults": {}, "screener": {},
        "references": [],
    })
    job = {"company": "TestCo", "external_id": "gh-ref-blank",
           "apply_url": _url("greenhouse_reference_fields_form.html")}
    res = drive_form(job, GH_SPEC, _resume(tmp_path), dry_run=True)
    # Every reference-slot field must be left genuinely blank (not present in
    # filled_fields at all) -- including "Reference 1 Email"/"Reference 1
    # Phone", which the applicant's OWN "Email *"/"Phone *" fields (correctly
    # filled with Jane's real contact info elsewhere on the form) must never
    # be confused with.
    for label in ("Reference 1 Name", "Reference 1 Email", "Reference 1 Phone",
                  "Reference 2 Name", "Reference 2 Email"):
        assert label not in res.filled_fields, (label, res.filled_fields)


def test_dry_run_reference_fields_filled_from_configured_referee(tmp_path, monkeypatch):
    """With a REAL configured referee, "Reference 1 ..." fields resolve to
    that person's own contact info (never fabricated, never the applicant's
    own) -- and the un-configured "Reference 2 ..." slot stays blank."""
    monkeypatch.setattr(config, "profile", lambda: {
        "identity": {"full_name": "Jane Doe", "first_name": "Jane",
                     "last_name": "Doe", "email": "you@example.com",
                     "phone": "(555) 010-0100"},
        "address": {}, "links": {}, "work_authorization": {}, "eeo": {},
        "compensation": {}, "screener_defaults": {}, "screener": {},
        "references": [
            {"name": "Jane Doe", "email": "jane@example.com",
             "phone": "555-123-4567"},
        ],
    })
    job = {"company": "TestCo", "external_id": "gh-ref-filled",
           "apply_url": _url("greenhouse_reference_fields_form.html")}
    res = drive_form(job, GH_SPEC, _resume(tmp_path), dry_run=True)
    assert res.filled_fields.get("Reference 1 Name") == "Jane Doe"
    assert res.filled_fields.get("Reference 1 Email") == "jane@example.com"
    assert res.filled_fields.get("Reference 1 Phone") == "555-123-4567"
    assert "Reference 2 Name" not in res.filled_fields
    assert "Reference 2 Email" not in res.filled_fields


def test_live_submit_verified_success(tmp_path, monkeypatch):
    monkeypatch.setenv("CAREEROPS_ALLOW_LIVE_SUBMIT", "true")
    job = {"company": "TestCo", "external_id": "gh-ok", "apply_url": _url("greenhouse_form.html")}
    res = drive_form(job, GH_SPEC, _resume(tmp_path), dry_run=False)
    assert res.status == "submitted", res.note
    assert "verified" in res.note.lower()
    assert res.screenshot and Path(res.screenshot).exists()
    # CRUCIAL INVARIANT (Fix A): the deterministic hard-correctness gate
    # (apply/abstention.deterministic_block) must NEVER trigger on a
    # complete, correct Greenhouse fill -- this is the proven happy path the
    # gate must not regress.
    assert res.hard_block is None


def test_deterministic_gate_resume_required_but_never_confirmed_uploaded_blocks(
        tmp_path, monkeypatch):
    """Fix A, condition (iii): a required résumé field with NO resume ever
    confirmed uploaded must block pre-submit -- distinct from (and NOT
    already caught by) the plain "was a resume_path given" check in
    _missing_required_live, which only looks at whether a path was PASSED
    IN, not whether the physical upload actually succeeded. Simulated here
    by pointing resume_path at a file that does not exist on disk: the
    upload's set_input_files() call fails (swallowed by drive_form's own
    try/except), so filled["_resume"] is never set, while `missing` stays
    empty because a (bad) resume_path was still given."""
    monkeypatch.setenv("CAREEROPS_ALLOW_LIVE_SUBMIT", "true")
    bad_resume = tmp_path / "does_not_exist.pdf"  # deliberately never written
    job = {"company": "TestCo", "external_id": "gh-noresume",
           "apply_url": _url("greenhouse_form.html")}
    res = drive_form(job, GH_SPEC, bad_resume, dry_run=False)
    assert res.status == "needs_human"
    assert res.hard_block == "broken_form"
    assert res.marker_id is None
    assert not res.missing_fields  # confirms this is NOT the upstream missing-field gate
    assert "résumé" in res.note.lower() or "resume" in res.note.lower()
    assert res.screenshot and Path(res.screenshot).exists()


def test_live_submit_writes_write_ahead_marker_before_click(tmp_path, monkeypatch):
    """Double-submit guard: a LIVE submit with a real job "id" must write a
    submit_clicked marker BEFORE the click, and hand its id back via
    ApplyResult.marker_id so the caller can finalize it."""
    monkeypatch.setenv("CAREEROPS_ALLOW_LIVE_SUBMIT", "true")
    d = tempfile.mkdtemp()
    monkeypatch.setenv("CAREEROPS_ROOT", d)
    dbpath = os.path.join(d, "test.db")
    monkeypatch.setattr(paths, "DB_PATH", dbpath)
    db.init_db(dbpath)
    with db.connect(dbpath) as conn:
        jid, _ = db.upsert_job(conn, {"source": "greenhouse", "company": "TestCo",
                                      "title": "RE", "url": "u1"})

    job = {"id": jid, "company": "TestCo", "external_id": "gh-marker",
           "apply_url": _url("greenhouse_form.html")}
    res = drive_form(job, GH_SPEC, _resume(tmp_path), dry_run=False)
    assert res.status == "submitted", res.note
    assert res.marker_id is not None

    with db.connect(dbpath) as conn:
        row = db.get_application(conn, res.marker_id)
        # Never finalized here (drive_form does not finalize; the caller
        # does) -- so it is still visible as the write-ahead 'submit_clicked'
        # row, proving it was written before/around the click.
        assert row["status"] == "submit_clicked"
        assert row["dry_run"] == 0


def test_live_submit_no_confirmation_is_not_submitted(tmp_path, monkeypatch):
    monkeypatch.setenv("CAREEROPS_ALLOW_LIVE_SUBMIT", "true")
    spec = FormSpec(ats="test", resume_input="input[type=file]",
                    submit_button="#submit_app, button[type=submit]")
    job = {"company": "TestCo", "external_id": "noconf",
           "apply_url": _url("no_confirmation.html")}
    res = drive_form(job, spec, _resume(tmp_path), dry_run=False)
    # The key guarantee: never a false 'submitted'.
    assert res.status != "submitted"
    assert res.status == "needs_human"
    assert res.screenshot and Path(res.screenshot).exists()


def test_live_submit_validation_error_fails(tmp_path, monkeypatch):
    """validation_error.html's error markup is present from initial page load
    (not injected only on submit), so the deterministic hard-correctness gate
    (Fix A -- see apply/abstention.deterministic_block) now catches it BEFORE
    the click, same as it would a blank required field: needs_human,
    hard_block='broken_form', never clicked. This is strictly safer than the
    old post-submit-only 'failed' outcome asserted here previously -- it never
    even attempts a submit it can already see is broken."""
    monkeypatch.setenv("CAREEROPS_ALLOW_LIVE_SUBMIT", "true")
    spec = FormSpec(ats="test", resume_input="input[type=file]",
                    submit_button="button[type=submit]")
    job = {"company": "TestCo", "external_id": "valerr",
           "apply_url": _url("validation_error.html")}
    res = drive_form(job, spec, _resume(tmp_path), dry_run=False)
    assert res.status == "needs_human"
    assert res.hard_block == "broken_form"
    assert res.marker_id is None
    assert "validation error" in res.note.lower()
    assert res.screenshot and Path(res.screenshot).exists()


def test_hard_form_captcha_detected_never_fills_or_submits(tmp_path, monkeypatch):
    """A CAPTCHA-gated page must be reported (needs_human, hard_block='captcha',
    screenshot captured) WITHOUT ever filling a field or clicking submit --
    even in LIVE mode, where a normal form would be allowed to click through."""
    monkeypatch.setenv("CAREEROPS_ALLOW_LIVE_SUBMIT", "true")
    job = {"company": "GateCo", "external_id": "captcha", "apply_url": _url("captcha_form.html")}
    res = drive_form(job, GH_SPEC, _resume(tmp_path), dry_run=False)
    assert res.status == "needs_human"
    assert res.hard_block == "captcha"
    assert "human 10-second step required" in res.note.lower()
    assert res.screenshot and Path(res.screenshot).exists()
    # Never attempted a fill: no field values recorded.
    assert not res.filled_fields


def test_invisible_recaptcha_v3_does_not_block_fills_normally(tmp_path):
    """Regression for the false-positive that made EVERY Greenhouse/Ashby form
    (which always embeds an invisible reCAPTCHA v3 for background bot-risk
    scoring -- no challenge, no interaction) bail out at the CAPTCHA hard-block
    gate before filling a single field. An invisible v3 badge/widget must NOT
    hard-block -- the form must fill exactly like a plain Greenhouse form."""
    job = {"company": "TestCo", "external_id": "invisible-v3",
           "apply_url": _url("captcha_invisible_v3_form.html")}
    res = drive_form(job, GH_SPEC, _resume(tmp_path), dry_run=True)
    assert res.status == "filled"
    assert res.hard_block is None
    assert any("Jane" == v for v in res.filled_fields.values())
    assert res.filled_fields.get("_resume")


def test_visible_captcha_challenge_text_hard_blocks(tmp_path, monkeypatch):
    """A genuinely visible, triggered CAPTCHA challenge (real challenge text
    rendered on the page, not just a background script) must still hard-block
    -- even in LIVE mode."""
    monkeypatch.setenv("CAREEROPS_ALLOW_LIVE_SUBMIT", "true")
    job = {"company": "GateCo", "external_id": "captcha-visible-text",
           "apply_url": _url("captcha_challenge_visible.html")}
    res = drive_form(job, GH_SPEC, _resume(tmp_path), dry_run=False)
    assert res.status == "needs_human"
    assert res.hard_block == "captcha"
    assert not res.filled_fields


def test_hard_form_login_wall_detected_dry_run(tmp_path):
    """Detection fires in dry-run too (never even worth filling a login wall)."""
    job = {"company": "GateCo", "external_id": "loginwall", "apply_url": _url("login_wall.html")}
    res = drive_form(job, GH_SPEC, _resume(tmp_path), dry_run=True)
    assert res.status == "needs_human"
    assert res.hard_block == "login_wall"
    assert res.screenshot and Path(res.screenshot).exists()


def test_shadow_mode_never_changes_outcome_but_logs_would_block(tmp_path, monkeypatch):
    """SHADOW INVARIANCE (load-bearing): even with a CERTIFIED conformal
    stratum whose threshold is guaranteed to be exceeded (would_block=True),
    shadow mode must NEVER change the apply outcome -- the decision is only
    logged onto the result, never acted on."""
    _write_certified_greenhouse_model()
    monkeypatch.setenv("CAREEROPS_ALLOW_LIVE_SUBMIT", "true")
    monkeypatch.setattr(
        config, "search", lambda: {"abstention": {"mode": "shadow"}})
    job = {"company": "TestCo", "external_id": "gh-shadow",
           "apply_url": _url("greenhouse_form.html")}
    res = drive_form(job, GH_SPEC, _resume(tmp_path), dry_run=False)
    assert res.status == "submitted", res.note   # outcome UNCHANGED
    assert res.abstain_mode == "shadow"
    assert res.abstain_would_block == 1           # logged, not acted on
    assert res.abstain_score is not None
    assert res.abstain_ats == "greenhouse"
    assert res.abstain_features_json


def test_uncertified_stratum_never_blocks_in_enforce_mode_end_to_end(tmp_path, monkeypatch):
    """Option A, end to end through the REAL driver: with NO calibrated model
    on disk (the out-of-the-box state), an uncertified stratum's fallback
    would_block must stay False and must NEVER convert a submit into
    needs_human, even in enforce mode and even with a threshold forced to
    trip on every score (provisional_threshold=0.0). This is the exact
    invariant that superseded the old Phase-1 naive-threshold-driven block."""
    assert not paths.MODEL_PATH.exists()
    monkeypatch.setenv("CAREEROPS_ALLOW_LIVE_SUBMIT", "true")
    monkeypatch.setattr(
        config, "search",
        lambda: {"abstention": {"mode": "enforce", "provisional_threshold": 0.0}})
    job = {"company": "TestCo", "external_id": "gh-uncertified-enforce",
           "apply_url": _url("greenhouse_form.html")}
    res = drive_form(job, GH_SPEC, _resume(tmp_path), dry_run=False)
    assert res.status == "submitted", res.note    # NOT blocked
    assert res.abstain_mode == "enforce"
    assert res.abstain_would_block == 0
    assert res.hard_block != "abstention"


def test_enforce_mode_blocks_before_marker_and_click(tmp_path, monkeypatch):
    """With a CERTIFIED conformal stratum whose threshold is guaranteed to be
    exceeded, the gate must convert the would-be submit into needs_human
    BEFORE the write-ahead marker/click -- no submit_clicked marker row is
    ever written."""
    _write_certified_greenhouse_model()
    monkeypatch.setenv("CAREEROPS_ALLOW_LIVE_SUBMIT", "true")
    monkeypatch.setattr(
        config, "search", lambda: {"abstention": {"mode": "enforce"}})
    d = tempfile.mkdtemp()
    monkeypatch.setenv("CAREEROPS_ROOT", d)
    dbpath = os.path.join(d, "test.db")
    monkeypatch.setattr(paths, "DB_PATH", dbpath)
    db.init_db(dbpath)
    with db.connect(dbpath) as conn:
        jid, _ = db.upsert_job(conn, {"source": "greenhouse", "company": "TestCo",
                                      "title": "RE", "url": "u1"})

    job = {"id": jid, "company": "TestCo", "external_id": "gh-enforce",
           "apply_url": _url("greenhouse_form.html")}
    res = drive_form(job, GH_SPEC, _resume(tmp_path), dry_run=False)
    assert res.status == "needs_human"
    assert "abstention" in res.note.lower()
    assert res.marker_id is None
    # Terminal / non-retryable: hard_block makes orchestrate._apply_with_retries
    # break instead of retrying (a retry could re-score below threshold and
    # submit the exact application the gate refused -- gavin red-team kill shot).
    assert res.hard_block == "abstention"
    assert res.abstain_mode == "enforce"
    assert res.abstain_would_block == 1

    with db.connect(dbpath) as conn:
        # No submit_clicked marker row was ever written -- the gate fired
        # BEFORE _mark_submit_clicked (called after the gate, right before
        # the real click). Mirrors the marker-DB assertion pattern from
        # test_live_submit_writes_write_ahead_marker_before_click above.
        assert db.submit_clicked_marker_id(conn, jid) is None


def test_dry_run_reports_missing_required(tmp_path):
    # Text fields are now always answered, so an unfillable required control is a
    # required file upload with no resume supplied. It must be reported missing.
    html = (
        '<form><label for="rc">Referral Code *</label>'
        '<input id="rc" name="rc" required>'
        '<label for="cv">Resume/CV *</label>'
        '<input type="file" id="cv" name="cv" required>'
        '<button type="submit">Submit Application</button></form>'
    )
    f = tmp_path / "missing.html"
    f.write_text(html)
    spec = FormSpec(ats="test", resume_input="input[type=file]",
                    submit_button="button[type=submit]")
    job = {"company": "TestCo", "external_id": "missreq", "apply_url": f.resolve().as_uri()}
    res = drive_form(job, spec, None, dry_run=True)
    assert res.status == "filled"
    # The required file field is missing (no resume); the text field got answered.
    assert any("resume" in m.lower() or "cv" in m.lower() for m in res.missing_fields)
    assert "Referral Code *" in res.filled_fields


# --------------------------------------------------------------------------- #
# Expired/closed job-posting detection (a posting that closed between sourcing
# and applying must report an honest "no longer open" outcome, not a
# misleading "submit button not found").
# --------------------------------------------------------------------------- #

class _FakeClosedPage:
    def __init__(self, url, body):
        self.url = url
        self._body = body
    def inner_text(self, _sel):
        return self._body


def test_check_job_closed_detects_error_redirect_url():
    from careerops.apply._driver import _check_job_closed
    p = _FakeClosedPage("https://job-boards.greenhouse.io/cssmerge?error=true",
                        "The job you are looking for is no longer open.")
    assert _check_job_closed(p) is not None


def test_check_job_closed_detects_closed_phrase():
    from careerops.apply._driver import _check_job_closed
    p = _FakeClosedPage("https://job-boards.greenhouse.io/acme/jobs/123",
                        "This position has been filled. Browse other roles.")
    assert _check_job_closed(p) is not None


def test_check_job_closed_none_for_normal_open_form():
    from careerops.apply._driver import _check_job_closed
    p = _FakeClosedPage("https://job-boards.greenhouse.io/acme/jobs/123",
                        "First name Last name Email Resume Submit application")
    assert _check_job_closed(p) is None


def test_closed_posting_tagged_hard_block_posting_closed(tmp_path):
    """FIX 13: a closed posting must be tagged `hard_block='posting_closed'`
    (a stable, DB-computable reason) so `_apply_with_retries` short-circuits
    instead of retrying a job that is externally, permanently closed --
    never just a plain untagged `status='failed'`."""
    job = {"company": "TestCo", "external_id": "closed-1",
           "apply_url": _url("closed_posting_form.html")}
    res = drive_form(job, GH_SPEC, _resume(tmp_path), dry_run=True)
    assert res.status == "failed"
    assert res.hard_block == "posting_closed"
    assert "no longer open" in res.note.lower()


# --------------------------------------------------------------------------- #
# FIX 13: DNS/name-resolution navigation failures are classified distinctly
# (pure function -- no browser/network needed).
# --------------------------------------------------------------------------- #

def test_classify_goto_error_dns_failure_is_url_unreachable():
    from careerops.apply._driver import _classify_goto_error
    err = Exception(
        "Page.goto: net::ERR_NAME_NOT_RESOLVED at https://totally-fake-domain-xyz.invalid/")
    assert _classify_goto_error(err) == "url_unreachable"
    # ERR_NAME_RESOLUTION_FAILED and getaddrinfo ENOTFOUND are also true
    # name-resolution dead ends.
    assert _classify_goto_error(
        Exception("net::ERR_NAME_RESOLUTION_FAILED")) == "url_unreachable"
    assert _classify_goto_error(
        Exception("getaddrinfo ENOTFOUND some.invalid")) == "url_unreachable"


def test_classify_goto_error_address_unreachable_is_retryable():
    """ERR_ADDRESS_UNREACHABLE is a ROUTING failure ('no route to host'), which
    can be transient (VPN drop, IPv6 flap) -- it must NOT be tagged terminal, or
    a one-off network blip strands the job with zero retries."""
    from careerops.apply._driver import _classify_goto_error
    err = Exception("Page.goto: net::ERR_ADDRESS_UNREACHABLE")
    assert _classify_goto_error(err) is None


def test_classify_goto_error_generic_timeout_is_not_classified():
    """A generic/transient navigation failure (timeout, connection reset) must
    NOT be classified terminal -- it could succeed on a later attempt, so it
    keeps its normal (retryable) path."""
    from careerops.apply._driver import _classify_goto_error
    err = Exception("Page.goto: Timeout 45000ms exceeded.")
    assert _classify_goto_error(err) is None
    err2 = Exception("Page.goto: net::ERR_CONNECTION_RESET")
    assert _classify_goto_error(err2) is None


# --------------------------------------------------------------------------- #
# FIX 6: fields REVEALED by an earlier answer (conditional/branching
# question) are discovered by a bounded re-scan-and-fill pass, not silently
# dropped because they were absent from the very first pre-fill snapshot.
# --------------------------------------------------------------------------- #

def test_conditionally_revealed_field_is_discovered_and_filled(tmp_path):
    job = {"company": "TestCo", "external_id": "reveal-1",
           "apply_url": _url("conditional_reveal_checkbox_form.html")}
    res = drive_form(job, GH_SPEC, _resume(tmp_path), dry_run=True)
    assert res.status == "filled", res.note
    # The always-affirmed SMS-consent checkbox got checked...
    assert any(v == "checked" for v in res.filled_fields.values())
    # ...which dynamically inserted the "SMS phone number" field -- absent
    # from the very first pre-fill DOM snapshot -- and it was discovered AND
    # filled by the bounded re-scan pass, never left as a silent gap.
    assert "SMS phone number for updates *" in res.filled_fields
    assert res.filled_fields["SMS phone number for updates *"].strip()
    assert not res.missing_fields, res.missing_fields


# --------------------------------------------------------------------------- #
# FIX 7: the ONE configured transcript file is the applicant's GRADUATE
# transcript -- never uploaded into a field specifically asking for an
# UNDERGRADUATE / bachelor's / high-school transcript.
# --------------------------------------------------------------------------- #

def test_graduate_transcript_uploaded_only_to_generic_or_graduate_field(tmp_path, monkeypatch):
    tpath = tmp_path / "grad_transcript.pdf"
    tpath.write_bytes(b"%PDF-1.4\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF\n")
    monkeypatch.setattr(config, "transcript_path", lambda: str(tpath))

    job = {"company": "TestCo", "external_id": "transcript-1",
           "apply_url": _url("transcript_undergrad_vs_graduate_form.html")}
    res = drive_form(job, GH_SPEC, _resume(tmp_path), dry_run=True)
    assert res.status == "filled", res.note
    assert "Graduate Transcript" in res.filled_fields
    assert res.filled_fields["Graduate Transcript"] == str(tpath)
    # Never uploaded (or reported filled) into the undergraduate field.
    assert "Undergraduate Transcript" not in res.filled_fields


# --------------------------------------------------------------------------- #
# FIX 11: a JS calendar/date-picker widget rendered as a plain `type=text`
# input must never be falsely reported as "filled" -- detected and left
# blank so the required-field gate honestly reports it missing.
# --------------------------------------------------------------------------- #

def test_datepicker_widget_field_never_falsely_filled(tmp_path):
    job = {"company": "TestCo", "external_id": "datepicker-1",
           "apply_url": _url("datepicker_widget_form.html")}
    res = drive_form(job, GH_SPEC, _resume(tmp_path), dry_run=True)
    assert res.status == "filled", res.note
    assert "Desired Start Date *" not in res.filled_fields
    assert any("start date" in m.lower() for m in res.missing_fields), res.missing_fields


# --------------------------------------------------------------------------- #
# FIX 5, end to end: a REQUIRED multi-option checkbox group with no
# confidently-matching option must surface in `missing_fields` (-> needs_human
# on a live attempt), never a silent "filled".
# --------------------------------------------------------------------------- #

def test_required_checkbox_group_no_match_reported_missing_end_to_end(tmp_path, monkeypatch):
    real_answer = _driver.answer_for_field

    def fake_answer(label, options=None, *, job=None, keywords=None):
        if "legacy programming languages" in (label or "").lower():
            return "Rust"  # matches NEITHER "COBOL" nor "FORTRAN" option
        return real_answer(label, options=options, job=job, keywords=keywords)

    monkeypatch.setattr(_driver, "answer_for_field", fake_answer)
    job = {"company": "TestCo", "external_id": "req-cb-1",
           "apply_url": _url("required_checkbox_group_form.html")}
    res = drive_form(job, GH_SPEC, _resume(tmp_path), dry_run=True)
    assert res.status == "filled", res.note
    assert not any(v in ("COBOL", "FORTRAN") for v in res.filled_fields.values())
    assert any("legacy programming languages" in m.lower()
              for m in res.missing_fields), res.missing_fields


def test_is_datepicker_field_static_detection():
    from careerops.apply._driver import _is_datepicker_field
    # A real native browser date widget (defensive -- already excluded from
    # _FILLABLE so this rarely fires in practice).
    assert _is_datepicker_field({"type": "date"})
    # A JS widget class name surfacing via placeholder/id/name.
    assert _is_datepicker_field(
        {"type": "text", "id": "dob", "placeholder": "flatpickr-input"})
    assert _is_datepicker_field(
        {"type": "text", "id": "start_date", "name": "react-datepicker-input"})
    # A plain manual "type your own date" text field (no widget class) must
    # NEVER be misclassified -- it keeps its normal fill behavior.
    assert not _is_datepicker_field(
        {"type": "text", "id": "start_date", "name": "start_date",
         "placeholder": "MM/DD/YYYY"})
    assert not _is_datepicker_field({"type": "number", "id": "start_date_year"})
