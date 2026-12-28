"""Tests for the Ashby-specific hardening in apply/ashby_fill.py.

Fixtures (tests/fixtures/ashby_sentilink_form.html, ashby_abridge_form.html)
are REAL, rendered ``page.content()`` snapshots captured once (headless) from
live jobs.ashbyhq.com application forms (SentiLink + Abridge) -- not
hand-written approximations. The offline/pure tests below (no browser)
exercise ``parse_ashby_plan`` -- the HTMLParser equivalent of the live
``ashby_field_plan`` -- directly against those snapshots.

The browser-backed tests (skipped automatically if Chromium is unavailable)
load the SAME static fixtures over file:// to exercise the live-DOM helpers
(``ashby_field_plan``, ``missing_required_ashby``, ``find_submit_ashby``, and
``drive_form``'s Ashby branch end-to-end). Because these are static snapshots
with no live React runtime behind them, clicking a Yes/No button or typing
into the Location combobox can never actually commit a value (there is no app
left to respond) -- which is itself the point of
``test_drive_form_ashby_dry_run_never_fabricates_unfillable_widgets`` below:
proving the driver correctly reports those questions as still missing rather
than ever fabricating a "filled" state for a control it could not verify.
"""

from pathlib import Path

import pytest

from careerops.apply import abstention, ashby as ashby_mod, ashby_fill, base
from careerops.apply._driver import drive_form

FIX = Path(__file__).parent / "fixtures"


def _plan_by_label(plan, needle):
    for item in plan:
        if needle.lower() in (item.get("label") or "").lower():
            return item
    raise AssertionError(f"no plan item matches {needle!r}: {plan}")


# --------------------------------------------------------------------------- #
# Pure parser tests (no browser) -- parse_ashby_plan over the captured
# fixtures.
# --------------------------------------------------------------------------- #

def test_sentilink_location_and_yesno_required_and_classified():
    html = (FIX / "ashby_sentilink_form.html").read_text()
    plan = ashby_fill.parse_ashby_plan(html)
    assert len(plan) >= 15

    loc = _plan_by_label(plan, "Location")
    assert loc["required"] is True
    assert loc["kind"] == "location"
    assert loc["field_path"] == "_systemfield_location"

    work_auth = _plan_by_label(plan, "legally authorized to work")
    assert work_auth["required"] is True
    assert work_auth["kind"] == "yesno"

    sponsor = _plan_by_label(plan, "sponsor an immigration case")
    assert sponsor["required"] is True
    assert sponsor["kind"] == "yesno"

    residency = _plan_by_label(plan, "plan to live in the US")
    assert residency["required"] is True
    assert residency["kind"] == "yesno"

    # Email/Phone/Name-style system fields resolve to the right kind.
    name = _plan_by_label(plan, "Name")
    assert name["required"] is True
    assert name["kind"] == "text"
    email = _plan_by_label(plan, "Email")
    assert email["required"] is True
    assert email["kind"] == "email"

    resume = _plan_by_label(plan, "Resume")
    assert resume["required"] is True
    assert resume["kind"] == "file"

    # A non-location type-ahead combobox ("Where did you learn about this
    # job?") must NOT be misclassified as 'location' (it would otherwise get
    # a city typed into it) -- this is the fix for the plan's naive "any
    # role=combobox is location" rule.
    referral = _plan_by_label(plan, "Where did you learn")
    assert referral["kind"] == "combobox"


def test_abridge_phone_checkbox_group_and_location():
    html = (FIX / "ashby_abridge_form.html").read_text()
    plan = ashby_fill.parse_ashby_plan(html)
    assert len(plan) >= 14

    phone = _plan_by_label(plan, "Phone")
    assert phone["required"] is True
    assert phone["kind"] == "tel"

    work_auth = _plan_by_label(plan, "authorized to work in the United States")
    assert work_auth["required"] is True
    assert work_auth["kind"] == "yesno"

    sponsor = _plan_by_label(plan, "visa sponsorship")
    assert sponsor["required"] is True
    assert sponsor["kind"] == "yesno"

    loc = _plan_by_label(plan, "city/state do you currently reside")
    assert loc["required"] is True
    assert loc["kind"] == "location"
    assert loc["field_path"] == "_systemfield_location"

    # A native, visibly-labeled "select all that apply" checkbox group
    # (pronouns) required=True, classified checkbox_group -- this is one
    # already correctly filled by the EXISTING generic radio/checkbox pass;
    # ashby_fill only needs to audit its live checked state, never fill it.
    pronouns = _plan_by_label(plan, "pronouns")
    assert pronouns["required"] is True
    assert pronouns["kind"] == "checkbox_group"

    # A native radio-group question wrapped in a <fieldset> that OMITS the
    # `.ashby-application-form-field-entry` class entirely (only
    # `label.ashby-application-form-question-title` is reliably present) --
    # this is the real DOM inconsistency that makes the label anchor, not the
    # wrapper class, the only complete way to enumerate every question.
    relocate = _plan_by_label(plan, "Where in the United States will you be working")
    assert relocate["required"] is True
    assert relocate["kind"] == "radio_group"


# --------------------------------------------------------------------------- #
# base.answer_for_field on the REAL captured labels.
# --------------------------------------------------------------------------- #

def test_answer_for_field_resolves_captured_work_auth_and_sponsorship_labels():
    work_auth_label = ("Are you legally authorized to work in the United States? "
                       "(This includes OPT and all work visas.)")
    sponsor_label = ("Will you now or in the future require SentiLink to sponsor "
                     "an immigration case in order to employ you?")
    assert base.answer_for_field(work_auth_label, options=["Yes", "No"]) == "Yes"
    assert base.answer_for_field(sponsor_label, options=["Yes", "No"]) == "No"

    abridge_auth = "Are you authorized to work in the United States?"
    abridge_sponsor = "Will you require visa sponsorship now or at any point in the future?"
    assert base.answer_for_field(abridge_auth, options=["Yes", "No"]) == "Yes"
    assert base.answer_for_field(abridge_sponsor, options=["Yes", "No"]) == "No"


# --------------------------------------------------------------------------- #
# Browser-backed tests (skipped automatically if Chromium can't launch).
# --------------------------------------------------------------------------- #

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


def test_find_submit_ashby_locates_real_submit_button():
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        b = pw.chromium.launch(headless=True)
        page = b.new_page()
        page.goto(_url("ashby_sentilink_form.html"))
        btn = ashby_fill.find_submit_ashby(page)
        assert btn is not None
        assert "Submit" in (btn.inner_text() or "")
        b.close()


def test_missing_required_ashby_flags_pristine_form_and_blocks_deterministic_gate():
    """KILL SHOT regression: on a pristine (unfilled) Ashby form, EVERY
    required question -- résumé, the 3 Yes/No questions, Location, and the
    plain required text fields -- must show up in missing_required_ashby's
    output, and feeding that into abstention.deterministic_block must return
    a blocking reason (never None) -- this is what stops a blank-required-
    field Ashby form from silently submitting."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        b = pw.chromium.launch(headless=True)
        page = b.new_page()
        page.goto(_url("ashby_sentilink_form.html"))
        plan = ashby_fill.ashby_field_plan(page)
        assert len(plan) >= 15

        missing = ashby_fill.missing_required_ashby(page, plan)
        low_missing = " | ".join(missing).lower()
        assert "resume" in low_missing
        assert "location" in low_missing
        assert "legally authorized" in low_missing
        assert "sponsor an immigration" in low_missing
        assert "plan to live in the us" in low_missing

        reason = abstention.deterministic_block({"missing_required_count": len(missing)})
        assert reason is not None
        assert str(len(missing)) in reason
        b.close()


def test_missing_required_ashby_empty_once_every_required_control_is_set():
    """The inverse of the pristine-form test: once every required control's
    LIVE value is actually set (résumé file attached, text/textarea/email
    filled, the yes/no hidden checkbox checked, the location combobox given a
    value), missing_required_ashby must report nothing missing, and
    deterministic_block must pass (return None)."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        b = pw.chromium.launch(headless=True)
        page = b.new_page()
        page.goto(_url("ashby_sentilink_form.html"))
        plan = ashby_fill.ashby_field_plan(page)

        resume_pdf = FIX.parent / "_ashby_test_resume.pdf"
        resume_pdf.write_bytes(b"%PDF-1.4\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF\n")
        try:
            for item in plan:
                if not item.get("required"):
                    continue
                field_path, kind = item["field_path"], item["kind"]
                if kind == "email":
                    page.fill(f'[id="{field_path}"]', "test@example.com")
                elif kind in ("text", "textarea", "tel", "select"):
                    # Digits-only so this also satisfies a required text
                    # question rendered as input[type=number] (e.g. "average
                    # ACV in dollars") -- .fill() rejects non-numeric text
                    # there.
                    page.fill(f'[id="{field_path}"]', "123456")
                elif kind == "file":
                    page.locator(f'[id="{field_path}"]').set_input_files(str(resume_pdf))
                elif kind == "yesno":
                    page.eval_on_selector(
                        f'[data-field-path="{field_path}"] input[type="checkbox"]'
                        '[tabindex="-1"]',
                        "el => { el.checked = true; }")
                elif kind in ("location", "combobox"):
                    page.fill(
                        f'[data-field-path="{field_path}"] input[role="combobox"]',
                        "test value")
                elif kind == "radio_group":
                    page.eval_on_selector(
                        f'[data-field-path="{field_path}"] input[type="radio"]',
                        "el => { el.checked = true; }")
                elif kind == "checkbox_group":
                    page.eval_on_selector(
                        f'[data-field-path="{field_path}"] input[type="checkbox"]',
                        "el => { el.checked = true; }")

            missing = ashby_fill.missing_required_ashby(page, plan)
            assert missing == []
            reason = abstention.deterministic_block({"missing_required_count": len(missing)})
            assert reason is None
        finally:
            resume_pdf.unlink(missing_ok=True)
        b.close()


@pytest.mark.timeout(300)  # a full 33-field Ashby fill answers custom questions
# via the local LLM (Ollama) -- legitimately slow, and bounded on live runs by
# config.job_timeout_seconds; the default 120s per-test cap is too tight here.
def test_drive_form_ashby_dry_run_never_fabricates_unfillable_widgets(tmp_path):
    """End-to-end (dry-run) smoke test of drive_form's Ashby branch against
    the static fixture. The résumé and plain text/email fields DO get filled
    by the existing generic passes (they need no React runtime); the Yes/No
    buttons and the Location/other type-ahead comboboxes have no live app
    behind them to respond to a click/keystroke, so ashby_fill correctly
    reports them as still missing rather than ever fabricating a value --
    proving the wiring never marks a control "filled" it could not verify."""
    job = {"company": "SentiLink", "external_id": "ashby-dry",
           "apply_url": _url("ashby_sentilink_form.html")}
    res = drive_form(job, ashby_mod.SPEC, _resume(tmp_path), dry_run=True)
    assert res.status == "filled", res.note
    assert res.filled_fields.get("_resume")
    low_missing = " | ".join(res.missing_fields).lower()
    assert "legally authorized" in low_missing
    assert "location" in low_missing
    assert res.screenshot and Path(res.screenshot).exists()


# --------------------------------------------------------------------------- #
# Regression tests for the four hardened failure modes (see this repo's
# apply-hardening task): id-less identity/pronouns fill, broadened submit
# detection (+ honest abstain when genuinely absent), and the SMS wall still
# abstaining. Fixtures live in tests/fixtures/apply/ (not this module's own
# tests/fixtures/, which holds the REAL captured SentiLink/Abridge snapshots).
# --------------------------------------------------------------------------- #

FIX_APPLY = Path(__file__).parent / "fixtures" / "apply"


def _url_apply(name: str) -> str:
    return (FIX_APPLY / name).resolve().as_uri()


def test_ashby_field_plan_classifies_idless_labelledby_controls():
    """``label[for]`` never resolves (no `for`/id pairing at all -- only
    ``aria-labelledby`` pointing at the LABEL's own id) still classifies
    Name/Email/Phone/Pronouns by their REAL control type, via the wrapper's
    own text-like child -- never 'unknown' (which would otherwise silently
    stop both the required-field audit AND every filler from ever touching
    them)."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        b = pw.chromium.launch(headless=True)
        page = b.new_page()
        page.goto(_url_apply("ashby_idless_identity_form.html"))
        plan = ashby_fill.ashby_field_plan(page)
        b.close()

    name = _plan_by_label(plan, "Full Name")
    assert name["kind"] == "text"
    assert name["required"] is True
    email = _plan_by_label(plan, "Email")
    assert email["kind"] == "email"
    phone = _plan_by_label(plan, "Phone Number")
    assert phone["kind"] == "tel"
    pronouns = _plan_by_label(plan, "pronouns")
    assert pronouns["kind"] == "select"
    assert pronouns["required"] is True

    # The pure (no-browser) parser must agree (see parse_ashby_plan's
    # "keep in sync with _JS_ASHBY_PLAN" contract).
    html = (FIX_APPLY / "ashby_idless_identity_form.html").read_text()
    offline_plan = ashby_fill.parse_ashby_plan(html)
    assert _plan_by_label(offline_plan, "Full Name")["kind"] == "text"
    assert _plan_by_label(offline_plan, "Email")["kind"] == "email"
    assert _plan_by_label(offline_plan, "Phone Number")["kind"] == "tel"
    assert _plan_by_label(offline_plan, "pronouns")["kind"] == "select"


def test_drive_form_ashby_fills_idless_identity_fields_and_pronouns_from_profile(tmp_path):
    """(a) + (c): the real live incident this fixes -- id-less Full Name /
    Email / Phone Number fill TRUTHFULLY from the profile, and an id-less
    pronouns <select> resolves to the configured screener value (He/Him),
    even though NONE of these controls have an id/name the generic
    id/name-based fill pass could ever target."""
    expected = base.field_values()
    job = {"company": "IdlessCo", "external_id": "ashby-idless",
           "apply_url": _url_apply("ashby_idless_identity_form.html")}
    res = drive_form(job, ashby_mod.SPEC, _resume(tmp_path), dry_run=True)
    assert res.status == "filled", res.note
    assert res.filled_fields.get("Full Name") == expected["full_name"]
    assert res.filled_fields.get("Email") == expected["email"]
    assert res.filled_fields.get("Phone Number") == expected["phone"]
    assert res.filled_fields.get("What pronouns do you use?") == expected["pronouns"]
    # Nothing left honestly missing -- every required control on this
    # fixture (Name/Email/Phone/Pronouns/Resume) got filled.
    assert res.missing_fields == [], res.missing_fields


def test_ashby_pronouns_select_left_blank_when_no_option_matches():
    """(c) inverse: a pronouns dropdown offering NO option matching the
    configured truthful value must be left BLANK -- never fabricated onto an
    unrelated option -- so it honestly surfaces as needs_human."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        b = pw.chromium.launch(headless=True)
        page = b.new_page()
        page.set_content("""
            <div class="ashby-application-form-container">
              <div class="ashby-application-form-field-entry" data-field-path="pronouns-2">
                <label class="ashby-application-form-question-title _required"
                       id="lbl-p2">What pronouns do you use?</label>
                <div><select aria-labelledby="lbl-p2">
                  <option value="">Select...</option>
                  <option value="x">Xemself</option>
                  <option value="y">Custom (specify below)</option>
                </select></div>
              </div>
            </div>
        """)
        picked = ashby_fill.fill_select_field(page, "pronouns-2",
                                              "What pronouns do you use?")
        assert picked == ""
        # And the live control's value genuinely stayed empty -- never a
        # silently-committed wrong option.
        val = page.locator('[data-field-path="pronouns-2"] select').first.input_value()
        assert val == ""
        b.close()


def test_find_submit_ashby_locates_broadened_class_match_scoped_to_form():
    """(b): a submit control that does NOT carry the exact known
    ``ashby-application-form-submit-button`` class is still located via the
    scoped, broadened class-prefix fallback -- and the unrelated page-wide
    "Submit feedback" button (outside the form's own container) is never
    matched instead."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        b = pw.chromium.launch(headless=True)
        page = b.new_page()
        page.goto(_url_apply("ashby_broadened_submit_form.html"))
        btn = ashby_fill.find_submit_ashby(page)
        assert btn is not None
        text = (btn.inner_text() or "").strip()
        assert text == "Apply now"
        assert "feedback" not in text.lower()
        assert not ashby_fill.is_submit_disabled(btn)
        b.close()


def test_drive_form_ashby_broadened_submit_button_is_located_not_reported_missing(tmp_path, monkeypatch):
    """(b) end-to-end: drive_form's Ashby branch finds + attempts the
    non-standard-classed submit button (never reports "submit button not
    found") -- the static fixture has no live app behind it to confirm a
    real submission, so this correctly lands as an UNVERIFIED needs_human
    rather than ever fabricating 'submitted'."""
    monkeypatch.setenv("CAREEROPS_ALLOW_LIVE_SUBMIT", "true")
    job = {"company": "BroadSubmitCo", "external_id": "ashby-broad-submit",
           "apply_url": _url_apply("ashby_broadened_submit_form.html")}
    res = drive_form(job, ashby_mod.SPEC, _resume(tmp_path), dry_run=False)
    assert res.status == "needs_human", res.note
    assert "submit button not found" not in res.note.lower()
    assert res.screenshot and Path(res.screenshot).exists()


def test_drive_form_ashby_genuinely_absent_submit_button_is_needs_human_not_crash(tmp_path, monkeypatch):
    """(b) inverse: no control anywhere matches ANY submit heuristic ->
    find_submit_ashby honestly returns None, and drive_form abstains to
    needs_human with a clear note -- never crashes, never clicks an
    unrelated control (e.g. "Save draft") as a stand-in for submit."""
    monkeypatch.setenv("CAREEROPS_ALLOW_LIVE_SUBMIT", "true")
    job = {"company": "NoSubmitCo", "external_id": "ashby-no-submit",
           "apply_url": _url_apply("ashby_no_submit_button_form.html")}
    res = drive_form(job, ashby_mod.SPEC, _resume(tmp_path), dry_run=False)
    assert res.status == "needs_human", res.note
    assert "submit button not found on page" in res.note.lower()
    assert res.screenshot and Path(res.screenshot).exists()


def test_ashby_sms_verification_wall_still_abstains_honestly(tmp_path):
    """(d): a genuine SMS/phone-verification wall must ALWAYS route to an
    honest abstain -- Ashby's own hardening must never weaken or bypass the
    ATS-agnostic hard-block gate that already catches this before any
    Ashby-specific fill logic ever runs."""
    job = {"company": "SmsCo", "external_id": "ashby-sms",
           "apply_url": _url_apply("sms_verification_form.html")}
    res = drive_form(job, ashby_mod.SPEC, _resume(tmp_path), dry_run=True)
    assert res.status == "needs_human", res.note
    assert res.hard_block == "sms_verification"
    assert res.screenshot and Path(res.screenshot).exists()
