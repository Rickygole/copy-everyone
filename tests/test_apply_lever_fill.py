"""Tests for the Lever-specific "Current location" typeahead hardening in
apply/lever_fill.py.

Fixture (tests/fixtures/lever_ifm_location.html) is a REAL, rendered
``page.content()`` snapshot captured once (headless) from a LIVE
jobs.lever.co application form (Institute of Foundation Models, ``ifm-us``)
-- not a hand-written approximation. See ``lever_fill.py``'s module docstring
for the full live-DOM investigation (the keydown-driven-debounce / blur-clear
/ hCaptcha-focus-steal race this module works around) that grounds the fix;
that investigation was carried out live against
https://jobs.lever.co/ifm-us/.../apply (no submit) and reproduced the exact
reported incident ("Current location [required] No location found. Try
entering a different location / Loading" stuck forever), then verified the
fix resolves a real suggestion ("Anytown, MD, USA") end-to-end there.

The offline/pure test below (no browser) exercises
``parse_lever_location_field`` -- the HTMLParser-free regex equivalent of the
live-page check -- directly against that snapshot. The browser-backed tests
(skipped automatically if Chromium is unavailable) load the SAME static
fixture over file:// -- since that is a dead snapshot with no live Lever app
(no ``/searchLocations`` backend) behind it, ``fill_location`` correctly
reports "" (never a fabricated committed value), exactly mirroring how
test_apply_ashby_fill.py proves Ashby's Location/Yes-No widgets are never
fabricated against its own static fixtures.
"""

from pathlib import Path

import pytest

from careerops.apply import _driver, lever, lever_fill
from careerops.apply._driver import drive_form

FIX = Path(__file__).parent / "fixtures"


# --------------------------------------------------------------------------- #
# Pure parser tests (no browser) -- parse_lever_location_field over the
# captured fixture.
# --------------------------------------------------------------------------- #

def test_parse_lever_location_field_detects_required_control():
    html = (FIX / "lever_ifm_location.html").read_text()
    field = lever_fill.parse_lever_location_field(html)
    assert field is not None
    assert field["required"] is True
    assert "location-input" in field["selector"]


def test_parse_lever_location_field_absent_returns_none():
    assert lever_fill.parse_lever_location_field(
        "<html><body><input name='email'></body></html>"
    ) is None
    assert lever_fill.parse_lever_location_field("") is None


def test_profile_city_state_reads_configured_address(monkeypatch):
    from careerops import config

    monkeypatch.setattr(
        config, "profile",
        lambda: {"address": {"city": "Anytown", "state": "MD"}},
    )
    assert lever_fill.profile_city_state() == ("Anytown", "MD")


def test_profile_city_state_never_raises_on_bad_config(monkeypatch):
    from careerops import config

    monkeypatch.setattr(config, "profile", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    assert lever_fill.profile_city_state() == ("", "")


# --------------------------------------------------------------------------- #
# Browser-backed tests (skipped automatically if Chromium can't launch) --
# same pattern as test_apply_ashby_fill.py.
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


def test_location_input_detected_live_dom():
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        b = pw.chromium.launch(headless=True)
        page = b.new_page()
        page.goto(_url("lever_ifm_location.html"))
        loc = page.locator(lever_fill._LOCATION_INPUT_SELECTOR)
        assert loc.count() == 1
        b.close()


def test_fill_location_never_fabricates_against_dead_fixture():
    """The static fixture has no live /searchLocations backend behind it --
    fill_location must report "" (never a fabricated committed value) rather
    than pretend some suggestion was picked."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        b = pw.chromium.launch(headless=True)
        page = b.new_page()
        page.goto(_url("lever_ifm_location.html"))
        committed = lever_fill.fill_location(page, "Anytown", "MD")
        assert committed == ""
        b.close()


def test_drive_form_lever_custom_questions_all_filled_distinctly(tmp_path):
    """Regression for the real incident: 'required fields empty after fill:
    Type your response, ✱' (Agile Defense 8389/8426, Samba TV, IFM). Four
    DISTINCT required Lever custom questions -- two free-text inputs sharing
    the IDENTICAL generic 'Type your response' placeholder, two
    placeholder-less textareas whose only fallback text used to be the bare
    '✱' required-marker glyph -- must each be recognized as its OWN control
    and answered, never collapsed under one shared bogus label and silently
    skipped by the fill pass's `key in filled` de-dup guard."""
    job = {"company": "TestCo", "external_id": "lever-custom-qs",
           "apply_url": _url("apply/lever_custom_questions.html")}
    res = drive_form(job, lever.SPEC, _resume(tmp_path), dry_run=True)
    assert res.status == "filled", res.note
    low_missing = " | ".join(res.missing_fields).lower()
    assert "type your response" not in low_missing
    assert "✱" not in low_missing
    # Keys are truncated to 40 chars (see _fill_text_fields's `key[:40]`), so
    # match on a distinguishing prefix of each real question rather than the
    # full text.
    keys = " | ".join(res.filled_fields.keys()).lower()
    assert "street address" in keys
    assert "desired salary" in keys
    assert "certificati" in keys
    assert "ongoing" in keys


# --------------------------------------------------------------------------- #
# Submit-enable gate (lever_fill.submit_button_disabled / wait_submit_enabled)
# -- FIX for the live incident "submit click failed: TimeoutError
# ElementHandle.click" (6x): Lever greys out `button[type=submit]` until
# every required control validates, and a blank/never-satisfiable required
# field left it disabled forever, surfacing as an opaque click timeout
# instead of an honest, specific abstain.
# --------------------------------------------------------------------------- #

class _FakeBtn:
    """Fake Playwright ElementHandle: each call to `submit_button_disabled`
    consumes exactly one item off `disabled_seq` (via the primary
    disabled/aria-disabled probe -- the className-probe call, made only as
    a fallback when that first probe reads False, always reads as "not
    disabled" here), simulating the button's state changing over
    successive polls (e.g. an async validator that clears it a couple of
    ticks later)."""

    def __init__(self, disabled_seq):
        self._seq = list(disabled_seq)
        self._idx = 0

    def evaluate(self, js):
        if "className" in js:
            return ""
        val = self._seq[min(self._idx, len(self._seq) - 1)]
        self._idx += 1
        return val


class _FakePage:
    def __init__(self):
        self.waits = 0

    def wait_for_timeout(self, _ms):
        self.waits += 1


def test_submit_button_disabled_reads_true_for_disabled_property():
    btn = _FakeBtn([True])
    assert lever_fill.submit_button_disabled(btn) is True


def test_submit_button_disabled_reads_false_for_enabled_button():
    btn = _FakeBtn([False])
    assert lever_fill.submit_button_disabled(btn) is False


def test_submit_button_disabled_never_raises_on_broken_handle():
    class _Boom:
        def evaluate(self, _js):
            raise RuntimeError("detached")

    assert lever_fill.submit_button_disabled(_Boom()) is False


def test_wait_submit_enabled_returns_immediately_if_never_disabled():
    page = _FakePage()
    btn = _FakeBtn([False])
    assert lever_fill.wait_submit_enabled(page, btn, timeout_ms=1000, poll_ms=100) is True
    assert page.waits == 0  # never polled -- was never disabled to begin with


def test_wait_submit_enabled_polls_until_enabled():
    page = _FakePage()
    # Disabled for the first 2 checks, enabled on the 3rd.
    btn = _FakeBtn([True, True, False])
    assert lever_fill.wait_submit_enabled(page, btn, timeout_ms=1000, poll_ms=100) is True
    assert page.waits == 2  # 2 polls before the 3rd (enabled) read


def test_wait_submit_enabled_gives_up_after_budget_if_never_enabled():
    page = _FakePage()
    btn = _FakeBtn([True])  # stuck disabled forever
    assert lever_fill.wait_submit_enabled(page, btn, timeout_ms=300, poll_ms=100) is False
    assert page.waits == 3  # exhausts the full bounded budget, never hangs


# --------------------------------------------------------------------------- #
# End-to-end (browser-backed): the submit-enable gate wired into drive_form.
# --------------------------------------------------------------------------- #

def test_drive_form_lever_custom_question_fills_and_reaches_submittable_state(
        tmp_path, monkeypatch):
    """(a) The required 'Type your response'-style custom-question textarea
    gets a real answer via the SAME answer_for_field pipeline, which in turn
    satisfies the fixture's own disable-until-valid submit gate (mirrors
    Lever's real behavior) -- a live submit goes all the way through and is
    verified, proving the fix resolves the root cause end to end rather than
    just at the static-fields layer."""
    monkeypatch.setenv("CAREEROPS_ALLOW_LIVE_SUBMIT", "true")
    job = {"company": "TestCo", "external_id": "lever-submit-gate",
           "apply_url": _url("apply/lever_submit_gate_form.html")}
    res = drive_form(job, lever.SPEC, _resume(tmp_path), dry_run=False)
    assert res.status == "submitted", res.note
    assert res.hard_block is None
    # Keys are truncated to 40 chars (see _fill_text_fields's `key[:40]`), so
    # match on a distinguishing prefix of the real question rather than the
    # (truncated-away) "distributed systems" tail.
    assert any("relevant experience" in k.lower() for k in res.filled_fields), \
        res.filled_fields


def test_drive_form_lever_blank_custom_question_answer_routes_needs_human(
        tmp_path, monkeypatch):
    """(b) When the answer pipeline resolves a REQUIRED custom question to
    "" (nothing truthful to say), the field is correctly left blank -- never
    fabricated -- and the driver refuses to submit (needs_human /
    missing_fields), even with live submit allowed and the click gate
    reachable. Never a forced click on a form it knows is incomplete."""
    monkeypatch.setenv("CAREEROPS_ALLOW_LIVE_SUBMIT", "true")
    real_answer = _driver.answer_for_field

    def fake_answer(label, options=None, *, job=None, keywords=None):
        if "distributed systems" in (label or "").lower():
            return ""  # the honest pipeline has nothing truthful to offer
        return real_answer(label, options=options, job=job, keywords=keywords)

    monkeypatch.setattr(_driver, "answer_for_field", fake_answer)
    job = {"company": "TestCo", "external_id": "lever-submit-gate-blank",
           "apply_url": _url("apply/lever_submit_gate_form.html")}
    res = drive_form(job, lever.SPEC, _resume(tmp_path), dry_run=False)
    assert res.status == "needs_human", res.note
    assert res.marker_id is None  # never reached the write-ahead click marker
    assert any("distributed systems" in m.lower() for m in res.missing_fields), \
        res.missing_fields
    assert not any("distributed systems" in k.lower() for k in res.filled_fields), \
        res.filled_fields


def test_drive_form_lever_disabled_submit_button_abstains_not_click_timeout(
        tmp_path, monkeypatch):
    """(c) Every required field already has a real value (so neither the
    missing-fields gate nor the validation-error gate fires first), but the
    submit button stays permanently `disabled` with no enabling script at
    all -- a genuinely stuck/broken gate. The driver must wait, then
    ABSTAIN to needs_human -- never force a click that would previously
    surface as the opaque 'submit click failed: TimeoutError' incident, and
    never a false 'submitted'."""
    monkeypatch.setenv("CAREEROPS_ALLOW_LIVE_SUBMIT", "true")
    job = {"company": "TestCo", "external_id": "lever-submit-stuck",
           "apply_url": _url("apply/lever_submit_stuck_disabled_form.html")}
    res = drive_form(job, lever.SPEC, _resume(tmp_path), dry_run=False)
    assert res.status == "needs_human", res.note
    assert res.status != "failed"
    assert res.marker_id is None
    assert "disabled" in res.note.lower()


def test_drive_form_lever_dry_run_never_fabricates_location(tmp_path):
    """End-to-end (dry-run) smoke test of drive_form's Lever branch against
    the static fixture: the generic text-fill pass correctly SKIPS the
    location input (excluded so it is never given a raw, uncommitted
    string -- see the skip in _fill_text_fields), and the dedicated Lever
    step correctly reports it as still missing (no live backend to resolve a
    real suggestion against) -- proving the driver never marks 'Current
    location' filled without a real committed value."""
    job = {"company": "Institute of Foundation Models", "external_id": "lever-dry",
           "apply_url": _url("lever_ifm_location.html")}
    res = drive_form(job, lever.SPEC, _resume(tmp_path), dry_run=True)
    assert res.status == "filled", res.note
    low_missing = " | ".join(res.missing_fields).lower()
    assert "current location" in low_missing
    # Never fabricated: no "Current location" entry in filled_fields at all.
    assert not any("current location" in k.lower() for k in (res.filled_fields or {}))
