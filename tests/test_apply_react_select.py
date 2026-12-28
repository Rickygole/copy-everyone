"""Tests for react-select custom-dropdown filling (Greenhouse "job-boards"
forms and similar). These dropdowns are NOT native <select>: they are a
`div.select__container` holding an `input.select__input[role=combobox]`, and the
chosen value shows up as `div.select__single-value`. The old native-select-only
fill left Country / work-auth / sponsorship empty, so the app correctly stalled
at needs_human. These tests prove the new filler opens each dropdown, types +
picks the right option, verifies the single-value stuck, that a filled
react-select no longer counts as a missing required field, that a fully-filled
form reaches a verified 'submitted', and that an unfillable required
react-select keeps the form at 'needs_human'.

Browser tests run over local file:// fixtures ONLY (never a real employer site),
stub the LLM for determinism, and auto-skip if Playwright/Chromium is missing.
"""

from pathlib import Path

import pytest

from careerops.apply import _driver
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


browser = pytest.mark.skipif(not _chromium_ok(),
                             reason="Playwright/Chromium not available")


def _url(name: str) -> str:
    return (FIX / name).resolve().as_uri()


def _resume(tmp_path: Path) -> Path:
    p = tmp_path / "resume.pdf"
    p.write_bytes(b"%PDF-1.4\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF\n")
    return p


SPEC = FormSpec(ats="test", resume_input="input[type=file]",
                submit_button="button[type=submit]",
                success_selector="#confirmation")

JOB = {"company": "Acme", "external_id": "rs-1", "title": "Research Scientist",
       "description": "Work on llm evaluation and reinforcement learning.",
       "apply_url": None}


@pytest.fixture()
def stub_llm(monkeypatch):
    """Offline, deterministic LLM answer that mentions the research team, so a
    free-text react-select ("Which team excites you most?") snaps to Research."""
    def fake_answer(question, facts, *, job=None, keywords=None):
        from careerops.llm import LLMResult
        return LLMResult(ok=True, text="I would love to join the Research team.")
    monkeypatch.setattr("careerops.llm.answer_question", fake_answer)
    return fake_answer


# --------------------------- low-level filler test --------------------------- #

@browser
def test_filler_opens_types_picks_and_sets_single_value(stub_llm):
    """Directly drive _fill_react_selects and confirm each .select__single-value
    is committed to the right option: Country=United States, auth=Yes,
    sponsorship=No, and the free-text team question snaps the LLM answer."""
    from playwright.sync_api import sync_playwright

    def single_value(page, field):
        return page.locator(f"#{field}").evaluate(
            "(el) => { const c = el.closest('.select__container');"
            " const sv = c && c.querySelector('.select__single-value');"
            " return sv ? sv.textContent.trim() : ''; }")

    with sync_playwright() as pw:
        b = pw.chromium.launch(headless=True)
        page = b.new_page()
        page.goto(_url("react_select_form.html"), wait_until="domcontentloaded")

        filled: dict[str, str] = {}
        log: list[str] = []
        _driver._fill_react_selects(page, JOB, [], filled, log)

        assert single_value(page, "country").startswith("United States")
        assert single_value(page, "work_auth") == "Yes"
        assert single_value(page, "sponsorship") == "No"
        # Free-text-ish question: LLM answer snapped to an available option.
        assert single_value(page, "team") == "Research"

        # The committed values are recorded in filled_fields under their labels.
        assert any(v.startswith("United States") for v in filled.values())
        assert "Yes" in filled.values()
        assert "No" in filled.values()
        b.close()


# ------------------------------ driver-level tests --------------------------- #

@browser
def test_dry_run_fills_react_selects_no_missing_required(tmp_path, stub_llm):
    job = dict(JOB, external_id="rs-dry", apply_url=_url("react_select_form.html"))
    res = drive_form(job, SPEC, _resume(tmp_path), dry_run=True)
    assert res.status == "filled", res.note
    fv = res.filled_fields
    # Each react-select committed the expected option.
    assert any(v.startswith("United States") for v in fv.values())
    assert "Yes" in fv.values()
    assert "No" in fv.values()
    # Plain text + resume still work.
    assert any(v == "Jane" for v in fv.values())
    assert fv.get("_resume")
    # The crux: correctly-set react-selects are NOT reported as empty required.
    assert not res.missing_fields, res.missing_fields


@browser
def test_live_submit_verified_when_react_selects_filled(tmp_path, monkeypatch, stub_llm):
    monkeypatch.setenv("CAREEROPS_ALLOW_LIVE_SUBMIT", "true")
    job = dict(JOB, external_id="rs-ok", apply_url=_url("react_select_form.html"))
    res = drive_form(job, SPEC, _resume(tmp_path), dry_run=False)
    assert res.status == "submitted", res.note
    assert "verified" in res.note.lower()
    assert res.screenshot and Path(res.screenshot).exists()


def _single_value(page, field: str) -> str:
    return page.locator(f"#{field}").evaluate(
        "(el) => { const c = el.closest('.select__container');"
        " const sv = c && c.querySelector('.select__single-value');"
        " return sv ? sv.textContent.trim() : ''; }")


# ------------------------ async / type-ahead react-select -------------------- #

@browser
def test_async_typeahead_location_filled_with_polling(stub_llm):
    """The Location autocomplete renders NO options on open (they arrive ~350ms
    after typing). The filler must treat empty-on-open as type-ahead, type only
    the profile CITY ("Anytown"), POLL for the async options, and pick the
    first city match — committing the SERVER-FORMATTED single-value. The static
    Yes/No, required willingness, and voluntary EEO selects fill in the same pass."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        b = pw.chromium.launch(headless=True)
        page = b.new_page()
        page.goto(_url("react_select_async.html"), wait_until="domcontentloaded")

        filled: dict[str, str] = {}
        log: list[str] = []
        _driver._fill_react_selects(page, JOB, [], filled, log)

        # Async type-ahead: city-only typing picked the right server-formatted
        # option (NOT the combined "Anytown, MD", which would never match).
        loc = _single_value(page, "candidate-location")
        assert loc.startswith("Anytown"), loc
        assert "Maryland" in loc and "United States" in loc, loc

        # Static path still works.
        assert _single_value(page, "work_auth") == "Yes"

        # Required job-specific willingness question -> affirmative (relocation).
        assert _single_value(page, "willing") == "Yes"

        # Voluntary EEO set truthfully from the profile.
        assert _single_value(page, "gender") == "Male"
        assert _single_value(page, "veteran") == "I am not a protected veteran"
        assert _single_value(page, "disability").lower().startswith("no")
        assert _single_value(page, "hispanic") == "No"
        b.close()


@browser
def test_async_would_be_missed_without_polling(stub_llm, monkeypatch):
    """Prove the polling is load-bearing: with the wait_options helper reduced to
    a single non-polling check (the old fixed-wait behavior), the async Location
    option list is still empty when we look, so it is left UNFILLED — while the
    synchronous static selects still fill."""
    from playwright.sync_api import sync_playwright

    def no_poll(page, cont, timeout_ms=2500, poll_ms=200):
        return _driver._react_option_texts(page, cont)  # look once, never wait

    monkeypatch.setattr(_driver, "_react_wait_options", no_poll)

    with sync_playwright() as pw:
        b = pw.chromium.launch(headless=True)
        page = b.new_page()
        page.goto(_url("react_select_async.html"), wait_until="domcontentloaded")

        filled: dict[str, str] = {}
        _driver._fill_react_selects(page, JOB, [], filled, [])

        # Async location never got its options in time -> stays empty.
        assert _single_value(page, "candidate-location") == ""
        # But synchronous static selects are unaffected.
        assert _single_value(page, "work_auth") == "Yes"
        b.close()


@browser
def test_dry_run_fills_async_react_selects_no_missing_required(tmp_path, stub_llm):
    """Driver-level: the async fixture fills end-to-end in dry-run with NO missing
    required field (both required react-selects — Location and willingness —
    committed), plus the voluntary EEO selects."""
    job = dict(JOB, external_id="rs-async",
               apply_url=_url("react_select_async.html"))
    res = drive_form(job, SPEC, _resume(tmp_path), dry_run=True)
    assert res.status == "filled", res.note
    fv = res.filled_fields
    assert any(v.startswith("Anytown") for v in fv.values()), fv
    assert "Yes" in fv.values()          # willingness / work-auth
    assert "Male" in fv.values()         # voluntary EEO
    assert fv.get("_resume")
    # Both required react-selects are committed -> nothing reported missing.
    assert not res.missing_fields, res.missing_fields


@browser
def test_unfillable_react_select_stays_needs_human(tmp_path, monkeypatch, stub_llm):
    """A required react-select whose menu has no options can never be filled, so
    the driver must refuse to submit and stay at needs_human (never a false
    'submitted'), reporting the empty dropdown as a missing required field."""
    html = """<!DOCTYPE html><html><body>
      <form id="app_form">
        <label for="first_name">First Name *</label>
        <input type="text" id="first_name" name="first_name" required>
        <label for="email">Email *</label>
        <input type="email" id="email" name="email" required>
        <div class="select__container" data-field="country">
          <label class="select__label" id="country-label">Country</label>
          <div class="select__control">
            <div class="select__placeholder">Select...</div>
            <input class="select__input" role="combobox" id="country"
                   aria-label="country-label" aria-required="true"
                   autocomplete="off" type="text">
          </div>
          <div class="select__menu" style="display:none"></div>
        </div>
        <label for="resume">Resume/CV *</label>
        <input type="file" id="resume" name="resume" required>
        <div id="errbox"></div>
        <button type="submit">Submit Application</button>
      </form>
      <script>
        // No options for the country react-select -> it can never be committed.
        document.querySelectorAll('.select__container').forEach(function (c) {
          var control = c.querySelector('.select__control');
          control.addEventListener('click', function () {
            c.querySelector('.select__menu').style.display = 'block';
          });
        });
        document.getElementById('app_form').addEventListener('submit', function (e) {
          e.preventDefault();
          var box = document.getElementById('errbox');
          box.setAttribute('role', 'alert');
          box.textContent = 'Country is required';
        });
      </script>
    </body></html>"""
    f = tmp_path / "react_select_unset.html"
    f.write_text(html)
    monkeypatch.setenv("CAREEROPS_ALLOW_LIVE_SUBMIT", "true")
    job = dict(JOB, external_id="rs-unset", apply_url=f.resolve().as_uri())
    res = drive_form(job, SPEC, _resume(tmp_path), dry_run=False)
    assert res.status == "needs_human", res.note
    assert res.status != "submitted"
    assert any("country" in m.lower() for m in res.missing_fields), res.missing_fields


# --------------- BUG 1: container-aware required-completeness check ----------- #

@browser
def test_missing_required_ignores_filled_react_select_remix_inputs(tmp_path, stub_llm):
    """BUG 1 regression: a required react-select holds TWO required, empty-value
    inner inputs — the primary select__input AND a secondary, NON-locatable
    remix-css-* input. Its committed value lives ONLY in .select__single-value.
    `_missing_required_live` must judge such a control by its CONTAINER: a
    committed single-value == satisfied (never flag the empty inner inputs), while
    a container with NO single-value IS reported missing."""
    from playwright.sync_api import sync_playwright

    from careerops.apply.base import extract_form_fields

    with sync_playwright() as pw:
        b = pw.chromium.launch(headless=True)
        page = b.new_page()
        page.goto(_url("react_select_remix.html"), wait_until="domcontentloaded")
        fields = extract_form_fields(page.content())

        # Sanity: the fixture really does contain a required inner input the driver
        # cannot build a selector for (the remix-css secondary) — the exact shape
        # that produced the old false positive.
        req = [f for f in fields if f.get("required")]
        assert any(not f.get("id") and not f.get("name") and not f.get("aria_label")
                   and not f.get("placeholder") for f in req), \
            "fixture must include a non-locatable required (remix) input"

        missing = _driver._missing_required_live(page, fields, str(_resume(tmp_path)))

        # The FILLED Country container is satisfied — never flagged, and none of
        # its empty inner inputs leak through as '*' / 'Select...'.
        assert not any("country" in m.lower() for m in missing), missing
        assert not any(m.strip() in ("*", "Select...", "Select…") for m in missing), missing
        # The UNFILLED Location container (no single-value) IS reported missing.
        assert any("location" in m.lower() for m in missing), missing
        b.close()


# --------------- BUG 2: truthful-or-blank education dropdowns ----------------- #

@browser
def test_education_react_selects_are_truthful_or_blank(stub_llm):
    """BUG 2 regression: School / Degree / Discipline type-ahead react-selects must
    be filled from the REAL resume and commit an option ONLY when it reasonably
    matches — otherwise LEFT BLANK. Never the fabricated first option."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        b = pw.chromium.launch(headless=True)
        page = b.new_page()
        page.goto(_url("react_select_education.html"), wait_until="domcontentloaded")

        filled: dict[str, str] = {}
        log: list[str] = []
        _driver._fill_react_selects(page, JOB, [], filled, log)

        # No real school in the server list -> BLANK (never "Adams State University").
        assert _single_value(page, "school--0") == "", _single_value(page, "school--0")
        # Real school present (NOT first) -> the truthful value is committed.
        assert _single_value(page, "school--1") == "Example State University", \
            _single_value(page, "school--1")
        # Real degree present (NOT first) -> committed, never "Associate's Degree".
        assert _single_value(page, "degree--0") == "Master of Science", \
            _single_value(page, "degree--0")
        # Only decoys (incl. the old fabricated "Accounting") -> BLANK.
        assert _single_value(page, "discipline--0") == "", _single_value(page, "discipline--0")

        # And nothing false was recorded under the education labels.
        for v in filled.values():
            assert "Adams" not in v and "Accounting" not in v and "Associate" not in v, filled
        b.close()


# --------------- GAP 1: required EEO/demographic react-selects --------------- #

def _committed(page, fid: str) -> str:
    """Committed value of a react-select (single- OR multi-value chip)."""
    return page.locator(f'[id="{fid}"]').evaluate(
        "(el) => { const c = el.closest('.select__container');"
        " const s = c && c.querySelector('.select__single-value');"
        " const m = c && c.querySelector('.select__multi-value');"
        " return (s && s.textContent.trim()) || (m && m.textContent.trim()) || ''; }")


@browser
def test_required_demographics_fill_truthful_decline_and_multi(stub_llm):
    """Every REQUIRED EEO/demographic react-select is committed: profile-backed
    ones truthfully (gender=Male, veteran/disability negative, military->not
    served), no-answer ones (sexual orientation, transgender) via a DECLINE
    option (never a fabricated identity), and the 'select up to 2 ethnicities'
    MULTI-select picks Asian."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        b = pw.chromium.launch(headless=True)
        page = b.new_page()
        page.goto(_url("react_select_demographics.html"), wait_until="domcontentloaded")

        filled: dict[str, str] = {}
        _driver._fill_react_selects(page, JOB, [], filled, [])

        # Truthful profile values.
        assert _committed(page, "gender") == "Male"
        assert _committed(page, "veteran") == "I am not a protected veteran"
        assert _committed(page, "disability").lower().startswith("no")
        # 'military status' (no 'veteran' keyword) -> negative option, never the
        # affirmative "I am a veteran".
        assert _committed(page, "military") == "I have not served in the military"

        # No truthful answer -> a DECLINE option, and NEVER a fabricated identity.
        orientation = _committed(page, "orientation")
        assert orientation == "Decline to self-identify", orientation
        assert orientation not in ("Heterosexual", "Gay or Lesbian", "Bisexual")
        trans = _committed(page, "transgender")
        assert trans == "I prefer not to answer", trans
        assert trans not in ("Yes", "No", "Male")

        # Multi-select ethnicities -> Asian chip committed.
        assert _committed(page, "ethnicity") == "Asian", _committed(page, "ethnicity")
        b.close()


@browser
def test_demographics_dry_run_reaches_no_missing_required(tmp_path, stub_llm):
    """Driver-level: the required-demographics form fills end-to-end in dry-run
    with NO missing required field (all EEO react-selects, incl. the multi-select
    ethnicities, are committed and pass the required gate)."""
    job = dict(JOB, external_id="demo",
               apply_url=_url("react_select_demographics.html"))
    res = drive_form(job, SPEC, _resume(tmp_path), dry_run=True)
    assert res.status == "filled", res.note
    assert not res.missing_fields, res.missing_fields
    fv = res.filled_fields
    assert "Male" in fv.values()
    assert any(v == "Asian" for v in fv.values()), fv
    assert any("decline" in v.lower() for v in fv.values()), fv


@browser
def test_demographics_live_submit_verified(tmp_path, monkeypatch, stub_llm):
    """With every required demographic committed, the form's required gate passes
    and the submit reaches a VERIFIED 'submitted'."""
    monkeypatch.setenv("CAREEROPS_ALLOW_LIVE_SUBMIT", "true")
    job = dict(JOB, external_id="demo-ok",
               apply_url=_url("react_select_demographics.html"))
    res = drive_form(job, SPEC, _resume(tmp_path), dry_run=False)
    assert res.status == "submitted", res.note
    assert "verified" in res.note.lower()


@browser
def test_no_decline_option_leaves_required_demographic_needs_human(tmp_path, monkeypatch, stub_llm):
    """A required no-answer demographic (sexual orientation) with NO decline option
    can only be honestly left blank, so the driver must NOT fabricate an identity
    and must stay at needs_human, reporting the empty control as missing."""
    html = """<!DOCTYPE html><html><body>
      <form id="app_form">
        <label for="first_name">First Name *</label>
        <input type="text" id="first_name" name="first_name" required>
        <label for="email">Email *</label>
        <input type="email" id="email" name="email" required>
        <div class="select__container" data-field="orientation">
          <label class="select__label" id="orientation-label">What sexual orientation do you most closely identify with? *</label>
          <div class="select__control">
            <div class="select__placeholder">Select...</div>
            <input class="select__input" role="combobox" id="orientation"
                   aria-label="orientation-label" aria-required="true"
                   autocomplete="off" type="text">
          </div>
          <div class="select__menu" style="display:none"></div>
        </div>
        <label for="resume">Resume/CV *</label>
        <input type="file" id="resume" name="resume" required>
        <div id="errbox"></div>
        <button type="submit">Submit Application</button>
      </form>
      <script>
        var DATA = ["Heterosexual", "Gay or Lesbian", "Bisexual"];  // NO decline
        document.querySelectorAll('.select__container').forEach(function (c) {
          var input = c.querySelector('.select__input');
          var menu = c.querySelector('.select__menu');
          var control = c.querySelector('.select__control');
          function render() {
            var q = (input.value || '').trim().toLowerCase();
            menu.innerHTML = '';
            DATA.filter(function (o) { return !q || o.toLowerCase().indexOf(q) !== -1; })
              .forEach(function (o) {
                var d = document.createElement('div');
                d.className = 'select__option';
                d.textContent = o;
                d.addEventListener('mousedown', function (e) {
                  e.preventDefault();
                  var sv = document.createElement('div');
                  sv.className = 'select__single-value';
                  sv.textContent = o;
                  control.insertBefore(sv, input);
                  menu.style.display = 'none';
                });
                menu.appendChild(d);
              });
          }
          control.addEventListener('click', function () { menu.style.display = 'block'; render(); input.focus(); });
          input.addEventListener('input', function () { menu.style.display = 'block'; render(); });
        });
        document.getElementById('app_form').addEventListener('submit', function (e) {
          e.preventDefault();
          var box = document.getElementById('errbox');
          box.setAttribute('role', 'alert');
          box.textContent = 'Sexual orientation is required';
        });
      </script>
    </body></html>"""
    f = tmp_path / "orientation_no_decline.html"
    f.write_text(html)
    monkeypatch.setenv("CAREEROPS_ALLOW_LIVE_SUBMIT", "true")
    job = dict(JOB, external_id="demo-nodec", apply_url=f.resolve().as_uri())
    res = drive_form(job, SPEC, _resume(tmp_path), dry_run=False)
    assert res.status == "needs_human", res.note
    assert res.status != "submitted"
    assert any("orientation" in m.lower() for m in res.missing_fields), res.missing_fields
    # No fabricated identity was ever recorded.
    for v in res.filled_fields.values():
        assert v not in ("Heterosexual", "Gay or Lesbian", "Bisexual"), res.filled_fields


# --------------- GAP 2: Ashby phone (digit-leading UUID id) ------------------ #

@browser
def test_ashby_phone_digit_leading_id_fills(tmp_path, stub_llm):
    """The real Ashby phone control is a plain <input type=tel> whose UUID id can
    START WITH A DIGIT (e.g. '6c28351c-...'). The old bare `#6c28...` selector was
    invalid, so the required Phone Number was left empty. The driver must now
    locate + fill it and reach no-missing-required."""
    job = dict(JOB, external_id="ashby-phone",
               apply_url=_url("ashby_phone_form.html"))
    res = drive_form(job, SPEC, _resume(tmp_path), dry_run=True)
    assert res.status == "filled", res.note
    # Phone landed from the profile.
    assert any("(555) 010-0100" == v for v in res.filled_fields.values()), res.filled_fields
    # And the required-field gate is satisfied (Phone Number not reported empty).
    assert not res.missing_fields, res.missing_fields
    assert not any("phone" in m.lower() for m in res.missing_fields)


@browser
def test_ashby_phone_live_submit_verified(tmp_path, monkeypatch, stub_llm):
    """The digit-leading-id phone form fills and reaches a verified submit."""
    monkeypatch.setenv("CAREEROPS_ALLOW_LIVE_SUBMIT", "true")
    job = dict(JOB, external_id="ashby-phone-ok",
               apply_url=_url("ashby_phone_form.html"))
    res = drive_form(job, SPEC, _resume(tmp_path), dry_run=False)
    assert res.status == "submitted", res.note
    assert "verified" in res.note.lower()
