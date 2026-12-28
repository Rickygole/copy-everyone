"""Regression tests for group-aware checkbox handling in
`_fill_radios_and_checkboxes` / `_plan_checkbox_checks`.

BUG: a LIVE application to Recursion went out with Canada, United Kingdom,
United States, AND "None of the above" ALL checked for the "Please select the
country(ies) where you have work authorization" question -- self-contradictory
and false (the applicant is authorized in the US ONLY, no sponsorship). The
root cause was that each checkbox in the group was judged independently
against its OWN label instead of the shared group question, so every option
(including the decline option) resolved "Yes" and got ticked.

The pure decision helper `_plan_checkbox_checks` (and its building block
`_choose_checkbox_group`) can be unit-tested with plain dicts -- exactly the
shape `_JS_CHOICE_GROUPS` hands back from the live page -- with no Playwright
required. A browser-level test at the bottom proves the fix end-to-end against
a local HTML fixture that reproduces the exact reported bug.
"""

from pathlib import Path

import pytest

from careerops.apply import _driver

FIX = Path(__file__).parent / "fixtures" / "apply"

JOB = {"company": "Recursion", "external_id": "cb-1"}


def _labels(chosen):
    return [c["label"] for c in chosen]


# --------------------------- pure decision helper --------------------------- #

def test_work_auth_country_group_selects_only_united_states():
    """The exact reported bug: a country-per-checkbox work-authorization group
    must select ONLY 'United States (USA)' -- never Canada, UK, or the decline
    option, and never more than one box."""
    boxes = [
        {"id": "ca", "name": "auth", "value": "CA", "label": "Canada (CA)",
         "question": "Please select the country(ies) where you have work authorization"},
        {"id": "uk", "name": "auth", "value": "UK", "label": "United Kingdom (UK)",
         "question": "Please select the country(ies) where you have work authorization"},
        {"id": "us", "name": "auth", "value": "USA", "label": "United States (USA)",
         "question": "Please select the country(ies) where you have work authorization"},
        {"id": "none", "name": "auth", "value": "none", "label": "None of the above",
         "question": "Please select the country(ies) where you have work authorization"},
    ]
    chosen = _driver._plan_checkbox_checks(boxes, JOB, [])
    assert _labels(chosen) == ["United States (USA)"]


def test_work_auth_group_recognized_even_without_auth_wording_in_question():
    """Fallback: even if the group legend didn't get captured (empty/generic
    question), 2+ country-like option labels are enough to recognize a
    country-eligibility group and pick only the US option."""
    boxes = [
        {"id": "ca", "name": "g", "value": "CA", "label": "Canada (CA)", "question": ""},
        {"id": "us", "name": "g", "value": "USA", "label": "United States (USA)", "question": ""},
        {"id": "none", "name": "g", "value": "none", "label": "None of the above", "question": ""},
    ]
    # Give them all the same non-empty synthetic question so they group together
    # (an empty question never forms a group -- see next test).
    for b in boxes:
        b["question"] = "Country eligibility"
    chosen = _driver._plan_checkbox_checks(boxes, JOB, [])
    assert _labels(chosen) == ["United States (USA)"]


def test_eeo_consent_singleton_still_checked():
    """The EEO data-collection consent checkbox (a singleton, no shared group
    question) must still be checked."""
    boxes = [
        {"id": "consent", "name": "consent", "value": "on",
         "label": "By checking this box, I consent to Acme collecting my "
                  "responses to the above demographic questions.",
         "question": ""},
    ]
    chosen = _driver._plan_checkbox_checks(boxes, JOB, [])
    assert len(chosen) == 1 and chosen[0]["id"] == "consent"


def test_none_of_the_above_never_auto_checked_as_singleton():
    """A lone 'None of the above' checkbox (no group) must never be auto-checked."""
    boxes = [
        {"id": "none", "name": "none", "value": "none",
         "label": "None of the above", "question": ""},
    ]
    chosen = _driver._plan_checkbox_checks(boxes, JOB, [])
    assert chosen == []


def test_generic_single_affirmative_checkbox_still_checked_no_regression():
    """A plain, non-consent, non-country affirmative singleton (e.g. willingness
    to relocate) must still be checked -- this is not a country/consent edge
    case, just the ordinary "Yes" path."""
    boxes = [
        {"id": "reloc", "name": "reloc", "value": "on",
         "label": "Are you willing to relocate for this position?", "question": ""},
    ]
    chosen = _driver._plan_checkbox_checks(boxes, JOB, [])
    assert len(chosen) == 1 and chosen[0]["id"] == "reloc"


def test_non_us_country_singleton_never_checked_even_if_ungrouped():
    """Safety guard: even if a country checkbox somehow ends up as a singleton
    (no shared question captured), a NON-US country must never be checked."""
    boxes = [
        {"id": "ca", "name": "ca", "value": "on", "label": "Canada (CA)", "question": ""},
    ]
    chosen = _driver._plan_checkbox_checks(boxes, JOB, [])
    assert chosen == []


def test_us_country_singleton_is_checked():
    """The mirror image: a lone US country checkbox IS checked."""
    boxes = [
        {"id": "us", "name": "us", "value": "on", "label": "United States (USA)",
         "question": ""},
    ]
    chosen = _driver._plan_checkbox_checks(boxes, JOB, [])
    assert len(chosen) == 1 and chosen[0]["id"] == "us"


def test_sponsorship_yesno_checkbox_group_selects_the_no_option():
    """LIVE bug (Truveta 5555763004 / "truveta-sponsor-10539"): a required
    SINGLE-CHOICE Yes/No sponsorship question --

        "Do you now OR in the future require visa sponsorship to continue
        working in the US? We are unable to sponsor work visas or permits
        (e.g. F-1 OPT, H1-B) at this time."

    -- is rendered by Greenhouse as a checkbox GROUP whose options are
    elaborated Yes/No variants, none of which name a country:

        "Yes, I am on an F1 Visa/CPT/OPT"
        "Yes, I am on an H1B Visa"
        "No, I do not require sponsorship either now OR in the future"
        "Other"

    `_is_work_auth_group` still recognizes this as a work-auth/sponsorship
    group (the question contains "sponsor"), so it used to take the
    country-selection branch and `return []` because no option is a US
    country name -- the required control was left unfilled, blocking the
    pre-submit validation gate. Real labels straight from the verbatim
    captured fieldset -- see tests/fixtures/apply/
    truveta_sponsorship_checkbox_group.html (and the raw DOM capture at
    /tmp/formcapture/truveta-sponsor-10539.html)."""
    question = (
        "Do you now OR in the future require visa sponsorship to continue "
        "working in the US? We are unable to sponsor work visas or permits "
        "(e.g. F-1 OPT, H1-B) at this time."
    )
    labels = [
        "Yes, I am on an F1 Visa/CPT/OPT",
        "Yes, I am on an H1B Visa",
        "No, I do not require sponsorship either now OR in the future",
        "Other",
    ]
    boxes = [
        {"id": f"question_14874100004[]_{i}", "name": "question_14874100004[]",
         "value": str(i), "label": lbl, "question": question}
        for i, lbl in enumerate(labels)
    ]
    chosen = _driver._plan_checkbox_checks(boxes, JOB, [])
    assert _labels(chosen) == [
        "No, I do not require sponsorship either now OR in the future"
    ]


def test_sponsorship_group_still_recognized_as_work_auth_group():
    """Sanity check on the routing: the sponsorship question DOES match
    `_is_work_auth_group` (it contains "sponsor") -- the bug was that this
    branch used to dead-end in `return []` when no option names a country,
    instead of falling through to the generic single-choice resolution."""
    question = "Do you now OR in the future require visa sponsorship to continue working in the US?"
    labels = [
        "Yes, I am on an H1B Visa",
        "No, I do not require sponsorship either now OR in the future",
    ]
    assert _driver._is_work_auth_group(question, labels)


def test_generic_multi_select_group_picks_matching_option_only(monkeypatch):
    """A non-country, non-work-auth multi-select group still resolves to a
    single (or truthful subset of) matching option(s), never all of them."""
    boxes = [
        {"id": "py", "name": "skills", "value": "py", "label": "Python",
         "question": "Which of the following do you have experience with?"},
        {"id": "none", "name": "skills", "value": "none", "label": "None of the above",
         "question": "Which of the following do you have experience with?"},
    ]

    def fake_answer_for_field(question, options=None, *, job=None, keywords=None):
        return "Python"

    monkeypatch.setattr(_driver, "answer_for_field", fake_answer_for_field)
    chosen = _driver._plan_checkbox_checks(boxes, JOB, [])
    assert _labels(chosen) == ["Python"]


# --------------------------- FIX 5: unresolved required groups -------------- #
# A "select all that apply" GROUP where nothing confidently matches the
# resolved answer must NOT be left silently unchecked when it is REQUIRED --
# that used to sail through the pre-submit gate as a false "filled" with real
# data loss. `_plan_checkbox_checks`'s optional `unresolved` sink reports the
# group's question text so the caller can route it to needs_human, same as
# any other required-but-empty control.

def test_required_group_with_no_confident_match_reported_unresolved(monkeypatch):
    """A required skills 'select all that apply' group where the resolved
    answer matches NO option must be reported via `unresolved` -- never
    silently left unchecked with no signal at all."""
    boxes = [
        {"id": "cobol", "name": "skills", "value": "cobol", "label": "COBOL",
         "question": "Which of the following do you have experience with?",
         "required": True},
        {"id": "fortran", "name": "skills", "value": "fortran", "label": "FORTRAN",
         "question": "Which of the following do you have experience with?",
         "required": True},
    ]

    def fake_answer_for_field(question, options=None, *, job=None, keywords=None):
        return "Python"  # matches NEITHER option

    monkeypatch.setattr(_driver, "answer_for_field", fake_answer_for_field)
    unresolved: list[str] = []
    chosen = _driver._plan_checkbox_checks(boxes, JOB, [], unresolved=unresolved)
    assert chosen == []  # never fabricate a selection nothing truthfully matches
    assert len(unresolved) == 1
    assert "experience with" in unresolved[0].lower()


def test_non_required_group_with_no_confident_match_not_reported_unresolved(monkeypatch):
    """The mirror case: an OPTIONAL group with no confident match is left
    unchecked exactly as before, but is NOT reported as missing -- an honest,
    harmless blank, same as any other optional field nothing matched."""
    boxes = [
        {"id": "cobol", "name": "skills", "value": "cobol", "label": "COBOL",
         "question": "Which of the following do you have experience with?",
         "required": False},
        {"id": "fortran", "name": "skills", "value": "fortran", "label": "FORTRAN",
         "question": "Which of the following do you have experience with?",
         "required": False},
    ]

    def fake_answer_for_field(question, options=None, *, job=None, keywords=None):
        return "Python"

    monkeypatch.setattr(_driver, "answer_for_field", fake_answer_for_field)
    unresolved: list[str] = []
    chosen = _driver._plan_checkbox_checks(boxes, JOB, [], unresolved=unresolved)
    assert chosen == []
    assert unresolved == []


def test_required_group_with_confident_match_not_reported_unresolved():
    """A required group that DOES resolve to a matching option must never be
    reported unresolved (no regression on the ordinary, working path)."""
    boxes = [
        {"id": "ca", "name": "auth", "value": "CA", "label": "Canada (CA)",
         "question": "Please select the country(ies) where you have work authorization",
         "required": True},
        {"id": "us", "name": "auth", "value": "USA", "label": "United States (USA)",
         "question": "Please select the country(ies) where you have work authorization",
         "required": True},
    ]
    unresolved: list[str] = []
    chosen = _driver._plan_checkbox_checks(boxes, JOB, [], unresolved=unresolved)
    assert _labels(chosen) == ["United States (USA)"]
    assert unresolved == []


def test_unresolved_defaults_to_none_and_never_raises():
    """Callers that don't care about unresolved groups (e.g. every existing
    call site/test above) must keep working unchanged with no `unresolved`
    argument at all."""
    boxes = [
        {"id": "cobol", "name": "skills", "value": "cobol", "label": "COBOL",
         "question": "Which of the following do you have experience with?",
         "required": True},
        {"id": "fortran", "name": "skills", "value": "fortran", "label": "FORTRAN",
         "question": "Which of the following do you have experience with?",
         "required": True},
    ]
    chosen = _driver._plan_checkbox_checks(boxes, JOB, [])  # no unresolved= at all
    assert chosen == []


# ------------------------------ helper regexes ------------------------------ #

def test_is_none_option():
    assert _driver._is_none_option("None of the above")
    assert _driver._is_none_option("Prefer not to answer")
    assert not _driver._is_none_option("United States (USA)")


def test_is_us_option():
    assert _driver._is_us_option("United States (USA)")
    assert _driver._is_us_option("USA")
    assert not _driver._is_us_option("United Kingdom (UK)")
    assert not _driver._is_us_option("Canada (CA)")


def test_looks_like_country_option():
    assert _driver._looks_like_country_option("Canada (CA)")
    assert _driver._looks_like_country_option("United Kingdom (UK)")
    assert _driver._looks_like_country_option("United States (USA)")
    assert not _driver._looks_like_country_option("Python")


# ------------------------------ browser regression --------------------------- #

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


@browser
def test_driver_checks_only_us_on_live_page_reproducing_recursion_bug(tmp_path):
    """End-to-end reproduction of the exact reported bug against a real page:
    drive_form must check ONLY United States (USA), never Canada/UK/None."""
    from playwright.sync_api import sync_playwright

    html = """<!DOCTYPE html><html><body>
      <form id="app_form">
        <fieldset>
          <legend>Please select the country(ies) where you have work authorization</legend>
          <label><input type="checkbox" id="ca" name="auth" value="CA"> Canada (CA)</label>
          <label><input type="checkbox" id="uk" name="auth" value="UK"> United Kingdom (UK)</label>
          <label><input type="checkbox" id="us" name="auth" value="USA"> United States (USA)</label>
          <label><input type="checkbox" id="none_auth" name="auth" value="none"> None of the above</label>
        </fieldset>
        <label><input type="checkbox" id="consent" name="consent">
          By checking this box, I consent to Acme collecting my responses.</label>
        <label for="resume">Resume/CV *</label>
        <input type="file" id="resume" name="resume" required>
        <button type="submit">Submit Application</button>
      </form>
    </body></html>"""
    f = tmp_path / "recursion_country_checkboxes.html"
    f.write_text(html)

    with sync_playwright() as pw:
        b = pw.chromium.launch(headless=True)
        page = b.new_page()
        page.goto(f.resolve().as_uri(), wait_until="domcontentloaded")

        filled: dict[str, str] = {}
        log: list[str] = []
        _driver._fill_radios_and_checkboxes(page, JOB, [], filled, log)

        assert page.locator("#us").is_checked()
        assert not page.locator("#ca").is_checked()
        assert not page.locator("#uk").is_checked()
        assert not page.locator("#none_auth").is_checked()
        # The unrelated consent checkbox is unaffected by the country group fix.
        assert page.locator("#consent").is_checked()
        b.close()


@browser
def test_driver_checks_no_on_truveta_sponsorship_checkbox_group_fixture():
    """End-to-end reproduction of the LIVE Truveta 10539 bug against the real,
    verbatim-captured fieldset markup (tests/fixtures/apply/
    truveta_sponsorship_checkbox_group.html): drive_form's checkbox-group fill
    must check exactly the "No, I do not require sponsorship..." option and
    leave the required group answered -- never [] (the reported failure) and
    never more than one option checked."""
    from playwright.sync_api import sync_playwright

    f = FIX / "truveta_sponsorship_checkbox_group.html"

    with sync_playwright() as pw:
        b = pw.chromium.launch(headless=True)
        page = b.new_page()
        page.goto(f.resolve().as_uri(), wait_until="domcontentloaded")

        filled: dict[str, str] = {}
        log: list[str] = []
        _driver._fill_radios_and_checkboxes(page, JOB, [], filled, log)

        no_box = page.locator("#question_14874100004\\[\\]_56262956004")
        assert no_box.is_checked()
        for cid in ("56262954004", "56262955004", "56262957004"):
            other = page.locator(f"input[name='question_14874100004[]'][value='{cid}']")
            assert not other.is_checked()
        b.close()
