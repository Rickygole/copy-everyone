"""Regression tests for the Greenhouse EEO self-ID dropdowns (Disability,
Veteran, Gender, Hispanic/Latino, Race) being left EMPTY by the react-select
filler, which tripped the deterministic broken-form gate on nearly every
Greenhouse application ("required fields empty after fill: Disability Status*").

ROOT CAUSE (proven live against
https://job-boards.greenhouse.io/pitchbookdata/jobs/4687505006, captured to
tests/fixtures/greenhouse_eeo_form.html): every EEO question IS a normal
react-select (`div.select__container` + `input.select__input[role=combobox]`)
-- label resolution, option-reading, and answer_for_field/_snap_to_option all
already worked correctly for it in isolation. The actual bug was in
`_fill_react_selects`'s LOOP: it snapshotted `n = containers.count()` ONCE
before iterating a fixed `range(n)` of positional indices. Answering "Are you
Hispanic/Latino?" = No makes Greenhouse insert a BRAND NEW "Please identify
your race" `.select__container` into the DOM immediately after it, shifting
every later container (Veteran Status, and the form's LAST field, Disability
Status) down by one position. Since the loop bound was frozen at the
PRE-insertion count, its last iteration landed on what used to be the
second-to-last field, and the true last field -- Disability Status on this
exact form -- was never visited at all.

The fix (`_fill_react_selects` + `_react_container_ident`) re-queries the live
container list on every pass and tracks already-handled containers by a STABLE
identity (input id, else label) instead of a positional index, looping until a
full pass makes no further progress -- so a container revealed mid-fill is
picked up on the next pass.
"""

from pathlib import Path

import pytest

from careerops import config
from careerops.apply import _driver
from careerops.apply import base

FIX = Path(__file__).parent / "fixtures"
FIX_APPLY = FIX / "apply"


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

JOB = {"company": "PitchBook", "external_id": "eeo-1", "title": "Data Analyst",
       "description": "Work with data and analytics.", "apply_url": None}


# --------------------------------------------------------------------------- #
# Offline (no browser): the captured REAL PitchBook DOM, parsed structurally.
# --------------------------------------------------------------------------- #

# The real option texts read live off the PitchBook Greenhouse form for each
# EEO react-select (client-rendered by React; NOT present in the static HTML,
# so a synthetic-but-grounded option list is used here for the offline test).
_REAL_GENDER_OPTIONS = ["Male", "Female", "Decline To Self Identify"]
_REAL_HISPANIC_OPTIONS = ["Yes", "No", "Decline To Self Identify"]
_REAL_VETERAN_OPTIONS = [
    "I am not a protected veteran",
    "I identify as one or more of the classifications of a protected veteran",
    "I don't wish to answer",
]
_REAL_DISABILITY_OPTIONS = [
    "Yes, I have a disability, or have had one in the past",
    "No, I do not have a disability and have not had one in the past",
    "I do not want to answer",
]


def test_greenhouse_eeo_form_fixture_detects_required_react_selects():
    """The captured real-DOM fixture's Disability/Veteran/Gender/Hispanic
    controls are detected by extract_form_fields as required react-select
    combobox inputs (id + aria-required="true" both resolve correctly)."""
    html = (FIX / "greenhouse_eeo_form.html").read_text(encoding="utf-8")
    fields = base.extract_form_fields(html)
    by_id = {f["id"]: f for f in fields if f.get("id")}

    for fid, expect_label in (
        ("disability_status", "disability"),
        ("veteran_status", "veteran"),
        ("gender", "gender"),
        ("hispanic_ethnicity", "hispanic"),
    ):
        assert fid in by_id, f"{fid!r} control not found by extract_form_fields"
        f = by_id[fid]
        assert f["required"] is True, f
        assert expect_label in f["label"].lower(), f


def test_snap_to_option_resolves_eeo_answers_to_real_option_text():
    """Given the profile's EEO answers, _snap_to_option resolves each to the
    EXACT real option text observed on the live PitchBook form -- i.e. the
    matching logic was never the problem; only the widget-loop was."""
    vals = base.field_values()

    disability = base._snap_to_option(vals["disability_status"], _REAL_DISABILITY_OPTIONS)
    assert disability in _REAL_DISABILITY_OPTIONS
    assert disability.lower().startswith("no")

    veteran = base._snap_to_option(vals["veteran_status"], _REAL_VETERAN_OPTIONS)
    assert veteran in _REAL_VETERAN_OPTIONS
    assert veteran == "I am not a protected veteran"

    hispanic = base._snap_to_option(vals["hispanic_latino"], _REAL_HISPANIC_OPTIONS)
    assert hispanic in _REAL_HISPANIC_OPTIONS
    assert hispanic == "No"

    gender = base._snap_to_option(vals["gender"], _REAL_GENDER_OPTIONS)
    assert gender in _REAL_GENDER_OPTIONS
    assert gender == "Male"


def test_answer_for_field_end_to_end_for_disability_label():
    """The exact label text Greenhouse renders ("Disability Status") maps
    through map_label_to_value + answer_for_field to a real option string."""
    mapped = base.map_label_to_value("Disability Status")
    assert mapped and "disability" in mapped.lower()

    answered = base.answer_for_field(
        "Disability Status", options=_REAL_DISABILITY_OPTIONS, job=JOB, keywords=[])
    assert answered in _REAL_DISABILITY_OPTIONS
    assert answered.lower().startswith("no")


# --------------------------------------------------------------------------- #
# Regression: `_is_education_label` false-matching the disability question and
# the "highest level of education" LEVEL question (Samsara, confirmed live).
# --------------------------------------------------------------------------- #

# The two real Samsara labels that `_is_education_label` used to WRONGLY match
# (via bare `\bmajor\b` and `\beducation\b`), routing them to the school-name
# filler (_react_fill_education) instead of the normal answer_for_field path --
# no school name ever matches a Yes/No-decline or a High-School/Bachelor's/
# Master's/PhD dropdown, so both fields were left BLANK -> needs_human.
_DISABILITY_LABEL = (
    "Do you have a physical or mental disability, impairment, or condition "
    "that substantially limits major life activity?")
_HIGHEST_EDU_LEVEL_LABEL = (
    "What is your highest level of education in Computer Science, Software "
    "Engineering, or a related technical field?")


def test_is_education_label_excludes_disability_and_education_level_questions():
    assert _driver._is_education_label(_DISABILITY_LABEL) is False
    assert _driver._is_education_label(_HIGHEST_EDU_LEVEL_LABEL) is False
    # The level question IS the dedicated "highest level of education" class,
    # answered via the normal path -> screener.highest_education_level.
    assert base.is_highest_education_level_question(_HIGHEST_EDU_LEVEL_LABEL)


def test_is_education_label_still_matches_real_school_degree_discipline_fields():
    for label in ("School", "University / College", "Degree", "Field of Study",
                  "Discipline"):
        assert _driver._is_education_label(label) is True, label


# --------------------------------------------------------------------------- #
# FIX 1 (2026-08-06, 14x in the backlog, PROVEN blank): "highest level of
# education" dropdowns that list ABBREVIATED degree options ("M.A./ M.S.",
# "B.S.", "Ph.D") used to answer BLANK -- the configured "Master's Degree"
# string shares no exact/substring/token match with an abbreviation, so
# `_snap_to_option` fell through every match strategy. Fixed by
# `highest_education_answer`, which resolves both the configured level and
# each option to a comparable LEVEL RANK (see its module comment in
# apply/base.py). REAL captured option lists below.
# --------------------------------------------------------------------------- #

# Real Stripe Greenhouse "What is your highest level of education?" options.
_STRIPE_EDU_OPTIONS = ["B.A./ B.S.", "M.A./ M.S.", "Ph.D"]
# Real captured abbreviated options from another Greenhouse form.
_ABBREV_EDU_OPTIONS = ["B.S.", "M.S.", "Ph.D", "None"]
# Full-name options (must keep working, unchanged).
_FULL_NAME_EDU_OPTIONS = ["High School", "Bachelor's Degree", "Master's Degree",
                          "Doctorate"]
# A form offering NOTHING at or above Jane's real Master's level -- must
# NEVER overclaim a Master's/Doctorate he doesn't (yet) hold on this form's
# terms; the highest TRUTHFUL option is Bachelor's (he really holds one).
_BELOW_LEVEL_EDU_OPTIONS = ["High School", "Bachelor's Degree"]


def _edu_level_test_profile():
    return {
        "identity": {"full_name": "Jane Doe"},
        "screener": {"highest_education_level": "Master's Degree"},
        "work_authorization": {"authorized_us": True, "requires_sponsorship": False},
        "eeo": {}, "compensation": {}, "address": {},
    }


def test_highest_education_answer_resolves_stripe_abbreviated_options(monkeypatch):
    monkeypatch.setattr(config, "profile", _edu_level_test_profile)
    q = "What is your highest level of education?"
    assert base.answer_custom_question(q, options=_STRIPE_EDU_OPTIONS) == "M.A./ M.S."
    assert base.answer_for_field(q, options=_STRIPE_EDU_OPTIONS) == "M.A./ M.S."


def test_highest_education_answer_resolves_bare_abbreviated_options(monkeypatch):
    monkeypatch.setattr(config, "profile", _edu_level_test_profile)
    q = "What is your highest level of education?"
    assert base.answer_custom_question(q, options=_ABBREV_EDU_OPTIONS) == "M.S."


def test_highest_education_answer_still_resolves_full_name_options(monkeypatch):
    monkeypatch.setattr(config, "profile", _edu_level_test_profile)
    q = "What is your highest level of education?"
    assert (base.answer_custom_question(q, options=_FULL_NAME_EDU_OPTIONS)
            == "Master's Degree")


def test_highest_education_answer_never_overclaims_above_real_level(monkeypatch):
    monkeypatch.setattr(config, "profile", _edu_level_test_profile)
    q = "What is your highest level of education?"
    ans = base.answer_custom_question(q, options=_BELOW_LEVEL_EDU_OPTIONS)
    assert ans == "Bachelor's Degree"
    assert ans not in ("Master's Degree", "Doctorate")


def test_highest_education_answer_recognized_for_technical_field_phrasing(monkeypatch):
    # The "... in Computer Science, Software Engineering, or a related
    # technical field?" phrasing (real captured Samsara label) must still
    # resolve to the abbreviated Master's option -- his M.S. Advanced
    # Computing IS a related technical field.
    monkeypatch.setattr(config, "profile", _edu_level_test_profile)
    q = ("What is your highest level of education in Computer Science, "
         "Software Engineering, or a related technical field?")
    assert base.is_highest_education_level_question(q) is True
    assert base.answer_custom_question(q, options=_STRIPE_EDU_OPTIONS) == "M.A./ M.S."


def test_degree_level_rank_recognizes_abbreviations_and_synonyms():
    masters = ["M.S.", "M.A.", "M.A./ M.S.", "MS", "MA", "MSc", "Master's",
               "Masters", "Master of Science", "Graduate degree"]
    for opt in masters:
        assert base._degree_level_rank(opt) == 3, opt
    bachelors = ["B.S.", "B.A.", "B.A./ B.S.", "BS", "BA", "Bachelor's",
                 "Bachelors", "Undergraduate degree"]
    for opt in bachelors:
        assert base._degree_level_rank(opt) == 2, opt
    doctorate = ["Ph.D", "PhD", "Doctorate", "Doctoral"]
    for opt in doctorate:
        assert base._degree_level_rank(opt) == 4, opt
    # No recognizable level -> None, never guessed.
    for opt in ("None", "Other", "Prefer not to say"):
        assert base._degree_level_rank(opt) is None, opt


# --------------------------------------------------------------------------- #
# Browser: the conditional-reveal bug, reproduced structurally + fixed.
# --------------------------------------------------------------------------- #

def _url(name: str) -> str:
    return (FIX_APPLY / name).resolve().as_uri()


def _single_value(page, field: str) -> str:
    return page.locator(f'[id="{field}"]').evaluate(
        "(el) => { const c = el.closest('.select__container');"
        " const sv = c && c.querySelector('.select__single-value');"
        " return sv ? sv.textContent.trim() : ''; }")


@browser
def test_conditionally_revealed_field_no_longer_skips_disability():
    """Reproduces the real PitchBook bug structurally: answering
    Hispanic/Latino inserts a NEW "race" react-select mid-fill, shifting
    Veteran Status and Disability Status (the form's LAST field) down by one
    DOM position. The fixed `_fill_react_selects` must still reach and commit
    Disability Status (and the newly-revealed Race field)."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        b = pw.chromium.launch(headless=True)
        page = b.new_page()
        page.goto(_url("react_select_conditional_reveal.html"),
                  wait_until="domcontentloaded")

        filled: dict[str, str] = {}
        log: list[str] = []
        _driver._fill_react_selects(page, JOB, [], filled, log)

        # The conditionally-revealed field itself got filled.
        assert _single_value(page, "race"), "race field (revealed mid-fill) is empty"
        # The crux: Disability Status (shifted past the original loop bound)
        # is now committed, never silently skipped.
        disability = _single_value(page, "disability_status")
        assert disability, "Disability Status is EMPTY -- the bug this fixes"
        assert disability.lower().startswith("no")
        # Sanity: nothing upstream regressed.
        assert _single_value(page, "gender") == "Male"
        assert _single_value(page, "hispanic_ethnicity") == "No"
        assert _single_value(page, "veteran_status") == "I am not a protected veteran"
        b.close()


@browser
def test_conditional_reveal_form_reaches_no_missing_required():
    """Driver-level: missing_required_live must no longer report Disability
    Status (or any other EEO react-select) as empty once the conditionally
    revealed field is accounted for."""
    from playwright.sync_api import sync_playwright

    from careerops.apply.base import extract_form_fields

    with sync_playwright() as pw:
        b = pw.chromium.launch(headless=True)
        page = b.new_page()
        page.goto(_url("react_select_conditional_reveal.html"),
                  wait_until="domcontentloaded")

        fields = extract_form_fields(page.content())
        filled: dict[str, str] = {}
        log: list[str] = []
        page.fill("#first_name", "Jane")
        page.fill("#email", "jane@example.com")
        _driver._fill_react_selects(page, JOB, [], filled, log)

        missing = _driver._missing_required_live(page, fields, resume_path=None)
        assert not any("disability" in m.lower() for m in missing), missing
        # Resume input is required too but out of scope for this test -- drop it.
        missing = [m for m in missing if "resume" not in m.lower()
                   and "cv" not in m.lower()]
        assert not missing, missing
        b.close()
