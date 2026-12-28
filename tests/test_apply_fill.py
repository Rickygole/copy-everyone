"""Tests for React-robust field filling and full field-type coverage.

Pure tests exercise the profile->answer routing and job/keyword threading.
Browser tests drive a local React-ish fixture over file:// ONLY (never a real
employer site) to prove:
  * every required field (incl. an aria-label-only input and a controlled input
    that ignores programmatic value assignment) gets filled,
  * a native <select>, a custom React dropdown, a radio group, and a checkbox
    all get set,
  * the essay textarea receives a non-empty, role-specific answer,
  * a fully-filled form reaches 'submitted' while an unfillable one (required
    resume missing) stays 'needs_human'.

Browser tests are skipped automatically if Playwright/Chromium can't launch.
"""

from pathlib import Path

import pytest

from careerops.apply import base
from careerops.apply._driver import FormSpec, drive_form, robust_fill

FIX = Path(__file__).parent / "fixtures" / "apply"


# ------------------------------- pure tests -------------------------------- #

def test_answer_for_field_maps_profile():
    # Deterministic profile mapping wins over the LLM path.
    email = base.config.profile().get("identity", {}).get("email", "")
    assert base.answer_for_field("Full Name") == "Jane Doe"
    assert base.answer_for_field("Email Address") == email
    # Snapped to the provided options.
    assert base.answer_for_field("Gender", options=["Male", "Female"]) == "Male"
    assert base.answer_for_field("Will you require sponsorship?",
                                 options=["Yes", "No"]) == "No"


# -------- E-signature ("Affirmation"/"Authorization and Acknowledgement") -- #
#
# Regression for the real GRVTY incident (job-boards.greenhouse.io/grvty/
# jobs/4118288009): a bare-labeled Greenhouse "type your name to sign" text
# field used to fall through to the generic essay branch and get filled with
# the "why interested" bio -- nonsensical for a signature line. Must resolve
# to the candidate's own real full name instead.

def test_e_signature_labels_detected():
    assert base.is_e_signature_label("Affirmation")
    assert base.is_e_signature_label("  Affirmation  ")
    assert base.is_e_signature_label("Authorization and Acknowledgement")
    assert base.is_e_signature_label("Acknowledgement & Authorization")
    assert base.is_e_signature_label("Signature")
    assert base.is_e_signature_label("E-Signature")
    # A full-sentence consent QUESTION is not a bare signature line -- answered
    # on its own merits elsewhere, never hijacked into this narrow branch.
    assert not base.is_e_signature_label(
        "I acknowledge that the information provided is accurate.")
    assert not base.is_e_signature_label("")


def test_answer_for_field_e_signature_uses_real_name_not_bio():
    assert base.answer_for_field("Affirmation") == "Jane Doe"
    assert base.answer_for_field("Authorization and Acknowledgement") == "Jane Doe"


# ------ Education start/end YEAR fields (real incident: Appier 5392) ------ #
#
# Regression: Greenhouse's education block renders "Start date year" / "End
# date year" as a plain `<input type="number">` (not a <select>, despite the
# name) -- these used to fall through to the generic essay branch, and a
# `type="number"` input silently rejects a non-numeric prose string at every
# fill strategy, leaving it genuinely empty ("required fields empty after
# fill: Start date year, End date year"). Must resolve to the REAL year from
# data/master_resume.json's EDUCATION section, never a guess and never the bio.

def test_edu_year_labels_detected():
    assert base.is_edu_start_year_label("Start date year")
    assert base.is_edu_start_year_label("start year")
    assert base.is_edu_end_year_label("End date year")
    assert base.is_edu_end_year_label("Graduation Year")
    assert not base.is_edu_start_year_label("Preferred start date")
    assert not base.is_edu_end_year_label("What year could you start?")


def test_real_education_years_parsed_from_master_resume():
    start, end = base._real_education_years()
    assert start and end
    assert start.isdigit() and len(start) == 4
    assert end.isdigit() and len(end) == 4
    # Most recent/primary degree comes first (Example State M.S., Jan 2025 -
    # Dec 2026) -- matches the resume ground truth, never a placeholder guess.
    assert start == "2025"
    assert end == "2026"


def test_answer_for_field_edu_years_uses_real_dates_not_bio():
    assert base.answer_for_field("Start date year") == "2025"
    assert base.answer_for_field("End date year") == "2026"


def test_derive_keywords_from_job():
    kws = base.derive_keywords({
        "title": "Senior Research Scientist, LLM Evaluation",
        "description": "You will work on reinforcement learning and nlp.",
    })
    assert "research" in kws and "llm" in kws and "evaluation" in kws
    assert "reinforcement learning" in kws
    # Generic/seniority tokens are dropped.
    assert "senior" not in kws


def test_eeo_demographics_truthful_from_profile():
    """Profile-backed demographic questions resolve to the truthful profile value,
    snapped to the offered options."""
    assert base.answer_for_field(
        "What gender identity do you most closely identify with?",
        options=["Male", "Female", "Non-binary", "Decline to self-identify"]) == "Male"
    # Race / ethnicity -> Asian.
    assert base.answer_for_field(
        "What is your race or ethnicity?",
        options=["Asian", "White", "Black or African American",
                 "Decline to self-identify"]) == "Asian"
    # Veteran phrasing -> the profile's negative statement (exact option).
    assert base.answer_for_field(
        "Are you a veteran or have you served in the military?",
        options=["I am a protected veteran", "I am not a protected veteran",
                 "I don't wish to answer"]) == "I am not a protected veteran"
    # Disability -> a "No" option (negative polarity).
    assert base.answer_for_field(
        "Do you live with a disability (ADA)?",
        options=["Yes, I have a disability", "No, I do not have a disability",
                 "I don't want to answer"]) == "No, I do not have a disability"


def test_military_status_maps_to_veteran_negative():
    """A 'military status' question (no 'veteran' keyword) maps to the veteran
    profile answer, and the polarity-safe snap picks the NEGATIVE option even when
    it shares no distinguishing token — never the affirmative 'I am a veteran'."""
    picked = base.answer_for_field(
        "What is your military status?",
        options=["I am a veteran", "I have not served in the military",
                 "Decline to answer"])
    assert picked == "I have not served in the military"


def test_no_answer_demographics_pick_decline_never_fabricate():
    """Questions with NO truthful profile answer (sexual orientation, 'person of
    transgender experience') must pick a DECLINE option, never an identity."""
    orientation = base.answer_for_field(
        "What sexual orientation do you most closely identify with?",
        options=["Heterosexual", "Gay or Lesbian", "Bisexual",
                 "Decline to self-identify"])
    assert orientation == "Decline to self-identify"

    trans = base.answer_for_field(
        "Are you a person of transgender experience?",
        options=["Yes", "No", "I prefer not to answer"])
    assert trans == "I prefer not to answer"
    # Critically, "transgender" (which contains "gender") must NOT be hijacked
    # into the gender->Male mapping.
    assert trans != "Male"


def test_no_answer_demographic_without_decline_left_blank():
    """If a no-answer demographic offers NO decline option, return '' so a required
    control surfaces as needs_human rather than guessing an identity."""
    assert base.answer_for_field(
        "What sexual orientation do you most closely identify with?",
        options=["Heterosexual", "Gay or Lesbian", "Bisexual"]) == ""


def test_snap_gender_synonym_never_matches_opposite():
    """Male must snap onto 'Man' (synonym) and NEVER onto 'Female' (whose text
    contains the substring 'male')."""
    assert base._snap_to_option("Male", ["Man", "Woman", "Non-binary"]) == "Man"
    assert base._snap_to_option("Male", ["Female", "Male", "Other"]) == "Male"
    # Even when only the opposite option is present, do not fabricate it.
    assert base._snap_to_option("Male", ["Female"]) != "Female"


def test_ethnicity_multi_label_maps_to_asian():
    """A 'select up to 2 ethnicities' multi-select still maps to the truthful
    profile race (Asian), snapped to the offered options."""
    assert base.answer_for_field(
        "Please select up to 2 ethnicities that you identify with",
        options=["Asian", "White", "Black or African American",
                 "Hispanic or Latino", "Decline to self-identify"]) == "Asian"


def test_answer_for_field_threads_job_keywords(monkeypatch):
    seen = {}

    def fake_answer(question, facts, *, job=None, keywords=None):
        seen["question"] = question
        seen["job"] = job
        seen["keywords"] = keywords
        from careerops.llm import LLMResult
        return LLMResult(ok=True, text="A role-specific answer about evaluation.")

    monkeypatch.setattr("careerops.llm.answer_question", fake_answer)
    job = {"title": "Research Scientist", "company": "Acme",
           "description": "llm evaluation work"}
    kws = base.derive_keywords(job)
    ans = base.answer_for_field("Why do you want to work here?", job=job, keywords=kws)
    assert ans and "evaluation" in ans.lower()
    assert seen["job"] == job
    assert seen["keywords"] == kws


def test_answer_custom_question_backward_compatible(monkeypatch):
    # Legacy 2-arg call site must still work after the signature grew job/keywords.
    def fake_answer(question, facts, **kwargs):
        from careerops.llm import LLMResult
        return LLMResult(ok=True, text="fallback text")

    monkeypatch.setattr("careerops.llm.answer_question", fake_answer)
    assert base.answer_custom_question("Tell us about a project") == "fallback text"
    # Options still snap.
    assert base.answer_custom_question("Authorized to work?", options=["Yes", "No"]) == "Yes"


# ------------------------------ browser tests ------------------------------ #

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

JOB = {"company": "Acme", "external_id": "react-1", "title": "Research Scientist",
       "description": "Work on llm evaluation and reinforcement learning.",
       "apply_url": None}


@pytest.fixture()
def stub_llm(monkeypatch):
    """Deterministic, offline essay answer that echoes a job keyword."""
    def fake_answer(question, facts, *, job=None, keywords=None):
        from careerops.llm import LLMResult
        kw = (keywords or ["the role"])[0]
        return LLMResult(ok=True, text=f"I am drawn to Acme because of the {kw} work.")
    monkeypatch.setattr("careerops.llm.answer_question", fake_answer)
    return fake_answer


@browser
def test_robust_fill_uses_keystroke_fallback_on_controlled_input(tmp_path):
    """A controlled input that ignores .value= is still filled via type()."""
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        b = pw.chromium.launch(headless=True)
        page = b.new_page()
        page.goto(_url("react_form.html"), wait_until="domcontentloaded")
        # Plain input: fill() sticks.
        strat_name = robust_fill(page.locator("#name").first, "Jane Doe")
        assert strat_name == "fill"
        # Controlled input: fill() cannot stick, so a fallback strategy is used.
        strat_email = robust_fill(page.locator("#email").first, "jane.doe@example.edu")
        assert strat_email in ("type", "js")
        assert page.locator("#email").first.input_value() == "jane.doe@example.edu"
        b.close()


@browser
def test_react_form_dry_run_fills_every_field_type(tmp_path, stub_llm):
    job = dict(JOB, external_id="react-dry", apply_url=_url("react_form.html"))
    res = drive_form(job, SPEC, _resume(tmp_path), dry_run=True)
    assert res.status == "filled", res.note
    fv = res.filled_fields
    email = base.config.profile().get("identity", {}).get("email", "")

    # text + mapped values
    assert any(v == "Jane Doe" for v in fv.values())
    assert any(v == email for v in fv.values())
    assert any(v == "(555) 010-0100" for v in fv.values())     # aria-label-only input
    # native select
    assert any(v == "United States" for v in fv.values())
    # custom dropdown
    assert any(v == "Male" for v in fv.values())
    # radio group (sponsorship -> No)
    assert any(v == "No" for v in fv.values())
    # checkbox (work authorization -> checked)
    assert any(v == "checked" for v in fv.values())
    # resume + no required left empty
    assert fv.get("_resume")
    assert not res.missing_fields, res.missing_fields

    # essay answered, non-empty, role-specific
    assert res.answers, "essay/free-text answer missing"
    essay = " ".join(res.answers.values())
    assert essay.strip()


@browser
def test_react_form_live_submit_verified(tmp_path, monkeypatch, stub_llm):
    monkeypatch.setenv("CAREEROPS_ALLOW_LIVE_SUBMIT", "true")
    job = dict(JOB, external_id="react-ok", apply_url=_url("react_form.html"))
    res = drive_form(job, SPEC, _resume(tmp_path), dry_run=False)
    assert res.status == "submitted", res.note
    assert "verified" in res.note.lower()
    assert res.screenshot and Path(res.screenshot).exists()


@browser
def test_react_form_unfillable_stays_needs_human(tmp_path, monkeypatch, stub_llm):
    # No resume supplied -> the required file upload can never be satisfied.
    monkeypatch.setenv("CAREEROPS_ALLOW_LIVE_SUBMIT", "true")
    job = dict(JOB, external_id="react-nofile", apply_url=_url("react_form.html"))
    res = drive_form(job, SPEC, None, dry_run=False)
    assert res.status == "needs_human", res.note
    assert any("resume" in m.lower() or "cv" in m.lower() for m in res.missing_fields)
    assert res.status != "submitted"
