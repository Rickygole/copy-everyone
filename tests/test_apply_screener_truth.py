"""Regression tests: real, LIVE-captured Greenhouse required screener
questions from four applications that ended NOT-submitted (Truveta x2,
Twitch, Gusto) must now be answered TRUTHFULLY and DETERMINISTICALLY by
``base.answer_for_field`` -- never blank/wrong for an answerable question,
and never a fabricated guess for a genuinely unanswerable one.

Each fixture below (tests/fixtures/apply/*_screener_form.html) is REAL
Greenhouse react-select/checkbox-group markup copied verbatim (trimmed to
just the relevant field-wrapper/fieldset blocks) from a live
``page.content()`` capture of the actual job posting -- not hand-invented
markup -- so these tests exercise the exact same label-resolution path
(``extract_form_fields`` -> ``_resolve_label``) that the live driver does.
"""

from pathlib import Path

from careerops.apply import base

FIX = Path(__file__).parent / "fixtures" / "apply"


def _required_answers(fixture_name: str) -> dict[str, str]:
    """{resolved required-field label: answer_for_field's answer} for a
    captured form, skipping the bare 'Select...' placeholder decoys and the
    plain first-name/email boilerplate fields."""
    html = (FIX / fixture_name).read_text(encoding="utf-8")
    fields = base.extract_form_fields(html)
    out = {}
    for f in fields:
        label = f["label"]
        if not f["required"] or label == "Select...":
            continue
        out[label] = base.answer_for_field(label)
    return out


# --------------------------------------------------------------------------- #
# Truveta (Machine Learning Engineer -- sponsorship required): confirmed live
# failure was "validation errors: Do [you require sponsorship]".
# --------------------------------------------------------------------------- #

def test_truveta_sponsor_form_work_auth_and_location():
    answers = _required_answers("truveta_sponsor_screener_form.html")
    assert answers["Are you authorized to work lawfully in the United States? *"] == "Yes"
    # Anytown, MD is not the Seattle area -- truthful "No", never a guess.
    assert answers["Are you located in the greater Seattle area? *"] == "No"


def test_truveta_postdoc_form_work_auth_sponsorship_and_visa_status():
    answers = _required_answers("truveta_postdoc_screener_form.html")
    assert answers["Are you authorized to work lawfully in the United States? *"] == "Yes"
    assert answers[
        "Do you now OR in the future require visa sponsorship to continue "
        "working in the US? *"
    ] == "No"
    # Visa STATUS possession sub-question (distinct from the sponsorship
    # question above) -- Jane needs no sponsorship, so he is not on one of
    # these dependent visas either.
    assert answers["Are you on a CPT/OPT/F1 Visa?*"] == "No"


# --------------------------------------------------------------------------- #
# Twitch (Amazon): confirmed live failures included "How many years have you
# been active on the platform?", "Are you currently a Twitch employee?", and
# a "Have [you...]" required field left empty.
# --------------------------------------------------------------------------- #

def test_twitch_form_employee_and_relocation():
    answers = _required_answers("twitch_screener_form.html")
    assert answers["Are you currently a Twitch employee?*"] == "No"
    # RED TEAM FINDING: this used to be silently hijacked by the bare
    # `r"location"` substring hint (matches inside "reLOCATIONn") into the
    # profile's raw "Anytown, MD" address string instead of "Yes".
    assert answers["Are you open to relocation? *"] == "Yes"


def test_twitch_form_unanswerable_platform_activity_stays_blank_never_fabricated():
    answers = _required_answers("twitch_screener_form.html")
    # Jane is not a Twitch streamer/viewer -- there is NO truthful profile
    # basis for a specific number of years. Must be blank (-> honest
    # needs_human upstream), never a fabricated figure.
    ans = answers["How many years have you been active on the platform? *"]
    assert ans == ""
    # Same guarantee holds even when the real control offers a plausible
    # numeric-range dropdown -- _snap_to_option must never guess options[0].
    snapped = base.answer_for_field(
        "How many years have you been active on the platform? *",
        options=["0-1 years", "1-3 years", "3-5 years", "5+ years"],
    )
    assert snapped == ""


# --------------------------------------------------------------------------- #
# Gusto: confirmed live failure was the required "Are you currently based in
# San Francisco?" screener question.
# --------------------------------------------------------------------------- #

def test_gusto_form_based_in_san_francisco_is_no():
    answers = _required_answers("gusto_screener_form.html")
    # Anytown, MD is not San Francisco -- truthful "No", never a guess.
    assert answers["Are you currently based in San Francisco?*"] == "No"


def test_gusto_form_hybrid_schedule_question_never_fabricates_address_string():
    # RED TEAM FINDING: this long compound willingness question mentions the
    # bare word "location" ("...confirm your current long-term location...")
    # and used to be silently hijacked by map_label_to_value into the raw
    # "Anytown, MD" address string -- not a Yes/No answer at all -- which
    # then fell through _snap_to_option's options[0] fallback and fabricated
    # whichever answer happened to be listed first (proving it: reversing the
    # option order used to flip the "answer" with no real reasoning behind
    # either one). Now answered via the genuine willingness rule (Jane IS
    # willing to relocate) regardless of option order.
    q = (
        "This is a hybrid role based in San Francisco. Gusto's hybrid work "
        "scheduled requires Gusties based in these locations to be in office "
        "on Tuesdays and Wednesdays, and working from home all other days of "
        "the week. Please confirm your current long-term location and "
        "ability to work in this hybrid schedule (yes/no)*"
    )
    assert base.map_label_to_value(q) is None
    assert base.answer_for_field(q) == "Yes"
    assert base.answer_for_field(q, options=["Yes", "No"]) == "Yes"
    assert base.answer_for_field(q, options=["No", "Yes"]) == "Yes"


def test_gusto_form_race_ethnicity_not_hijacked_by_city_substring():
    # RED TEAM FINDING: "ethnicity" contains "...ethni-CITY" as a bare
    # substring, so the un-bounded `r"city"` hint used to hijack this
    # REQUIRED EEO question into the address city field ("Anytown")
    # instead of the truthful race/ethnicity answer ("Asian").
    answers = _required_answers("gusto_screener_form.html")
    assert answers["I identify my race/ethnicity as (mark all that apply):*"] == "Asian"


# --------------------------------------------------------------------------- #
# Direct unit coverage for the new deterministic helpers (independent of the
# captured-HTML fixtures above).
# --------------------------------------------------------------------------- #

def test_company_employee_question_always_no():
    for q in [
        "Are you currently a Twitch employee?",
        "Are you a current employee with Amazon or any Amazon subsidiary "
        "(outside of Twitch)?",
        "Do you currently work for Google?",
        "Have you previously applied to Amazon or any Amazon subsidiary?",
        "Have you previously been employed by Amazon or any Amazon subsidiary?",
    ]:
        assert base.answer_custom_question(q) == "No", q
        assert base.answer_custom_question(q, options=["Yes", "No"]) == "No", q


def test_based_in_city_matches_and_mismatches_profile():
    # Mismatch (a different real city/region) -> No.
    assert base.answer_custom_question("Are you currently based in San Francisco?") == "No"
    assert base.answer_custom_question(
        "Are you located in the greater Seattle area?") == "No"
    # Match (the applicant's REAL city) -> Yes.
    assert base.answer_custom_question("Are you currently based in Anytown?") == "Yes"
    # Match via the applicant's REAL state (full name form) -> Yes.
    assert base.answer_custom_question("Are you located in Maryland?") == "Yes"


def test_visa_possession_question_grounded_in_sponsorship_fact():
    assert base.answer_custom_question("Are you on a CPT/OPT/F1 Visa?") == "No"
    assert base.answer_custom_question(
        "Are you currently holding an H1B Visa?") == "No"
