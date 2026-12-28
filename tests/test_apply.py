"""Tests for pure profile->field mapping and screener answers."""

from careerops.apply import base


def test_map_common_labels():
    email = base.config.profile().get("identity", {}).get("email", "")
    assert base.map_label_to_value("First Name") == "Jane"
    assert base.map_label_to_value("Email Address") == email
    assert base.map_label_to_value("Phone number") == "(555) 010-0100"


def test_work_auth_mapping():
    assert base.map_label_to_value("Are you legally authorized to work in the US?") == "Yes"
    assert base.map_label_to_value("Do you require sponsorship?") == "No"


def test_eeo_mapping():
    assert base.map_label_to_value("Gender") == "Male"
    assert "not a protected veteran" in base.map_label_to_value("Veteran status").lower()


def test_answer_structured_questions():
    assert base.answer_custom_question("Are you authorized to work in the United States?") == "Yes"
    assert base.answer_custom_question("Will you require visa sponsorship?") == "No"


def test_option_snapping():
    assert base.answer_custom_question("Authorized to work?", options=["Yes", "No"]) == "Yes"
    assert base.answer_custom_question("Need sponsorship?", options=["Yes", "No"]) == "No"


def test_no_todo_links_leak():
    vals = base.field_values()
    # Placeholder TODO values must never leak into a real application field.
    for v in vals.values():
        assert not str(v).startswith("TODO")


# --------------------------------------------------------------------------- #
# Regression tests for the Scale AI (Greenhouse) self-sabotaging answers.
# --------------------------------------------------------------------------- #

# The bio must NEVER be returned for short factual / conditional fields.
_BIO = base.config.profile().get("screener_defaults", {}).get("why_interested", "")


def test_sponsorship_always_no_even_with_work_authorization_phrasing():
    # The exact Scale AI question mentions "work authorization" but is really a
    # sponsorship question — it MUST answer "No", not get hijacked by the
    # authorized-to-work -> Yes rule.
    q = ("Will you now or in the future require company sponsorship to retain "
         "or extend your work authorization in the United States?")
    assert base.answer_custom_question(q) == "No"
    assert base.answer_custom_question(q, options=["Yes", "No"]) == "No"
    # Same via the field path (label mapping must also resolve to No).
    assert base.answer_for_field(q, options=["Yes", "No"]) == "No"


def test_genuine_authorization_still_yes():
    assert base.answer_custom_question(
        "Are you legally authorized to work in the United States?") == "Yes"
    assert base.answer_custom_question("Will you require visa sponsorship?") == "No"


def test_restrictive_agreement_no():
    for q in [
        ("Are you currently bound by any agreements with a current or former "
         "employer that may restrict your ability to work for Scale AI?"),
        "Do you have a non-compete agreement in place?",
        "Are you subject to any restrictive covenant?",
        "Is there anything that would prevent you from working for us?",
    ]:
        assert base.answer_custom_question(q) == "No", q
        assert base.answer_custom_question(q, options=["Yes", "No"]) == "No", q
    assert base.answer_for_field(
        "Are you bound by any agreement that may restrict your ability to work?",
        options=["Yes", "No"]) == "No"


def test_willingness_still_yes():
    for q in [
        "Are you willing to relocate?",
        "Can you work in person 3 days per week in our office?",
        "Are you comfortable working onsite?",
        "Are you able to commute to the office?",
        "Are you willing to work from the office?",
    ]:
        assert base.answer_custom_question(q) == "Yes", q


def test_current_employer_maps_not_bio():
    for q in [
        "What is your current or most recent employer?",
        "Current company",
        "Most recent employer",
    ]:
        ans = base.answer_custom_question(q)
        assert ans == "Example State University", q
        assert ans != _BIO
    assert base.answer_for_field("Current Employer") == "Example State University"


def test_current_title_maps_not_bio():
    for q in [
        "What is your current or most recent job title?",
        "Current title",
        "Most recent role",
        "Current position",
    ]:
        ans = base.answer_custom_question(q)
        assert ans == "Teaching Assistant", q
        assert ans != _BIO
    assert base.answer_for_field("Current Job Title") == "Teaching Assistant"


def test_if_yes_explain_not_bio():
    for q in [
        "If yes, please explain.",
        "If so, provide details.",
        "If you answered yes above, please comment.",
    ]:
        ans = base.answer_custom_question(q)
        assert ans != _BIO, q
        assert ans in ("N/A", "n/a", "N/a"), q


def test_bio_only_for_genuine_essay():
    # A genuine "why are you interested" essay may still use the bio (LLM path
    # falls back to it when Ollama is down). This confirms the bio is reachable
    # for real essays but not for the factual/conditional fields above.
    ans = base.answer_custom_question(
        "Why are you interested in working at Scale AI?")
    assert ans  # non-empty; bio or an LLM-phrased essay, never blank


# --------------------------------------------------------------------------- #
# FIX 6 regression: _snap_to_option("") used to fabricate options[0].
#
# Attack: `answer_custom_question`/`answer_for_field` can legitimately produce
# a blank answer (a blank profile field, or a no-truthful-answer demographic
# question). `_snap_to_option`'s FIRST check was a bare substring test
# (`a in ol or ol in a`), and an empty string `a` is a substring of EVERY
# option, so it silently returned `options[0]` -- e.g. a blank veteran-status
# answer snapped to "I am a veteran", and a blank yes/no snapped to "Yes".
# Proven live via a blank EEO/salary answer reaching a required dropdown.
# --------------------------------------------------------------------------- #

def test_snap_to_option_empty_answer_never_fabricates_first_option():
    options = ["I am a veteran", "I am not a veteran", "I don't wish to answer"]
    assert base._snap_to_option("", options) == ""
    assert base._snap_to_option("   ", options) == ""
    # Same guarantee through the yes/no shape that most triggered the bug.
    assert base._snap_to_option("", ["Yes", "No"]) == ""


def test_blank_demographic_answer_stays_blank_through_answer_for_field():
    # A "no truthful answer" demographic question with NO decline option on
    # the form must leave the control blank (-> needs_human upstream), never
    # a fabricated affirmative pulled from options[0].
    ans = base.answer_for_field(
        "What is your sexual orientation?", options=["Gay", "Straight", "Bisexual"])
    assert ans == ""
