"""Profile-fact answers: each confirmed fact answers its question, unset keys
never guess, and non-US relocation is never auto-affirmed."""
import pytest

from careerops import config
from careerops.apply import base

FACTS = {
    "may_contact_current_employer": "Yes",
    "notice_period": "Available immediately",
    "degree_conferred_year": "2026",
    "referred_by_senior_leader": "No",
    "accept_listed_salary_range": "Yes",
    "age_18_plus": "Yes",
    "current_residence": "Baltimore, Maryland",
    "languages_fluent": "English, Hindi, Nepali",
    "accept_in_office_or_hybrid": "Yes",
}


@pytest.fixture
def facts(monkeypatch):
    monkeypatch.setattr(config, "screener_prefs", lambda: dict(FACTS))


@pytest.mark.parametrize("question,expected", [
    ("May we contact your current employer?", "Yes"),
    ("What is your current notice period?", "Available immediately"),
    ("Please provide the year in which your most recent university degree was conferred.", "2026"),
    ("To your knowledge, were you referred to this position by a senior leader or decision-maker?", "No"),
    ("Do you accept the listed salary range for this position?", "Yes"),
    ("At the time of application, are you 18+ years of age?", "Yes"),
    ("Where do you currently reside?", "Baltimore, Maryland"),
    ("Our office has a 3 day in office expectation. Are you able to meet this requirement?", "Yes"),
    ("Do you acknowledge that this is a hybrid role based in San Francisco?", "Yes"),
])
def test_each_fact_answers_its_question(facts, question, expected):
    assert base.profile_fact_answer(question) == expected


def test_languages_multi_select(facts):
    got = base.profile_fact_answer("Select all the languages you speak fluently.",
                                   ["English", "Hindi", "Nepali", "Spanish"])
    assert got == "English, Hindi, Nepali"


def test_non_us_relocation_is_no_never_yes(facts):
    q = ("This position is required to work out of a Lyft Office in Toronto; "
         "are you willing to relocate?")
    assert base.profile_fact_answer(q) == "No"


def test_non_us_in_office_not_affirmed(facts):
    q = "This role requires 3 days a week in our London office. Are you able to meet this?"
    assert base.profile_fact_answer(q) in ("", None)


def test_unset_key_never_guesses(monkeypatch):
    monkeypatch.setattr(config, "screener_prefs", lambda: {})
    assert base.profile_fact_answer("May we contact your current employer?") is None


def test_unrelated_question_untouched(facts):
    assert base.profile_fact_answer("Will you now or in the future require sponsorship?") is None


def test_contact_employer_beats_current_employer_rule(facts):
    # Previously hijacked into "Example State University" -> blank on a Yes/No.
    assert base.answer_custom_question("May we contact your current employer?",
                                       ["Yes", "No"]) == "Yes"
