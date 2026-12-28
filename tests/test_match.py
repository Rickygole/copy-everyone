"""Tests for hard filters + heuristic scoring (pure functions)."""

from careerops import match

SEARCH = {
    "include_title_keywords": ["research scientist", "machine learning", "ml engineer",
                               "data scientist", "ai safety", "research engineer", "llm"],
    "exclude_title_keywords": ["software engineer", "frontend", "sales", "recruiter",
                               "intern", "account executive"],
    "boost_keywords": ["reinforcement learning", "llm", "evaluation", "pytorch",
                       "robustness", "nlp", "fine-tuning"],
    "location": {"remote_preferred": True, "drop_non_us": False, "countries_allowed": ["USA"]},
    "scoring": {"min_score": 60, "llm_weight": 0.6, "heuristic_weight": 0.4},
    "role_families": ["Research Scientist"],
}


def test_pure_swe_dropped():
    r = match.hard_filter({"title": "Software Engineer, Backend"}, SEARCH)
    assert not r.passed and "software engineer" in r.reason


def test_frontend_dropped():
    assert not match.hard_filter({"title": "Senior Frontend Engineer"}, SEARCH).passed


def test_sales_and_intern_dropped():
    assert not match.hard_filter({"title": "Account Executive"}, SEARCH).passed
    assert not match.hard_filter({"title": "ML Research Intern"}, SEARCH).passed


def test_research_scientist_passes():
    assert match.hard_filter({"title": "Research Scientist, LLM Evaluation"}, SEARCH).passed


def test_offtarget_title_dropped():
    # No include keyword present.
    assert not match.hard_filter({"title": "Office Manager"}, SEARCH).passed


def test_foreign_onsite_location_dropped_even_with_drop_non_us_false():
    # REAL INCIDENT: an onsite "Tokyo" Data Scientist role was applied to because
    # the location gate was off (drop_non_us: False) AND a bare foreign city name
    # ("Tokyo", no ", Country" tail) wasn't detected as foreign. Jane is
    # US-work-authorized with no sponsorship, so a clearly-foreign ONSITE role is
    # a hard mismatch and must be dropped regardless of drop_non_us.
    for loc in ("Tokyo", "London", "Berlin", "Paris, France", "Bangalore",
                "Singapore", "Toronto, Canada", "Sydney", "Tel Aviv", "Dublin"):
        r = match.hard_filter({"title": "Data Scientist", "location": loc, "remote": 0}, SEARCH)
        assert not r.passed, f"foreign onsite must be dropped: {loc!r}"
        assert "foreign" in r.reason or "non-US" in r.reason


def test_foreign_remote_restricted_role_dropped():
    # A REMOTE role geo-restricted to a foreign country is still a mismatch (no
    # foreign work authorization). REAL INCIDENT: Instacart "ML Engineer II" @
    # "Canada - Remote (ON, AB, BC, or NS Only)" -- whose ", ON" even looked like
    # a US state. Must drop despite remote=1.
    for loc in ("Canada - Remote (ON, AB, BC, or NS Only)", "Remote - UK",
                "Remote (India)", "EMEA - Remote", "Remote - Germany"):
        r = match.hard_filter({"title": "Data Scientist", "location": loc, "remote": 1}, SEARCH)
        assert not r.passed, f"foreign-restricted remote must be dropped: {loc!r}"


def test_us_remote_variants_pass():
    for loc in ("Remote - US", "Remote (US)", "US Remote", "Remote", "Remote - USA"):
        r = match.hard_filter({"title": "Data Scientist", "location": loc, "remote": 1}, SEARCH)
        assert r.passed, f"US/ambiguous remote must pass: {loc!r}"


def test_us_and_remote_and_ambiguous_locations_still_pass():
    # US locations, Remote, blank/ambiguous, and US cities that merely SHARE a
    # foreign name but carry a US state suffix must NOT be dropped.
    for loc, remote in [("New York, NY", 0), ("Denver, CO", 0), ("Anytown, MD", 0),
                        ("San Francisco", 0), ("Remote", 1), ("Remote - US", 0),
                        ("United States", 0), ("Paris, TX", 0), ("London, KY", 0),
                        ("Berlin, NH", 0), ("", 0)]:
        r = match.hard_filter({"title": "Data Scientist", "location": loc, "remote": remote}, SEARCH)
        assert r.passed, f"US/remote/ambiguous must pass: {loc!r}"


def test_heuristic_scores_research_higher_than_generic():
    strong = {"title": "Research Scientist", "description":
              "reinforcement learning llm evaluation pytorch robustness nlp", "remote": True}
    weak = {"title": "Data Scientist", "description": "spreadsheets", "remote": False}
    s_strong, _ = match.heuristic_score(strong, SEARCH)
    s_weak, _ = match.heuristic_score(weak, SEARCH)
    assert s_strong > s_weak
    assert s_strong >= 60


def test_score_job_eligible_and_filtered(monkeypatch):
    # Force LLM off for determinism.
    monkeypatch.setattr(match.llm, "is_available", lambda *a, **k: False)
    good = match.score_job(
        {"title": "Machine Learning Engineer",
         "description": "fine-tuning llm evaluation pytorch nlp robustness", "remote": True},
        SEARCH, use_llm=False)
    assert good["status"] == "eligible" and good["score"] >= 60

    bad = match.score_job({"title": "Software Engineer"}, SEARCH, use_llm=False)
    assert bad["status"] == "filtered_out" and bad["score"] == 0.0
