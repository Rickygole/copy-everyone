"""Pure tests for reference/reference-letter and writing-sample field handling
in apply/base.py.

References: NEVER fabricated -- free text answers "Available upon request.",
a file-upload reference field is simply left unfilled by the driver.

Writing sample: routed to tailor.writing_sample(), which is grounded strictly
in the applicant's REAL published work (see test_tailor_writing_sample.py for
the content-generation guarantees); here we only test the field-detection and
the wiring into answer_custom_question/answer_for_field.
"""

from careerops.apply import base


# ------------------------------- references --------------------------------- #

def test_is_reference_question_detects_common_phrasings():
    for q in [
        "Please provide 3 references.",
        "List your professional references.",
        "Please provide the name and contact information of your references.",
        "Please attach a letter of recommendation.",
        "Reference contact",
        "Reference Letters",
    ]:
        assert base.is_reference_question(q), f"expected reference match: {q!r}"


def test_is_reference_question_no_false_positive():
    for q in ["How did you hear about us?", "What is your current employer?",
              "Are you willing to relocate?", "What is your desired salary?"]:
        assert not base.is_reference_question(q), f"unexpected reference match: {q!r}"


def test_reference_free_text_answer_is_available_upon_request(monkeypatch):
    # The LLM must never even be consulted for a reference question -- this is
    # a deterministic, never-fabricate branch.
    def boom(*a, **k):
        raise AssertionError("LLM must never be called for a reference question")

    monkeypatch.setattr("careerops.llm.answer_question", boom)
    ans = base.answer_custom_question("Please provide 2 professional references.")
    assert ans == "Available upon request."


def test_reference_answer_never_a_fabricated_name(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("LLM must never be called for a reference question")

    monkeypatch.setattr("careerops.llm.answer_question", boom)
    ans = base.answer_for_field(
        "Please provide the name and contact information of your references.")
    assert ans == "Available upon request."
    # Never anything that looks like a fabricated person/contact.
    assert "@" not in ans


# ---------------------------- writing sample --------------------------------- #

def test_is_writing_sample_label_detects_common_phrasings():
    for q in [
        "Writing Sample",
        "Please upload a writing sample",
        "Share a piece of your writing",
        "Please submit a sample of your writing",
        "Technical writing example",
        "Research Statement",
    ]:
        assert base.is_writing_sample_label(q), f"expected writing-sample match: {q!r}"


def test_is_writing_sample_label_no_false_positive():
    for q in ["Why do you want to work here?", "Cover letter",
              "Tell us about a project you are proud of"]:
        assert not base.is_writing_sample_label(q), f"unexpected writing-sample match: {q!r}"


def test_writing_sample_question_routes_to_tailor_writing_sample(monkeypatch):
    captured = {}

    def fake_writing_sample(job):
        captured["job"] = job
        return "A real grounded writing sample."

    monkeypatch.setattr("careerops.tailor.writing_sample", fake_writing_sample)
    job = {"title": "Research Scientist", "company": "Acme"}
    ans = base.answer_custom_question("Please share a sample of your writing.", job=job)
    assert ans == "A real grounded writing sample."
    assert captured["job"] == job


def test_writing_sample_question_falls_back_when_no_real_content(monkeypatch):
    # writing_sample() legitimately returns '' when there is no real research
    # content to ground it in -- answer_custom_question must not crash or
    # fabricate, it falls back to the honest generic interest statement.
    monkeypatch.setattr("careerops.tailor.writing_sample", lambda job: "")
    ans = base.answer_custom_question("Research statement")
    assert ans  # non-empty, safe fallback text
    assert ans != ""
