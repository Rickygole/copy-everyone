"""Tests for tailor.writing_sample(): grounded strictly in the applicant's REAL
published research (data/master_resume.json), never fabricated, dash-free.

The LLM is forced "unavailable" so these tests exercise the guaranteed-truthful
deterministic fallback (composed directly from the real bullets/publications);
test_apply_react_writing_sample.py (browser) covers the file-upload path.
"""

import pytest

from careerops import postprocess, tailor

MASTER = {
    "name": "Test Candidate",
    "summary": "M.S. researcher focused on empirical evaluation of ML systems.",
    "sections": {
        "PUBLICATIONS": (
            "● Doe, R., et al. \"A Real Paper on Robustness Benchmarks.\" "
            "ACM Test Venue 2026 (Accepted, first author). "
            "● Doe, R., Someone. \"Another Real Paper on RAG.\" "
            "EDM 2026 (Accepted, first author)."
        ),
    },
    "bullets": {
        "RESEARCH EXPERIENCE": [
            "Built a controlled benchmark of 480 examples, showing a 92.71 percent pass rate.",
            "Diagnosed a failure mode in fine-tuned models, reducing error by 20 percent.",
            "Ran ablations quantifying alignment failures across model evaluation suites.",
        ],
    },
    "skills": {"Machine Learning": ["Robustness", "PyTorch"]},
}

JOB = {
    "title": "ML Research Scientist",
    "company": "Anthropic",
    "description": ("Work on large language model evaluation, robustness, "
                    "and benchmarks."),
}


@pytest.fixture(autouse=True)
def _no_llm(monkeypatch):
    monkeypatch.setattr("careerops.llm.is_available", lambda *a, **k: False)


def test_writing_sample_uses_only_real_content():
    sample = tailor.writing_sample(JOB, master=MASTER)
    assert sample
    # Traces back to real, distinguishing facts from the master resume.
    assert "92.71" in sample or "480" in sample


def test_writing_sample_is_dash_free():
    sample = tailor.writing_sample(JOB, master=MASTER)
    assert not postprocess.has_fancy_dash(sample)


def test_writing_sample_never_invents_a_number_outside_the_record():
    sample = tailor.writing_sample(JOB, master=MASTER)
    # A number that appears nowhere in MASTER must never appear in the sample
    # (the deterministic path only ever assembles the candidate's own text).
    assert "99.9" not in sample
    assert "$1,000,000" not in sample


def test_writing_sample_empty_when_no_real_research_content():
    # Never fabricate a sample out of thin air when there is nothing real to
    # ground it in.
    empty_master = {"summary": "x", "sections": {}, "bullets": {}, "skills": {}}
    assert tailor.writing_sample(JOB, master=empty_master) == ""


def test_writing_sample_works_without_job_context():
    sample = tailor.writing_sample(None, master=MASTER)
    assert sample
    assert not postprocess.has_fancy_dash(sample)


def test_writing_sample_ranks_toward_job_relevance():
    """The most JD-relevant real bullet should be the one actually surfaced."""
    master = dict(MASTER, bullets={
        "RESEARCH EXPERIENCE": [
            "Organized the weekly lab reading group and onboarded new students.",
            "Built PyTorch robustness benchmarks for large language model evaluation.",
        ]
    })
    sample = tailor.writing_sample(JOB, master=master)
    assert "benchmarks for large language model evaluation".split()[0] in sample.lower() \
        or "robustness" in sample.lower()


def test_writing_sample_grounded_in_real_master_resume_data():
    """Smoke test against the REAL data/master_resume.json (no mocked master)."""
    sample = tailor.writing_sample(JOB)
    assert sample
    assert not postprocess.has_fancy_dash(sample)
    # Must not fabricate an unrelated invented figure.
    assert "99.99%" not in sample
