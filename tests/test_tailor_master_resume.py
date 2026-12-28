"""Tests that the corrected master resume (data/master_resume.json) actually
propagates into every tailored resume:

  1. Publication statuses are truthful -- a rejected/under-review venue must
     never be claimed; only Published/Accepted papers name a venue.
  2. The completed summary flows through.
  3. The new flagship PROJECTS section is ALWAYS included (never dropped by
     keyword-relevance selection, never LLM-rephrased) with its bullets
     verbatim.

These run against the REAL data/master_resume.json (no mocked master) so a
future accidental regression to the master JSON is caught here, not just in
the unit tests that use a hand-built MASTER fixture.
"""

from __future__ import annotations

import pytest

from careerops import tailor

JOB = {
    "title": "Machine Learning Engineer",
    "company": "Acme Corp",
    "description": (
        "Build and evaluate machine learning systems, run ablations, and "
        "ship reliable data pipelines in Python."
    ),
}


@pytest.fixture(autouse=True)
def _no_llm(monkeypatch):
    # Force the deterministic (no-Ollama) path so this exercises the
    # guaranteed-truthful pass-through/fallback logic.
    monkeypatch.setattr("careerops.llm.is_available", lambda *a, **k: False)


def test_publications_never_claim_a_rejected_or_under_review_venue():
    t = tailor.tailor_resume(JOB, job_id=1)
    pubs = "\n".join(t.publications)
    # Per Jane's directive (2026-08), the resume keeps ONLY the two PUBLISHED
    # papers; every accepted / under-review / co-author entry was removed. So
    # the strongest form of "never claim a rejected/under-review venue" holds:
    # the only venues named are Published ones.
    assert "ACM Learning@Scale 2026 (Published" in pubs
    assert "EDM 2026 (Published" in pubs
    # No non-published status is claimed anywhere.
    assert "Accepted" not in pubs
    assert "Under review" not in pubs
    assert "under review" not in pubs
    # Removed venues/papers must not reappear.
    assert "IEEE Cloud Summit" not in pubs
    assert "SDM 2026" not in pubs
    assert "IEEE ICDM" not in pubs
    assert "EMNLP 2026" not in pubs
    # Exactly the two published, first-author papers -- nothing else.
    assert pubs.count("(Published, first author)") == 2


def test_summary_reflects_the_completed_master_summary():
    t = tailor.tailor_resume(JOB, job_id=1)
    assert "published work at ACM Learning@Scale and EDM" in t.summary


def test_projects_always_included_with_verbatim_flagship_bullet():
    t = tailor.tailor_resume(JOB, job_id=1)
    assert t.projects, "flagship PROJECTS section must always be present"
    proj = t.projects[0]
    assert "Automated Job-Application Pipeline (lazy-apply)" in proj["title"]
    assert any(
        "6 applicant-tracking-system JSON APIs" in b for b in proj["bullets"]
    ), "flagship project bullet must appear verbatim"


def test_projects_present_even_for_an_unrelated_job_description():
    """Projects are never dropped by keyword-relevance selection."""
    unrelated_job = {
        "title": "Watercolor Painting Instructor",
        "company": "Local Art Studio",
        "description": "Teach watercolor techniques to community members.",
    }
    t = tailor.tailor_resume(unrelated_job, job_id=2)
    assert t.projects
    assert t.projects[0]["bullets"]


def test_to_dict_includes_projects_key():
    t = tailor.tailor_resume(JOB, job_id=1)
    d = t.to_dict()
    assert "projects" in d
    assert d["projects"] == t.projects
