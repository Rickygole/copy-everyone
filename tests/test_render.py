"""Tests for résumé rendering: applicant-named file + clickable link hyperlinks."""

from __future__ import annotations

from careerops import render

_TAILORED = {
    "job_id": 3884,
    "company": "Recursion",
    "title": "Engineering Manager - Machine Learning",
    "name": "Jane Doe",
    "contact": (
        "jane.doe@example.edu | (555) 010-0100 | "
        "https://www.linkedin.com/in/your-profile/ | "
        "https://github.com/your-username | https://janedoe.github.io/ | "
        "https://scholar.google.com/citations?user=iSRJouQAAAAJ&hl=en"
    ),
    "summary": "ML researcher who shipped X by Y.",
    "education": "M.S. Machine Learning, Example State University",
    "publications": ["First-author paper on RL."],
    "experience": ["Improved eval accuracy by 12 percent."],
    "skills": {"Languages": ["Python"]},
    "projects": [
        {
            "title": "Automated Job-Application Pipeline (lazy-apply). (Personal Project) 2026",
            "bullets": [
                "Architected an end-to-end automated job-application pipeline in Python.",
                "Built a local LLM engine with Ollama for relevance scoring.",
            ],
        }
    ],
}


def test_linkify_contact_labels_email_and_urls():
    out = render._linkify_contact(
        "a@b.com | (555) 010-0100 | https://github.com/x | https://janedoe.github.io/"
    )
    assert '<a href="mailto:a@b.com">a@b.com</a>' in out
    assert '<a href="https://github.com/x">GitHub</a>' in out
    # unknown host -> host+path label (no scheme / www / trailing slash)
    assert '<a href="https://janedoe.github.io/">janedoe.github.io</a>' in out
    # phone is not a link -> plain text
    assert "(555) 010-0100" in out
    assert "<a" not in out.split("|")[1]  # the phone segment carries no anchor


def test_render_resume_names_file_after_applicant_and_hyperlinks(tmp_path, monkeypatch):
    # Force the HTML fallback (no PDF engine) so the test is fast + inspectable.
    monkeypatch.setattr(render, "_chromium_available", lambda: False)
    monkeypatch.setattr(render, "_weasyprint_available", lambda: False)

    out = render.render_resume(_TAILORED, out_dir=tmp_path)

    # Recruiter-facing name: "<Full Name> Resume", in a per-job subdirectory.
    assert out.name == "Jane Doe Resume.html"
    assert out.parent.name == "3884"

    html = out.read_text()
    # Every contact link is a real hyperlink, with clean display labels.
    assert '<a href="mailto:jane.doe@example.edu">jane.doe@example.edu</a>' in html
    assert '<a href="https://www.linkedin.com/in/your-profile/">LinkedIn</a>' in html
    assert '<a href="https://github.com/your-username">GitHub</a>' in html
    assert ">Google Scholar</a>" in html
    # the & in the scholar URL is HTML-escaped inside the href
    assert "user=iSRJouQAAAAJ&amp;hl=en" in html


def test_render_resume_includes_projects_section(tmp_path, monkeypatch):
    monkeypatch.setattr(render, "_chromium_available", lambda: False)
    monkeypatch.setattr(render, "_weasyprint_available", lambda: False)

    out = render.render_resume(_TAILORED, out_dir=tmp_path)
    html = out.read_text()

    assert "<h2>Projects</h2>" in html
    assert "Automated Job-Application Pipeline (lazy-apply)" in html
    assert "Built a local LLM engine with Ollama for relevance scoring." in html


def test_render_resume_omits_projects_section_when_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(render, "_chromium_available", lambda: False)
    monkeypatch.setattr(render, "_weasyprint_available", lambda: False)

    no_projects = {**_TAILORED, "projects": []}
    out = render.render_resume(no_projects, out_dir=tmp_path)
    html = out.read_text()

    assert "<h2>Projects</h2>" not in html
