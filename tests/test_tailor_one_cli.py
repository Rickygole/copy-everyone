"""`careerops tailor-one`: ad-hoc JD in, tailored resume PDF out.

Covers the two halves of the standalone path that the DB-driven pipeline never
exercises: parsing a pasted/fetched posting into a job dict (careerops.jd) and
the CLI wiring that turns it into a rendered file. The autouse isolation
fixture in conftest redirects paths.RESUMES_DIR into tmp_path, so these write
nothing into the real data/ tree.
"""

from __future__ import annotations

from click.testing import CliRunner

from careerops import jd, paths
from careerops.cli import main

JD_TEXT = """Research Engineer at Anthropic

We are looking for a research engineer to work on large language model
evaluation and interpretability. You will build data pipelines in Python and
train transformer models with PyTorch, then analyze the results.

Requirements:
- Strong Python and PyTorch experience
- Machine learning research and evaluation experience
"""


def test_strip_html_produces_readable_text():
    text = jd.strip_html(
        "<html><head><style>p{color:red}</style></head><body>"
        "<h1>ML Engineer</h1><p>Build&nbsp;models.</p>"
        "<ul><li>Python</li><li>PyTorch</li></ul></body></html>"
    )
    assert "color:red" not in text
    assert "ML Engineer" in text
    assert "Build models." in text
    assert "- Python" in text and "- PyTorch" in text
    assert "<" not in text


def test_infer_title_company_from_headline():
    title, company = jd.infer_title_company(JD_TEXT)
    assert title == "Research Engineer"
    assert company == "Anthropic"


def test_infer_company_from_labeled_line():
    title, company = jd.infer_title_company(
        "Senior Data Scientist\nCompany: Acme Corp\n\nDo science.")
    assert title == "Senior Data Scientist"
    assert company == "Acme Corp"


def test_infer_returns_empty_rather_than_guessing_wrong():
    # No role word anywhere in the head: better blank than a bogus header.
    title, company = jd.infer_title_company("Join us!\nWe move fast.\nApply today.")
    assert title == ""
    assert company == ""


def test_job_key_is_filesystem_safe():
    key = jd.job_key("Scale AI, Inc.", "ML Engineer / Research")
    assert key == "manual-scale-ai-inc-ml-engineer-research"
    assert "/" not in key and " " not in key


def test_tailor_one_renders_a_file_from_a_jd_file(tmp_path):
    jd_file = tmp_path / "jd.txt"
    jd_file.write_text(JD_TEXT, encoding="utf-8")

    result = CliRunner().invoke(main, ["tailor-one", "-f", str(jd_file)])

    assert result.exit_code == 0, result.output
    assert "Inferred title  : Research Engineer" in result.output
    assert "Inferred company: Anthropic" in result.output
    out_dir = paths.RESUMES_DIR / "manual-anthropic-research-engineer"
    written = list(out_dir.iterdir())
    assert len(written) == 1
    assert written[0].suffix in {".pdf", ".html"}


def test_tailor_one_reads_stdin_and_copies_to_out(tmp_path):
    dest = tmp_path / "nested" / "Tailored.pdf"

    result = CliRunner().invoke(
        main, ["tailor-one", "-c", "Acme", "-t", "ML Engineer", "-o", str(dest)],
        input=JD_TEXT)

    assert result.exit_code == 0, result.output
    assert dest.exists()
    # Explicit flags win over inference.
    assert "Inferred" not in result.output


def test_tailor_one_rejects_an_empty_jd():
    result = CliRunner().invoke(main, ["tailor-one"], input="too short\n")
    assert result.exit_code != 0
    assert "No job description given" in result.output


def test_tailor_one_rejects_file_and_url_together(tmp_path):
    jd_file = tmp_path / "jd.txt"
    jd_file.write_text(JD_TEXT, encoding="utf-8")
    result = CliRunner().invoke(
        main, ["tailor-one", "-f", str(jd_file), "-u", "https://example.com/job"])
    assert result.exit_code != 0
    assert "not both" in result.output
