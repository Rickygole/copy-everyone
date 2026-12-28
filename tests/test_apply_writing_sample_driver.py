"""Browser test for the file-upload writing-sample path in the driver.

Uses ONLY a local static HTML fixture over file:// (never a real employer
site). Skipped automatically if Playwright/Chromium can't launch here.

Also guards against a real regression found while building this: rendering
the writing-sample PDF must reuse the driver's OWN already-open browser, never
open a second ``sync_playwright()`` context (Playwright's sync API raises
"using Playwright Sync API inside the asyncio loop" if it does).
"""

from pathlib import Path

import pytest

from careerops import postprocess
from careerops.apply._driver import FormSpec, drive_form

FIX = Path(__file__).parent / "fixtures" / "apply"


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


pytestmark = pytest.mark.skipif(not _chromium_ok(),
                                reason="Playwright/Chromium not available")


def _url(name: str) -> str:
    return (FIX / name).resolve().as_uri()


def _resume(tmp_path: Path) -> Path:
    p = tmp_path / "resume.pdf"
    p.write_bytes(b"%PDF-1.4\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF\n")
    return p


SPEC = FormSpec(ats="test", resume_input="input#resume[type=file]",
                submit_button="#submit_app, button[type=submit]",
                success_selector="#confirmation")

JOB = {"company": "Acme", "external_id": "ws-1", "title": "Research Scientist",
       "description": "Work on llm evaluation and reinforcement learning.",
       "id": 42}


@pytest.fixture(autouse=True)
def _no_llm(monkeypatch):
    """Force the deterministic (guaranteed-truthful, no real Ollama call)
    writing_sample() path -- these tests only exercise the file-upload
    mechanics, not LLM output quality (see test_tailor_writing_sample.py)."""
    monkeypatch.setattr("careerops.llm.is_available", lambda *a, **k: False)


def test_writing_sample_field_uploaded_as_pdf(tmp_path, monkeypatch):
    monkeypatch.setenv("CAREEROPS_ALLOW_LIVE_SUBMIT", "true")
    job = dict(JOB, apply_url=_url("writing_sample_form.html"))
    res = drive_form(job, SPEC, _resume(tmp_path), dry_run=False)
    assert res.status == "submitted", res.note
    ws_key = next((k for k in res.filled_fields if "writing" in k.lower()), None)
    assert ws_key, res.filled_fields
    ws_path = Path(res.filled_fields[ws_key])
    assert ws_path.exists()
    assert ws_path.suffix in (".pdf", ".html")


def test_writing_sample_html_fallback_is_dash_free(tmp_path, monkeypatch):
    """If PDF rendering degrades to the HTML fallback, the content is still
    dash-free (postprocess.clean is applied inside writing_sample_html)."""
    from careerops import render as render_mod

    monkeypatch.setenv("CAREEROPS_ALLOW_LIVE_SUBMIT", "true")
    # Force the PDF render to fail so the HTML-fallback path is exercised.
    monkeypatch.setattr(
        "careerops.apply._driver._render_pdf_with_browser",
        lambda browser, html, pdf_path: False)
    job = dict(JOB, apply_url=_url("writing_sample_form.html"))
    res = drive_form(job, SPEC, _resume(tmp_path), dry_run=False)
    assert res.status == "submitted", res.note
    ws_key = next((k for k in res.filled_fields if "writing" in k.lower()), None)
    assert ws_key
    ws_path = Path(res.filled_fields[ws_key])
    assert ws_path.suffix == ".html"
    text = ws_path.read_text(encoding="utf-8")
    assert not postprocess.has_fancy_dash(text)
    assert render_mod  # imported for parity/clarity, unused directly here


def test_resume_field_never_mistaken_for_writing_sample(tmp_path, monkeypatch):
    """The resume upload must never be swept up by the writing-sample step."""
    monkeypatch.setenv("CAREEROPS_ALLOW_LIVE_SUBMIT", "true")
    job = dict(JOB, apply_url=_url("writing_sample_form.html"))
    res = drive_form(job, SPEC, _resume(tmp_path), dry_run=False)
    assert res.filled_fields.get("_resume")
    assert Path(res.filled_fields["_resume"]).name == "resume.pdf"
