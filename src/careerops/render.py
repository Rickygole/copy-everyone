"""Render a TailoredResume to a clean 2-page PDF with graceful fallbacks.

Preference order: headless Chromium (Playwright) -> WeasyPrint -> raw HTML.
Chromium is the primary path (no Homebrew/native libs needed). If no PDF engine
is available we still write the HTML so the pipeline stays inspectable;
render_resume returns the path actually written (.pdf or .html).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from jinja2 import Template

from . import paths, postprocess

RESUME_CSS = """
@page { size: Letter; margin: 0.55in 0.6in; }
* { box-sizing: border-box; }
body { font-family: "Georgia", "Times New Roman", serif; font-size: 9.6pt;
       line-height: 1.28; color: #111; }
.name { font-size: 19pt; font-weight: 700; letter-spacing: 0.5px; }
.contact { font-size: 8.6pt; color: #333; margin: 2px 0 6px; }
.summary { font-size: 9.4pt; margin-bottom: 6px; text-align: justify; }
h2 { font-size: 10.4pt; text-transform: uppercase; letter-spacing: 0.6px;
     border-bottom: 1px solid #444; padding-bottom: 1px; margin: 9px 0 4px; }
.edu-line, .pub, .exp li { margin-bottom: 3px; }
ul { margin: 0 0 4px 15px; padding: 0; }
.pub { font-size: 9pt; margin-left: 2px; }
.pub-list { list-style: none; margin-left: 0; }
.pub-list li { margin-bottom: 3px; padding-left: 12px; text-indent: -12px; }
.skills div { margin-bottom: 2px; }
.skills .g { font-weight: 700; }
.proj-title { font-weight: 700; margin-top: 3px; }
.section { margin-bottom: 2px; }
a { color: #0b4f9c; text-decoration: none; }
"""

RESUME_HTML = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>{{ css }}</style></head>
<body>
  <div class="name">{{ r.name }}</div>
  <div class="contact">{{ r.contact }}</div>
  <div class="summary">{{ r.summary }}</div>

  {% if r.education %}
  <h2>Education</h2>
  <div class="section edu-line">{{ r.education }}</div>
  {% endif %}

  {% if r.publications %}
  <h2>Publications</h2>
  <ul class="pub-list">
    {% for p in r.publications %}<li>{{ p }}</li>{% endfor %}
  </ul>
  {% endif %}

  {% if r.experience %}
  <h2>Experience &amp; Research</h2>
  <ul class="exp">
    {% for b in r.experience %}<li>{{ b }}</li>{% endfor %}
  </ul>
  {% endif %}

  {% if r.projects %}
  <h2>Projects</h2>
  {% for proj in r.projects %}
  <div class="proj-title">{{ proj.title }}</div>
  <ul class="exp">
    {% for b in proj.bullets %}<li>{{ b }}</li>{% endfor %}
  </ul>
  {% endfor %}
  {% endif %}

  {% if r.skills %}
  <h2>Skills</h2>
  <div class="skills">
    {% for group, items in r.skills.items() %}
    <div><span class="g">{{ group }}:</span> {{ items | join(', ') }}</div>
    {% endfor %}
  </div>
  {% endif %}
</body></html>
"""

COVER_HTML = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>
@page { size: Letter; margin: 1in; }
body { font-family: Georgia, serif; font-size: 11pt; line-height: 1.4; color:#111; }
p { margin: 0 0 10px; white-space: pre-wrap; }
</style></head><body><p>{{ body }}</p></body></html>
"""


def _safe(text: str) -> str:
    # Minimal HTML escaping; Jinja autoescape is off for this simple template.
    return (text or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# Known link domains -> clean display labels, so the résumé shows "LinkedIn" /
# "GitHub" (clickable) instead of a raw URL. Unknown hosts fall back to host+path.
_LINK_LABELS = (
    ("linkedin.com", "LinkedIn"),
    ("github.com", "GitHub"),
    ("scholar.google", "Google Scholar"),
)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")


def _link_label(url: str) -> str:
    """Clean, human display text for a contact URL (e.g. "LinkedIn")."""
    low = url.lower()
    for frag, label in _LINK_LABELS:
        if frag in low:
            return label
    return re.sub(r"^https?://(www\.)?", "", url).rstrip("/")


def _linkify_contact(contact: str) -> str:
    """Render the contact line as clickable links: each URL -> an <a> with a clean
    label (LinkedIn/GitHub/Google Scholar/host), email -> a mailto link; phone and
    any other plain text pass through escaped. Headless Chromium keeps <a href> as
    a live hyperlink in the PDF, so every link in the résumé is clickable.

    The result is trusted HTML (the résumé template renders with Jinja autoescape
    off), so every segment is HTML-escaped here before it goes into an <a>.
    """
    out: list[str] = []
    for raw in (p.strip() for p in (contact or "").split("|")):
        if not raw:
            continue
        if raw.lower().startswith(("http://", "https://")):
            out.append(f'<a href="{_safe(raw)}">{_safe(_link_label(raw))}</a>')
        elif _EMAIL_RE.match(raw):
            out.append(f'<a href="mailto:{_safe(raw)}">{_safe(raw)}</a>')
        else:
            out.append(_safe(raw))
    return " | ".join(out)


def _slug(*parts: str) -> str:
    s = "_".join(p for p in parts if p)
    s = re.sub(r"[^A-Za-z0-9]+", "-", s).strip("-")
    return s[:80] or "resume"


def _weasyprint_available() -> bool:
    try:
        import weasyprint  # noqa: F401

        return True
    except Exception:
        return False


def _chromium_available() -> bool:
    try:
        from playwright.sync_api import sync_playwright  # noqa: F401

        return True
    except Exception:
        return False


def _html_to_pdf_chromium(html: str, pdf_path: Path) -> None:
    """Render HTML to PDF using headless Chromium (Playwright). CSS @page drives
    size + margins (prefer_css_page_size + zero pdf margins), so output matches
    the WeasyPrint path exactly."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            page = browser.new_page()
            page.set_content(html, wait_until="load")
            page.pdf(
                path=str(pdf_path),
                print_background=True,
                prefer_css_page_size=True,
                margin={"top": "0", "bottom": "0", "left": "0", "right": "0"},
            )
        finally:
            browser.close()


def _write_pdf_or_html(html: str, out_dir: Path, base: str) -> Path:
    """Preferred: Chromium PDF (installed, no Homebrew). Then WeasyPrint. Then raw HTML."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if _chromium_available():
        try:
            pdf_path = out_dir / f"{base}.pdf"
            _html_to_pdf_chromium(html, pdf_path)
            return pdf_path
        except Exception:
            pass  # fall through
    if _weasyprint_available():
        try:
            import weasyprint

            pdf_path = out_dir / f"{base}.pdf"
            weasyprint.HTML(string=html).write_pdf(str(pdf_path))
            return pdf_path
        except Exception:
            pass
    html_path = out_dir / f"{base}.html"
    html_path.write_text(html, encoding="utf-8")
    return html_path


def render_resume(tailored: Any, out_dir: Path | None = None) -> Path:
    """Render a TailoredResume (or its dict) to PDF (or HTML fallback).

    The file is named ``"<Full Name> Resume.pdf"`` (e.g. ``the applicant Resume.pdf``)
    so the recruiter who downloads it from the ATS -- and the owner who gets it
    attached to a notification e-mail -- sees a résumé named after the applicant,
    not an internal slug. It is written in a per-job subdirectory so every job's
    file can share that same clean name while staying unique on disk (the digest
    attaches the exact per-job PDF).
    """
    r0 = tailored.to_dict() if hasattr(tailored, "to_dict") else tailored
    # Escape user content (already dash-stripped by tailor.clean); the contact
    # line is linkified into clickable <a> hyperlinks instead of plain text.
    r = {
        **r0,
        "name": _safe(r0.get("name", "")),
        "contact": _linkify_contact(r0.get("contact", "")),
        "summary": _safe(r0.get("summary", "")),
        "education": _safe(r0.get("education", "")),
        "publications": [_safe(p) for p in r0.get("publications", [])],
        "experience": [_safe(b) for b in r0.get("experience", [])],
        "skills": {_safe(g): [_safe(s) for s in items] for g, items in r0.get("skills", {}).items()},
        "projects": [
            {"title": _safe(p.get("title", "")), "bullets": [_safe(b) for b in p.get("bullets", [])]}
            for p in r0.get("projects", [])
        ],
    }
    html = Template(RESUME_HTML).render(r=r, css=RESUME_CSS)

    out_dir = out_dir or paths.RESUMES_DIR
    person = (str(r0.get("name") or "")).strip() or "Resume"
    job_key = re.sub(r"[^A-Za-z0-9_\-]+", "_", str(r0.get("job_id") or "")).strip("_") \
        or _slug(r0.get("company", ""), r0.get("title", ""))
    return _write_pdf_or_html(html, out_dir / job_key, f"{person} Resume")


def render_cover_letter(body: str, company: str, title: str, job_id: Any = None,
                        out_dir: Path | None = None) -> Path:
    body = postprocess.clean(body)
    html = Template(COVER_HTML).render(body=_safe(body))
    out_dir = out_dir or paths.RESUMES_DIR
    base = _slug(company, title, str(job_id or ""), "cover")
    return _write_pdf_or_html(html, out_dir, base)


def writing_sample_html(body: str) -> str:
    """Build the writing-sample HTML (prose, same layout as a cover letter).

    Split out from ``render_writing_sample`` so a caller that already has an
    ACTIVE Playwright browser/page open (the apply driver, mid file-upload
    fill) can render the PDF against its own browser instance instead of
    calling ``render_writing_sample`` -- which launches a fresh
    ``sync_playwright()``, and Playwright's sync API raises
    ``"using Playwright Sync API inside the asyncio loop"`` if a second
    ``sync_playwright()`` context is opened while one is already active in the
    same thread.
    """
    return Template(COVER_HTML).render(body=_safe(postprocess.clean(body)))


def render_writing_sample(body: str, company: str, title: str, job_id: Any = None,
                          out_dir: Path | None = None) -> Path:
    """Render a writing sample (grounded in the applicant's real work, see
    ``tailor.writing_sample``) to a PDF (or HTML fallback), for upload to a
    file-upload writing-sample form field.

    Only safe to call when NO Playwright ``sync_playwright()`` context is
    already active in the current thread (see ``writing_sample_html`` for the
    reused-browser alternative used inside the apply driver)."""
    html = writing_sample_html(body)
    out_dir = out_dir or paths.RESUMES_DIR
    base = _slug(company, title, str(job_id or ""), "writing-sample")
    return _write_pdf_or_html(html, out_dir, base)
