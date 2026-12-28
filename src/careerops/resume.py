"""Parse the master resume PDF into structured JSON (the tailoring source of truth).

The parser is heuristic: it extracts text with pypdf, repairs the word-per-line
spacing artifacts common in PDF extraction, then splits on known section headers.
Nothing here invents content; it only reorganizes the real resume text.

Output (data/master_resume.json):
    {
      "name", "contact", "summary",
      "sections": {"EDUCATION": "...", "PUBLICATIONS": "...", ...},
      "bullets": {"<section>": ["bullet", ...]},
      "skills": {"<group>": ["skill", ...]}
    }
"""

from __future__ import annotations

import json
import re
from typing import Any

from . import paths

SECTION_HEADERS = [
    "EDUCATION",
    "PUBLICATIONS",
    "RESEARCH EXPERIENCE",
    "WORK EXPERIENCE",
    "SKILLS",
    "PROJECTS",
    "AWARDS",
]


def _raw_text() -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(paths.MASTER_RESUME_PDF))
    return "\n".join(p.extract_text() or "" for p in reader.pages)


def _repair_spacing(text: str) -> str:
    """PDF extraction often puts each word on its own line and doubles spaces."""
    # Join single-word lines back into paragraphs, keep blank-line breaks.
    text = re.sub(r"[ \t]{2,}", " ", text)
    lines = [ln.strip() for ln in text.splitlines()]
    out: list[str] = []
    buf: list[str] = []
    for ln in lines:
        if not ln:
            if buf:
                out.append(" ".join(buf))
                buf = []
            continue
        # A header line stands alone.
        if ln.upper() in SECTION_HEADERS:
            if buf:
                out.append(" ".join(buf))
                buf = []
            out.append(ln.upper())
            continue
        buf.append(ln)
    if buf:
        out.append(" ".join(buf))
    return "\n".join(out)


def _split_sections(text: str) -> dict[str, str]:
    """Split repaired text into {HEADER: body}. Anything before the first header
    is treated as the header/summary block."""
    # Build a regex that finds headers as whole tokens.
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(h) for h in SECTION_HEADERS) + r")\b"
    )
    matches = list(pattern.finditer(text))
    sections: dict[str, str] = {}
    if not matches:
        sections["_preamble"] = text.strip()
        return sections
    sections["_preamble"] = text[: matches[0].start()].strip()
    for i, m in enumerate(matches):
        name = m.group(1).upper()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        # If a section repeats, keep the longest.
        if name not in sections or len(body) > len(sections[name]):
            sections[name] = body
    return sections


def _extract_bullets(body: str) -> list[str]:
    # Bullets are marked with • or - in the source.
    parts = re.split(r"[•●]|(?:^|\s)-\s", body)
    bullets = [re.sub(r"\s+", " ", p).strip(" .") for p in parts]
    return [b for b in bullets if len(b) > 25]


def _extract_skills(body: str) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    # Skill lines look like "Machine Learning : a, b, c".
    for chunk in re.split(r"[•●]", body):
        chunk = chunk.strip()
        if ":" in chunk:
            label, items = chunk.split(":", 1)
            skills = [re.sub(r"\s+", " ", s).strip(" .") for s in re.split(r",", items)]
            skills = [s for s in skills if s]
            if skills:
                groups[re.sub(r"\s+", " ", label).strip()] = skills
    return groups


def parse_master_resume() -> dict[str, Any]:
    raw = _raw_text()
    repaired = _repair_spacing(raw)
    sections = _split_sections(repaired)

    preamble = sections.pop("_preamble", "")
    # Name + contact are on the first line of the preamble.
    name = ""
    contact = ""
    summary = preamble
    m = re.search(r"([A-Z][A-Za-z]+\s+[A-Z][A-Za-z]+)", preamble)
    if m:
        name = m.group(1)
    cm = re.search(r"(\(\d{3}\)\s*\d{3}-\d{4}.*?(?:Website|Scholar|com))", preamble)
    if cm:
        contact = cm.group(1)
    # Summary = text after the contact/links line.
    sm = re.search(r"(M\.S\.\s+researcher.*)", preamble, re.DOTALL)
    if sm:
        summary = re.sub(r"\s+", " ", sm.group(1)).strip()

    bullets = {name: _extract_bullets(body) for name, body in sections.items()
               if name in ("RESEARCH EXPERIENCE", "WORK EXPERIENCE")}
    skills = _extract_skills(sections.get("SKILLS", ""))

    return {
        "name": name,
        "contact": contact,
        "summary": summary,
        "sections": sections,
        "bullets": bullets,
        "skills": skills,
    }


def _fallback_from_profile() -> dict[str, Any]:
    """Minimal structured resume when no PDF/JSON exists, so tailoring degrades
    gracefully instead of crashing. Uses profile.yaml facts only (never invents)."""
    try:
        from . import config

        p = config.profile()
    except Exception:
        p = {}
    ident = p.get("identity", {}) if isinstance(p, dict) else {}
    sd = p.get("screener_defaults", {}) if isinstance(p, dict) else {}
    summary = sd.get("summary") or sd.get("why_interested") or ""
    return {
        "name": ident.get("full_name", ""),
        "contact": ident.get("email", ""),
        "summary": summary,
        "sections": {},
        "bullets": {},
        "skills": {},
    }


def build(force: bool = False) -> dict[str, Any]:
    """Parse and cache master_resume.json. Returns the structured dict.

    If the source PDF is missing or unparseable, returns a minimal profile-based
    fallback rather than raising, so the pipeline still runs (degraded)."""
    if paths.MASTER_RESUME_JSON.exists() and not force:
        try:
            return json.loads(paths.MASTER_RESUME_JSON.read_text())
        except Exception:
            pass  # corrupt cache -> rebuild
    if not paths.MASTER_RESUME_PDF.exists():
        return _fallback_from_profile()
    try:
        data = parse_master_resume()
    except Exception:
        return _fallback_from_profile()
    paths.ensure_dirs()
    paths.MASTER_RESUME_JSON.write_text(json.dumps(data, indent=2))
    return data


def load() -> dict[str, Any]:
    """Load structured resume, building it from the PDF if needed."""
    if paths.MASTER_RESUME_JSON.exists():
        try:
            return json.loads(paths.MASTER_RESUME_JSON.read_text())
        except Exception:
            pass
    return build()


def profile_summary(max_chars: int = 1200) -> str:
    """A compact candidate summary string for LLM scoring prompts."""
    d = load()
    skills_flat = ", ".join(s for group in d.get("skills", {}).values() for s in group)
    parts = [
        d.get("summary", ""),
        "Key skills: " + skills_flat if skills_flat else "",
    ]
    text = "\n".join(p for p in parts if p)
    return text[:max_chars]
