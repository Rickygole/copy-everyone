"""Ad-hoc job-description input for `careerops tailor-one`.

The main pipeline gets structured jobs straight from ATS JSON APIs, so it never
needs any of this. A pasted posting is messier: it arrives as raw text or as a
page of HTML, and it usually does not say "company:" or "title:" anywhere in a
machine-readable way. This module normalizes it into the same
``{"title", "company", "description"}`` dict the tailor already consumes.

Nothing here touches the DB or any ATS.
"""

from __future__ import annotations

import html
import re

_SCRIPT_RE = re.compile(r"<(script|style|noscript)\b.*?</\1>", re.S | re.I)
_TAG_RE = re.compile(r"<[^>]+>")
_BLANKS_RE = re.compile(r"\n{3,}")

_TITLE_HINT = re.compile(
    r"\b(engineer|scientist|researcher|developer|analyst|manager|intern|"
    r"architect|designer|lead|director|associate|specialist|consultant)\b", re.I)

# "Senior ML Engineer at Anthropic", "Research Engineer - Anthropic",
# "Research Engineer | Anthropic"
_TITLE_AT_COMPANY = re.compile(
    r"^\s*(?P<title>[^\n|]{3,80}?)\s*(?:\bat\b|[-|–—])\s*"
    r"(?P<company>[A-Z][\w&.,' ]{1,60})\s*$")


def strip_html(text: str) -> str:
    """Turn a page of HTML into readable plain text (no external deps)."""
    text = _SCRIPT_RE.sub(" ", text)
    text = re.sub(r"<(br|/p|/div|/li|/h[1-6])\s*/?>", "\n", text, flags=re.I)
    text = re.sub(r"<li\b[^>]*>", "\n- ", text, flags=re.I)
    text = _TAG_RE.sub(" ", text)
    text = html.unescape(text)
    # &nbsp; unescapes to U+00A0, which survives \s-based tokenizing downstream
    # and would otherwise glue words together in the extracted keywords.
    text = text.replace("\u00a0", " ").replace("\u200b", "")
    text = "\n".join(ln.strip() for ln in text.splitlines())
    text = re.sub(r"[ \t]{2,}", " ", text)
    return _BLANKS_RE.sub("\n\n", text).strip()


def fetch(url: str, timeout: float = 20.0) -> str:
    """Fetch a posting URL and return its plain text.

    Many ATS postings are client-rendered, so this can legitimately come back
    nearly empty; the caller reports that as "no job description given" and the
    user pastes the text instead.
    """
    import httpx

    headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                             "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125 Safari/537.36"}
    resp = httpx.get(url, headers=headers, timeout=timeout, follow_redirects=True)
    resp.raise_for_status()
    body = resp.text
    return strip_html(body) if "<" in body[:2000] else body.strip()


def infer_title_company(text: str) -> tuple[str, str]:
    """Best-effort (title, company) from the head of a pasted posting.

    Deterministic and deliberately conservative: an empty string is better than
    a wrong company name on the resume header, and both are overridable with
    --title / --company.
    """
    lines = [ln.strip() for ln in text.splitlines()[:15] if ln.strip()]
    title = company = ""

    for ln in lines:
        m = _TITLE_AT_COMPANY.match(ln)
        if m and _TITLE_HINT.search(m.group("title")):
            return m.group("title").strip(), m.group("company").strip()

    for ln in lines:
        if _TITLE_HINT.search(ln) and len(ln) <= 80:
            title = ln
            break

    for ln in lines:
        m = re.match(r"^\s*(?:company|employer|organization)\s*[:\-]\s*(.+)$", ln, re.I)
        if m:
            company = m.group(1).strip()
            break

    return title, company


def job_key(company: str, title: str) -> str:
    """Filesystem-safe per-job directory key for an ad-hoc tailoring run."""
    raw = f"{company}-{title}".strip("-") or "manual"
    key = re.sub(r"[^A-Za-z0-9]+", "-", raw).strip("-").lower()
    return f"manual-{key[:60]}"
