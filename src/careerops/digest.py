"""Daily digest email (SMTP) + IMAP verification-code reader.

Both use a Google Workspace app password from .env (SMTP_APP_PASSWORD /
IMAP_APP_PASSWORD). If credentials are absent or are still TODO placeholders,
run_digest prints a preview instead of sending, so it is safe to run now.
"""

from __future__ import annotations

import email
import html as _html
import imaplib
import os
import re
import smtplib
import ssl
from collections import Counter
from email.mime.application import MIMEApplication
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

from . import config, db, guardrails


# Hard-blocks that are EXTERNAL dead-ends (posting taken down, host does not
# resolve) rather than an actionable ~10s human step (CAPTCHA / login wall).
# These are reported as failures, not on the "needs you" action list.
_DEAD_END_HARD_BLOCKS = frozenset({"posting_closed", "url_unreachable"})


def _outcome_label(a: dict) -> str:
    """Human label distinguishing LIVE submitted vs needs_human vs failed vs dry-run."""
    status = a.get("status") or a.get("outcome") or "prepared"
    hb = a.get("hard_block")
    if hb in _DEAD_END_HARD_BLOCKS:
        return "closed / unreachable" if hb == "url_unreachable" else "posting closed"
    if hb:
        return "needs you (10s)"
    if status == "submitted":
        return "SUBMITTED (LIVE)"
    if status == "needs_human":
        return "needs human"
    if status == "failed":
        return "failed"
    if status in ("filled", "prepared"):
        return "filled (dry-run)" if a.get("dry_run") else f"{status} (LIVE)"
    return status


def _verify_label(a: dict) -> str:
    """Verification state for a row: verified vs submitted-unverified for LIVE
    submissions, else the plain outcome (failed / needs human / dry-run)."""
    status = a.get("status") or a.get("outcome") or "prepared"
    if status == "submitted" and not a.get("dry_run"):
        return "✅ verified" if a.get("verified") else "⚠️ submitted-unverified"
    return _outcome_label(a)


def _fmt_path(p: str | None) -> str:
    """Show a short basename for a resume/screenshot artifact (with full path in title)."""
    if not p:
        return ""
    return os.path.basename(p)


def _counts(apps: list[dict]) -> Counter:
    return Counter(_outcome_label(a) for a in apps)


def _esc(v) -> str:
    return _html.escape(str(v)) if v not in (None, "") else ""


def _cell_link(path: str | None) -> str:
    if not path:
        return ""
    # file:// links are clickable when the digest is opened on the host.
    href = "file://" + _esc(path) if str(path).startswith("/") else _esc(path)
    return f'<a href="{href}" title="{_esc(path)}">{_esc(_fmt_path(path))}</a>'


# --------------------------------------------------------------------------- #
# Digest sections. Every application row is bucketed into exactly one of these
# so the 8AM email leads with a clear, labeled action list, before the full
# per-row detail table (kept for back-compat / completeness).
# --------------------------------------------------------------------------- #

_SKIPPED_SOURCE_RE = re.compile(r"no automated flow for source", re.IGNORECASE)


def _is_skipped_source(a: dict) -> bool:
    """True for a source with no automated apply flow (LinkedIn/Indeed/etc.),
    where the pipeline never attempted to fill anything -- see apply/__init__.py
    ``apply_to``'s ``no automated flow for source=...`` fallback note."""
    return bool(_SKIPPED_SOURCE_RE.search(a.get("note") or ""))


def _bucket(a: dict) -> str:
    """Digest section key for one application row.

    Priority: a CAPTCHA/login-wall hard block always wins (it is the highest-
    value action item for the human); then a source with no automated apply
    flow; then a verified LIVE submission; then a real failure; everything
    else (dry-run fills, plain needs_human, LIVE-submitted-but-unverified)
    falls into "other" so nothing is silently dropped from the digest.
    """
    status = a.get("status") or a.get("outcome") or "prepared"
    if a.get("hard_block") in _DEAD_END_HARD_BLOCKS:
        return "failed"
    if a.get("hard_block"):
        return "needs_you"
    if _is_skipped_source(a):
        return "skipped"
    if status == "submitted" and not a.get("dry_run") and a.get("verified"):
        return "verified"
    if status == "failed":
        return "failed"
    return "other"


_SECTION_TITLES = {
    "verified": "✅ Applied & verified (confirmation email received)",
    "needs_you": "⚠️ Needs you — ~10 seconds each (CAPTCHA / login-walled)",
    "failed": "❌ Failed",
    "skipped": "⏭️ Skipped (manual apply required)",
    "other": "ℹ️ Other",
}
_SECTION_ORDER = ["verified", "needs_you", "failed", "skipped", "other"]


def _bucket_apps(apps: list[dict]) -> dict[str, list[dict]]:
    buckets: dict[str, list[dict]] = {k: [] for k in _SECTION_ORDER}
    for a in apps:
        buckets[_bucket(a)].append(a)
    return buckets


def _section_txt(bucket: str, rows: list[dict]) -> list[str]:
    lines = [f"{_SECTION_TITLES[bucket]} ({len(rows)})"]
    for a in rows:
        n = a.get("attempts") or 1
        suffix = f" [failed after {n} attempt(s)]" if bucket == "failed" and n > 1 else ""
        outcome = _outcome_label(a)
        lines.append(f"  - {a.get('company','?')} :: {a.get('title','?')} [{outcome}]{suffix}")
        if a.get("resume_path"):
            lines.append(f"      resume: {_fmt_path(a['resume_path'])}")
        if a.get("cover_path"):
            lines.append(f"      cover letter: {_fmt_path(a['cover_path'])}")
        if bucket == "skipped" and a.get("source"):
            lines.append(f"      source: {a['source']}")
        if bucket in ("needs_you", "failed") and a.get("note"):
            lines.append(f"      reason: {a['note']}")
        if bucket == "needs_you" and a.get("url"):
            lines.append(f"      apply: {a['url']}")
        if a.get("screenshot"):
            lines.append(f"      screenshot: {a['screenshot']}")
    return lines


def _section_html(bucket: str, rows: list[dict]) -> str:
    items = []
    for a in rows:
        n = a.get("attempts") or 1
        suffix = f" — failed after {n} attempt(s)" if bucket == "failed" and n > 1 else ""
        outcome = _outcome_label(a)
        bits = [f"<b>{_esc(a.get('company'))}</b> :: {_esc(a.get('title'))} "
               f"[{_esc(outcome)}]{_esc(suffix)}"]
        if a.get("resume_path"):
            bits.append(f"resume: {_cell_link(a.get('resume_path'))}")
        if a.get("cover_path"):
            bits.append(f"cover letter: {_cell_link(a.get('cover_path'))}")
        if bucket == "skipped" and a.get("source"):
            bits.append(f"source: {_esc(a['source'])}")
        if bucket in ("needs_you", "failed") and a.get("note"):
            bits.append(f"reason: {_esc(a['note'])}")
        if bucket == "needs_you" and a.get("url"):
            bits.append(f'<a href="{_esc(a["url"])}">finish this application</a>')
        if a.get("screenshot"):
            bits.append(f"screenshot: {_cell_link(a.get('screenshot'))}")
        items.append(f"<li>{'<br>'.join(bits)}</li>")
    return (f"<h3>{_esc(_SECTION_TITLES[bucket])} ({len(rows)})</h3>"
            f"<ul>{''.join(items)}</ul>")


# --------------------------------------------------------------------------- #
# "Apply yourself" recommendation section -- top-scored ELIGIBLE roles at
# BLOCKLISTED companies (Anthropic/Meta/Apple/Microsoft, see
# guardrails.is_blocklisted). These are still sourced + scored (so the owner
# gets the best-fit recommendations), but NEVER auto-submitted -- the digest
# just surfaces title + apply link for the owner to apply to manually.
# --------------------------------------------------------------------------- #

_RECOMMENDED_TITLE = "⭐ Recommended — apply yourself (blocklisted -- never auto-submitted)"


def _recommended_score(j: dict) -> str:
    score = j.get("score")
    return f"{score:.0f}" if isinstance(score, (int, float)) else "?"


def _recommended_txt(rows: list[dict]) -> list[str]:
    lines = [f"{_RECOMMENDED_TITLE} ({len(rows)})"]
    for j in rows:
        lines.append(f"  - {j.get('company','?')} :: {j.get('title','?')} "
                     f"(score {_recommended_score(j)})")
        link = j.get("apply_url") or j.get("url")
        if link:
            lines.append(f"      apply: {link}")
    return lines


def _recommended_html(rows: list[dict]) -> str:
    items = []
    for j in rows:
        bits = [f"<b>{_esc(j.get('company'))}</b> :: {_esc(j.get('title'))} "
               f"(score {_esc(_recommended_score(j))})"]
        link = j.get("apply_url") or j.get("url")
        if link:
            bits.append(f'<a href="{_esc(link)}">apply</a>')
        items.append(f"<li>{'<br>'.join(bits)}</li>")
    return (f"<h3>{_esc(_RECOMMENDED_TITLE)} ({len(rows)})</h3>"
            f"<ul>{''.join(items)}</ul>")


def _build_digest_html(date_str: str, apps: list[dict],
                       recommended: list[dict] | None = None,
                       attachment_note: str | None = None) -> tuple[str, str]:
    recommended = recommended or []
    if not apps:
        body_txt = f"careerops daily digest {date_str}\nNo applications recorded on {date_str}."
        html = (f"<h2>careerops daily digest — {date_str}</h2>"
                f"<p>No applications recorded on {date_str}.</p>")
        if recommended:
            body_txt += "\n\n" + "\n".join(_recommended_txt(recommended))
            html += _recommended_html(recommended)
        return body_txt, html

    counts = _counts(apps)
    count_line = ", ".join(f"{label}: {n}" for label, n in counts.most_common())
    buckets = _bucket_apps(apps)

    # ---- plain text ----
    lines = [f"careerops daily digest {date_str}",
             f"{len(apps)} application(s): {count_line}"]
    if attachment_note:
        lines.append(attachment_note)
    lines.append("")
    for b in _SECTION_ORDER:
        rows = buckets[b]
        if not rows:
            continue
        lines.extend(_section_txt(b, rows))
        lines.append("")
    if recommended:
        lines.extend(_recommended_txt(recommended))
        lines.append("")
    lines.append("--- full detail ---")
    for a in apps:
        outcome = _outcome_label(a)
        parts = [f"- {a.get('company','?')} :: {a.get('title','?')} [{outcome}]"]
        if a.get("status") == "submitted" and not a.get("dry_run"):
            parts.append(f"    verify: {_verify_label(a)}")
            if a.get("verify_note"):
                parts.append(f"    verify-note: {a['verify_note']}")
        if a.get("note"):
            parts.append(f"    note: {a['note']}")
        if a.get("resume_path"):
            parts.append(f"    resume: {a['resume_path']}")
        if a.get("cover_path"):
            parts.append(f"    cover letter: {a['cover_path']}")
        if a.get("screenshot"):
            parts.append(f"    screenshot: {a['screenshot']}")
        if a.get("url"):
            parts.append(f"    link: {a['url']}")
        lines.append("\n".join(parts))
    txt = "\n".join(lines)

    # ---- html ----
    sections_html = "".join(
        _section_html(b, buckets[b]) for b in _SECTION_ORDER if buckets[b]
    )
    if recommended:
        sections_html += _recommended_html(recommended)

    rows = []
    for a in apps:
        outcome = _outcome_label(a)
        color = {"SUBMITTED (LIVE)": "#0a7d28", "failed": "#b00020",
                 "needs human": "#8a6d00", "needs you (10s)": "#8a6d00"}.get(outcome, "#333")
        link = f'<a href="{_esc(a["url"])}">open</a>' if a.get("url") else ""
        vlabel = _verify_label(a)
        vcolor = {"✅ verified": "#0a7d28",
                  "⚠️ submitted-unverified": "#8a6d00"}.get(vlabel, "#666")
        rows.append(
            "<tr>"
            f"<td>{_esc(a.get('company'))}</td>"
            f"<td>{_esc(a.get('title'))}</td>"
            f"<td style='color:{color};font-weight:600'>{_esc(outcome)}</td>"
            f"<td style='color:{vcolor}' title='{_esc(a.get('verify_note'))}'>{_esc(vlabel)}</td>"
            f"<td>{_esc(a.get('note'))}</td>"
            f"<td>{_cell_link(a.get('resume_path'))}</td>"
            f"<td>{_cell_link(a.get('screenshot'))}</td>"
            f"<td>{link}</td>"
            "</tr>"
        )
    summary_html = "".join(
        f"<li><b>{_esc(label)}</b>: {n}</li>" for label, n in counts.most_common()
    )
    attachment_note_html = f"<p><i>{_esc(attachment_note)}</i></p>" if attachment_note else ""
    html = (
        f"<h2>careerops daily digest — {_esc(date_str)}</h2>"
        f"<p>{len(apps)} application(s)</p>"
        f"{attachment_note_html}"
        f"<ul>{summary_html}</ul>"
        f"{sections_html}"
        "<h3>Full detail</h3>"
        "<table border=1 cellpadding=5 cellspacing=0 "
        "style='border-collapse:collapse;font-family:system-ui,Arial;font-size:13px'>"
        "<tr style='background:#f0f0f0'><th>Company</th><th>Title</th><th>Outcome</th>"
        "<th>Verified</th><th>Note</th><th>Resume</th><th>Screenshot</th><th>Link</th></tr>"
        + "".join(rows) + "</table>"
    )
    return txt, html


def _creds_ready() -> bool:
    user = config.env("SMTP_USERNAME")
    pw = config.env("SMTP_APP_PASSWORD")
    return bool(user and pw and "TODO" not in (pw or ""))


# --------------------------------------------------------------------------- #
# Résumé-attachment selection for the send path -- the owner gets the exact
# tailored PDF that went out per job, attached to the daily digest email.
# --------------------------------------------------------------------------- #

_MAX_ATTACH_BYTES = 20 * 1024 * 1024  # stay well under Gmail's ~25MB/message cap


def _resume_attachment_name(a: dict) -> str:
    """``<Full Name> Resume - <Company>.pdf`` -- leads with the applicant's name
    (from the profile), so the owner sees a résumé named after the applicant
    rather than an internal slug. Company disambiguates when one e-mail carries
    several résumés (the daily digest); a single per-application e-mail just
    reads e.g. ``the applicant Resume - Recursion.pdf``."""
    try:
        name = (config.profile().get("identity", {}).get("full_name") or "").strip()
    except Exception:  # noqa: BLE001 -- naming must never break the send
        name = ""
    name = name or "Resume"
    company = re.sub(r"[^A-Za-z0-9]+", " ", str(a.get("company") or "")).strip()
    return f"{name} Resume - {company}.pdf" if company else f"{name} Resume.pdf"


def _select_resume_attachments(
    apps: list[dict], max_total_bytes: int = _MAX_ATTACH_BYTES
) -> tuple[list[tuple[str, str]], int]:
    """Pick which tailored-résumé PDFs to attach to the send-path email.

    Returns ``(selected, omitted_count)`` where ``selected`` is a list of
    ``(attachment_filename, resume_path)`` pairs. Identical ``resume_path``
    values are deduped (attached once). Missing files and non-PDF paths (e.g.
    an ``.html`` render fallback) are skipped silently -- they were never
    real attachable artifacts. Running total is capped at ``max_total_bytes``
    so the message stays under Gmail's ~25MB ceiling; anything that would
    push the total over the cap is counted in ``omitted_count`` instead of
    attached, so the digest body can note how many were left out.
    """
    seen_paths: set[str] = set()
    used_names: set[str] = set()
    selected: list[tuple[str, str]] = []
    total = 0
    omitted = 0
    for a in apps:
        path = a.get("resume_path")
        if not path or path in seen_paths:
            continue
        seen_paths.add(path)
        if not str(path).lower().endswith(".pdf"):
            continue
        try:
            size = os.path.getsize(path)
        except OSError:
            continue  # missing file -- skip gracefully
        if total + size > max_total_bytes:
            omitted += 1
            continue
        name = _resume_attachment_name(a)
        if name in used_names:
            stem, ext = os.path.splitext(name)
            i = 2
            while f"{stem}-{i}{ext}" in used_names:
                i += 1
            name = f"{stem}-{i}{ext}"
        used_names.add(name)
        selected.append((name, path))
        total += size
    return selected, omitted


def _attachment_note(selected: list[tuple[str, str]], omitted: int, attaching: bool) -> str:
    """Body-text line describing what will/would be attached. Empty string
    when there is nothing to say (no resumes at all)."""
    if not selected and not omitted:
        return ""
    n = len(selected)
    n_word = "résumé" if n == 1 else "résumés"
    if attaching:
        line = f"{n} {n_word} attached"
    else:
        line = f"{n} {n_word} would be attached (preview mode — nothing sent)"
    if omitted:
        m_word = "résumé" if omitted == 1 else "résumés"
        line += f", {omitted} {m_word} omitted for size — see data/resumes/"
    return line


def build_message(subject: str, text_body: str, html_body: str, *,
                  attachments: list[tuple[str, str]] | None = None,
                  to: str | None = None, strict_attachment: bool = False,
                  plain_only: bool = False, message_id: str | None = None,
                  in_reply_to: str | None = None, references: str | None = None):
    """The exact MIME message ``send_email`` sends (also what outreach drafts append to Gmail
    Drafts). Returns ``(msg, attached_count)`` or a ``{"sent": False, "reason": ...}`` dict."""
    to_addr = to or config.env("DIGEST_TO", config.env("SMTP_USERNAME"))
    msg = MIMEMultipart("mixed")
    msg["Subject"] = subject
    msg["From"] = config.env("SMTP_USERNAME")
    msg["To"] = to_addr
    if message_id:
        msg["Message-ID"] = message_id
    if in_reply_to:
        msg["In-Reply-To"] = in_reply_to
    if references:
        msg["References"] = references
    if strict_attachment:
        for name, path in attachments or []:
            if not os.path.isfile(path):
                return {"sent": False, "reason": f"attachment missing: {name}", "attachments": 0}
    if plain_only:
        msg.attach(MIMEText(text_body, "plain", "utf-8"))
    else:
        alt = MIMEMultipart("alternative")
        alt.attach(MIMEText(text_body, "plain"))
        alt.attach(MIMEText(f"<html><body>{html_body}</body></html>", "html"))
        msg.attach(alt)
    attached = 0
    for name, path in attachments or []:
        try:
            with open(path, "rb") as f:
                data = f.read()
        except OSError:
            continue  # file vanished between selection and send -- skip gracefully
        part = MIMEApplication(data, _subtype="pdf")
        part.add_header("Content-Disposition", "attachment", filename=name)
        msg.attach(part)
        attached += 1
    return msg, attached


def send_email(subject: str, text_body: str, html_body: str, *,
              attachments: list[tuple[str, str]] | None = None,
              to: str | None = None, strict_attachment: bool = False,
              plain_only: bool = False, message_id: str | None = None,
              in_reply_to: str | None = None, references: str | None = None) -> dict:
    """Send one email via Gmail SMTP (app password from .env).

    Shared by the daily digest send path and the per-application notification
    (see ``send_application_email``). ``attachments`` is a list of
    ``(attachment_filename, file_path)`` pairs, same shape as
    ``_select_resume_attachments`` returns; a path that vanishes between
    selection and send is skipped silently (never crashes the send) unless
    ``strict_attachment`` is set, in which case the send is refused.
    Recruiter outreach passes ``plain_only`` (no HTML part), ``message_id`` and
    ``in_reply_to`` / ``references`` (follow-up threading).

    Never raises: any credential/build/SMTP failure is caught and returned as
    ``{"sent": False, "reason": ...}`` instead of propagating, so a caller
    that already recorded a real outcome (an application, a digest) never
    fails because the notification email did not go out.

    Returns ``{"sent": bool, "reason": str | None, "attachments": int}``.
    """
    to_addr = to or config.env("DIGEST_TO", config.env("SMTP_USERNAME"))
    if not _creds_ready():
        return {"sent": False, "reason": "SMTP app password not set (TODO in .env)",
                "attachments": 0}

    built = build_message(subject, text_body, html_body, attachments=attachments, to=to_addr,
                          strict_attachment=strict_attachment, plain_only=plain_only,
                          message_id=message_id, in_reply_to=in_reply_to, references=references)
    if isinstance(built, dict):
        return built
    msg, attached = built

    host = config.env("SMTP_HOST", "smtp.gmail.com")
    try:
        port = int(config.env("SMTP_PORT", "587") or "587")
    except ValueError:
        port = 587
    ctx = ssl.create_default_context()
    try:
        with smtplib.SMTP(host, port, timeout=30) as s:
            s.starttls(context=ctx)
            s.login(config.env("SMTP_USERNAME"), config.env("SMTP_APP_PASSWORD"))
            s.send_message(msg)
    except Exception as e:
        return {"sent": False, "reason": f"{type(e).__name__}: {e}", "attachments": 0}
    return {"sent": True, "reason": None, "attachments": attached}


# --------------------------------------------------------------------------- #
# Per-application email -- sent the moment ONE application finishes (see
# orchestrate.apply_one / run_pipeline), independent of the once-daily digest.
# Shows the exact questions the form asked and what was entered, so the owner
# can verify every answer is correct + truthful before the ATS moves forward.
# --------------------------------------------------------------------------- #

def _qa_lines(filled_fields: dict | None, answers: dict | None) -> list[tuple[str, str]]:
    """Merge every filled form field with every screener answer into ordered
    ``(question, answer)`` pairs for the per-application email.

    ``filled_fields`` (name/email/phone/links/work-auth/sponsorship/EEO/etc,
    label -> value entered) comes first, then ``answers`` (screener/essay
    questions). A key already covered by ``filled_fields`` is not duplicated
    even if ``answers`` also carries it (case-insensitive match), and blank
    values are dropped -- there is nothing to verify about an empty answer.
    """
    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
    for k, v in (filled_fields or {}).items():
        if v in (None, ""):
            continue
        pairs.append((str(k), str(v)))
        seen.add(str(k).strip().lower())
    for k, v in (answers or {}).items():
        if v in (None, ""):
            continue
        key = str(k).strip().lower()
        if key in seen:
            continue
        pairs.append((str(k), str(v)))
        seen.add(key)
    return pairs


def send_application_email(app: dict) -> dict:
    """Email the owner the moment ONE application finishes applying.

    ``app`` carries: ``company``, ``title``, ``url`` (apply link), ``status``
    (submitted/needs_human/failed/filled/prepared), ``note``, ``resume_path``
    (the tailored PDF used for THIS job), ``answers`` (screener Q/A dict) and
    ``filled_fields`` (every other field the driver filled, label -> value).

    Subject: ``Applied: <Company> — <Title> [<status>]``. Body: company,
    position + apply link, outcome + note, resume filename, then a
    "Questions & Answers" section merging ``filled_fields`` and ``answers`` as
    ``Question -> Answer`` lines so the owner can scan and verify every
    answer. The tailored résumé PDF is attached (an ``.html`` fallback or a
    missing file is skipped gracefully, never raises).

    Never raises: build/send failures are caught and returned as
    ``{"sent": False, "reason": ...}`` -- the caller (orchestrate) also wraps
    this in try/except, but this function is safe to call directly too.
    """
    try:
        company = app.get("company") or "?"
        title = app.get("title") or "?"
        status = app.get("status") or app.get("outcome") or "prepared"
        outcome_label = _outcome_label(app)
        url = app.get("url")
        note = app.get("note")
        resume_path = app.get("resume_path")
        qa = _qa_lines(app.get("filled_fields"), app.get("answers"))

        # Honest status: NEVER title an email "Applied" for a job that did not
        # actually submit. Only status=="submitted" means the site accepted it.
        if status == "submitted":
            subj_prefix = "Applied"
            submitted_line = ("SUBMITTED - the site confirmed it; watch for the "
                              "company's 'thank you for applying' email to fully confirm")
        elif status in ("needs_human", "prepared", "filled"):
            subj_prefix = "NOT submitted - needs you"
            submitted_line = "NOT SUBMITTED - needs your attention (reason below)"
        else:  # failed / anything else
            subj_prefix = "NOT submitted - failed"
            submitted_line = "NOT SUBMITTED - the submit did not go through (reason below)"
        subject = f"{subj_prefix}: {company} - {title}"

        txt_lines = [
            submitted_line,
            "",
            f"Company: {company}",
            f"Position: {title}",
        ]
        if url:
            txt_lines.append(f"Apply URL: {url}")
        outcome_line = f"Outcome: {outcome_label}"
        if note:
            outcome_line += f" — {note}"
        txt_lines.append(outcome_line)
        if resume_path:
            txt_lines.append(f"Resume used: {_fmt_path(resume_path)}")
        txt_lines.append("")
        txt_lines.append(f"Questions & Answers ({len(qa)}):")
        for q, a in qa:
            txt_lines.append(f"  {q} -> {a}")
        txt = "\n".join(txt_lines)

        banner_color = "#0a7d28" if status == "submitted" else "#b00020"
        html_bits = [
            f'<p style="font-size:15px;font-weight:700;color:{banner_color}">'
            f"{_esc(submitted_line)}</p>",
            f"<p><b>Company:</b> {_esc(company)}<br>"
            f"<b>Position:</b> {_esc(title)}"
        ]
        if url:
            html_bits[0] += f'<br><b>Apply URL:</b> <a href="{_esc(url)}">{_esc(url)}</a>'
        outcome_html = f"<b>Outcome:</b> {_esc(outcome_label)}"
        if note:
            outcome_html += f" — {_esc(note)}"
        html_bits[0] += f"<br>{outcome_html}"
        if resume_path:
            html_bits[0] += f"<br><b>Resume used:</b> {_esc(_fmt_path(resume_path))}"
        html_bits[0] += "</p>"
        qa_items = "".join(f"<li><b>{_esc(q)}</b> -&gt; {_esc(a)}</li>" for q, a in qa)
        html_bits.append(f"<h3>Questions &amp; Answers ({len(qa)})</h3><ul>{qa_items}</ul>")
        html = "".join(html_bits)

        attachments: list[tuple[str, str]] = []
        if resume_path and str(resume_path).lower().endswith(".pdf"):
            attachments.append((_resume_attachment_name(app), str(resume_path)))

        return send_email(subject, txt, html, attachments=attachments)
    except Exception as e:  # noqa: BLE001 -- a notification bug must never propagate
        return {"sent": False, "reason": f"{type(e).__name__}: {e}", "attachments": 0}


def run_digest(send: bool = False, date_str: str | None = None,
               verify: bool = False) -> dict:
    date_str = date_str or guardrails.today()
    db.init_db()
    if verify:
        # Refresh confirmation-email verification state before rendering so the
        # digest reflects the latest ✅ / ⚠️ status. Best-effort; never aborts.
        try:
            from .orchestrate import verify_submissions

            verify_submissions()
        except Exception as e:  # noqa: BLE001
            print(f"[digest verify pass skipped] {type(e).__name__}: {e}")
    with db.connect() as conn:
        apps = [dict(r) for r in db.applications_on(conn, date_str)]
        eligible_jobs = [dict(r) for r in db.jobs_by_status(conn, "eligible")]
    recommended = sorted(
        (j for j in eligible_jobs if guardrails.is_blocklisted(j.get("company"))),
        key=lambda j: (j.get("score") or 0.0),
        reverse=True,
    )[:10]

    will_attach = send and _creds_ready()
    selected, omitted = _select_resume_attachments(apps)
    note = _attachment_note(selected, omitted, attaching=will_attach)
    txt, html = _build_digest_html(date_str, apps, recommended, attachment_note=note)
    to_addr = config.env("DIGEST_TO", config.env("SMTP_USERNAME"))

    if not will_attach:
        reason = "preview mode" if not send else "SMTP app password not set (TODO in .env)"
        print(f"[digest {reason}] to={to_addr}\n{'-'*40}\n{txt}")
        return {"sent": False, "count": len(apps), "reason": reason,
                "attachments": 0, "attachments_omitted": omitted}

    subject = f"careerops daily digest {date_str} ({len(apps)} applications)"
    result = send_email(subject, txt, html, attachments=selected, to=to_addr)
    if not result["sent"]:
        print(f"[digest send FAILED] {result['reason']}")
        return {"sent": False, "count": len(apps), "reason": result["reason"],
                "attachments": 0, "attachments_omitted": omitted}
    print(f"[digest sent] {len(apps)} applications -> {to_addr} "
          f"({result['attachments']} résumé(s) attached)")
    return {"sent": True, "count": len(apps), "attachments": result["attachments"],
            "attachments_omitted": omitted}


# --------------------------------------------------------------------------
# IMAP verification-code reader (for ATS forms that email a code)
# --------------------------------------------------------------------------
_CODE_RE = re.compile(r"\b(\d{4,8})\b")


def fetch_verification_code(sender_contains: str | None = None,
                            subject_contains: str | None = None,
                            since_minutes: int = 15) -> str | None:
    """Read the newest matching email and extract a numeric code. Returns None
    if IMAP is not configured or nothing matches."""
    user = config.env("IMAP_USERNAME", config.env("SMTP_USERNAME"))
    pw = config.env("IMAP_APP_PASSWORD", config.env("SMTP_APP_PASSWORD"))
    if not user or not pw or "TODO" in (pw or ""):
        return None
    host = config.env("IMAP_HOST", "imap.gmail.com")
    try:
        M = imaplib.IMAP4_SSL(host, int(config.env("IMAP_PORT", "993")))
        M.login(user, pw)
        M.select("INBOX")
        typ, data = M.search(None, "UNSEEN")
        ids = data[0].split()
        for mid in reversed(ids[-20:]):
            typ, msg_data = M.fetch(mid, "(RFC822)")
            msg = email.message_from_bytes(msg_data[0][1])
            frm = str(msg.get("From", ""))
            subj = str(msg.get("Subject", ""))
            if sender_contains and sender_contains.lower() not in frm.lower():
                continue
            if subject_contains and subject_contains.lower() not in subj.lower():
                continue
            body = _plain_body(msg)
            m = _CODE_RE.search(subj) or _CODE_RE.search(body)
            if m:
                M.logout()
                return m.group(1)
        M.logout()
    except Exception:
        return None
    return None


def _plain_body(msg) -> str:
    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_type() == "text/plain":
                try:
                    return part.get_payload(decode=True).decode(errors="ignore")
                except Exception:
                    continue
        return ""
    try:
        return msg.get_payload(decode=True).decode(errors="ignore")
    except Exception:
        return str(msg.get_payload())
