"""Read-only Gmail "prior applications index".

``outcomes.run`` only keeps mail it can match to an application already in the
DB, so applications made outside the system are invisible to the duplicate
guard. This scans for application-CONFIRMATION mail from any sender (rules only,
no LLM) and stores each as an ``outcomes`` row (label 'confirmation', job_id
NULL, method 'prior_index'); ``pipeline.applied_company_jobs`` then counts it.
"""
from __future__ import annotations

import email.utils
import re
from datetime import date
from typing import Iterable, Optional

from . import outcomes as oc
from .pipeline import company_norm

DEFAULT_SINCE = date(2026, 1, 1)
METHOD = "prior_index"

_SKIP = re.compile(r"security code|verification code|verify your|one[- ]time|"
                   r"passcode|confirm your email|reset your password", re.I)
# status updates / rejections / reminders are not confirmations
_NOT_CONFIRM = re.compile(
    r"unfortunately|update on|status|interview|next steps|assessment|invit|reminder|"
    r"incomplete|finish your|complete your|not moving|decision|offer\b|job alert|"
    r"still time|deadline|submit your application|starting your|beginning your|initiated|"
    r"important information|application update|"
    r"jobs? (?:for you|you may)|recommended", re.I)

_CONFIRM_SUBJ = re.compile(
    r"thank(?:s| you) for (?:your )?appl(?:ying|ication)|"
    r"(?:we(?:'ve| have)?|has been) received your application|application (?:has been )?received|"
    r"received your application|your application (?:to|for|with|at) |"
    r"your application was (?:sent|submitted|received)|application (?:submitted|confirmation)|"
    r"thanks for (?:your )?appl(?:ying|ication)|thank you for your interest in", re.I)
_SENT = re.compile(r"application (?:was )?sent to ", re.I)
_ATS_APPLY = re.compile(r"\bappl(?:y|ied|ying|ication)\b", re.I)

# order matters: first match wins; group 1 is the raw company text
_CO_PATTERNS = tuple(re.compile(p, re.I) for p in (
    r"\b(?:position|role|job) at (.+)",
    r"application was sent to (.+)",
    r"thank(?:s| you) for appl(?:ying|ication)\s+(?:to|at|with)\s+(.+)",
    r"thank(?:s| you) for your application\s+(?:to|at|with|for)\s+(.+)",
    r"thank(?:s| you) for your interest in (?:joining |career opportunities at )?(.+)",
    r"your application (?:to|for|with|at) (.+)",
    r"application (?:has been )?(?:received|submitted)\s*(?:at|by|for|-|:)\s*(.+)",
    r"received your application (?:to|for|at|with)\s+(.+)",
    r"\b(?:at|with) ([A-Z][^,;|]+)$",
))
_LEAD = re.compile(r"^(?:the|our|a|an)\s+", re.I)
_CUT = re.compile(r"\s+[-\u2013\u2014|]\s+.*$|\s+(?:for|as|has|was|is)\s+.*$|[!.:|(\u2013\u2014,].*$", re.I)
# "Acme Recruiting Team", "Acme Careers", "Acme via Greenhouse"
_NAME_JUNK = re.compile(
    r"\s+via\s+.*$|\b(?:recruiting|recruitment|hiring|talent(?: acquisition)?|careers?|jobs|"
    r"people|hr|human resources|team|no-?reply|notifications?|applications?)\b", re.I)
_ATS_NAMES = ("greenhouse", "lever", "ashby", "workable", "smartrecruiters", "workday",
              "myworkday", "icims", "jobvite", "recruitee", "bamboohr", "teamtailor",
              "linkedin", "indeed", "gmail", "google")


_ROLE_WORDS = re.compile(r"\b(?:position|role|intern|internship|engineer|scientist|analyst|job #)\b", re.I)


def _clean_company(raw: str) -> str:
    s = (raw or "").strip().strip("\"'")
    s = _CUT.sub("", s).strip(" .!,-–—:'\"")
    s = _LEAD.sub("", s).strip()
    return s


def _name_from_sender(sender: str) -> str:
    name, addr = email.utils.parseaddr(sender or "")
    cand = _NAME_JUNK.sub(" ", name or "")
    cand = re.sub(r"\s+", " ", cand).strip(" -,|")
    if cand and not any(a in cand.lower().replace(" ", "") for a in _ATS_NAMES):
        return cand
    return ""


def is_confirmation(sender: str, subject: str) -> bool:
    subj = subject or ""
    if not subj or _SKIP.search(subj):
        return False
    if _SENT.search(subj):  # LinkedIn/Indeed: "Your application was sent to X"
        return True
    if oc.sender_is_bulk(sender):
        return False
    if _NOT_CONFIRM.search(subj) and not re.search(r"thank(?:s| you) for appl|received your application", subj, re.I):
        return False
    if _CONFIRM_SUBJ.search(subj):
        return True
    return oc.sender_is_ats(sender) and bool(_ATS_APPLY.search(subj))


def extract_company(sender: str, subject: str) -> str:
    """Display company name (un-normalized) or '' when none can be found."""
    subject = re.sub(r"\s+", " ", subject or "")
    for pat in _CO_PATTERNS:
        m = pat.search(subject)
        if m:
            c = _clean_company(m.group(1))
            if len(c) >= 2 and not _ROLE_WORDS.search(c):
                return c
    name = _name_from_sender(sender)
    if name:
        return name
    if not oc.sender_is_ats(sender) and not oc.sender_is_bulk(sender):
        lab = oc._sender_label(sender)
        if lab and lab not in _ATS_NAMES:
            return lab
    return ""


def scan(conn, imap, *, since: date = DEFAULT_SINCE, write: bool = True,
         folders: tuple[str, ...] = ("INBOX", oc.ALL_MAIL),
         own_addresses: Iterable[str] = ()) -> dict:
    """Index confirmation mail since ``since``. Returns counts and the rows found."""
    M = imap if isinstance(imap, oc.ReadOnlyIMAP) else oc.ReadOnlyIMAP(imap)
    known = oc._known_ids(conn)
    mine = {a.strip().lower() for a in own_addresses if a}
    found: dict[str, dict] = {}
    skipped_no_company = 0

    def wanted(m: oc.Message) -> bool:
        if email.utils.parseaddr(m.sender)[1].lower() in mine:
            return False
        return is_confirmation(m.sender, m.subject)

    seen: set[str] = set()
    for folder in folders:
        for m in oc.scan_folder(M, folder, since, wanted, known | seen):
            seen.add(m.msg_id)
            co = extract_company(m.sender, m.subject)
            cn = company_norm(co) if co else ""
            if not cn:
                skipped_no_company += 1
                continue
            found[m.msg_id] = {
                "msg_id": m.msg_id, "job_id": None, "company_norm": cn,
                "received_at": m.received.isoformat() if m.received else None,
                "sender": m.sender[:200],
                "subject": re.sub(r"\s+", " ", m.subject)[:300],
                "label": "confirmation", "confidence": 1.0, "method": METHOD,
                "company": co}
    rows = sorted(found.values(), key=lambda r: r["received_at"] or "", reverse=True)
    stored = 0
    if write:
        for r in rows:
            cur = conn.execute(
                """INSERT OR IGNORE INTO outcomes(msg_id, job_id, company_norm, received_at,
                   sender, subject, label, confidence, method)
                   VALUES (:msg_id,:job_id,:company_norm,:received_at,:sender,:subject,
                           :label,:confidence,:method)""", r)
            stored += cur.rowcount
        conn.commit()
    return {"found": len(rows), "stored": stored, "skipped_no_company": skipped_no_company,
            "companies": len({r["company_norm"] for r in rows}), "rows": rows}
