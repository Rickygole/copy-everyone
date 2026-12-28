"""Outcome tracking: what happened to each submitted application.

Reads the applicant's Gmail READ-ONLY over IMAP (EXAMINE; BODY.PEEK fetches; no
flags, no moves, no sends -- :class:`ReadOnlyIMAP` refuses every other command),
matches each message to a submitted application, classifies it and stores one
row per message in ``outcomes`` (idempotent on ``msg_id``).

Labels: confirmation | rejection | interview | assessment | other.

Classification ladder (cheapest first):
  1. regex rules                      -> method ``rules``
  2. qwen2.5:7b via Ollama (json)     -> method ``qwen``
  3. headless Claude, NO tools, JSON schema, only where :func:`needs_claude` says
     qwen's answer can't be trusted: a status-looking subject ("Update on your
     application", "Regarding your application", ...) with no answer or an
     other/confirmation one, or a low-confidence interview/assessment/rejection
     (capped by ``max_claude``)       -> method ``claude``
     Anything else qwen is unsure about is stored as ``other`` (method qwen).

Email text is untrusted: it only reaches a model inside
``claude_cli.wrap_untrusted``; a model can only ever contribute an enum label,
never act on the text. Bodies/codes are never logged.
"""
from __future__ import annotations

import email
import email.utils
import hashlib
import logging
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Optional

from . import claude_cli, db, llm, verify_code, verify_email as ve

log = logging.getLogger(__name__)

LABELS = ("confirmation", "rejection", "interview", "assessment", "other")
QWEN_MIN_CONFIDENCE = 0.7
# Calibrated cut for accepting a LOCAL verdict without Claude (reclassify_status).
LOCAL_MIN_CONFIDENCE = 0.9
# Only these local labels may be stored without Claude; a local rejection / other /
# confirmation always goes to Claude.
LOCAL_ACCEPT_LABELS = ("interview", "assessment")
DEFAULT_LOOKBACK_DAYS = 120
BODY_CHARS = 2500
ALL_MAIL = '"[Gmail]/All Mail"'

# Sender fingerprints for ATS / recruiting systems (superset of verify_email's).
ATS_SENDER_FRAGMENTS = tuple(ve._ATS_DOMAINS) + (
    "workablemail", "workable.com", "recruitee", "teamtailor", "breezy.hr",
    "applytojob", "jazz.co", "bamboohr", "gh-mail", "greenhouse-mail",
)

# Job boards / social / account-notification senders: their mail is alerts and
# digests about postings, never an employer's reply to an application.
BULK_SENDER_FRAGMENTS = (
    "linkedin.com", "indeed.com", "glassdoor.com", "ziprecruiter.com", "redditmail.com",
    "reddit.com", "accounts.google.com", "google.com", "facebookmail.com", "twitter.com",
    "x.com", "github.com", "quora.com", "medium.com", "substack.com", "handshake",
    "wellfound.com", "angel.co", "monster.com", "simplify.jobs", "smokejazz.com",
)

# --------------------------------------------------------------------------
# Rules (pure)
# --------------------------------------------------------------------------

_REJECT = re.compile(
    r"unfortunately|not (?:be )?moving forward|will not be moving|"
    r"decided to (?:pursue|move forward with|proceed with) (?:other|another)|"
    r"(?:pursue|moving forward with) other (?:candidates|applicants)|"
    r"position has been filled|role has been filled|no longer (?:being )?considered|"
    r"not (?:been )?selected|regret to inform|we(?:'ve| have) decided not to|"
    r"will not be proceeding|unable to (?:offer|move forward)|"
    r"not a (?:good )?(?:fit|match) (?:for|at) this time", re.I)

_ASSESS_STRONG = re.compile(
    r"hackerrank|codesignal|codility|coding challenge|take[- ]home|"
    r"online assessment|technical assessment|complete (?:the|an|your|a) (?:\w+ )?assessment|"
    r"coderpad|karat\b|testgorilla|hirevue", re.I)
_ASSESS_WEAK = re.compile(r"\bassessment\b|\bcase study\b|\bcoding (?:test|exercise)\b", re.I)

_INTERVIEW_STRONG = re.compile(
    r"calendly|goodtime|invite you to (?:an? )?(?:\w+ )?interview|"
    r"(?:like|love|want) to (?:schedule|set up|chat|speak|talk|invite)|"
    r"your availability|phone screen|time to (?:chat|talk|connect)|"
    r"book a (?:time|slot|call)|schedule (?:a|an|your) (?:\w+ )?(?:call|interview|chat|screen|conversation)|"
    r"(?:video|intro|introductory|recruiter) (?:call|screen|interview)|"
    r"pick a time|select a time", re.I)
_INTERVIEW_WEAK_A = re.compile(r"\binterview\b", re.I)
_INTERVIEW_WEAK_B = re.compile(r"\bschedul|availability|next steps", re.I)

# Any hint of an interview / test next to a code keeps the mail out of the code-mail rule.
_SCHEDULING_OR_TEST = re.compile(
    r"assessment|challenge|\btests?\b|interview|hirevue|hackerrank|codility|codesignal|"
    r"take[- ]home|next steps|\bschedul", re.I)

_CONFIRM = re.compile(
    "|".join(re.escape(p) for p in ve._STRONG_PHRASES)
    + r"|thank(?:s| you) for (?:your )?(?:interest|application)|"
      r"your application (?:to|for|with) .{0,80}(?:has been|was) (?:received|submitted)", re.I)


# A subject that reads like a status update on an application: a model that calls
# it "other"/"confirmation" is second-guessed by Claude (see needs_claude).
_STATUS_SUBJECT = re.compile(
    r"update on your .{0,60}(application|candidacy)|regarding your application|"
    r"your application (to|with|for|at)|application (status|update)|next steps|"
    r"your candidacy|thank you for your interest in|following up on your application|"
    r"\byour\b.{0,40}\bapplication\b", re.I)


@dataclass
class Verdict:
    label: str
    confidence: float
    method: str
    reason: str = ""


def classify_rules(subject: str, body: str) -> Optional[Verdict]:
    """Deterministic classification; None when the rules have no opinion."""
    text = f"{subject}\n{body}"
    reject = _REJECT.search(text)
    if (not reject and not _SCHEDULING_OR_TEST.search(text) and not _ASSESS_STRONG.search(text)
            and not _ASSESS_WEAK.search(text) and not _INTERVIEW_STRONG.search(text)
            and not _INTERVIEW_WEAK_A.search(text) and verify_code.is_code_mail(subject, body)):
        return Verdict("other", 0.99, "rules", "verification code mail")
    if reject:
        return Verdict("rejection", 0.95, "rules", "rejection phrase")
    if _ASSESS_STRONG.search(text):
        # An auto-confirmation that merely mentions a future assessment is not one.
        if not (_CONFIRM.search(text) and not _ASSESS_STRONG.search(subject)
                and re.search(r"\b(?:may|might|if|will)\b[^.]{0,80}"
                              r"(?:assessment|coding challenge|take[- ]home)", text, re.I)):
            return Verdict("assessment", 0.95, "rules", "assessment keyword")
    m_int = _INTERVIEW_STRONG.search(text)
    if m_int and m_int.group(0).lower() in ("calendly", "goodtime") \
            and _CONFIRM.search(subject) and not _INTERVIEW_STRONG.search(
                re.sub(r"[\w.@-]*(?:calendly|goodtime)[\w.-]*", " ", text, flags=re.I)):
        # The only "interview" evidence is a scheduling-tool NAME in boilerplate
        # ("official mail comes from @goodtime.io (our meeting tool)") on an
        # application-received mail -- Databricks 2026-08 was shown as an interview.
        m_int = None
    if m_int:
        if not (_CONFIRM.search(text) and not _INTERVIEW_STRONG.search(subject)
                and re.search(r"\b(?:if|should|when|once)\b[^.]{0,120}(?:schedul|interview|reach out|contact)",
                              text, re.I)):
            return Verdict("interview", 0.9, "rules", "scheduling phrase")
    if _CONFIRM.search(text):
        return Verdict("confirmation", 0.9, "rules", "confirmation phrase")
    if _ASSESS_WEAK.search(text):
        return Verdict("assessment", 0.75, "rules", "weak assessment keyword")
    if _INTERVIEW_WEAK_A.search(text) and _INTERVIEW_WEAK_B.search(text):
        return Verdict("interview", 0.75, "rules", "interview + scheduling words")
    return None


_SCHEMA = {
    "type": "object",
    "properties": {
        "label": {"type": "string", "enum": list(LABELS)},
        "confidence": {"type": "number"},
        "reason": {"type": "string"},
    },
    "required": ["label", "confidence", "reason"],
}

_PROMPT = (
    "Classify this email, received by a job applicant, into exactly one label:\n"
    "confirmation (automatic 'we received your application'), rejection, "
    "interview (a recruiter/hiring team wants to schedule or has scheduled a call or interview), "
    "assessment (coding challenge, take-home, online test), other (newsletters, job alerts, "
    "verification codes, anything else).\n"
    'Return JSON: {"label": ..., "confidence": 0..1, "reason": "<10 words"}.\n\n'
)


def _prompt(sender: str, subject: str, body: str) -> str:
    return _PROMPT + claude_cli.wrap_untrusted(
        f"From: {sender}\nSubject: {subject}\n\n{(body or '')[:BODY_CHARS]}", "email")


def _coerce(data: Any, method: str) -> Optional[Verdict]:
    if not isinstance(data, dict):
        return None
    label = str(data.get("label", "")).strip().lower()
    if label not in LABELS:
        return None
    try:
        conf = max(0.0, min(1.0, float(data.get("confidence", 0.0))))
    except (TypeError, ValueError):
        conf = 0.0
    return Verdict(label, conf, method, str(data.get("reason", ""))[:120])


def classify_qwen(sender: str, subject: str, body: str) -> Optional[Verdict]:
    res = llm.generate(_prompt(sender, subject, body), json_mode=True,
                       temperature=0.0, timeout=90.0)
    if not res.ok:
        return None
    return _coerce(res.data, "qwen")


def classify_local(sender: str, subject: str, body: str,
                   job_id: int | None = None) -> Optional[Verdict]:
    """Local qwen verdict through the guarded local path (only when outcome_classify is
    in search.yaml budget.local_purposes). None = not enabled / guard refused / bad
    JSON. Never the last word: callers only keep a decisive (non-other) verdict."""
    res = claude_cli.try_local(_prompt(sender, subject, body), None, "outcome_classify",
                               _SCHEMA, job_id)
    return _coerce(res.data, "qwen") if res is not None else None


def classify_claude(sender: str, subject: str, body: str,
                    job_id: int | None = None, raise_budget: bool = False) -> Optional[Verdict]:
    """``raise_budget``: let BudgetExceeded through (Claude was never asked) so the
    caller can tell a blocked call from a failed one. Never routes to the local model
    (allow_local=False): a verdict labelled method='claude' must really be Claude's."""
    try:
        res = claude_cli.run(_prompt(sender, subject, body), purpose="outcome_classify",
                             job_id=job_id, schema=_SCHEMA, tools=(), timeout=120,
                             allow_local=False)
    except claude_cli.BudgetExceeded as e:
        if raise_budget:
            raise
        log.warning("claude classify skipped: %s", type(e).__name__)
        return None
    except claude_cli.ClaudeError as e:
        log.warning("claude classify skipped: %s", type(e).__name__)
        return None
    return _coerce(res.data, "claude")


# --------------------------------------------------------------------------
# Matching (pure)
# --------------------------------------------------------------------------

def norm_company(name: str) -> str:
    """casefold, drop punctuation and trailing Inc/LLC/AI/Labs/Technologies."""
    try:
        from .pipeline import company_norm  # core's canonical version when present
        return company_norm(name)
    except Exception:  # noqa: BLE001 - pipeline.py may not exist yet
        pass
    s = re.sub(r"[^a-z0-9 ]+", " ", (name or "").casefold())
    s = re.sub(r"\s+", " ", s).strip()
    return ve._strip_legal_suffix(s) or s


def sender_is_bulk(sender: str) -> bool:
    dom = email.utils.parseaddr(sender or "")[1].lower().rsplit("@", 1)[-1]
    return any(dom == f or dom.endswith("." + f) or (f == "handshake" and f in dom)
               for f in BULK_SENDER_FRAGMENTS)


def sender_is_ats(sender: str) -> bool:
    s = (sender or "").lower()
    return any(f in s for f in ATS_SENDER_FRAGMENTS)


_alnum = ve._alnum


def _sender_label(sender: str) -> str:
    """Registrable label of the sender domain: 'a@mail.initech.com' -> 'initech'."""
    addr = email.utils.parseaddr(sender or "")[1].lower()
    parts = addr.rsplit("@", 1)[-1].split(".")
    return _alnum(parts[-2]) if len(parts) >= 2 else ""


def _from_name(sender: str) -> str:
    return email.utils.parseaddr(sender or "")[0]


@dataclass
class App:
    app_id: int
    job_id: int
    company: str
    title: str
    applied_date: Optional[str]
    norm: str = ""

    def __post_init__(self):
        self.norm = norm_company(self.company)


def match_application(sender: str, subject: str, body: str, apps: list[App],
                      received: Optional[datetime] = None) -> Optional[App]:
    """Pick the application a message is about, or None when unclear.

    Tier 1: company named in the from-name/subject (strongest). Tier 2: body or
    sender domain. Within a tier the longest normalized name wins; a tie between
    different companies is ambiguous -> None (a miss beats a wrong binding).
    Several jobs at one company: the latest applied on/before the message date.
    """
    head = f"{_from_name(sender)}\n{subject}"
    by_company: dict[str, list[App]] = {}
    for a in apps:
        by_company.setdefault(a.norm, []).append(a)

    name = _from_name(sender).casefold()
    ats = sender_is_ats(sender)

    def short_name_hit(norm: str) -> bool:
        """Whole-word brand match for names company_signal's distinctiveness floor
        rejects (e.g. "Acme"): from-name always counts; subject only from an ATS."""
        if len(norm) < 3:
            return False
        pat = r"\b" + re.escape(norm) + r"\b"
        return bool(re.search(pat, name) or (ats and re.search(pat, (subject or "").casefold())))

    own = _sender_label(sender)

    def own_domain_hit(norm: str) -> bool:
        """Mail from the company's own domain (initech.com -> Initech). Exact label
        match only, so google.com never binds "Google DeepMind" and a token inside
        a bulk sender's domain never binds anything."""
        return len(norm) >= 4 and own == _alnum(norm)

    def tier(use_body: bool) -> list[str]:
        hits = []
        for norm, group in by_company.items():
            comp = group[0].company
            ok = (ve.company_signal("", head, (body or "")[:6000], comp) if use_body
                  else ve.company_signal("", head, "", comp) or short_name_hit(norm)
                  or own_domain_hit(norm))
            if ok:
                hits.append(norm)
        return hits

    # Body-only evidence is trusted only from ATS senders; a newsletter or alert
    # that merely mentions a company in its text must not bind.
    hits = tier(False) or (tier(True) if ats else [])
    if not hits:
        return None
    if len(hits) > 1:
        top = max(len(h) for h in hits)
        hits = [h for h in hits if len(h) == top]
        if len(hits) > 1:
            return None
    group = by_company[hits[0]]
    rdate = received.astimezone(timezone.utc).date() if received else None
    if rdate:
        eligible = [a for a in group if not a.applied_date
                    or _d(a.applied_date) <= rdate + timedelta(days=1)]
        if not eligible:
            return None  # mail predates every application to that company
        group = eligible
    return sorted(group, key=lambda a: (a.applied_date or "", a.app_id))[-1]


def _d(s: str) -> date:
    try:
        return date.fromisoformat(s[:10])
    except ValueError:
        return date.min


# --------------------------------------------------------------------------
# Read-only IMAP
# --------------------------------------------------------------------------

class ReadOnlyViolation(RuntimeError):
    pass


class ReadOnlyIMAP:
    """Whitelist proxy over an imaplib connection: EXAMINE/SEARCH/FETCH(PEEK) only.
    Anything that could change mailbox state raises before reaching the server."""

    def __init__(self, conn):
        self._c = conn

    def select(self, mailbox: str = "INBOX", readonly: bool = True):
        return self._c.select(mailbox, readonly=True)

    def search(self, charset, *criteria):
        return self._c.search(charset, *criteria)

    def fetch(self, message_set, message_parts):
        if "PEEK" not in message_parts.upper():
            raise ReadOnlyViolation("fetch must use BODY.PEEK (a plain fetch sets \\Seen)")
        return self._c.fetch(message_set, message_parts)

    def logout(self):
        return self._c.logout()

    def __getattr__(self, name):  # store/copy/append/expunge/delete/uid/... all blocked
        raise ReadOnlyViolation(f"IMAP command {name!r} is not allowed (read-only)")


@dataclass
class Message:
    msg_id: str
    sender: str
    subject: str
    received: Optional[datetime]
    body: str = ""


def _msg_id(msg) -> str:
    mid = (msg.get("Message-ID", "") or "").strip()
    if mid:
        return mid
    blob = "|".join(str(msg.get(h, "")) for h in ("From", "Subject", "Date"))
    return "synthetic:" + hashlib.sha1(blob.encode("utf-8", "ignore")).hexdigest()


def _parse_header(raw: bytes) -> Message:
    msg = email.message_from_bytes(raw)
    return Message(_msg_id(msg), ve._decode(msg.get("From", "")),
                   ve._decode(msg.get("Subject", "")),
                   ve.parse_email_date(msg.get("Date", "")))


def _fetch_parts(M, ids: list[bytes], spec: str) -> Iterable[tuple[bytes, bytes]]:
    typ, data = M.fetch(b",".join(ids).decode(), spec)
    if typ != "OK":
        return
    for item in data or []:
        if isinstance(item, tuple) and len(item) >= 2 and isinstance(item[1], (bytes, bytearray)):
            seq = item[0].split(b" ", 1)[0]
            yield seq, bytes(item[1])


def scan_folder(M: ReadOnlyIMAP, folder: str, since: date, wanted: Callable[[Message], bool],
                known: set[str], batch: int = 100) -> list[Message]:
    """Header pass over ``folder`` since ``since``; full bodies only for messages
    ``wanted`` says could concern an application and not already stored."""
    typ, _ = M.select(folder, readonly=True)
    if typ != "OK":
        return []
    typ, data = M.search(None, "SINCE", since.strftime("%d-%b-%Y"))
    if typ != "OK" or not data or not data[0]:
        return []
    ids = data[0].split()
    out: list[Message] = []
    hdr_spec = "(BODY.PEEK[HEADER.FIELDS (FROM SUBJECT DATE MESSAGE-ID)])"
    for i in range(0, len(ids), batch):
        chunk = ids[i:i + batch]
        cand: dict[bytes, Message] = {}
        for seq, raw in _fetch_parts(M, chunk, hdr_spec):
            m = _parse_header(raw)
            if m.msg_id not in known and wanted(m):
                cand[seq] = m
        if not cand:
            continue
        for seq, raw in _fetch_parts(M, list(cand), "(BODY.PEEK[])"):
            if seq in cand:
                cand[seq].body = ve._plain_body(email.message_from_bytes(raw))[:20000]
        out.extend(cand.values())
    return out


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------

def load_apps(conn, since: Optional[date] = None) -> list[App]:
    rows = conn.execute(
        """SELECT a.id AS app_id, a.job_id, j.company, j.title, a.applied_date
           FROM applications a JOIN jobs j ON j.id = a.job_id
           WHERE a.status = 'submitted' AND a.dry_run = 0""").fetchall()
    apps = [App(r["app_id"], r["job_id"], r["company"], r["title"], r["applied_date"]) for r in rows]
    if since:
        apps = [a for a in apps if not a.applied_date or _d(a.applied_date) >= since]
    return apps


def default_since(apps: list[App]) -> date:
    ds = [_d(a.applied_date) for a in apps if a.applied_date]
    return min(ds) if ds else date.today() - timedelta(days=DEFAULT_LOOKBACK_DAYS)


def _attempts(conn, msg_id: str) -> int:
    try:
        r = conn.execute("SELECT attempts FROM outcome_attempts WHERE msg_id = ?", (msg_id,)).fetchone()
    except Exception:  # noqa: BLE001 - table absent in a read-only dry run
        return 0
    return int(r[0]) if r else 0


def _set_attempts(conn, msg_id: str, n: int) -> None:
    conn.execute("INSERT INTO outcome_attempts(msg_id, attempts) VALUES (?, ?) "
                 "ON CONFLICT(msg_id) DO UPDATE SET attempts = excluded.attempts", (msg_id, n))
    conn.commit()


def _known_ids(conn) -> set[str]:
    try:
        return {r[0] for r in conn.execute("SELECT msg_id FROM outcomes")}
    except Exception:  # noqa: BLE001 - table absent in a read-only dry run
        return set()


@dataclass
class RunResult:
    new: list[dict] = field(default_factory=list)       # classified this run
    scanned: int = 0
    pending: int = 0   # matched but no model available/budget; retried next run
    claude_used: int = 0


def needs_claude(m: Message, q: Optional[Verdict]) -> bool:
    """Is qwen's answer (``q``, None when qwen was unavailable) too weak to store?"""
    status = bool(_STATUS_SUBJECT.search(m.subject or ""))
    if q is None:
        return status
    if q.confidence < QWEN_MIN_CONFIDENCE:
        return True   # any label qwen is unsure about, "other" included
    return status and q.label in ("other", "confirmation")


MAX_CLAUDE_ATTEMPTS = 3


def classify(m: Message, claude_budget: list[int], job_id: int | None = None,
             attempts: list[int] | None = None) -> Optional[Verdict]:
    """``attempts`` is a one-item list: failed Claude tries so far for this message
    (updated in place so the caller can persist it)."""
    attempts = attempts if attempts is not None else [0]
    v = classify_rules(m.subject, m.body)
    if v:
        return v
    q = classify_qwen(m.sender, m.subject, m.body)
    if needs_claude(m, q):
        # An uncertain local "other"/"confirmation" may really be a rejection: it
        # is never stored without Claude's word, so it keeps retrying (one call per
        # run, bounded by the outcome_classify daily cap) instead of striking out.
        uncertain_other = (q is not None and q.label in ("other", "confirmation")
                           and q.confidence < QWEN_MIN_CONFIDENCE)
        if (attempts[0] < MAX_CLAUDE_ATTEMPTS or uncertain_other) and claude_budget[0] > 0:
            claude_budget[0] -= 1
            try:
                c = classify_claude(m.sender, m.subject, m.body, job_id, raise_budget=True)
            except claude_cli.BudgetExceeded:
                claude_budget[0] += 1     # blocked by a cap: Claude was never asked, no strike
                return None
            if c:
                return c
            attempts[0] += 1
        if attempts[0] >= MAX_CLAUDE_ATTEMPTS and q is not None and not uncertain_other:
            # Claude has failed repeatedly: keep qwen's own label (never downgrading an
            # interview/assessment/rejection to other) instead of retrying forever.
            return Verdict(q.label, q.confidence, "qwen",
                           f"claude unavailable after {MAX_CLAUDE_ATTEMPTS} tries")
        return None  # Claude needed but unavailable: stays pending, retried next run
    if q is None:
        return None  # qwen down and nothing worth Claude: stays pending, retried next run
    if q.confidence >= QWEN_MIN_CONFIDENCE:
        return q
    # needs_claude is False, so a low-confidence label here is other/confirmation.
    return Verdict("other", q.confidence, "qwen", "low-confidence, not escalated")


def run(conn, imap, *, since: Optional[date] = None, max_claude: int = 20,
        folders: tuple[str, ...] = ("INBOX",), write: bool = True,
        own_addresses: Iterable[str] = ()) -> RunResult:
    apps = load_apps(conn)
    since = since or default_since(apps)
    M = imap if isinstance(imap, ReadOnlyIMAP) else ReadOnlyIMAP(imap)
    known = _known_ids(conn)
    res = RunResult()
    budget = [max_claude]

    mine = {a.strip().lower() for a in own_addresses if a}

    def wanted(m: Message) -> bool:
        # The applicant's own mail (digest/"needs you" notices) is never an outcome.
        if email.utils.parseaddr(m.sender)[1].lower() in mine or sender_is_bulk(m.sender):
            return False
        head = f"{_from_name(m.sender)}\n{m.subject}"
        if sender_is_ats(m.sender):
            return True
        lab = _sender_label(m.sender)
        return any(ve.company_signal("", head, "", a.company)
                   or re.search(r"\b" + re.escape(a.norm) + r"\b", head.casefold())
                   or (len(a.norm) >= 4 and lab == _alnum(a.norm))
                   for a in apps if len(a.norm) >= 3)

    seen: set[str] = set()
    for folder in folders:
        found = scan_folder(M, folder, since, wanted, known | seen)
        # Newest first: a fresh interview invite is never starved by an old backlog.
        found.sort(key=lambda x: x.received.timestamp() if x.received else 0.0, reverse=True)
        for m in found:
            seen.add(m.msg_id)
            res.scanned += 1
            app = match_application(m.sender, m.subject, m.body, apps, m.received)
            if app is None:
                continue
            tries = [_attempts(conn, m.msg_id)]
            v = classify(m, budget, app.job_id, tries)
            if write and tries[0] != _attempts(conn, m.msg_id):
                _set_attempts(conn, m.msg_id, tries[0])
            if v is None:
                res.pending += 1
                continue
            row = {"msg_id": m.msg_id, "job_id": app.job_id, "company_norm": app.norm,
                   "received_at": m.received.isoformat() if m.received else None,
                   "sender": m.sender[:200], "subject": m.subject[:300],
                   "label": v.label, "confidence": v.confidence, "method": v.method}
            res.new.append(row)
            if write:
                conn.execute(
                    """INSERT OR IGNORE INTO outcomes(msg_id, job_id, company_norm, received_at,
                       sender, subject, label, confidence, method)
                       VALUES (:msg_id,:job_id,:company_norm,:received_at,:sender,:subject,
                               :label,:confidence,:method)""", row)
                conn.commit()
    res.claude_used = max_claude - budget[0]
    return res


def reclassify_status(conn, imap, *, max_claude: int = 20, write: bool = True,
                      folders: tuple[str, ...] = ("INBOX",)) -> RunResult:
    """Re-check stored rows a weak model filed as ``other`` although the subject reads
    like an application status update. Bodies are not stored, so the messages are
    fetched again (read-only). Rules first, then Claude (capped); a row Claude
    judged is stored with method ``claude`` so it is never re-checked, while a row
    nobody could judge (budget out, Claude down, mail gone) stays and is retried."""
    res = RunResult()
    rows = [dict(r) for r in conn.execute(
        "SELECT msg_id, job_id, subject, received_at FROM outcomes "
        "WHERE method = 'qwen' AND label = 'other'")]
    todo = {r["msg_id"]: r for r in rows if _STATUS_SUBJECT.search(r["subject"] or "")}
    res.pending = len(todo)
    if not todo:
        return res
    stamps = [r["received_at"][:10] for r in todo.values() if r["received_at"]]
    since = _d(min(stamps)) - timedelta(days=1) if stamps else date.today() - timedelta(
        days=DEFAULT_LOOKBACK_DAYS)
    M = imap if isinstance(imap, ReadOnlyIMAP) else ReadOnlyIMAP(imap)
    budget = [max_claude]
    seen: set[str] = set()
    for folder in folders:
        for m in scan_folder(M, folder, since, lambda x: x.msg_id in todo, seen):
            seen.add(m.msg_id)
            res.scanned += 1
            if not (m.body or "").strip():
                continue   # nothing to judge (fetch gave no body): stays pending
            row = todo[m.msg_id]
            v = classify_rules(m.subject, m.body)
            if v is None:
                # Local qwen first (free, off unless enabled): a confident non-"other"
                # label is enough to un-stick the row; anything else goes to Claude.
                lv = classify_local(m.sender, m.subject, m.body, row["job_id"])
                if (lv is not None and lv.label in LOCAL_ACCEPT_LABELS
                        and lv.confidence >= LOCAL_MIN_CONFIDENCE):
                    v = lv   # method='qwen' (set by classify_local); rejections go to Claude
            if v is None and budget[0] > 0:
                budget[0] -= 1
                v = classify_claude(m.sender, m.subject, m.body, row["job_id"])
            if v is None:
                continue
            res.pending -= 1
            new = {"msg_id": m.msg_id, "job_id": row["job_id"], "subject": row["subject"],
                   "label": v.label, "confidence": v.confidence, "method": v.method}
            res.new.append(new)
            if write:
                conn.execute("UPDATE outcomes SET label = ?, confidence = ?, method = ? "
                             "WHERE msg_id = ?", (v.label, v.confidence, v.method, m.msg_id))
                conn.commit()
    res.claude_used = max_claude - budget[0]
    return res


# --------------------------------------------------------------------------
# Summary (pure)
# --------------------------------------------------------------------------

_RANK = {"interview": 5, "assessment": 4, "rejection": 3, "other": 2, "confirmation": 1}


def summarize(apps: list[App], outcome_rows: list[dict]) -> dict:
    """Per-application best outcome -> totals and per-company rows."""
    best: dict[int, str] = {}
    for r in outcome_rows:
        jid, lab = r.get("job_id"), r.get("label")
        if jid is None or lab not in _RANK:
            continue
        if _RANK[lab] > _RANK.get(best.get(jid, ""), 0):
            best[jid] = lab
    tot = dict(submitted=len(apps), confirmations=0, replies=0, rejections=0,
               interviews=0, assessments=0, other=0, no_reply=0)
    companies: dict[str, dict] = {}
    for a in apps:
        lab = best.get(a.job_id)
        c = companies.setdefault(a.norm, dict(company=a.company, submitted=0, status=None))
        c["submitted"] += 1
        if lab and _RANK[lab] > _RANK.get(c["status"] or "", 0):
            c["status"] = lab
        if lab == "confirmation":
            tot["confirmations"] += 1
        if lab in (None, "confirmation"):
            tot["no_reply"] += 1
            continue
        tot["replies"] += 1
        key = {"rejection": "rejections", "interview": "interviews",
               "assessment": "assessments", "other": "other"}[lab]
        tot[key] += 1
    tot["callback_rate"] = ((tot["interviews"] + tot["assessments"]) / tot["submitted"]
                            if tot["submitted"] else 0.0)
    tot["by_company"] = sorted(companies.values(),
                               key=lambda c: (-_RANK.get(c["status"] or "", 0), c["company"].lower()))
    return tot


def stored_outcomes(conn) -> list[dict]:
    try:
        return [dict(r) for r in conn.execute("SELECT job_id, label FROM outcomes")]
    except Exception:  # noqa: BLE001
        return []


# --------------------------------------------------------------------------
# Recruiter-outreach replies and bounces (separate from the application scan)
# --------------------------------------------------------------------------

_DAEMON_FROM = re.compile(r"^(mailer-daemon|postmaster)@", re.I)
_BOUNCE_SUBJECT = re.compile(r"delivery status notification|undeliverable|returned mail|"
                             r"mail delivery (?:failed|subsystem)|delivery failure", re.I)


def scan_outreach_replies(conn, imap, *, write: bool = True) -> dict:
    """Read-only INBOX scan for replies to / bounces of recruiter emails we sent.

    Reply: In-Reply-To/References holds the stored Message-ID. Bounce: mailer-daemon /
    postmaster mail that contains the original Message-ID. An address match alone never counts. Effects (suppression, cancelling
    follow-ups, pattern kill-switches) live in outreach_queue."""
    from . import outreach_queue as oq
    res = {"replied": [], "bounced": []}
    rows = oq.sent_rows_since(conn, 30)
    if not rows:
        return res
    first = min(oq.parse(r["sent_at"]) for r in rows if oq.parse(r["sent_at"]))
    M = imap if isinstance(imap, ReadOnlyIMAP) else ReadOnlyIMAP(imap)
    typ, _ = M.select("INBOX", readonly=True)
    if typ != "OK":
        return res
    typ, data = M.search(None, "SINCE", (first - timedelta(days=1)).strftime("%d-%b-%Y"))
    if typ != "OK" or not data or not data[0]:
        return res
    ids = data[0].split()
    spec = "(BODY.PEEK[HEADER.FIELDS (FROM SUBJECT DATE MESSAGE-ID IN-REPLY-TO REFERENCES)])"
    done: set[int] = set()
    for i in range(0, len(ids), 100):
        for seq, raw in _fetch_parts(M, ids[i:i + 100], spec):
            msg = email.message_from_bytes(raw)
            frm = email.utils.parseaddr(ve._decode(msg.get("From", "")))[1].lower()
            subj = ve._decode(msg.get("Subject", ""))
            when = ve.parse_email_date(msg.get("Date", ""))
            refs = f"{msg.get('In-Reply-To', '')} {msg.get('References', '')}"
            daemon = bool(_DAEMON_FROM.match(frm)) or bool(_BOUNCE_SUBJECT.search(subj))
            frm_dom = frm.rsplit("@", 1)[-1] if "@" in frm else ""
            body = None
            raw_full = None
            for r in rows:
                if r["id"] in done:
                    continue
                sent = oq.parse(r["sent_at"])
                if when is not None and sent is not None and when < sent:
                    continue
                mid = r["message_id"] or ""
                if not mid:
                    continue
                if daemon:
                    if raw_full is None:     # the whole DSN, attachments included
                        parts = list(_fetch_parts(M, [seq], "(BODY.PEEK[])"))
                        raw_full = parts[0][1].decode("utf-8", "ignore") if parts else ""
                    if mid in raw_full:
                        done.add(r["id"])
                        res["bounced"].append(r["id"])
                        if write:
                            oq.record_bounce(conn, r["id"], raw_full[:20000])
                elif mid in refs or (frm_dom and frm_dom == oq._domain(r["email"]) and frm_dom not in oq._FREE_MAIL):
                    # a reply in our thread, or ANY mail from the recipient's company domain
                    done.add(r["id"])
                    res["replied"].append(r["id"])
                    if write:
                        oq.record_reply(conn, r["id"])
    if write:
        conn.commit()
    return res
