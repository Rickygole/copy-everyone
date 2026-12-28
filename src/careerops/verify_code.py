"""Email verification-code handling for apply runs.

Some application forms email a one-time verification / security code that must
be typed back into the page before the submission completes. `wait_for_code`
resolves that code from TWO sources on every poll, returning whichever appears
first:

  (a) a FILE HANDOFF -- a plain-text file a human operator can write the code
      into (the original attended-run behaviour), and
  (b) the applicant's personal Gmail INBOX via IMAP -- so an UNATTENDED run can
      auto-fetch the ATS security-code email with no human in the loop.

The IMAP path is *fresh-only*: it only accepts a code from an email received
at/after `since` (default: call time minus a small skew), so a stale code from
a previous submission is never returned. IMAP is graceful: missing creds or a
login failure fall back to file-only and never raise out of `wait_for_code`.

The pure detection / extraction helpers (`looks_like_code_field`,
`extract_code`, `_extract_email_code`) touch neither disk nor network and are
unit-tested directly; the IMAP layer is injectable (`connect_fn`) so tests run
instantly and offline.
"""

from __future__ import annotations

import email
import email.utils
import logging
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from . import verify_email

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Field detection
# --------------------------------------------------------------------------- #

# Phrases that, when found in a field's label/placeholder/name/aria-label,
# identify it as an email-verification-code input. Kept intentionally specific
# so generic "code" fields (zip code, area code, promo/coupon code, country
# code) do NOT match.
_CODE_LABEL_PATTERNS: list[str] = [
    r"verification\s*code",
    r"confirmation\s*code",
    r"one[\s-]*time\s*(?:code|pass\s*code|password|pin|passcode)?",
    r"\botp\b",
    r"security\s*code",
    r"code\s+we\s+sent",
    r"code\s+(?:we\s+)?sent\s+to",
    r"enter\s+the\s+code",
    r"\d\s*-?\s*digit\s*(?:code|pin)?",
    r"email(?:ed)?\s*(?:verification|confirmation)\s*code",
    r"pass\s*code",
]

_CODE_LABEL_RE = re.compile("|".join(f"(?:{p})" for p in _CODE_LABEL_PATTERNS),
                            re.IGNORECASE)

# Attribute keywords for building CSS selectors that target a code input.
_CODE_ATTR_KEYWORDS = [
    "verification", "confirmation", "one-time", "onetime", "otp",
    "security code", "passcode", "verify",
]

# Input types that could plausibly hold a typed-in code.
_CODE_INPUT_TYPES = {"text", "tel", "number", "", "search"}


def looks_like_code_field(label_or_attrs: str) -> bool:
    """True if the given label / attribute text names a verification-code input.

    Pure and unit-tested. Matches phrases like "verification code",
    "confirmation code", "one-time code", "OTP", "security code",
    "code we sent", "enter the code", "6-digit code"; rejects unrelated
    "code" fields (zip/area/promo/country code).
    """
    return bool(_CODE_LABEL_RE.search(label_or_attrs or ""))


def code_field_selectors() -> list[str]:
    """CSS selectors that (best-effort) target an email verification-code input.

    Covers the reliable `autocomplete="one-time-code"` hint plus attribute
    substring matches on name/id/placeholder/aria-label. Case-insensitive
    attribute matching (`i` flag) so varied ATS casing is caught.
    """
    selectors = ['input[autocomplete="one-time-code" i]',
                 'input[inputmode="numeric"][name*="code" i]']
    for kw in _CODE_ATTR_KEYWORDS:
        for attr in ("name", "id", "placeholder", "aria-label"):
            selectors.append(f'input[{attr}*="{kw}" i]')
    return selectors


def find_code_field(fields: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Return the first extracted form field that looks like a code input.

    `fields` are descriptors from `apply.base.extract_form_fields`. Only
    text-like single-line inputs are considered.
    """
    for f in fields:
        tag = (f.get("tag") or "").lower()
        typ = (f.get("type") or "").lower()
        if tag != "input" or typ not in _CODE_INPUT_TYPES:
            continue
        blob = " ".join(str(f.get(k) or "") for k in
                        ("label", "name", "id", "placeholder", "aria_label"))
        if looks_like_code_field(blob):
            return f
    return None


# --------------------------------------------------------------------------- #
# Code extraction
# --------------------------------------------------------------------------- #

_ALL_DIGITS_RE = re.compile(r"\b(\d{4,8})\b")
_ALNUM_WITH_DIGIT_RE = re.compile(r"\b([A-Za-z0-9]{4,8})\b")
_SINGLE_TOKEN_RE = re.compile(r"^[A-Za-z0-9]{4,8}$")


def extract_code(text: str | None) -> str | None:
    """Pull a plausible verification code out of raw operator-supplied text.

    Handles a bare code ("483920"), a pasted sentence ("Your code is 483920"),
    or an alphanumeric token ("A1B2C3"). Returns the code (stripped) or None.
    Strategy, most-specific first:
      1. a standalone run of 4-8 digits,
      2. a 4-8 char alphanumeric token that contains at least one digit,
      3. the whole input if it is a single 4-8 char alphanumeric token.
    """
    if not text:
        return None
    s = text.strip()
    if not s:
        return None

    m = _ALL_DIGITS_RE.search(s)
    if m:
        return m.group(1)

    for m in _ALNUM_WITH_DIGIT_RE.finditer(s):
        tok = m.group(1)
        if any(ch.isdigit() for ch in tok):
            return tok

    if _SINGLE_TOKEN_RE.match(s):
        return s
    return None


# --------------------------------------------------------------------------- #
# Email (IMAP) code extraction -- pure helpers
# --------------------------------------------------------------------------- #

# The exact Greenhouse security-code wording:
#   "Copy and paste this code into the security code field on your
#    application: 738291"
_EMAIL_CODE_PHRASE_RE = re.compile(
    r"security code field on your application:\s*([A-Za-z0-9]{6,12})",
    re.IGNORECASE,
)
# Generic "<...> code[: -] TOKEN" for other ATS wordings (lever/ashby/workday).
_GENERIC_CODE_PHRASE_RE = re.compile(
    r"(?:security|verification|one[\s-]*time|confirmation)\s*code\b"
    r"[^0-9A-Za-z]{0,40}?[:\-]?\s*([A-Za-z0-9]{6,12})",
    re.IGNORECASE,
)
# Last-ditch: a standalone 6-8 char token (must contain a digit).
_STANDALONE_TOKEN_RE = re.compile(r"\b([A-Za-z0-9]{6,8})\b")

# Subject/body phrases that mark a message as a security/verification-code mail.
_CODE_MAIL_PHRASES = (
    "security code",
    "verification code",
    "one-time code",
    "one time code",
    "confirmation code",
)

# ATS sender fingerprints reused from the confirmation matcher.
_ATS_DOMAINS = verify_email._ATS_DOMAINS


def is_code_mail(subject: str, body: str = "") -> bool:
    """True if a message is a security / verification-code mail by wording alone
    (subject names a code phrase, or the body has an explicit "<kind> code: TOKEN").
    No sender or company binding: callers use it only to *rule out* an outcome
    (a code mail is never a reply to an application), never to extract a code."""
    low = (subject or "").lower()
    # "confirmation code" is too generic to decide on the subject alone.
    if any(p in low for p in _CODE_MAIL_PHRASES if p != "confirmation code"):
        return True
    text = f"{subject}\n{(body or '')[:3000]}"
    return bool(_EMAIL_CODE_PHRASE_RE.search(text) or any(
        any(ch.isdigit() for ch in m.group(1)) for m in _GENERIC_CODE_PHRASE_RE.finditer(text)))


def _looks_like_code_mail(sender: str, subject: str, body: str, company: str = "") -> bool:
    """True if this message is plausibly an ATS security/verification-code mail
    for ``company``.

    ANTI-SPOOF BINDING: mirrors ``verify_email.is_confirmation_email`` -- a
    match requires a **company-name signal** (the job's company, via
    :func:`verify_email.company_signal`) AND at least one of an **ATS sender**
    domain OR recognisable code wording. Without the company requirement, ANY
    email that merely says "your verification code: 123456" would be accepted
    as this job's code, regardless of who sent it -- this is what stops that.
    A missing/blank ``company`` can never match (fails closed).
    """
    # ``company`` may carry aliases joined by "||" (DB name || the employer name
    # the apply page itself shows, e.g. "Toggleai||Reflexivity" -- 2026-12-19:
    # the code mail names the employer as the page does, not as the DB slug).
    names = [c.strip() for c in (company or "").split("||") if c.strip()]
    if not any(verify_email.company_signal(sender, subject, body, c) for c in names):
        return False
    s = (sender or "").lower()
    domain = s.split("@", 1)[-1] if "@" in s else s
    if any(d in domain for d in _ATS_DOMAINS):
        return True
    text = f"{subject}\n{body}".lower()
    return any(p in text for p in _CODE_MAIL_PHRASES)


def _extract_email_code(subject: str, body: str) -> str | None:
    """Pull a security code out of an ATS email's subject + body.

    Most specific first: the exact Greenhouse phrase, then a generic
    "<...> code: TOKEN" phrase, then -- only when the mail clearly *is* a
    code mail -- a standalone 6-8 char token that contains a digit.
    """
    text = f"{subject}\n{body}"
    m = _EMAIL_CODE_PHRASE_RE.search(text)
    if m:
        return m.group(1)
    # Generic phrasing: accept only a token that contains a digit, so a trailing
    # word ("code\nPlease ...") is not mistaken for the code.
    for m in _GENERIC_CODE_PHRASE_RE.finditer(text):
        tok = m.group(1)
        if any(ch.isdigit() for ch in tok):
            return tok
    lowered = text.lower()
    if any(p in lowered for p in _CODE_MAIL_PHRASES):
        for m in _STANDALONE_TOKEN_RE.finditer(text):
            tok = m.group(1)
            if any(ch.isdigit() for ch in tok):
                return tok
    return None


# --------------------------------------------------------------------------- #
# Email (IMAP) code fetch -- network, graceful
# --------------------------------------------------------------------------- #

# Single-criterion IMAP searches. A multi-word `SUBJECT "security code"` breaks
# many servers, so every criterion is a SINGLE token; subject/body are filtered
# in Python afterwards. FROM narrows to ATS senders; the SUBJECT single-words
# catch generic code mail from unknown senders.
_IMAP_FROM_DOMAINS = (
    "greenhouse-mail.io",
    "greenhouse.io",
    "lever.co",
    "ashbyhq.com",
    "myworkday",
    "workday",
)
_IMAP_SUBJECT_WORDS = ("security", "verification")

# Mailboxes swept for a code email, in priority order. INBOX first (the
# common case), then Gmail's Spam folder -- an ATS security-code mail can
# legitimately land there (a burst of near-identical "security code" emails
# from the same sender in a short window is exactly the kind of pattern a
# spam filter flags), and a code sitting unread in Spam while the pipeline
# only ever checked INBOX would look identical, from the outside, to the code
# never having arrived at all. NOT "[Gmail]/All Mail": that label does not
# include Spam/Trash, so it would add scan cost without covering the one
# folder INBOX doesn't already overlap with.
_IMAP_MAILBOXES = ("INBOX", "[Gmail]/Spam")


def _to_utc(dt: datetime) -> datetime:
    """Normalise a datetime to timezone-aware UTC (assume UTC if naive)."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _msg_datetime(msg) -> Optional[datetime]:
    """Parse an email's Date header into an aware UTC datetime, or None."""
    raw = msg.get("Date")
    if not raw:
        return None
    try:
        dt = email.utils.parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        return None
    if dt is None:
        return None
    try:
        return _to_utc(dt)
    except Exception:
        return None


def _msg_identity(msg) -> str:
    """A stable per-message identity for the cross-application dedup registry.

    Prefers the ``Message-ID`` header (globally unique, assigned by the
    sending MTA, stable across IMAP sessions/reconnects -- unlike an IMAP
    sequence number, which is only a position within the currently-selected
    mailbox and is not a durable identity to key a cross-call registry on).
    Falls back to a header tuple if a message is somehow missing one.
    """
    mid = msg.get("Message-ID")
    if mid:
        return mid.strip()
    return "|".join((msg.get("From", ""), msg.get("Subject", ""), msg.get("Date", "")))


def _evaluate_code_message(
    raw: bytes,
    since_dt: datetime,
    company: str = "",
    consumed: Optional[set[str]] = None,
) -> str | None:
    """Parse one RFC822 message; return its code iff FRESH, code-shaped,
    bound to ``company`` (see :func:`_looks_like_code_mail`), AND not already
    ``consumed`` by a prior application this run.

    ``consumed`` is the SAME-COMPANY cross-application guard: two code-
    requiring jobs at one company can each have their own code email sitting
    in the inbox at once (a same-ATS "security code" mail carries no per-job
    identifier -- see the module docstring's incident writeup), so freshness
    and company-binding alone cannot tell job A's code from job B's. Once a
    code email has been served to ANY application this run, its identity is
    recorded here and it is never served again, so a later job can never
    accidentally re-fetch an earlier job's already-used code.
    """
    try:
        msg = email.message_from_bytes(raw)
    except Exception:
        return None
    dt = _msg_datetime(msg)
    if dt is not None and dt < since_dt:
        return None  # stale -- received before `since`
    if consumed is not None and _msg_identity(msg) in consumed:
        return None  # already served to another application this run
    sender = verify_email._decode(msg.get("From", ""))
    subject = verify_email._decode(msg.get("Subject", ""))
    body = verify_email._plain_body(msg)
    if not _looks_like_code_mail(sender, subject, body, company):
        return None
    code = _extract_email_code(subject, body)
    if code and consumed is not None:
        consumed.add(_msg_identity(msg))
    return code


def _collect_candidate_ids(M, since_dt: datetime) -> list[bytes]:
    """Union of message ids from the single-criterion searches, de-duplicated
    and sorted OLDEST-FIRST by IMAP sequence number.

    Each individual criterion's SEARCH result is itself ascending, but the
    UNION across several criteria (FROM x several domains, SUBJECT x several
    words) interleaves them in whatever order the criteria happen to be
    iterated in, which is not necessarily a global sort. Since a HIGHER IMAP
    sequence number is always a message appended later in the mailbox (i.e.
    newer), sorting the merged, de-duplicated id list numerically makes
    ``_imap_sweep``'s "newest fresh match wins" choice (it walks this list
    reversed) correct across the merged criteria too, not just within a single
    one -- this matters most exactly when it is needed most: two code emails
    for the SAME company sitting in the inbox at once (see the module
    docstring's same-company incident), where picking the wrong (older,
    sibling) one is the whole bug.
    """
    # IMAP SINCE filters on each message's SERVER-LOCAL internal DATE (Gmail's is
    # US Pacific), but `since_dt` is UTC. During the hours when the UTC date is a
    # day AHEAD of the server's date (US afternoons/evenings), a UTC-derived SINCE
    # would ask for "today" and EXCLUDE a code email Gmail just filed under
    # "yesterday" -- returning 0 candidates while the code sits in the INBOX. That
    # is the real, intermittent (time-of-day-dependent) bug behind the "code never
    # fetched" timeouts (it looked like Gmail throttling; it was not). Back the
    # coarse pre-filter off by a full day so it can never wrongly drop a fresh
    # email across a date boundary or timezone; the EXACT per-second freshness is
    # still enforced message-by-message by _evaluate_code_message below.
    since_str = (since_dt - timedelta(days=1)).strftime("%d-%b-%Y")
    seen: set[bytes] = set()
    ordered: list[bytes] = []
    criteria: list[tuple[str, str]] = [("FROM", d) for d in _IMAP_FROM_DOMAINS]
    criteria += [("SUBJECT", w) for w in _IMAP_SUBJECT_WORDS]
    for key, value in criteria:
        try:
            typ, data = M.search(None, key, value, "SINCE", since_str)
        except Exception:
            continue
        if typ != "OK" or not data or not data[0]:
            continue
        for mid in data[0].split():
            if mid not in seen:
                seen.add(mid)
                ordered.append(mid)
    # Sort numerically (IMAP sequence numbers are decimal), not lexically
    # (b"10" < b"9" as bytes) and not "first-seen-across-criteria" order (see
    # docstring) -- so callers walking this reversed get a true newest-first
    # traversal even when the union came from several search criteria.
    try:
        ordered.sort(key=int)
    except (TypeError, ValueError):
        pass  # malformed id from a non-conformant server; leave as collected
    return ordered


def _consume(M, mid: bytes) -> None:
    """Best-effort mark a message \\Seen so it is not re-fetched. Never raises."""
    try:
        M.store(mid, "+FLAGS", "\\Seen")
    except Exception:
        pass


def _imap_sweep(
    M, since_dt: datetime, company: str = "", consumed: Optional[set[str]] = None
) -> str | None:
    """One sweep of every mailbox in ``_IMAP_MAILBOXES`` (INBOX, then Gmail
    Spam) for a FRESH, company-bound, not-yet-``consumed`` ATS security-code
    email, on an ALREADY-OPEN connection ``M``.

    Connection lifecycle (connect / logout) is owned entirely by the caller --
    this helper never opens or closes ``M``, so it can be called repeatedly
    against the SAME connection across many polls (see ``wait_for_code``)
    instead of paying for a fresh IMAP login every poll (that repeated-login
    pattern is what triggers Gmail's IMAP throttling, where SEARCH silently
    starts returning 0 results even though the code email is sitting in the
    INBOX).

    Unlike the old per-poll fetch, this CAN raise (e.g. ``M.select`` on a
    dropped/aborted connection) -- callers must catch that as the signal to
    reconnect. Per-criterion search failures and per-message fetch failures
    are still swallowed internally (unchanged from before), since those are
    normal transient hiccups, not a dead connection. ``M.select`` itself is
    NOT wrapped in a try/except here -- a real dead connection must keep
    propagating out (so the caller reconnects), and a mailbox that legitimately
    doesn't exist (e.g. a non-Gmail account with no Spam label) is signalled by
    imaplib via a non-``"OK"`` return, not an exception, so that case is
    handled by the plain ``typ != "OK"`` check below without swallowing a real
    connection failure.

    ``consumed`` -- see :func:`_evaluate_code_message`: the SAME-COMPANY
    cross-application guard. IMAP's ``\\Seen`` flag (set by :func:`_consume`
    below) is NOT sufficient on its own for this: SEARCH does not filter on
    message flags here (no ``UNSEEN`` criterion is used, deliberately, so an
    operator re-reading a code email in the Gmail app never hides it from this
    sweep), so a message already marked ``\\Seen`` by an earlier application
    this run is still a valid SEARCH hit for a later one -- ``consumed`` is
    the actual guard against re-serving it.
    """
    for mailbox in _IMAP_MAILBOXES:
        typ, _data = M.select(mailbox)
        if typ != "OK":
            continue
        ids = _collect_candidate_ids(M, since_dt)
        # Newest first so the most recent fresh code wins.
        for mid in reversed(ids):
            try:
                typ, msg_data = M.fetch(mid, "(RFC822)")
            except Exception:
                continue
            if typ != "OK" or not msg_data or not msg_data[0]:
                continue
            raw = msg_data[0][1]
            if not isinstance(raw, (bytes, bytearray)):
                continue
            code = _evaluate_code_message(bytes(raw), since_dt, company, consumed)
            if code:
                _consume(M, mid)  # consume so it is not re-used
                return code
    return None


def _imap_fetch_code(
    connect_fn: Callable[[], tuple],
    since_dt: datetime,
    company: str = "",
    consumed: Optional[set[str]] = None,
) -> str | None:
    """Connect, run ONE INBOX sweep, logout. Never raises.

    Thin wrapper around :func:`_imap_sweep` that owns a single connection's
    full lifecycle (connect -> sweep -> logout) for callers that want a
    one-shot fetch. ``wait_for_code`` does NOT use this for its poll loop --
    it opens one connection and reuses it via ``_imap_sweep`` directly across
    every poll -- but this wrapper is kept so a single fetch is still easy to
    call (and to test) in isolation.

    Opens a connection via ``connect_fn`` (``(imap, err)``); on missing creds
    or login failure logs a one-liner and returns None (file-only fallback).
    """
    try:
        M, err = connect_fn()
    except Exception as e:  # noqa: BLE001 -- never crash the caller
        log.info("verify_code: IMAP connect raised (%s); file-only fallback", e)
        return None
    if M is None:
        log.info("verify_code: IMAP unavailable (%s); file-only fallback", err)
        return None
    try:
        return _imap_sweep(M, since_dt, company, consumed)
    except Exception as e:  # noqa: BLE001 -- never crash the caller
        log.info("verify_code: IMAP sweep failed (%s); file-only fallback", e)
        return None
    finally:
        try:
            M.logout()
        except Exception:
            pass


# --------------------------------------------------------------------------- #
# Cross-application consumed-code registry (same-company sequential-apply fix)
# --------------------------------------------------------------------------- #

# CONFIRMED INCIDENT (Anduril, 2026-08-02): two Greenhouse "security code"
# emails for the SAME company, requested seconds apart by two DIFFERENT jobs'
# submissions, sat in the inbox at once -- e.g. codes `eq8XYXtl` (for job A's
# submit) and `9d2R7x8A` (for job B's, requested ~50s later) were both fresh
# and both company-bound to "Anduril" by the time job B's own code-wait ran.
# The email body carries ZERO per-job identifier (no requisition id, no job
# title -- just "Copy and paste this code ... on your application: <code>"),
# so freshness + company-name binding CANNOT distinguish which of two
# same-company codes belongs to which job by content alone. A run-scoped
# "already served" registry is the actual guard: once a code email has been
# returned to ANY application this run, it is never returned again, so job B
# is forced past the sibling and onto its own (later-arriving) code, or times
# out honestly (needs_human) rather than resubmit with a leftover code that
# was never its.
#
# One `run_pipeline` invocation applies to many jobs SEQUENTIALLY in a single
# process (see careerops.orchestrate), so a module-level set naturally spans
# the whole batch. `reset_consumed_code_ids` exists for callers that want an
# explicit fresh start (e.g. the top of a new run/batch) and for test
# isolation; conftest.py's autouse fixture calls it between every test.
_RUN_CONSUMED_CODE_IDS: set[str] = set()


def reset_consumed_code_ids() -> None:
    """Clear the process-wide consumed-code registry (see above).

    Call at the start of a fresh apply run/batch. Also called by the test
    suite's autouse isolation fixture so state never leaks between tests.
    """
    _RUN_CONSUMED_CODE_IDS.clear()


# --------------------------------------------------------------------------- #
# File handoff
# --------------------------------------------------------------------------- #

def _clear_code_file(code_file: Path) -> None:
    """Best-effort removal of the handoff file so a code is consumed once."""
    try:
        Path(code_file).unlink()
    except FileNotFoundError:
        pass
    except Exception:
        # As a fallback, blank it so a stale code is not re-read.
        try:
            Path(code_file).write_text("")
        except Exception:
            pass


def read_code_file(code_file: Path) -> str | None:
    """Read the handoff file and extract a code, or None if empty/missing."""
    try:
        raw = Path(code_file).read_text()
    except FileNotFoundError:
        return None
    except Exception:
        return None
    return extract_code(raw)


def wait_for_code(
    code_file: Path,
    timeout_s: int = 180,
    poll_s: float = 3.0,
    *,
    since: Optional[datetime] = None,
    imap_enabled: bool = True,
    connect_fn: Optional[Callable[[], tuple]] = None,
    clock: Optional[Callable[[], float]] = None,
    sleep_fn: Optional[Callable[[float], None]] = None,
    company: str = "",
    consumed_ids: Optional[set[str]] = None,
    # Back-compat aliases for the original attended-only signature.
    _sleep: Optional[Callable[[float], None]] = None,
    _clock: Optional[Callable[[], float]] = None,
) -> str | None:
    """Wait for a verification code from the file handoff OR the Gmail INBOX.

    On every poll BOTH sources are checked and the first code found is returned:

      1. ``code_file`` -- the operator handoff file (checked first; a pre-written
         file returns immediately with zero sleeps), consumed on read; and
      2. the personal Gmail INBOX via IMAP -- a FRESH, company-bound, not
         already ``consumed_ids``-served ATS security-code email (received
         at/after ``since``), decoded and code-extracted.

    Returns the code, or ``None`` if none appears within ``timeout_s``.

    ``since`` -- the freshness cutoff; older emails are ignored so a stale
    code from a previous submission is never returned. Default: now minus a
    300s skew, for a caller with no better anchor. CALLERS THAT KNOW THE
    EXACT SUBMIT-CLICK TIME OF *THIS* APPLICATION (the apply driver does)
    SHOULD PASS IT EXPLICITLY (with a small clock-drift allowance, not a
    5-minute one) -- the wide default skew exists only to tolerate a slow
    submit->wait gap when no better anchor is available, but it is exactly
    what let a SIBLING same-company job's just-emailed code (requested
    seconds to a couple of minutes earlier, by a DIFFERENT job at the same
    company) still look "fresh enough" to this job. Anchoring to the actual
    click makes the freshness window tight AND correct regardless of how long
    the driver takes to start waiting afterward.

    ``consumed_ids`` -- the SAME-COMPANY cross-application guard (see the
    module-level incident writeup above ``reset_consumed_code_ids``): a set of
    message identities already served to an earlier application THIS RUN.
    Defaults to the process-wide registry (``_RUN_CONSUMED_CODE_IDS``) so
    consecutive applications in one batch never re-fetch each other's already-
    used code, even when both are fresh and both are correctly company-bound
    -- content alone cannot tell a same-ATS code email's job apart (it carries
    no per-job identifier), so this is the guard that actually can. Pass an
    explicit set to isolate a call (e.g. in tests, or a caller that wants its
    own scope instead of the process-wide one).

    ``imap_enabled=False`` disables the IMAP source (file-only).
    ``connect_fn`` overrides the IMAP factory (default
    :func:`verify_email.connect`); it must return ``(imap, err)`` and its
    failures degrade gracefully to file-only -- this function never raises.
    ``clock`` / ``sleep_fn`` are injectable so tests run without real waiting
    (``_clock`` / ``_sleep`` remain accepted as back-compat aliases).

    CONNECTION LIFECYCLE: exactly ONE IMAP connection is opened (via
    ``connect_fn``) for the whole wait and reused for every poll's INBOX sweep
    -- NOT a fresh connect+login+logout per poll. A wait can run ~140 polls
    (poll_s=3, timeout_s~7min); logging in that often trips Gmail's IMAP
    throttling, where SEARCH silently starts returning 0 results even though
    the code email is sitting in the INBOX, so the code is never found and the
    wait times out despite the email having arrived. Reusing one connection
    avoids that. If a poll's sweep raises (dropped connection / server
    hiccup), the dead connection is closed best-effort and ``connect_fn`` is
    tried ONCE more for the remaining polls; if that reconnect also fails,
    the rest of this wait degrades to file-only (never raises). The
    connection (whichever one is live) is logged out exactly once when the
    wait ends, found/timed-out/errored alike.

    ``company`` -- ANTI-SPOOF BINDING: the company of the job in flight. The
    IMAP source only ever accepts a code email that also carries this
    company's signal (mirrors ``verify_email.is_confirmation_email``); a
    random email that merely contains code-shaped wording ("your code:
    123456") from an unrelated sender is never accepted. If ``company`` is
    blank the IMAP source is disabled entirely (fails closed) -- callers in the
    apply driver MUST pass the job's company for the IMAP path to be used.
    The file handoff is unaffected (an operator who writes a code is already a
    trusted human in the loop).
    """
    clock = clock or _clock or time.monotonic
    sleep = sleep_fn or _sleep or time.sleep
    connect_fn = connect_fn or verify_email.connect
    if since is None:
        # Wall-clock freshness cutoff (email Date headers are wall-clock).
        #
        # The skew must be GENEROUS, not just clock-drift-sized. The ATS emails
        # the code at SUBMIT time, but this wait only starts AFTER the post-
        # submit page settles (networkidle/load waits) and the code field is
        # located -- and the form fill itself (LLM-answered screener questions,
        # under batch load) can be slow. If that submit->wait gap exceeds the
        # skew, `now - skew` lands AFTER the code's own timestamp and the
        # legitimately-fresh code is wrongly rejected as stale, so the wait
        # times out with the code sitting unread in the inbox (the real
        # incident this fixes: fast forms like Recursion worked at 60s; slower
        # forms silently failed). A code from a PRIOR submission of the same
        # job is minutes/hours old, so a 5-minute window still excludes it.
        since = datetime.now(timezone.utc) - timedelta(seconds=300)
    since = _to_utc(since)
    consumed = _RUN_CONSUMED_CODE_IDS if consumed_ids is None else consumed_ids

    company = (company or "").strip()
    if imap_enabled and not company:
        log.info("verify_code: no company bound to this apply; IMAP code-fetch "
                  "disabled (anti-spoof binding requires a company); file-only")
        imap_enabled = False

    # Open ONE connection up front and reuse it for every poll's IMAP sweep
    # (see CONNECTION LIFECYCLE above) instead of connect+logout per poll.
    M = None
    if imap_enabled:
        try:
            M, err = connect_fn()
        except Exception as e:  # noqa: BLE001 -- never crash the caller
            log.info("verify_code: IMAP connect raised (%s); file-only fallback", e)
            M = None
        else:
            if M is None:
                log.info("verify_code: IMAP unavailable (%s); file-only fallback", err)

    code_file = Path(code_file)
    try:
        deadline = clock() + max(0, timeout_s)
        while True:
            # (a) operator handoff file -- cheap, checked first.
            code = read_code_file(code_file)
            if code:
                _clear_code_file(code_file)
                return code
            # (b) fresh, company-bound ATS security-code email via IMAP, on the
            # ONE reused connection -- graceful, never raises out of this loop.
            if imap_enabled and M is not None:
                try:
                    code = _imap_sweep(M, since, company, consumed)
                except Exception as e:  # noqa: BLE001 -- dropped connection / hiccup
                    log.info("verify_code: IMAP sweep failed (%s); reconnecting", e)
                    try:
                        M.logout()
                    except Exception:
                        pass
                    M = None
                    try:
                        M, err = connect_fn()
                    except Exception as e2:  # noqa: BLE001 -- never crash the caller
                        log.info(
                            "verify_code: IMAP reconnect raised (%s); "
                            "file-only fallback for remainder", e2,
                        )
                        M = None
                    else:
                        if M is None:
                            log.info(
                                "verify_code: IMAP reconnect unavailable (%s); "
                                "file-only fallback for remainder", err,
                            )
                    code = None
                if code:
                    return code
            now = clock()
            if now >= deadline:
                return None
            sleep(min(poll_s, max(0.0, deadline - now)))
    finally:
        if M is not None:
            try:
                M.logout()
            except Exception:
                pass
