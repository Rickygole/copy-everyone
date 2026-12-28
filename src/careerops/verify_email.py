"""IMAP confirmation-email matcher for application verification.

An application is only "truly applied" once the employer / ATS confirmation
email is found. Submissions are made with the applicant's personal Gmail
address (``config/profile.yaml``'s ``identity.email``, currently
``you@example.com``), and confirmations land directly in that
IMAP-readable Gmail account -- no forwarding hop. This module therefore
searches that Gmail INBOX via IMAP.

Design: network I/O is kept thin (``connect`` / ``find_confirmation``) while the
matching logic (:func:`is_confirmation_email`) is a PURE function that is easily
unit-tested with sample strings and never touches the network.
"""

from __future__ import annotations

import email
import email.utils
import imaplib
import re
import time
from datetime import datetime, timezone
from email.header import decode_header, make_header
from typing import Callable, Optional

from . import config

# --------------------------------------------------------------------------
# Pure matching logic (no network) — thoroughly unit-tested.
# --------------------------------------------------------------------------

# Known ATS / recruiting sender fingerprints. Domain fragments plus common
# transactional local-parts. A match here is a "this looks like it came from an
# applicant-tracking / careers system" signal, not proof of a confirmation.
_ATS_DOMAINS = (
    "greenhouse.io",
    "greenhouse-mail",
    "us.greenhouse-mail",
    "lever.co",
    "hire.lever.co",
    "ashbyhq.com",
    "workday",
    "myworkday",
    "myworkdayjobs",
    "icims.com",
    "smartrecruiters",
    "jobvite",
)
_ATS_LOCALPARTS = (
    "no-reply@",
    "noreply@",
    "no_reply@",
    "donotreply@",
    "do-not-reply@",
    "notifications@",
    "notification@",
    "careers@",
    "talent@",
    "recruiting@",
    "recruitment@",
    "jobs@",
    "apply@",
    "applications@",
)

# Confirmation phrases. STRONG phrases are authoritative enough to survive an
# otherwise-negative (marketing/alert) signal.
_STRONG_PHRASES = (
    "thank you for applying",
    "thanks for applying",
    "application received",
    "we received your application",
    "we have received your application",
    "we've received your application",
    "your application has been received",
    "received your application",
    "successfully submitted",
    "application was submitted",
    "application has been submitted",
    "your application was received",
)
_WEAK_PHRASES = (
    "your application to",
    "application to",
    "thanks for your interest",
    "thank you for your interest",
    "we appreciate your interest",
    "your application for",
)

# Marketing / job-alert phrasing that must NOT be treated as a confirmation.
_NEGATIVE_PHRASES = (
    "job alert",
    "new opportunit",
    "new jobs",
    "new job ",
    "jobs for you",
    "recommended job",
    "recommended for you",
    "job recommendation",
    "matching jobs",
    "jobs matching",
    "new roles",
    "new opening",
    "openings that match",
    "we're hiring",
    "we are hiring",
    "check out these",
    "apply now",
    "similar jobs",
    "top picks",
    "based on your search",
    "invite you to apply",
)

_NONALNUM_RE = re.compile(r"[^a-z0-9]+")
_WORD_RE = re.compile(r"[A-Za-z0-9]+")


def _alnum(s: str) -> str:
    return _NONALNUM_RE.sub("", (s or "").lower())


# Common connector words dropped when reducing a company name to its
# "significant" identifying words (e.g. "Center for AI Safety" -> the "for"
# doesn't identify the company).
_STOPWORDS = {"the", "for", "of", "and", "a"}

# Legal-entity suffixes AND the generic "AI"/"Labs"/"Technologies" filler that
# so many company names now carry. These are dropped when building the
# SIGNIFICANT-token set (below) -- both because a legal suffix is routinely
# abbreviated/dropped/added between how a company is stored and how an ATS
# spells it in a subject line ("Acme Corp" vs "Acme"), and because "AI" in
# particular is so common across company names that treating it as
# identifying would make the token-overlap check too easy to satisfy by
# accident (a real anti-spoof risk we want to avoid).
_LEGAL_SUFFIX_WORDS = {
    "inc", "incorporated", "llc", "ltd", "limited", "corp", "corporation",
    "co", "company", "technologies", "labs", "ai",
}


def _significant_tokens(comp: str) -> list[str]:
    """Lowercased word tokens of ``comp`` with stopwords and legal-suffix /
    filler words dropped -- the tokens that actually identify the company,
    used by the token-overlap fallback in :func:`company_signal`."""
    words = _WORD_RE.findall((comp or "").lower())
    return [w for w in words if w not in _STOPWORDS and w not in _LEGAL_SUFFIX_WORDS]


def _strip_legal_suffix(comp_lower: str) -> str:
    """Drop a TRAILING run of legal-suffix words from an already-lowercased
    company name, e.g. "acme corp" -> "acme". Only strips from the end, so a
    legal-suffix word used mid-name (rare) is left alone."""
    words = comp_lower.split()
    while words and words[-1].strip(".,") in _LEGAL_SUFFIX_WORDS:
        words.pop()
    return " ".join(words)


# RED TEAM FINDING: the legal-suffix-stripped leftover ((1) below) had the
# exact same hole as the parent-brand-stripped leftover ((1b) below) before it
# was hardened -- it matched as a plain SUBSTRING with no distinctiveness
# floor. Proven live: "Scale AI" -> strip "ai" -> "scale", then a bare
# substring match binds ANY unrelated email that merely says "...scale your
# career..." (e.g. a Databricks email); "Notion Labs" -> strip "labs" ->
# "notion", which is a substring of the unrelated word "notional"; "Applied
# Intelligence" has no legal-suffix word to strip, but its 2-LETTER acronym
# ("AI") matched the bare word "AI" inside "we work on AI" (see the acronym
# rung below). Each of those would bind a confirmation/security code to the
# WRONG company. Fixed identically to (1b): the stripped leftover is matched
# as a WHOLE WORD/PHRASE (never a substring) AND gated by the same
# distinctiveness floor (`_leftover_is_distinctive`), so a short/generic
# leftover ("scale", 5 chars) never binds alone, while a genuinely distinctive
# leftover ("notion", 6 chars) still does -- but only as a whole word, so it
# can never match inside an unrelated word like "notional".


# Well-known BIG-TECH parent/conglomerate words that ATS job postings routinely
# drop when they refer to the (more distinctive) subsidiary/product name alone
# -- e.g. a DB company of "Google DeepMind" but the Greenhouse security-code
# subject says only "...application to DeepMind" (real incident: this exact
# mismatch made a genuinely-arrived, correctly-timed DeepMind code email fail
# the anti-spoof company-signal check and the apply silently timed out waiting
# for a code that was already sitting in the inbox). Mirrors
# `_LEGAL_SUFFIX_WORDS` in spirit (a small, explicit, hardcoded set of generic
# corporate-naming filler) but strips from the FRONT instead of the back.
# Deliberately tiny and explicit -- broadening this to "any first word" would
# let one generic word match alone, the exact over-loosening the rest of this
# module guards against.
_PARENT_BRAND_PREFIX_WORDS = {"google", "meta", "amazon", "microsoft"}


def _strip_parent_brand_prefix(comp_lower: str) -> str:
    """Drop a LEADING known parent-brand word from an already-lowercased,
    multi-word company name, e.g. "google deepmind" -> "deepmind". Never
    strips a single-word name down to nothing."""
    words = comp_lower.split()
    if len(words) >= 2 and words[0].strip(".,") in _PARENT_BRAND_PREFIX_WORDS:
        return " ".join(words[1:])
    return comp_lower


# Minimum length EVERY word of a stripped leftover must have to be considered
# distinctive enough to bind on its own -- shared by company_signal's (1)
# (legal-suffix-stripped leftover, e.g. "Scale AI" -> "scale") and (1b)
# (parent-brand-stripped leftover, e.g. "Google DeepMind" -> "deepmind").
#
# RED TEAM FINDING (Gavin): the original (1b) matched the leftover as a plain
# SUBSTRING, with no distinctiveness floor. That let a short/generic
# subsidiary word spoof an unrelated company whose product name merely
# CONTAINS it: "Google Pay" -> "pay" matched "PayPal security code: ..."
# ("pay" is a substring of "paypal"); "Microsoft Teams" -> "teams" matched
# "Your Teams meeting code ..."; "Amazon Games" -> "games" matched "Epic Games
# verification code ..."; "Google Cloud" -> "cloud" matched "Cloudflare login
# code ...". Each of those would have bound a real OTP/confirmation email to
# the WRONG company (feeding a wrong-company code into a live form via
# verify_code, or recording a false verified=1 via is_confirmation_email) --
# a direct honesty-invariant violation. Not live at the time (only "Google
# DeepMind" used this path, and "deepmind" is safe), but armed the moment a
# generic-second-word subsidiary name is added.
#
# The fix is two-fold (mirrors the >=4/>=3 char thresholds already used by the
# sender-domain check further down, and the >=2-significant-token guard on
# (3)): (a) match the leftover as a WHOLE WORD/PHRASE (`\b...\b`), never a
# substring, so "pay" can never match inside "paypal"; and (b) require every
# word of the leftover to clear this length floor, so a short generic word
# ("pay", "cloud", "teams", "games" -- all <=5 chars) never binds alone, while
# a genuinely distinctive subsidiary name ("deepmind", 8 chars) still does.
_PARENT_BRAND_LEFTOVER_MIN_WORD_LEN = 6


def _leftover_is_distinctive(leftover: str) -> bool:
    """True if a legal-suffix- or parent-brand-stripped leftover is
    distinctive enough to bind on its own -- see
    `_PARENT_BRAND_LEFTOVER_MIN_WORD_LEN` above for why this guard exists and
    what it stops."""
    words = leftover.split()
    return bool(words) and all(
        len(w) >= _PARENT_BRAND_LEFTOVER_MIN_WORD_LEN for w in words
    )


def _acronym_words(company: str) -> list[str]:
    """Original-case word tokens of ``company`` with only STOPWORDS dropped
    (legal suffixes are kept here -- they rarely land at a position that
    matters for the acronym, and dropping them is unnecessary since the
    acronym check below requires the WHOLE acronym as a word, not a
    substring)."""
    words = _WORD_RE.findall(company or "")
    return [w for w in words if w.lower() not in _STOPWORDS]


def _company_acronym(company: str) -> str:
    """Best-effort acronym for a multi-word company name, e.g. "Center for AI
    Safety" -> "CAIS" -- the real, well-known abbreviation for that org.

    Each ordinary word contributes its first letter; a word that is ALREADY
    an all-caps abbreviation in the source name (like "AI") contributes its
    full span of letters, mirroring how such acronyms are actually formed in
    the wild. Returns "" when there are fewer than 2 words -- a "one-letter
    acronym" from a single-word name is meaningless and far too easy to match
    by coincidence (anti-spoof: we'd rather miss than over-match).

    RED TEAM FINDING: a 2-letter acronym is ALSO far too easy to match by
    coincidence -- proven live, "Applied Intelligence" -> acronym "AI" (from
    "Applied" + "Intelligence", an all-caps-looking pair only because the
    SECOND word happens to start with the letters that spell a common
    2-letter word) matched the bare word "AI" inside a completely unrelated
    "we work on AI" sentence, binding the wrong company. Requiring >=3 letters
    keeps genuinely distinctive acronyms ("CAIS", from "Center for AI
    Safety") while refusing to bind on a coin-flip 2-letter coincidence.
    """
    words = _acronym_words(company)
    if len(words) < 2:
        return ""
    parts = []
    for w in words:
        if len(w) > 1 and w.isupper():
            parts.append(w)
        else:
            parts.append(w[0])
    acronym = "".join(parts).upper()
    return acronym if len(acronym) >= 3 else ""


def _tokens_in_order(tokens: list[str], text: str) -> int:
    """Count how many of ``tokens`` occur in ``text`` as whole words, IN THE
    SAME RELATIVE ORDER as ``tokens`` (not necessarily adjacent -- other words
    may sit between them). Order is required so an unrelated company that
    merely shares a couple of generic words, in some unrelated order/context,
    can't spuriously satisfy the token-overlap fallback in
    :func:`company_signal`."""
    pos = 0
    hits = 0
    for tok in tokens:
        m = re.search(r"\b" + re.escape(tok) + r"\b", text[pos:])
        if m:
            hits += 1
            pos += m.end()
    return hits


# Fraction of a company's significant tokens that must appear (in order) in
# the subject/body for the token-overlap fallback to bind. Chosen
# conservatively: for a 2-significant-token name (the smallest size the
# fallback applies to -- see the len(sig) >= 2 guard below) 0.6 still demands
# BOTH tokens (1/2 = 0.5 is not enough), and for 3+ tokens it tolerates at
# most one being abbreviated/omitted/spelled differently. This is the
# "expanded name" side of the acronym<->expansion fix (e.g. "Center for AI
# Safety" binding to "...Center for Artificial Intelligence Safety Inc"): the
# real Center for AI Safety incident is caught by this rule (2/2 significant
# tokens "center"+"safety" both present, in order) rather than by the acronym
# check. We deliberately do NOT go lower than 0.6 -- per the brief, a
# false-negative (falls back to needs_human) is far preferable to a
# false-positive (binding a code/confirmation to the wrong company).
_TOKEN_OVERLAP_THRESHOLD = 0.6


def company_signal(sender: str, subject: str, body: str, company: str) -> bool:
    """True if sender/subject/body carries a signal that this mail concerns
    ``company`` specifically -- the company name (or a tolerant variant of
    it -- see below) appears in the subject/body, or a distinctive company
    token appears in the sender's domain.

    This is the anti-spoof binding shared by :func:`is_confirmation_email`
    (application-confirmation mail) and :mod:`careerops.verify_code`
    (verification-code mail): without it, ANY email using confirmation/code
    wording would be accepted regardless of which company it actually came
    from. Pure function, no network.

    Beyond a literal substring match, three tolerant variants are tried (all
    still requiring the company's own words, never a generic word alone):

      1. legal-suffix-stripped whole-word match, gated by a distinctiveness
         floor ("Acme Corp" <-> "Acme"; never a bare substring, so "Scale AI"
         -> "scale" cannot match unrelated "...scale your career..." mail),
      2. acronym<->expansion ("Center for AI Safety" <-> "...CAIS...";
         acronym must be >=3 letters, so a 2-letter coincidence like
         "Applied Intelligence" -> "AI" can never match a bare "AI" mention),
      3. a high (>=0.6, in-order) fraction of the company's SIGNIFICANT
         tokens (stopwords/legal-suffix words dropped) appearing in the text
         -- this is what actually resolves the real "Center for AI Safety"
         incident, where the ATS subject spells "AI" out as "Artificial
         Intelligence".

    Each is intentionally conservative (see docstrings below / the threshold
    comment) since the cost of a false-positive here (binding a confirmation
    or security code to the WRONG company) is much worse than a
    false-negative (degrading to needs_human).
    """
    comp = (company or "").strip().lower()
    if not comp:
        return False
    subj = (subject or "").lower()
    bod = (body or "").lower()
    if comp in subj or comp in bod:
        return True
    # Names built from an ATS slug lose their spaces ("Vertexservicepartners"
    # for "Vertex Service Partners"): compare with spaces/punctuation removed.
    # Long names only (>= 8 chars), so a short slug can't match inside a word.
    squash = re.sub(r"[^a-z0-9]", "", comp)
    # Exact squashed match against the company the subject names ("Security
    # code for your application to Arize AI" vs DB "Arizeai", 2026-12-19): an
    # equality test, so short names are safe here.
    m_to = re.search(r"application\s+(?:to|for|at)\s+(.+?)\s*$", subj)
    if m_to and squash and re.sub(r"[^a-z0-9]", "", m_to.group(1)) == squash:
        return True
    if len(squash) >= 8 and (squash in re.sub(r"[^a-z0-9]", "", subj)
                             or squash in re.sub(r"[^a-z0-9]", "", bod[:4000])):
        return True
    text = f"{subj}\n{bod}"

    # (1) legal-suffix-stripped WHOLE-WORD match, e.g. DB company "Acme Corp"
    # binds to a subject that only ever says "Acme" (suffix dropped/added
    # between how the company is stored and how the ATS phrases it). Gated by
    # the same distinctiveness floor and whole-word (never substring) match as
    # (1b) below -- see the RED TEAM FINDING comment above `_strip_legal_suffix`
    # for why a bare substring match here let "Scale AI" -> "scale" bind
    # unrelated "...scale your career..." mail, and "Notion Labs" -> "notion"
    # bind the unrelated word "notional".
    stripped = _strip_legal_suffix(comp)
    if (
        stripped
        and stripped != comp
        and _leftover_is_distinctive(stripped)
        and re.search(r"\b" + re.escape(stripped) + r"\b", text)
    ):
        return True

    # (1b) leading-parent-brand-stripped WHOLE-WORD match, e.g. DB company
    # "Google DeepMind" binds to a subject that only ever says "DeepMind" (the
    # ATS drops the well-known conglomerate parent). See
    # `_PARENT_BRAND_PREFIX_WORDS` for why the strip itself is safe (a tiny,
    # explicit, hardcoded set of known parent names, only from the front, never
    # down to nothing) and `_PARENT_BRAND_LEFTOVER_MIN_WORD_LEN` for why this
    # is a WHOLE-WORD regex match gated by a distinctiveness floor, NOT a bare
    # substring check -- a bare substring check let "Google Pay" -> "pay" bind
    # "PayPal", "Microsoft Teams" -> "teams" bind a Teams-meeting-code email,
    # etc. (real red-team finding; see the comment above `_leftover_is_distinctive`).
    prefix_stripped = _strip_parent_brand_prefix(comp)
    if (
        prefix_stripped
        and prefix_stripped != comp
        and _leftover_is_distinctive(prefix_stripped)
        and re.search(r"\b" + re.escape(prefix_stripped) + r"\b", text)
    ):
        return True

    # (2) acronym<->expansion: the company's own acronym appears as a whole
    # word in the subject/body (e.g. "CAIS" for "Center for AI Safety").
    acronym = _company_acronym(company or "")
    if acronym and re.search(r"\b" + re.escape(acronym.lower()) + r"\b", text):
        return True

    # (3) high-fraction, in-order significant-token overlap -- the fallback
    # that actually resolves the real incident (see threshold comment above).
    # Guarded to >=2 significant tokens: a single-token name reduces to a
    # plain substring check, which is already covered above, so allowing it
    # here would just let one generic word (with legal-suffix noise
    # stripped) match on its own -- exactly the over-loosening we must avoid.
    sig = _significant_tokens(company or "")
    if len(sig) >= 2:
        hits = _tokens_in_order(sig, text)
        if hits / len(sig) >= _TOKEN_OVERLAP_THRESHOLD:
            return True

    s = (sender or "").lower()
    domain = s.split("@", 1)[-1] if "@" in s else s
    comp_alnum = _alnum(comp)
    first_tok = _alnum(comp.split()[0]) if comp.split() else ""
    dom_alnum = _alnum(domain)
    # Full company token inside the sender domain (e.g. "acme" in
    # jobs@acme.com), or a distinctive (>=4 char) first token.
    if comp_alnum and len(comp_alnum) >= 3 and comp_alnum in dom_alnum:
        return True
    if first_tok and len(first_tok) >= 4 and first_tok in dom_alnum:
        return True
    return False


def is_confirmation_email(
    sender: str, subject: str, body: str, company: str
) -> tuple[bool, float]:
    """Classify one email as an application-confirmation for ``company``.

    Returns ``(matched, confidence)`` where confidence is 0..~0.99.

    Rule: a confirmation needs a **company-name signal** AND at least one of a
    confirmation **phrase** OR an **ATS sender**. Job-alert / marketing mail is
    rejected unless it also carries a strong confirmation phrase.
    """
    s = (sender or "").lower()
    subj = (subject or "").lower()
    bod = (body or "").lower()
    text = f"{subj}\n{bod}"

    domain = s.split("@", 1)[-1] if "@" in s else s

    ats_sender = any(d in domain for d in _ATS_DOMAINS) or any(
        lp in s for lp in _ATS_LOCALPARTS
    )

    strong_phrase = any(p in text for p in _STRONG_PHRASES)
    weak_phrase = any(p in text for p in _WEAK_PHRASES)
    phrase_hit = strong_phrase or weak_phrase

    negative = any(n in text for n in _NEGATIVE_PHRASES)

    # ---- company-name signal ----
    comp_hit = company_signal(sender, subject, body, company)

    # ---- confidence ----
    conf = 0.0
    if strong_phrase:
        conf += 0.55
    elif weak_phrase:
        conf += 0.4
    if ats_sender:
        conf += 0.3
    if comp_hit:
        conf += 0.25
    conf = min(conf, 0.99)

    matched = comp_hit and (phrase_hit or ats_sender)
    # Job-alert / marketing veto — unless a strong confirmation phrase is present.
    if negative and not strong_phrase:
        matched = False

    return matched, round(conf, 2)


def parse_email_date(raw: str | None) -> Optional[datetime]:
    """Parse a match dict's raw ``"date"`` field (the email's ``Date:``
    header, as extracted by :func:`_evaluate_message`) into an aware UTC
    datetime, or ``None`` if missing/unparseable.

    Used by ``orchestrate.verify_submissions``'s marker-resolved
    reclassification pass to enforce that a confirmation email is only ever
    attributed to a row if it arrived AFTER that row's own submit-click
    timestamp -- a confirmation that predates the click cannot possibly be
    evidence for it. Mirrors ``verify_code._msg_datetime`` (which parses the
    same header directly off a ``Message`` object rather than an
    already-extracted string).
    """
    if not raw:
        return None
    try:
        dt = email.utils.parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        return None
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


# --------------------------------------------------------------------------
# Thin IMAP layer (network) — graceful, never crashes the pipeline.
# --------------------------------------------------------------------------

def _creds() -> tuple[Optional[str], Optional[str], str, int]:
    user = config.env("IMAP_USERNAME", config.env("SMTP_USERNAME"))
    pw = config.env("IMAP_APP_PASSWORD", config.env("SMTP_APP_PASSWORD"))
    host = config.env("IMAP_HOST", "imap.gmail.com") or "imap.gmail.com"
    try:
        port = int(config.env("IMAP_PORT", "993") or "993")
    except ValueError:
        port = 993
    return user, pw, host, port


def connect() -> tuple[Optional[imaplib.IMAP4_SSL], Optional[str]]:
    """Log in to IMAP over SSL from ``.env``. Returns ``(imap, None)`` on success
    or ``(None, error_message)`` if creds are missing / placeholder / login fails.
    Never raises."""
    user, pw, host, port = _creds()
    if not user or not pw or "TODO" in (pw or ""):
        return None, "IMAP credentials missing or placeholder (IMAP_USERNAME / IMAP_APP_PASSWORD)"
    try:
        M = imaplib.IMAP4_SSL(host, port)
        M.login(user, pw)
        return M, None
    except Exception as e:  # noqa: BLE001 — never crash the caller
        return None, f"IMAP login failed: {type(e).__name__}: {e}"


def _decode(value: str | None) -> str:
    if not value:
        return ""
    try:
        return str(make_header(decode_header(value)))
    except Exception:
        return str(value)


def _plain_body(msg) -> str:
    """Extract a decoded text/plain body from a (possibly multipart) message,
    falling back to a crude tag-strip of text/html."""
    html_fallback = ""
    if msg.is_multipart():
        for part in msg.walk():
            ctype = part.get_content_type()
            if part.get_content_disposition() == "attachment":
                continue
            try:
                payload = part.get_payload(decode=True)
            except Exception:
                continue
            if payload is None:
                continue
            charset = part.get_content_charset() or "utf-8"
            try:
                decoded = payload.decode(charset, errors="ignore")
            except (LookupError, Exception):
                decoded = payload.decode("utf-8", errors="ignore")
            if ctype == "text/plain":
                return decoded
            if ctype == "text/html" and not html_fallback:
                html_fallback = decoded
        return re.sub(r"<[^>]+>", " ", html_fallback)
    try:
        payload = msg.get_payload(decode=True)
        charset = msg.get_content_charset() or "utf-8"
        decoded = payload.decode(charset, errors="ignore") if payload else ""
    except Exception:
        decoded = str(msg.get_payload())
    if msg.get_content_type() == "text/html":
        decoded = re.sub(r"<[^>]+>", " ", decoded)
    return decoded


def _evaluate_message(raw: bytes, company: str) -> Optional[dict]:
    """Parse one RFC822 message and, if it is a confirmation, return a match dict."""
    try:
        msg = email.message_from_bytes(raw)
    except Exception:
        return None
    sender = _decode(msg.get("From", ""))
    subject = _decode(msg.get("Subject", ""))
    body = _plain_body(msg)
    matched, conf = is_confirmation_email(sender, subject, body, company)
    if not matched:
        return None
    return {
        "from": sender,
        "subject": subject,
        "date": _decode(msg.get("Date", "")),
        "message_id": (msg.get("Message-ID", "") or "").strip(),
        "confidence": conf,
    }


def _search_once(M, company: str, since_dt) -> Optional[dict]:
    """One INBOX sweep: return the highest-confidence confirmation, or None."""
    try:
        M.select("INBOX")
        since = since_dt.strftime("%d-%b-%Y")
        typ, data = M.search(None, "SINCE", since)
        if typ != "OK" or not data or not data[0]:
            return None
        ids = data[0].split()
    except Exception:
        return None
    best: Optional[dict] = None
    # Newest first; cap the scan so a huge inbox stays fast.
    for mid in reversed(ids[-200:]):
        try:
            typ, msg_data = M.fetch(mid, "(RFC822)")
        except Exception:
            continue
        if typ != "OK" or not msg_data or not msg_data[0]:
            continue
        raw = msg_data[0][1]
        if not isinstance(raw, (bytes, bytearray)):
            continue
        hit = _evaluate_message(raw, company)
        if hit and (best is None or hit["confidence"] > best["confidence"]):
            best = hit
    return best


def find_confirmation(
    company: str,
    since_dt,
    timeout_s: float = 0,
    poll_s: float = 30,
    *,
    imap=None,
    connect_fn: Optional[Callable[[], tuple]] = None,
    sleep_fn: Optional[Callable[[float], None]] = None,
    clock: Optional[Callable[[], float]] = None,
) -> Optional[dict]:
    """Search recent INBOX mail for ``company``'s confirmation email.

    Returns the best-match dict ``{from, subject, date, message_id, confidence}``
    or ``None``. Messages since ``since_dt`` (a date/datetime) are considered.

    With ``timeout_s > 0`` the search retries every ``poll_s`` seconds until a
    match is found or the deadline passes (confirmations often take a few
    minutes). ``timeout_s=0`` (the default) does a single sweep so tests stay
    fast. ``imap`` reuses an open connection; otherwise ``connect_fn`` (default
    :func:`connect`) opens one per sweep. ``sleep_fn`` / ``clock`` are injectable
    for deterministic tests.
    """
    connect_fn = connect_fn or connect
    sleep_fn = sleep_fn or time.sleep
    clock = clock or time.monotonic

    deadline = clock() + max(0.0, timeout_s)
    while True:
        M = imap
        opened = False
        if M is None:
            M, err = connect_fn()
            if M is None:
                return None  # cannot verify (no connection); caller reports err separately
            opened = True
        try:
            best = _search_once(M, company, since_dt)
        finally:
            if opened:
                try:
                    M.logout()
                except Exception:
                    pass
        if best is not None or clock() >= deadline:
            return best
        sleep_fn(poll_s)


def message_text(message_id: str, *, imap=None) -> Optional[str]:
    """Subject + plain body of the message with this Message-ID (read-only:
    the mailbox is EXAMINEd, the fetch uses BODY.PEEK). None if not found or
    Gmail is unreachable."""
    mid = (message_id or "").strip()
    if not mid or '"' in mid:
        return None
    M, opened = imap, False
    if M is None:
        M, _err = connect()
        if M is None:
            return None
        opened = True
    try:
        for box in ('"[Gmail]/All Mail"', "INBOX"):
            try:
                typ, _ = M.select(box, readonly=True)
                if typ != "OK":
                    continue
                typ, data = M.search(None, "HEADER", "Message-ID", f'"{mid}"')
                if typ != "OK" or not data or not data[0]:
                    continue
                typ, md = M.fetch(data[0].split()[-1], "(BODY.PEEK[])")
                if typ != "OK" or not md or not md[0]:
                    continue
                msg = email.message_from_bytes(md[0][1])
                return _decode(msg.get("Subject", "")) + "\n" + _plain_body(msg)
            except Exception:  # noqa: BLE001
                continue
        return None
    finally:
        if opened:
            try:
                M.logout()
            except Exception:  # noqa: BLE001
                pass
