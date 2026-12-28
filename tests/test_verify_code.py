"""Unit tests for email verification-code handling (careerops.verify_code).

All pure / filesystem-only: no browser, no network. `wait_for_code` is exercised
with a pre-written file (returns immediately) and with a tiny real timeout, so
the suite stays fast.
"""

import email
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from email.utils import format_datetime

import pytest

from careerops import verify_code as vc
from careerops.apply.base import extract_form_fields


# --------------------------------------------------------------------------- #
# looks_like_code_field
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("text", [
    "Verification code",
    "Enter your confirmation code",
    "One-time code",
    "One time code",
    "OTP",
    "Enter the OTP we sent you",
    "Security code",
    "Enter the code we sent to your email",
    "Please enter the code",
    "6-digit code",
    "Enter the 6 digit code",
    "Email verification code",
    "Passcode",
])
def test_looks_like_code_field_positive(text):
    assert vc.looks_like_code_field(text) is True


@pytest.mark.parametrize("text", [
    "First name",
    "Email address",
    "Zip code",
    "Postal code",
    "Area code",
    "Promo code",
    "Coupon code",
    "Country code",
    "Phone number",
    "Resume/CV",
    "",
])
def test_looks_like_code_field_negative(text):
    assert vc.looks_like_code_field(text) is False


# --------------------------------------------------------------------------- #
# code_field_selectors / find_code_field
# --------------------------------------------------------------------------- #

def test_code_field_selectors_nonempty_and_onetime():
    sels = vc.code_field_selectors()
    assert sels
    assert any("one-time-code" in s for s in sels)


def test_find_code_field_detects_verification_input():
    html = (
        '<form>'
        '<label for="em">Email</label><input id="em" name="email" type="email">'
        '<label for="vc">Verification code</label>'
        '<input id="vc" name="verification_code" type="text">'
        '<button type="submit">Verify</button>'
        '</form>'
    )
    fields = extract_form_fields(html)
    f = vc.find_code_field(fields)
    assert f is not None
    assert f["id"] == "vc"


def test_find_code_field_none_on_plain_form():
    html = (
        '<form>'
        '<label for="z">Zip code</label><input id="z" name="zip" type="text">'
        '<label for="e">Email</label><input id="e" name="email" type="email">'
        '</form>'
    )
    fields = extract_form_fields(html)
    assert vc.find_code_field(fields) is None


# --------------------------------------------------------------------------- #
# extract_code
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("raw,expected", [
    ("123456", "123456"),
    ("  483920\n", "483920"),
    ("Your verification code is 483920.", "483920"),
    ("Code: 4821", "4821"),
    ("A1B2C3", "A1B2C3"),
    ("The code we sent is X9Y8Z7 today", "X9Y8Z7"),
    ("ABCDEF", "ABCDEF"),          # single all-alpha token fallback
])
def test_extract_code_positive(raw, expected):
    assert vc.extract_code(raw) == expected


@pytest.mark.parametrize("raw", [
    None, "", "   ", "no code available here", "please check your email",
])
def test_extract_code_none(raw):
    assert vc.extract_code(raw) is None


# --------------------------------------------------------------------------- #
# read_code_file / wait_for_code
# --------------------------------------------------------------------------- #

def test_read_code_file_missing(tmp_path):
    assert vc.read_code_file(tmp_path / "nope.txt") is None


def test_read_code_file_empty(tmp_path):
    p = tmp_path / "code.txt"
    p.write_text("   \n")
    assert vc.read_code_file(p) is None


def test_wait_for_code_file_present_returns_and_clears(tmp_path):
    p = tmp_path / "code.txt"
    p.write_text("  552413 \n")
    calls: list[float] = []
    code = vc.wait_for_code(p, timeout_s=5, poll_s=1.0,
                            _sleep=lambda s: calls.append(s))
    assert code == "552413"
    # No sleeping happened (file was present up front).
    assert calls == []
    # File is consumed so the code is not re-read.
    assert not p.exists() or vc.read_code_file(p) is None


def test_wait_for_code_extracts_from_pasted_text(tmp_path):
    p = tmp_path / "code.txt"
    p.write_text("Your one-time code is 700815")
    assert vc.wait_for_code(p, timeout_s=1, poll_s=0.1,
                            _sleep=lambda s: None) == "700815"


def test_wait_for_code_timeout_returns_none(tmp_path):
    p = tmp_path / "code.txt"  # never created
    # Fake clock that advances past the deadline after one poll.
    ticks = iter([0.0, 0.0, 0.05, 10.0, 20.0])
    slept: list[float] = []

    def clock() -> float:
        try:
            return next(ticks)
        except StopIteration:
            return 100.0

    code = vc.wait_for_code(p, timeout_s=0.1, poll_s=0.01, imap_enabled=False,
                            _sleep=lambda s: slept.append(s), _clock=clock)
    assert code is None
    # It should have polled at least once before giving up.
    assert slept


def test_wait_for_code_real_short_timeout(tmp_path):
    # A genuinely fast real-clock timeout (well under a second), no network.
    p = tmp_path / "code.txt"
    assert vc.wait_for_code(p, timeout_s=0, poll_s=0.01, imap_enabled=False) is None


# --------------------------------------------------------------------------- #
# IMAP auto-fetch (offline, injected connect_fn / clock / sleep)
# --------------------------------------------------------------------------- #

GREENHOUSE_BODY = (
    "Hello,\n\n"
    "Copy and paste this code into the security code field on your "
    "application: {code}\n\n"
    "If you did not request this, ignore this email.\n"
)


def _build_email(code="738291", *, when=None,
                 sender="no-reply@us.greenhouse-mail.io",
                 subject="Security code for your application to Acme Corp",
                 body=None):
    """Build a raw RFC822 bytes message like a Greenhouse security-code mail."""
    msg = EmailMessage()
    msg["From"] = sender
    msg["To"] = "jane.doe@example.edu"
    msg["Subject"] = subject
    if when is not None:
        msg["Date"] = format_datetime(when)
    msg.set_content(body if body is not None else GREENHOUSE_BODY.format(code=code))
    return msg.as_bytes()


class FakeIMAP:
    """Minimal IMAP stub: holds {id: raw_bytes}; supports search/fetch/store."""

    def __init__(self, messages):
        # messages: dict[int, bytes]
        self.messages = dict(messages)
        self.selected = None
        self.seen = []
        self.logged_out = False

    def select(self, mailbox):
        self.selected = mailbox
        return ("OK", [b"1"])

    def search(self, charset, *criteria):
        # Return every message id regardless of criteria; Python-side filtering
        # (freshness/wording) is what the module is expected to enforce.
        ids = b" ".join(str(i).encode() for i in sorted(self.messages))
        return ("OK", [ids])

    def fetch(self, mid, spec):
        i = int(mid)
        raw = self.messages.get(i)
        if raw is None:
            return ("NO", [None])
        return ("OK", [(b"%d (RFC822)" % i, raw)])

    def store(self, mid, flags, value):
        self.seen.append(int(mid))
        return ("OK", [b""])

    def logout(self):
        self.logged_out = True
        return ("BYE", [b""])


class PerMailboxFakeIMAP:
    """IMAP stub with genuinely SEPARATE per-mailbox message stores, so tests
    can prove a message living in one mailbox only (e.g. Spam) is/isn't found
    depending on which mailboxes are swept. ``messages`` is
    ``dict[mailbox_name, dict[id, raw_bytes]]``."""

    def __init__(self, messages):
        self.messages = {box: dict(msgs) for box, msgs in messages.items()}
        self.selected = None
        self.select_calls: list[str] = []
        self.seen: list[tuple[str, int]] = []
        self.logged_out = False

    def select(self, mailbox):
        self.selected = mailbox
        self.select_calls.append(mailbox)
        if mailbox not in self.messages:
            return ("NO", [b"Mailbox does not exist"])
        return ("OK", [b"1"])

    def search(self, charset, *criteria):
        box = self.messages.get(self.selected, {})
        ids = b" ".join(str(i).encode() for i in sorted(box))
        return ("OK", [ids])

    def fetch(self, mid, spec):
        box = self.messages.get(self.selected, {})
        i = int(mid)
        raw = box.get(i)
        if raw is None:
            return ("NO", [None])
        return ("OK", [(b"%d (RFC822)" % i, raw)])

    def store(self, mid, flags, value):
        self.seen.append((self.selected, int(mid)))
        return ("OK", [b""])

    def logout(self):
        self.logged_out = True
        return ("BYE", [b""])


def _connect(imap):
    return lambda: (imap, None)


def _now():
    return datetime(2026, 7, 22, 18, 0, 0, tzinfo=timezone.utc)


def test_wait_for_code_imap_fresh_greenhouse(tmp_path):
    since = _now()
    fresh = _build_email(code="738291", when=since + timedelta(minutes=1))
    imap = FakeIMAP({1: fresh})
    p = tmp_path / "code.txt"  # no file written
    code = vc.wait_for_code(p, timeout_s=5, poll_s=0.01, since=since,
                            connect_fn=_connect(imap), company="Acme Corp",
                            sleep_fn=lambda s: None)
    assert code == "738291"
    assert imap.logged_out is True
    assert imap.seen == [1]  # consumed


def test_wait_for_code_imap_without_company_is_disabled(tmp_path):
    """Anti-spoof safe default: with NO company given, the IMAP source is
    disabled entirely (fails closed) -- callers MUST pass the job's company
    for IMAP auto-fetch to be used at all."""
    since = _now()
    fresh = _build_email(code="738291", when=since + timedelta(minutes=1))
    imap = FakeIMAP({1: fresh})
    p = tmp_path / "code.txt"  # no file
    ticks = iter([0.0, 0.0, 0.05, 10.0, 20.0])

    def clock():
        try:
            return next(ticks)
        except StopIteration:
            return 100.0

    code = vc.wait_for_code(p, timeout_s=0.1, poll_s=0.01, since=since,
                            connect_fn=_connect(imap),
                            sleep_fn=lambda s: None, clock=clock)  # no company=
    assert code is None
    assert imap.selected is None  # IMAP never touched


def test_wait_for_code_imap_rejects_wrong_company(tmp_path):
    """A genuinely fresh, well-formed code email for a DIFFERENT company must
    never be accepted as this job's code (anti-spoof company binding)."""
    since = _now()
    fresh = _build_email(code="738291", when=since + timedelta(minutes=1),
                         subject="Security code for your application to Acme Corp")
    imap = FakeIMAP({1: fresh})
    p = tmp_path / "code.txt"
    ticks = iter([0.0, 0.0, 0.05, 10.0, 20.0])

    def clock():
        try:
            return next(ticks)
        except StopIteration:
            return 100.0

    code = vc.wait_for_code(p, timeout_s=0.1, poll_s=0.01, since=since,
                            connect_fn=_connect(imap), company="Wayne Enterprises",
                            sleep_fn=lambda s: None, clock=clock)
    assert code is None  # wrong company -> rejected, not this job's code


def test_wait_for_code_imap_rejects_random_code_shaped_mail(tmp_path):
    """A random unrelated email that merely LOOKS code-shaped ("your code:
    123456") must NOT be accepted, even with the phrase present, because it
    carries no company signal for the job in flight."""
    since = _now()
    spoof = _build_email(code="999999", when=since + timedelta(minutes=1),
                         sender="random@example.com", subject="Your code",
                         body="Your code is 999999, thanks!")
    imap = FakeIMAP({1: spoof})
    p = tmp_path / "code.txt"
    ticks = iter([0.0, 0.0, 0.05, 10.0, 20.0])

    def clock():
        try:
            return next(ticks)
        except StopIteration:
            return 100.0

    code = vc.wait_for_code(p, timeout_s=0.1, poll_s=0.01, since=since,
                            connect_fn=_connect(imap), company="Acme Corp",
                            sleep_fn=lambda s: None, clock=clock)
    assert code is None


def test_wait_for_code_imap_ignores_stale(tmp_path):
    since = _now()
    stale = _build_email(code="111111", when=since - timedelta(minutes=10))
    imap = FakeIMAP({1: stale})
    p = tmp_path / "code.txt"
    slept = []
    # Clock advances past deadline so the loop terminates with None.
    ticks = iter([0.0, 0.0, 0.05, 10.0, 20.0])

    def clock():
        try:
            return next(ticks)
        except StopIteration:
            return 100.0

    code = vc.wait_for_code(p, timeout_s=0.1, poll_s=0.01, since=since,
                            connect_fn=_connect(imap), company="Acme Corp",
                            sleep_fn=lambda s: slept.append(s), clock=clock)
    assert code is None  # stale email ignored -> timeout
    assert imap.seen == []  # nothing consumed


def test_wait_for_code_stale_email_falls_through_to_file(tmp_path):
    since = _now()
    stale = _build_email(code="111111", when=since - timedelta(minutes=10))
    imap = FakeIMAP({1: stale})
    p = tmp_path / "code.txt"
    p.write_text("903214\n")  # operator supplied a code
    code = vc.wait_for_code(p, timeout_s=5, poll_s=0.01, since=since,
                            connect_fn=_connect(imap), company="Acme Corp",
                            sleep_fn=lambda s: None)
    assert code == "903214"  # file wins (checked first; email stale)


def test_wait_for_code_file_present_beats_imap(tmp_path):
    since = _now()
    fresh = _build_email(code="738291", when=since + timedelta(minutes=1))
    imap = FakeIMAP({1: fresh})
    p = tmp_path / "code.txt"
    p.write_text("552413\n")
    # File is checked first every poll, so no IMAP fetch even when a fresh
    # email exists.
    code = vc.wait_for_code(p, timeout_s=5, poll_s=0.01, since=since,
                            connect_fn=_connect(imap), company="Acme Corp",
                            sleep_fn=lambda s: None)
    assert code == "552413"
    assert imap.seen == []  # IMAP never consulted the message


def test_wait_for_code_imap_login_failure_falls_back_to_file(tmp_path):
    since = _now()
    p = tmp_path / "code.txt"
    p.write_text("446622\n")

    def bad_connect():
        return (None, "IMAP login failed: AUTHENTICATIONFAILED")

    code = vc.wait_for_code(p, timeout_s=5, poll_s=0.01, since=since,
                            connect_fn=bad_connect, company="Acme Corp",
                            sleep_fn=lambda s: None)
    assert code == "446622"  # no raise; file used


def test_wait_for_code_imap_connect_raises_is_swallowed(tmp_path):
    since = _now()
    p = tmp_path / "code.txt"  # no file
    slept = []
    ticks = iter([0.0, 0.0, 0.05, 10.0, 20.0])

    def clock():
        try:
            return next(ticks)
        except StopIteration:
            return 100.0

    def boom_connect():
        raise RuntimeError("network down")

    code = vc.wait_for_code(p, timeout_s=0.1, poll_s=0.01, since=since,
                            connect_fn=boom_connect, company="Acme Corp",
                            sleep_fn=lambda s: slept.append(s), clock=clock)
    assert code is None  # exception swallowed, timed out gracefully


def test_wait_for_code_imap_disabled_skips_network(tmp_path):
    since = _now()
    fresh = _build_email(code="738291", when=since + timedelta(minutes=1))
    imap = FakeIMAP({1: fresh})
    p = tmp_path / "code.txt"  # no file
    ticks = iter([0.0, 0.0, 0.05, 10.0, 20.0])

    def clock():
        try:
            return next(ticks)
        except StopIteration:
            return 100.0

    code = vc.wait_for_code(p, timeout_s=0.1, poll_s=0.01, since=since,
                            imap_enabled=False, connect_fn=_connect(imap),
                            sleep_fn=lambda s: None, clock=clock)
    assert code is None
    assert imap.selected is None  # IMAP never touched


def test_wait_for_code_imap_reuses_one_connection(tmp_path):
    """The throttling-fix contract under test: wait_for_code must open ONE
    IMAP connection and reuse it across every poll's sweep -- NOT connect and
    logout on every poll (repeated logins are what trip Gmail's IMAP
    throttling, where SEARCH silently starts returning 0 results even though
    the code email is sitting in the INBOX)."""
    since = _now()
    fresh = _build_email(code="738291", when=since + timedelta(minutes=1))
    imap = FakeIMAP({})  # no message yet -- appears after a couple of polls
    connect_calls = []

    def connect():
        connect_calls.append(1)
        return (imap, None)

    poll_count = {"n": 0}
    real_search = imap.search

    def search(charset, *criteria):
        poll_count["n"] += 1
        if poll_count["n"] >= 3:
            imap.messages[1] = fresh  # code "arrives" on the 3rd sweep
        return real_search(charset, *criteria)

    imap.search = search

    p = tmp_path / "code.txt"  # no file -- must come from IMAP
    code = vc.wait_for_code(p, timeout_s=5, poll_s=0.001, since=since,
                            connect_fn=connect, company="Acme Corp",
                            sleep_fn=lambda s: None)
    assert code == "738291"
    assert connect_calls == [1]  # exactly ONE connect for the whole wait
    assert poll_count["n"] >= 3  # multiple polls/sweeps really happened
    assert imap.logged_out is True  # closed exactly once, at the end


def test_wait_for_code_imap_reconnects_after_dropped_connection(tmp_path):
    """If a poll's IMAP sweep raises (dropped connection / server hiccup),
    wait_for_code must recover gracefully: close the dead connection,
    reconnect once via connect_fn, and keep finding the code on a later poll
    -- never crash."""
    since = _now()
    fresh = _build_email(code="738291", when=since + timedelta(minutes=1))

    class DroppingIMAP(FakeIMAP):
        def __init__(self, messages):
            super().__init__(messages)
            self.select_calls = 0

        def select(self, mailbox):
            self.select_calls += 1
            if self.select_calls == 1:
                raise OSError("connection dropped")  # only the FIRST sweep
            return super().select(mailbox)

    dead = DroppingIMAP({})
    fresh_conn = FakeIMAP({1: fresh})
    connections = [dead, fresh_conn]
    connect_calls = []

    def connect():
        connect_calls.append(1)
        return (connections.pop(0), None)

    p = tmp_path / "code.txt"  # no file -- must come from IMAP
    code = vc.wait_for_code(p, timeout_s=5, poll_s=0.001, since=since,
                            connect_fn=connect, company="Acme Corp",
                            sleep_fn=lambda s: None)
    assert code == "738291"  # recovered and found the code on a later poll
    assert len(connect_calls) == 2  # initial connect + exactly one reconnect
    assert dead.logged_out is True  # dead connection closed before reconnect
    assert fresh_conn.logged_out is True  # final connection closed at the end


# --------------------------------------------------------------------------- #
# Multi-mailbox sweep (INBOX + Gmail Spam)
# --------------------------------------------------------------------------- #

def test_wait_for_code_finds_code_in_spam_folder(tmp_path):
    """A genuinely fresh, company-bound code email that Gmail filed into Spam
    (not INBOX) must still be found -- an ATS sending several near-identical
    "security code" emails in a short window is exactly the pattern spam
    filters flag, so INBOX-only search can silently miss an arrived code."""
    since = _now()
    fresh = _build_email(code="601122", when=since + timedelta(minutes=1))
    imap = PerMailboxFakeIMAP({"INBOX": {}, "[Gmail]/Spam": {1: fresh}})
    p = tmp_path / "code.txt"  # no file -- must come from IMAP
    code = vc.wait_for_code(p, timeout_s=5, poll_s=0.01, since=since,
                            connect_fn=_connect(imap), company="Acme Corp",
                            sleep_fn=lambda s: None)
    assert code == "601122"
    assert "INBOX" in imap.select_calls  # INBOX was checked (and came up empty)
    assert "[Gmail]/Spam" in imap.select_calls  # Spam was also checked
    assert imap.seen == [("[Gmail]/Spam", 1)]  # consumed from where it was found


def test_wait_for_code_inbox_found_first_does_not_need_spam(tmp_path):
    """When the code is already in INBOX, INBOX wins (checked first) --
    exercised so the multi-mailbox loop doesn't change the common-case result."""
    since = _now()
    fresh = _build_email(code="483920", when=since + timedelta(minutes=1))
    imap = PerMailboxFakeIMAP({"INBOX": {1: fresh}, "[Gmail]/Spam": {}})
    p = tmp_path / "code.txt"
    code = vc.wait_for_code(p, timeout_s=5, poll_s=0.01, since=since,
                            connect_fn=_connect(imap), company="Acme Corp",
                            sleep_fn=lambda s: None)
    assert code == "483920"
    assert imap.seen == [("INBOX", 1)]


def test_imap_sweep_missing_spam_label_does_not_crash():
    """A non-Gmail account with no [Gmail]/Spam label at all must not break
    the sweep -- imaplib signals a nonexistent mailbox via a non-"OK" select
    response (not an exception), so this must be handled without raising.
    (INBOX is left empty here so the loop actually reaches the missing Spam
    mailbox instead of short-circuiting on an INBOX hit.)"""
    since = _now()
    imap = PerMailboxFakeIMAP({"INBOX": {}})  # no Spam key at all
    assert vc._imap_sweep(imap, since, "Acme Corp") is None  # no crash, no match
    assert imap.select_calls == ["INBOX", "[Gmail]/Spam"]  # both attempted


# --------------------------------------------------------------------------- #
# SAME-COMPANY, BACK-TO-BACK applications (Anduril incident regression)
#
# Real incident (2026-08-02): two Greenhouse "security code" emails for
# Anduril, requested ~50s apart by TWO DIFFERENT jobs at that company, sat in
# the inbox at once. The email body carries NO per-job identifier (just
# "...on your application: <code>"), so freshness + company-name binding alone
# cannot tell job A's code from job B's -- job B's wait grabbed job A's
# already-emailed (and already-used) code, and the real submission failed
# with "Incorrect security code". These tests pin the fix: a code already
# served to one application this run is never re-served to another, so the
# second job is forced onto its own later-arriving code (or times out
# honestly) instead of resubmitting with a stale sibling code.
# --------------------------------------------------------------------------- #

def test_wait_for_code_second_same_company_job_does_not_reuse_first_jobs_code(tmp_path):
    """Job A's wait_for_code consumes codeA. Job B (same company) starts a
    SEPARATE wait_for_code call sharing the same run-scoped consumed registry
    and must NOT accept codeA again even though it is still perfectly fresh
    and company-bound -- it must keep polling until its OWN (later-arriving)
    code shows up, and return THAT one, not the sibling's."""
    since = _now()
    consumed: set[str] = set()

    # --- Job A: only its own code exists so far. ---
    code_a = _build_email(code="AAAA1111", when=since + timedelta(seconds=5),
                          subject="Security code for your application to Anduril Industries")
    imap_a = FakeIMAP({1: code_a})
    result_a = vc.wait_for_code(tmp_path / "a.txt", timeout_s=5, poll_s=0.01,
                                since=since, connect_fn=_connect(imap_a),
                                company="Anduril", sleep_fn=lambda s: None,
                                consumed_ids=consumed)
    assert result_a == "AAAA1111"
    assert imap_a.seen == [1]

    # --- Job B: a SEPARATE connection/session (new FakeIMAP, as a real
    # reconnect would be), where job A's code (message id 1) is STILL present
    # and still "fresh" by `since` -- exactly the incident scenario -- and
    # job B's OWN code (message id 2) only "arrives" a couple of polls later.
    code_b = _build_email(code="BBBB2222", when=since + timedelta(seconds=55),
                          subject="Security code for your application to Anduril Industries")
    imap_b = FakeIMAP({1: code_a})  # job A's code still sitting in the inbox
    poll_count = {"n": 0}
    real_search = imap_b.search

    def search(charset, *criteria):
        poll_count["n"] += 1
        if poll_count["n"] >= 3:
            imap_b.messages[2] = code_b  # job B's own code arrives later
        return real_search(charset, *criteria)

    imap_b.search = search

    result_b = vc.wait_for_code(tmp_path / "b.txt", timeout_s=5, poll_s=0.001,
                                since=since, connect_fn=_connect(imap_b),
                                company="Anduril", sleep_fn=lambda s: None,
                                consumed_ids=consumed)
    assert result_b == "BBBB2222"  # job B's own code, never job A's
    assert poll_count["n"] >= 3  # really did keep polling past the sibling


def test_wait_for_code_shares_process_wide_consumed_registry_by_default(tmp_path):
    """Without an explicit `consumed_ids`, two SEPARATE wait_for_code calls
    (as two sequential job applications in one process/run) still share the
    module-level registry -- the production default, exercised here without
    the test wiring its own set (mirrors how the real apply driver calls it
    once per job with no `consumed_ids=` argument at all)."""
    since = _now()
    code_a = _build_email(code="CCCC3333", when=since + timedelta(seconds=5),
                          subject="Security code for your application to GRVTY")
    imap_a = FakeIMAP({1: code_a})
    result_a = vc.wait_for_code(tmp_path / "a.txt", timeout_s=5, poll_s=0.01,
                                since=since, connect_fn=_connect(imap_a),
                                company="GRVTY", sleep_fn=lambda s: None)
    assert result_a == "CCCC3333"

    # Job B's connection still sees job A's (already-consumed) code and never
    # gets its own -- must time out honestly (needs_human), NOT resubmit with
    # job A's code.
    imap_b = FakeIMAP({1: code_a})
    ticks = iter([0.0, 0.0, 0.05, 10.0, 20.0])

    def clock():
        try:
            return next(ticks)
        except StopIteration:
            return 100.0

    result_b = vc.wait_for_code(tmp_path / "b.txt", timeout_s=0.1, poll_s=0.01,
                                since=since, connect_fn=_connect(imap_b),
                                company="GRVTY", sleep_fn=lambda s: None,
                                clock=clock)
    assert result_b is None  # never falls back to the sibling's used code


def test_wait_for_code_single_stale_presubmit_code_not_accepted(tmp_path):
    """A single code email that predates this job's own submit-click anchor
    (`since`) must never be accepted, even with no sibling job involved --
    the plain single-job freshness guarantee this whole registry sits on top
    of must keep holding."""
    since = _now()
    stale = _build_email(code="DDDD4444", when=since - timedelta(minutes=2))
    imap = FakeIMAP({1: stale})
    ticks = iter([0.0, 0.0, 0.05, 10.0, 20.0])

    def clock():
        try:
            return next(ticks)
        except StopIteration:
            return 100.0

    code = vc.wait_for_code(tmp_path / "code.txt", timeout_s=0.1, poll_s=0.01,
                            since=since, connect_fn=_connect(imap),
                            company="Together AI", sleep_fn=lambda s: None,
                            clock=clock)
    assert code is None
    assert imap.seen == []  # never even consumed as a candidate


def test_evaluate_code_message_skips_already_consumed_identity():
    """Pure-function unit test of the consumed-registry check inside
    `_evaluate_code_message` (no IMAP/network): a message whose identity is
    already in `consumed` is rejected even though it is fresh and
    company-bound; a message with a NEW identity is accepted and its
    identity gets added."""
    since = _now()
    raw = _build_email(code="EEEE5555", when=since + timedelta(seconds=1))
    msg = email.message_from_bytes(raw)
    msg_id = vc._msg_identity(msg)

    consumed = {msg_id}
    assert vc._evaluate_code_message(raw, since, "Acme Corp", consumed) is None

    consumed = set()
    assert vc._evaluate_code_message(raw, since, "Acme Corp", consumed) == "EEEE5555"
    assert msg_id in consumed  # newly served identity recorded


def test_collect_candidate_ids_sorted_numerically_not_by_criterion_order():
    """The merged/de-duplicated candidate list must be sorted by NUMERIC IMAP
    sequence number so `_imap_sweep`'s "walk reversed = newest first" holds
    even when the union of several search criteria interleaves ids out of
    order (e.g. FROM matches [20, 5], SUBJECT matches [15, 10] -> merged/
    de-duped should still come out [5, 10, 15, 20], not the first-seen order
    [20, 5, 15, 10])."""
    class _FakeM:
        def __init__(self):
            self.calls = 0

        def search(self, charset, *criteria):
            self.calls += 1
            # First criterion returns out-of-order-looking high numbers,
            # second returns lower ones -- the union must still sort overall.
            if self.calls == 1:
                return ("OK", [b"20 5"])
            if self.calls == 2:
                return ("OK", [b"15 10"])
            return ("OK", [b""])

    ids = vc._collect_candidate_ids(_FakeM(), _now())
    assert ids == sorted(ids, key=int)
    assert set(ids) >= {b"5", b"10", b"15", b"20"}


# --------------------------------------------------------------------------- #
# _extract_email_code (pure)
# --------------------------------------------------------------------------- #

def test_extract_email_code_greenhouse_wording():
    body = GREENHOUSE_BODY.format(code="ABC123")
    assert vc._extract_email_code("Security code for your application", body) == "ABC123"


def test_extract_email_code_generic_wording():
    assert vc._extract_email_code(
        "Your verification code", "Your verification code is: 449182 thanks"
    ) == "449182"


def test_extract_email_code_standalone_token_needs_code_context():
    # A bare 6-digit number with no code wording must NOT be treated as a code.
    assert vc._extract_email_code("Order update", "Order 483920 shipped") is None
    # With code wording, the standalone token is accepted.
    assert vc._extract_email_code(
        "Security code", "Please use 483920 to continue"
    ) == "483920"


def test_looks_like_code_mail_ats_sender():
    # ATS sender + a matching company signal in the subject -> accepted.
    assert vc._looks_like_code_mail(
        "no-reply@us.greenhouse-mail.io",
        "Security code for your application to Acme Corp", "body",
        "Acme Corp") is True
    assert vc._looks_like_code_mail(
        "friend@example.com", "lunch?", "let's eat", "Acme Corp") is False


def test_looks_like_code_mail_requires_company_signal():
    # ANTI-SPOOF: an ATS sender with NO company signal for the job in flight
    # must NOT be accepted -- otherwise any code-shaped ATS mail (for any
    # other company/job) would be mistaken for this one's code.
    assert vc._looks_like_code_mail(
        "no-reply@us.greenhouse-mail.io", "hi", "body", "Acme Corp") is False
    # A random email that merely LOOKS code-shaped, with no company signal at
    # all, must not be accepted either -- the exact spoof scenario this fixes.
    assert vc._looks_like_code_mail(
        "random@example.com", "Your code", "Your code is 123456", "Acme Corp"
    ) is False
    # Blank/missing company fails closed (never matches, even for a real ATS
    # sender + real code wording).
    assert vc._looks_like_code_mail(
        "no-reply@us.greenhouse-mail.io",
        "Security code for your application to Acme Corp", "body", ""
    ) is False


def test_looks_like_code_mail_binds_parent_brand_dropped_by_ats():
    # Same real incident as verify_email's test: Greenhouse's subject drops
    # the well-known "Google" parent prefix and says only "DeepMind" -- the
    # code mail must still be recognised as bound to "Google DeepMind".
    assert vc._looks_like_code_mail(
        "no-reply@us.greenhouse-mail.io",
        "Security code for your application to DeepMind",
        "",
        "Google DeepMind",
    ) is True
    # And an unrelated company must NOT bind to that same subject.
    assert vc._looks_like_code_mail(
        "no-reply@us.greenhouse-mail.io",
        "Security code for your application to DeepMind",
        "",
        "Meta AI",
    ) is False


# RED-TEAM REGRESSION (Gavin): the parent-brand-stripped leftover must never
# bind as a bare substring (e.g. "pay" matching inside "PayPal") -- see the
# mirrored, more detailed test in test_verify_email.py for the full incident
# writeup. Exercised here too since verify_code._looks_like_code_mail is the
# other consumer of the shared company_signal anti-spoof binding, and it's
# this path (not is_confirmation_email) that would feed a wrong-company code
# into a live form.
@pytest.mark.parametrize("company,subject", [
    ("Google Pay", "PayPal security code: 123456"),
    ("Microsoft Teams", "Your Teams meeting code is 445566"),
    ("Amazon Games", "Epic Games verification code: 998877"),
    ("Google Cloud", "Cloudflare login code: 334455"),
])
def test_looks_like_code_mail_parent_brand_leftover_never_matches_as_substring(
    company, subject
):
    assert vc._looks_like_code_mail(
        "no-reply@us.greenhouse-mail.io", subject, "", company,
    ) is False


def test_looks_like_code_mail_binds_abbreviated_to_expanded_company_name():
    # Same real incident as verify_email's test: the ATS subject spells the
    # company name out in full even though the DB/job record has the short
    # form -- the code mail must still be recognised as bound to this job.
    assert vc._looks_like_code_mail(
        "no-reply@us.greenhouse-mail.io",
        "Security code for your application to Center for Artificial "
        "Intelligence Safety Inc",
        "",
        "Center for AI Safety",
    ) is True
    # And an unrelated company must NOT bind to that same subject.
    assert vc._looks_like_code_mail(
        "no-reply@us.greenhouse-mail.io",
        "Security code for your application to Center for Artificial "
        "Intelligence Safety Inc",
        "",
        "Stripe",
    ) is False


def test_collect_candidate_ids_since_backs_off_a_day_for_tz_boundary():
    """IMAP SINCE filters on the server-LOCAL date; `since_dt` is UTC. The coarse
    pre-filter must ask for a day BEFORE `since_dt` so a code Gmail filed under
    server-local 'yesterday' (while UTC is already 'today') is not excluded --
    the real date-boundary bug that made the code fetch silently return nothing
    in US evenings. Exact freshness is still enforced per-message downstream."""
    from datetime import datetime, timezone
    from careerops import verify_code as _vc

    calls = []

    class _FakeM:
        def search(self, charset, *criteria):
            calls.append(criteria)
            return ("OK", [b""])

    _vc._collect_candidate_ids(_FakeM(), datetime(2026, 7, 26, 4, 0, tzinfo=timezone.utc))
    assert calls, "no searches were issued"
    for crit in calls:
        assert "SINCE" in crit, crit
        assert crit[crit.index("SINCE") + 1] == "25-Jul-2026", crit
