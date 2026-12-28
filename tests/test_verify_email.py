"""Tests for confirmation-email verification.

Covers the PURE matcher (is_confirmation_email), the IMAP search/ranking
(find_confirmation, with a mocked IMAP object — NO real network), and the DB
verify helpers (temp DB).
"""

import os
import tempfile
from datetime import date
from email.message import EmailMessage

import pytest

from careerops import db, verify_email
from careerops.verify_email import find_confirmation, is_confirmation_email


# --------------------------------------------------------------------------
# Pure matcher — positives across ATS vendors + generic senders
# --------------------------------------------------------------------------

def test_greenhouse_confirmation_positive():
    ok, conf = is_confirmation_email(
        sender="no-reply@greenhouse.io",
        subject="Thank you for applying to Acme",
        body="We received your application for the Research Engineer role.",
        company="Acme",
    )
    assert ok is True
    assert conf >= 0.8


def test_lever_confirmation_positive():
    ok, conf = is_confirmation_email(
        sender="no-reply@hire.lever.co",
        subject="Your application to Globex",
        body="Thanks for applying! Your application to Globex has been received.",
        company="Globex",
    )
    assert ok is True
    assert conf >= 0.7


def test_ashby_confirmation_positive():
    ok, conf = is_confirmation_email(
        sender="notifications@ashbyhq.com",
        subject="Application received",
        body="Thank you for applying to Initech. We appreciate your interest.",
        company="Initech",
    )
    assert ok is True
    assert conf >= 0.7


def test_workday_confirmation_positive():
    ok, conf = is_confirmation_email(
        sender="hcm-do-not-reply@myworkday.com",
        subject="We received your application",
        body="Your application to Umbrella Corp was submitted successfully.",
        company="Umbrella Corp",
    )
    assert ok is True
    assert conf >= 0.7


def test_generic_careers_sender_positive():
    ok, conf = is_confirmation_email(
        sender="careers@stark-industries.com",
        subject="Application received",
        body="We have received your application. Thank you for applying.",
        company="Stark Industries",
    )
    # Company signal via 'stark' in the sender domain + strong phrase.
    assert ok is True
    assert conf >= 0.7


def test_company_signal_via_body_only():
    ok, conf = is_confirmation_email(
        sender="jobs@somerecruiter.com",
        subject="Application received",
        body="Thanks for applying to Wayne Enterprises. Your application was received.",
        company="Wayne Enterprises",
    )
    assert ok is True
    assert conf > 0.0


def test_ats_sender_without_phrase_but_company_still_matches():
    # ATS sender + company signal, no explicit phrase -> still a match (lower conf).
    ok, conf = is_confirmation_email(
        sender="no-reply@greenhouse.io",
        subject="Acme application update",
        body="An update regarding your Acme submission.",
        company="Acme",
    )
    assert ok is True
    assert conf < 0.7  # weaker than a phrase-backed match


# --------------------------------------------------------------------------
# Pure matcher — negatives
# --------------------------------------------------------------------------

def test_job_alert_is_rejected():
    ok, conf = is_confirmation_email(
        sender="jobs-noreply@greenhouse.io",
        subject="New jobs at Acme for you",
        body="Here are new opportunities at Acme matching your search. Apply now!",
        company="Acme",
    )
    assert ok is False


def test_marketing_newsletter_rejected():
    ok, _ = is_confirmation_email(
        sender="newsletter@somejobsite.com",
        subject="Top picks: recommended jobs this week",
        body="Check out these new roles we found for you.",
        company="Acme",
    )
    assert ok is False


def test_unrelated_email_rejected():
    ok, _ = is_confirmation_email(
        sender="friend@gmail.com",
        subject="Lunch tomorrow?",
        body="Hey, want to grab lunch?",
        company="Acme",
    )
    assert ok is False


def test_confirmation_for_different_company_no_company_signal():
    # A real confirmation, but for a company we didn't apply to -> no company signal.
    ok, _ = is_confirmation_email(
        sender="no-reply@greenhouse.io",
        subject="Thank you for applying to Hooli",
        body="We received your application to Hooli.",
        company="Acme",
    )
    assert ok is False


def test_missing_company_signal_rejects_even_with_phrase():
    ok, _ = is_confirmation_email(
        sender="random@example.com",
        subject="Thank you for applying",
        body="We received your application.",
        company="Acme",
    )
    assert ok is False


def test_company_signal_binds_abbreviated_to_expanded_company_name():
    # Real incident: DB company is the short form "Center for AI Safety" but
    # the ATS (Greenhouse) security-code subject spells it out in full as
    # "Center for Artificial Intelligence Safety Inc" -- the code must still
    # bind (company-token overlap, in order: "center" ... "safety").
    assert verify_email.company_signal(
        "no-reply@us.greenhouse-mail.io",
        "Security code for your application to Center for Artificial "
        "Intelligence Safety Inc",
        "",
        "Center for AI Safety",
    ) is True


def test_company_signal_rejects_unrelated_company_for_expanded_subject():
    # ANTI-SPOOF: an unrelated company must NOT bind to that same expanded
    # subject just because a security-code mail exists for it.
    assert verify_email.company_signal(
        "no-reply@us.greenhouse-mail.io",
        "Security code for your application to Center for Artificial "
        "Intelligence Safety Inc",
        "",
        "Stripe",
    ) is False


def test_company_signal_binds_parent_brand_dropped_by_ats():
    # Real incident: DB company is "Google DeepMind" but the Greenhouse
    # security-code subject drops the well-known parent brand and says only
    # "...application to DeepMind" -- the code must still bind (this made a
    # genuinely-arrived, correctly-timed code email fail anti-spoof binding
    # and the apply silently timed out with the code sitting in the inbox).
    assert verify_email.company_signal(
        "no-reply@us.greenhouse-mail.io",
        "Security code for your application to DeepMind",
        "",
        "Google DeepMind",
    ) is True


def test_company_signal_parent_brand_strip_rejects_unrelated_company():
    # ANTI-SPOOF: an unrelated company must NOT bind just because the subject
    # happens to mention a subsidiary name that isn't its own.
    assert verify_email.company_signal(
        "no-reply@us.greenhouse-mail.io",
        "Security code for your application to DeepMind",
        "",
        "Meta AI",
    ) is False


def test_company_signal_parent_brand_strip_never_empties_single_word_name():
    # A single-word company name that happens to BE one of the parent-brand
    # words must never be stripped down to nothing (guarded by len(words)>=2).
    assert verify_email._strip_parent_brand_prefix("google") == "google"


# --------------------------------------------------------------------------
# RED-TEAM REGRESSION (Gavin): (1b)'s parent-brand-stripped leftover must
# never bind as a bare SUBSTRING with no distinctiveness floor -- that hole
# let a short/generic subsidiary word spoof an unrelated company whose
# product name merely contains it. Fixed via a whole-word match gated by
# `_leftover_is_distinctive`. Each of these previously bound True (the hole);
# they must now all be False, while the legitimate Google DeepMind case
# (covered above) keeps binding True.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("company,subject", [
    ("Google Pay", "PayPal security code: 123456"),
    ("Microsoft Teams", "Your Teams meeting code is 445566"),
    ("Amazon Games", "Epic Games verification code: 998877"),
    ("Google Cloud", "Cloudflare login code: 334455"),
])
def test_company_signal_parent_brand_leftover_never_matches_as_substring(
    company, subject
):
    assert verify_email.company_signal(
        "no-reply@us.greenhouse-mail.io", subject, "", company,
    ) is False


def test_leftover_is_distinctive_rejects_short_generic_words():
    assert verify_email._leftover_is_distinctive("pay") is False
    assert verify_email._leftover_is_distinctive("teams") is False
    assert verify_email._leftover_is_distinctive("games") is False
    assert verify_email._leftover_is_distinctive("cloud") is False
    assert verify_email._leftover_is_distinctive("deepmind") is True


# --------------------------------------------------------------------------
# RED-TEAM REGRESSION (Gavin, FIX 5): the legal-suffix-stripped leftover ((1)
# in company_signal) had the SAME hole as the parent-brand leftover above --
# no distinctiveness floor, and a bare SUBSTRING match. "Scale AI" -> strip
# "ai" -> "scale" then substring-matched unrelated text ("...scale your
# career..."); "Notion Labs" -> strip "labs" -> "notion", a substring of the
# unrelated word "notional". Separately, a 2-letter company acronym
# ("Applied Intelligence" -> "AI") matched a bare "AI" mention in unrelated
# text. All three previously bound True (the holes); they must now be False,
# while legitimate bindings (full company name present, or a genuinely
# distinctive stripped leftover / >=3-letter acronym) keep working.
# --------------------------------------------------------------------------

def test_company_signal_rejects_scale_ai_substring_spoof():
    # PROVEN: "scale your career" in an unrelated (e.g. Databricks) email body
    # must NOT bind to DB company "Scale AI".
    assert verify_email.company_signal(
        "no-reply@databricks.com",
        "Your Databricks application update",
        "Come scale your career with us at Databricks!",
        "Scale AI",
    ) is False


def test_company_signal_rejects_notion_labs_substring_spoof():
    # PROVEN: the unrelated word "notional" contains "notion" as a substring.
    assert verify_email.company_signal(
        "no-reply@someatscompany.com",
        "Your application update",
        "Thank you for your notional interest in our upcoming roles.",
        "Notion Labs",
    ) is False


def test_company_signal_rejects_applied_intelligence_two_letter_acronym_spoof():
    # PROVEN: a bare "AI" mention in unrelated text must not bind via the
    # 2-letter "Applied Intelligence" -> "AI" acronym coincidence.
    assert verify_email.company_signal(
        "no-reply@someunrelatedcompany.com",
        "Your application update",
        "We work on AI and are excited to have you on the team.",
        "Applied Intelligence",
    ) is False


def test_company_acronym_requires_at_least_three_letters():
    assert verify_email._company_acronym("Applied Intelligence") == ""
    assert verify_email._company_acronym("Center for AI Safety") == "CAIS"


def test_company_signal_legal_suffix_strip_rejects_short_generic_leftover():
    assert verify_email._leftover_is_distinctive("scale") is False
    assert verify_email._leftover_is_distinctive("notion") is True


def test_company_signal_legal_suffix_strip_still_binds_distinctive_leftover():
    # Legitimate binding must keep working: a genuinely distinctive
    # legal-suffix-stripped leftover ("notion", 6 chars) still binds, as a
    # WHOLE WORD, when the ATS drops the "Labs" suffix.
    assert verify_email.company_signal(
        "no-reply@us.greenhouse-mail.io",
        "Thank you for applying to Notion",
        "",
        "Notion Labs",
    ) is True


def test_company_signal_google_deepmind_still_binds_after_fix5():
    # Regression guard: FIX 5 must not disturb the already-fixed Google
    # DeepMind parent-brand-strip binding.
    assert verify_email.company_signal(
        "no-reply@us.greenhouse-mail.io",
        "Security code for your application to DeepMind",
        "",
        "Google DeepMind",
    ) is True


def test_company_signal_acme_corp_full_name_still_binds():
    # Legitimate binding must keep working: the full ("Acme Corp") name
    # present verbatim in the subject/body is caught by the direct substring
    # check at the top of company_signal (unaffected by the (1) hardening).
    assert verify_email.company_signal(
        "no-reply@us.greenhouse-mail.io",
        "Security code for your application to Acme Corp",
        "",
        "Acme Corp",
    ) is True


def test_strong_phrase_overrides_incidental_negative_word():
    # 'apply now' style marketing veto is overridden by a strong confirmation phrase.
    ok, conf = is_confirmation_email(
        sender="no-reply@greenhouse.io",
        subject="Thank you for applying to Acme",
        body="We received your application to Acme. Apply now to more roles later!",
        company="Acme",
    )
    assert ok is True


# --------------------------------------------------------------------------
# find_confirmation — mocked IMAP, ranking, retry
# --------------------------------------------------------------------------

def _raw(sender, subject, body, content_type="plain"):
    msg = EmailMessage()
    msg["From"] = sender
    msg["Subject"] = subject
    msg["Date"] = "Wed, 22 Jul 2026 09:00:00 -0000"
    msg["Message-ID"] = f"<{abs(hash((sender, subject)))}@mail>"
    if content_type == "html":
        msg.set_content("plain fallback")
        msg.add_alternative(f"<html><body>{body}</body></html>", subtype="html")
    else:
        msg.set_content(body)
    return msg.as_bytes()


class FakeIMAP:
    """Minimal IMAP4_SSL stand-in: id -> raw RFC822 bytes."""

    def __init__(self, messages):
        # messages: dict[str id -> raw bytes]
        self.messages = messages
        self.logged_out = False
        self.searches = 0

    def select(self, mailbox):
        return ("OK", [b"1"])

    def search(self, charset, *criteria):
        self.searches += 1
        ids = " ".join(self.messages.keys()).encode()
        return ("OK", [ids])

    def fetch(self, mid, parts):
        key = mid.decode() if isinstance(mid, bytes) else str(mid)
        raw = self.messages.get(key)
        if raw is None:
            return ("NO", [None])
        return ("OK", [(b"%s (RFC822)" % (mid if isinstance(mid, bytes) else str(mid).encode()), raw)])

    def logout(self):
        self.logged_out = True


def test_find_confirmation_matches_and_returns_best():
    msgs = {
        "1": _raw("friend@gmail.com", "hi", "unrelated"),
        "2": _raw("no-reply@greenhouse.io", "Thank you for applying to Acme",
                  "We received your application to Acme."),
    }
    imap = FakeIMAP(msgs)
    hit = find_confirmation("Acme", date(2026, 7, 20), imap=imap)
    assert hit is not None
    assert "greenhouse.io" in hit["from"]
    assert "Acme" in hit["subject"]
    assert hit["confidence"] >= 0.8
    assert hit["message_id"]


def test_find_confirmation_ranks_highest_confidence():
    # A weak (ATS-only) match and a strong (phrase) match; strong should win.
    msgs = {
        "1": _raw("no-reply@greenhouse.io", "Acme update", "An update about your Acme submission."),
        "2": _raw("no-reply@greenhouse.io", "Thank you for applying to Acme",
                  "We received your application to Acme."),
    }
    hit = find_confirmation("Acme", date(2026, 7, 20), imap=FakeIMAP(msgs))
    assert hit is not None
    assert "Thank you for applying" in hit["subject"]


def test_find_confirmation_no_match_returns_none():
    msgs = {"1": _raw("friend@gmail.com", "hi", "nothing here")}
    assert find_confirmation("Acme", date(2026, 7, 20), imap=FakeIMAP(msgs)) is None


def test_find_confirmation_handles_html_body():
    msgs = {
        "1": _raw("careers@acme.com", "Application received",
                  "We received your application to Acme. Thank you for applying.",
                  content_type="html"),
    }
    hit = find_confirmation("Acme", date(2026, 7, 20), imap=FakeIMAP(msgs))
    assert hit is not None


def test_find_confirmation_retries_until_match():
    calls = {"n": 0}

    empty = FakeIMAP({"1": _raw("friend@gmail.com", "hi", "nope")})
    good = FakeIMAP({"2": _raw("no-reply@greenhouse.io",
                               "Thank you for applying to Acme",
                               "We received your application to Acme.")})

    def connect_fn():
        calls["n"] += 1
        return (empty if calls["n"] < 3 else good), None

    slept = []
    ticks = iter([0, 1, 2, 3, 4, 5, 6, 7, 8])

    hit = find_confirmation(
        "Acme", date(2026, 7, 20), timeout_s=100, poll_s=5,
        connect_fn=connect_fn, sleep_fn=slept.append, clock=lambda: next(ticks),
    )
    assert hit is not None
    assert calls["n"] >= 3
    assert slept  # it did poll/sleep between sweeps


def test_find_confirmation_no_connection_returns_none():
    hit = find_confirmation("Acme", date(2026, 7, 20),
                            connect_fn=lambda: (None, "creds missing"))
    assert hit is None


def test_connect_missing_creds(monkeypatch):
    monkeypatch.setattr(verify_email.config, "env",
                        lambda k, d=None: "" if "PASSWORD" in k or "USERNAME" in k else d)
    M, err = verify_email.connect()
    assert M is None
    assert err and "credential" in err.lower()


def test_connect_placeholder_password(monkeypatch):
    def fake_env(k, d=None):
        return {"IMAP_USERNAME": "x@y.com",
                "IMAP_APP_PASSWORD": "TODO_password"}.get(k, d)
    monkeypatch.setattr(verify_email.config, "env", fake_env)
    M, err = verify_email.connect()
    assert M is None and err


# --------------------------------------------------------------------------
# DB verify helpers — temp DB
# --------------------------------------------------------------------------

@pytest.fixture()
def tmpdb(monkeypatch):
    d = tempfile.mkdtemp()
    monkeypatch.setenv("CAREEROPS_ROOT", d)
    path = os.path.join(d, "test.db")
    db.init_db(path)
    return path


def _live_submitted(conn, company="Acme", title="RE", applied_date="2026-07-22"):
    jid, _ = db.upsert_job(conn, {"source": "greenhouse", "company": company,
                                  "title": title, "url": f"u/{company}/{title}"})
    return db.record_application(conn, {
        "job_id": jid, "dry_run": False, "status": "submitted",
        "outcome": "submitted", "applied_date": applied_date,
    })


def test_migration_adds_verify_columns(tmpdb):
    with db.connect(tmpdb) as conn:
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(applications)")}
    assert {"verified", "verify_note", "confirmation_msgid"} <= cols


def test_needs_verification_selects_live_unverified(tmpdb):
    with db.connect(tmpdb) as conn:
        _live_submitted(conn, "Acme")
        # dry-run submitted -> excluded
        jid2, _ = db.upsert_job(conn, {"source": "s", "company": "Dry", "title": "T", "url": "u2"})
        db.record_application(conn, {"job_id": jid2, "dry_run": True, "status": "submitted",
                                     "applied_date": "2026-07-22"})
        # live but failed -> excluded
        jid3, _ = db.upsert_job(conn, {"source": "s", "company": "Fail", "title": "T", "url": "u3"})
        db.record_application(conn, {"job_id": jid3, "dry_run": False, "status": "failed",
                                     "applied_date": "2026-07-22"})
    with db.connect(tmpdb) as conn:
        pending = db.applications_needing_verification(conn, since_days=2, today_str="2026-07-22")
    companies = {r["company"] for r in pending}
    assert companies == {"Acme"}


def test_needs_verification_respects_since_days(tmpdb):
    with db.connect(tmpdb) as conn:
        _live_submitted(conn, "Old", applied_date="2026-07-01")
        _live_submitted(conn, "Recent", applied_date="2026-07-22")
    with db.connect(tmpdb) as conn:
        pending = db.applications_needing_verification(conn, since_days=2, today_str="2026-07-22")
    assert {r["company"] for r in pending} == {"Recent"}


def test_mark_verified_flips_state_and_is_excluded_next_time(tmpdb):
    with db.connect(tmpdb) as conn:
        app_id = _live_submitted(conn, "Acme")
    with db.connect(tmpdb) as conn:
        db.mark_verified(conn, app_id, True, "verified conf=0.90: subject", "<abc@mail>")
    with db.connect(tmpdb) as conn:
        row = db.get_application(conn, app_id)
        assert row["verified"] == 1
        assert row["confirmation_msgid"] == "<abc@mail>"
        assert "0.90" in row["verify_note"]
        # Now excluded from the needs-verification set (idempotent).
        pending = db.applications_needing_verification(conn, since_days=5, today_str="2026-07-22")
        assert app_id not in {r["id"] for r in pending}


def test_mark_verified_can_clear(tmpdb):
    with db.connect(tmpdb) as conn:
        app_id = _live_submitted(conn, "Acme")
        db.mark_verified(conn, app_id, True, "n", "m")
        db.mark_verified(conn, app_id, False, None, None)
        row = db.get_application(conn, app_id)
    assert row["verified"] == 0


def test_needs_verification_default_window_is_widened_to_14_days(tmpdb):
    """Regression: the default lookback (was 2 days) meant a still-unverified
    submitted row that aged out of the window was NEVER re-checked again. A
    5-day-old row must still be returned WITHOUT the caller specifying
    since_days explicitly."""
    with db.connect(tmpdb) as conn:
        _live_submitted(conn, "FiveDaysAgo", applied_date="2026-07-17")
    with db.connect(tmpdb) as conn:
        pending = db.applications_needing_verification(conn, today_str="2026-07-22")
    assert {r["company"] for r in pending} == {"FiveDaysAgo"}
