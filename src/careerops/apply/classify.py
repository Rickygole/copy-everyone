"""Hard-form detection: CAPTCHA / bot-challenge and login/account-required walls.

These are the forms the pipeline must NEVER attempt to solve or click through --
detecting one here stops ``_driver.drive_form`` before it fills a single field or
(worse) clicks submit into a challenge. Detection is pure (operates on already-
fetched HTML), so it is unit-tested directly against static fixtures; the driver
calls it against the live page's ``page.content()``.

On a positive match the caller is expected to:
  * capture a screenshot (proof for the human),
  * return ``ApplyResult(status="needs_human", hard_block=<kind>, note=<note>)``,
  * stop that job immediately -- no retry (see orchestrate._apply_with_retries).

IMPORTANT -- CAPTCHA static detection is TEXT-ONLY, deliberately:
Nearly every modern ATS form (Greenhouse, Ashby) embeds an invisible reCAPTCHA
v3 (background bot-risk scoring: no challenge, no interaction, the form fills
and submits fine) whose iframe + widget div/badge are ALWAYS present in the
HTML. Matching on the mere PRESENCE of a recaptcha/hcaptcha iframe or widget
class (as this module used to) is a false positive that hard-blocks EVERY
such form before a single field is filled. A raw HTML string cannot tell an
invisible v3 badge from a genuinely visible, blocking v2 checkbox/challenge --
that requires the LIVE rendered page (computed visibility + bounding box), so
that distinction is made by ``_driver._captcha_actively_blocking`` (checked
against the live ``page``, not this module) at the driver's hard-block gate.
This module only matches unambiguous VISIBLE-challenge TEXT that a real bot
wall shows a human ("select all images with...", "verify you are human", a
Cloudflare/Datadome interstitial, "complete the security check", ...) -- text
that only appears when a challenge is actually being presented.
"""

from __future__ import annotations

import re
from typing import NamedTuple

# --------------------------------------------------------------------------- #
# CAPTCHA / bot-challenge signals.
#
# Text-only: presence of a recaptcha/hcaptcha iframe or widget class (g-recaptcha,
# h-captcha, cf-turnstile, ...) is NOT matched here -- those are used for both
# invisible v3 (background-only, no interaction) and genuinely visible/blocking
# challenges alike, and a raw HTML string cannot tell them apart. That visibility
# distinction is made live, against the rendered page, by
# ``_driver._captcha_actively_blocking``.
# --------------------------------------------------------------------------- #

_CAPTCHA_TEXT_RE = re.compile(
    r'select all (?:the )?(?:images|squares) (?:with|that)|'
    r'verify (?:that )?you(?:\'re| are) (?:a )?human|'
    r"i'?m not a robot|"
    r'checking your browser before accessing|'
    r'complete the (?:captcha|security check)|solve the puzzle|'
    r'additional verification required|'
    r'this (?:request|site) (?:has been|is) (?:flagged|blocked)|'
    r'unusual traffic (?:from|has been detected)|'
    r'\bdatadome\b',
    re.IGNORECASE)


def detect_captcha(html: str) -> str | None:
    """Return a short signal description if `html` shows a CAPTCHA/bot-challenge, else None.

    Only matches genuinely-blocking CHALLENGE text (see module docstring) --
    the bare presence of a recaptcha/hcaptcha iframe or widget class is NOT a
    signal here (that would false-positive on every invisible reCAPTCHA v3
    embed, which is the common case on Greenhouse/Ashby forms).
    """
    if not html:
        return None
    m = _CAPTCHA_TEXT_RE.search(html)
    if m:
        return f"CAPTCHA/challenge text detected ({m.group(0)!r})"
    return None


# --------------------------------------------------------------------------- #
# Login / account-required wall signals.
# --------------------------------------------------------------------------- #

_LOGIN_WALL_RE = re.compile(
    r'sign in to apply|log in to apply|sign in to continue applying|'
    r'you must (?:sign in|log in|create an account) (?:to apply|to continue)|'
    r'please (?:sign in|log in) to (?:apply|continue)|'
    r'create an account to apply|register (?:an account )?to apply|'
    r'create your account to (?:apply|continue)|'
    r'login required to apply',
    re.IGNORECASE)

# Workday's own auth wall ("Sign In" / "Create Account" gating an apply flow
# hosted on myworkday.com).
_WORKDAY_AUTH_RE = re.compile(
    r'myworkday\.com[^"\']*(?:signin|login)|'
    r'workday[^.]{0,20}(?:sign in|create account)[^.]{0,40}(?:apply|continue)|'
    r'create account[^.]{0,40}apply.{0,10}workday',
    re.IGNORECASE)


def detect_login_wall(html: str) -> str | None:
    """Return a short signal description if `html` shows a login/account-required wall."""
    if not html:
        return None
    m = _LOGIN_WALL_RE.search(html)
    if m:
        return f"login/account wall detected ({m.group(0)!r})"
    m = _WORKDAY_AUTH_RE.search(html)
    if m:
        return f"Workday auth wall detected ({m.group(0)!r})"
    return None


# --------------------------------------------------------------------------- #
# SMS / phone verification-code signals.
#
# This pipeline only auto-fetches EMAILED verification codes (see verify_code.py
# / verify_email.py). A code texted to a phone can never be retrieved, so a form
# that says it will text/call/SMS a code must be routed straight to needs_human
# instead of polling `code_timeout` seconds for a code that will never arrive.
# --------------------------------------------------------------------------- #

_SMS_VERIFICATION_RE = re.compile(
    r"cod(?:e)?\s+(?:has\s+been\s+|was\s+)?sent\s+to\s+your\s+(?:phone|mobile|cell)|"
    r"(?:sen(?:d|t|ding)|text(?:ed|ing)?)\s+(?:you\s+)?(?:a\s+)?(?:\w+\s+){0,2}"
    r"(?:code|pin|passcode)\s+(?:to\s+)?(?:your\s+)?(?:phone|mobile|cell)"
    r"(?:\s*number)?|"
    r"we\s+(?:have\s+|will\s+)?text(?:ed)?\s+you\s+(?:a\s+)?(?:code|pin|passcode)|"
    # A "text message WITH a code/pin" is a verification step; a bare "text
    # message" is NOT -- it is almost always a CONSENT opt-in ("consent to
    # receive text message updates about your application", Abridge). Require a
    # nearby code/pin (allowing a couple of intervening words, e.g. "text
    # message with a VERIFICATION code") so a consent checkbox is never
    # mis-flagged as an SMS code requirement (which routes the whole application
    # to needs_human).
    r"text\s+message\s+with\s+(?:a\s+)?(?:\w+\s+){0,2}(?:code|pin|passcode)|"
    # Likewise bare "sms" alone matches "receive SMS updates" (a consent). Only
    # treat SMS as a verification step when a code/pin/verify term sits within a
    # short window on EITHER side ("Check your SMS for the code", "a one-time
    # passcode ... via SMS"); "receive SMS updates" then never matches.
    r"\bsms\b.{0,30}(?:code|pin|passcode|otp|verif\w*)|"
    r"(?:code|pin|passcode|otp|verif\w*|one[\s-]?time)\b.{0,30}\bsms\b|"
    r"phone\s+verification|"
    r"verify\s+(?:your\s+)?phone(?:\s+number)?|"
    r"enter\s+the\s+code\s+(?:we\s+)?(?:sent|texted)\s+(?:to\s+)?(?:your\s+)?"
    r"(?:phone|mobile|cell)\s*(?:number)?|"
    r"one[\s-]*time\s*(?:pass\s*code|pin|code)\s+(?:via|by)\s+(?:sms|text)|"
    r"call\s+or\s+text\s+you\s+a\s+code",
    re.IGNORECASE)


def detect_sms_verification(html: str) -> str | None:
    """Return a short signal description if `html` requires an SMS/phone-texted
    verification code, else None.

    This pipeline only supports EMAIL verification codes (verify_code.py polls
    the file handoff + the applicant's Gmail INBOX). Detecting an SMS/phone step
    lets the driver bail out immediately -- rather than blocking for
    `code_timeout` seconds waiting on a code that can never be fetched.
    """
    if not html:
        return None
    m = _SMS_VERIFICATION_RE.search(html)
    if m:
        return f"SMS/phone verification signal detected ({m.group(0)!r})"
    return None


class HardBlock(NamedTuple):
    kind: str   # "captcha" | "login_wall" | "sms_verification"
    note: str   # human-readable note, threaded straight into ApplyResult.note


def classify_hard_block(html: str) -> HardBlock | None:
    """Classify a live page's HTML as a hard block drive_form must NEVER attempt.

    Checked in priority order: CAPTCHA first (the more specific / highest-signal
    case), then a login/account-required wall, then an SMS/phone verification
    requirement. Returns None if none is present, in which case the driver
    proceeds with its normal fill/submit flow.

    Checking SMS here (not just deep inside the post-submit code-field flow)
    matters for TIMING: some ATS forms reveal the "we'll text you a code"
    notice in the page's initial HTML (present but visually hidden until the
    form is submitted), well before any field is filled. Classifying it as a
    hard block at this stage lets ``drive_form`` bail out immediately -- before
    ever starting the (potentially tens-of-seconds) fill / resume-upload /
    submit sequence -- instead of only discovering it after paying that full
    cost and then still polling `code_timeout` seconds for a code that can
    never arrive via email.
    """
    sig = detect_captcha(html)
    if sig:
        return HardBlock(kind="captcha",
                         note=f"CAPTCHA — human 10-second step required ({sig})")
    sig = detect_login_wall(html)
    if sig:
        return HardBlock(kind="login_wall",
                         note=f"login/account wall — human 10-second step required ({sig})")
    sig = detect_sms_verification(html)
    if sig:
        return HardBlock(kind="sms_verification",
                         note=f"SMS/phone code required — email-only supported ({sig})")
    return None
