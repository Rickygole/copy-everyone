"""Pure tests for CAPTCHA / login-wall hard-block detection (apply/classify.py).

No browser needed: classify_hard_block operates on already-fetched HTML
strings, exactly as _driver.drive_form calls it against page.content().
"""

from pathlib import Path

from careerops.apply import classify

FIX = Path(__file__).parent / "fixtures" / "apply"


# ------------------------------- CAPTCHA detection -------------------------- #

def test_detect_captcha_challenge_text():
    for html in [
        "<p>Please select all images with traffic lights.</p>",
        "<h1>Verify you are human before continuing.</h1>",
        "<div>Checking your browser before accessing this site.</div>",
        "<p>We have detected unusual traffic from your network.</p>",
        "<p>Protected by DataDome.</p>",
    ]:
        assert classify.detect_captcha(html), f"expected CAPTCHA signal in {html!r}"
    block = classify.classify_hard_block(
        "<h1>Verify you are human before continuing.</h1>")
    assert block is not None
    assert block.kind == "captcha"
    assert "human 10-second step required" in block.note


def test_no_false_positive_captcha_on_plain_greenhouse_form():
    html = (FIX / "greenhouse_form.html").read_text()
    assert classify.detect_captcha(html) is None
    assert classify.classify_hard_block(html) is None


# --------------------------------------------------------------------------- #
# Regression: a bare recaptcha/hcaptcha iframe or widget CLASS (g-recaptcha,
# h-captcha, cf-turnstile) must NOT, by itself, be treated as a block. This is
# the exact false-positive that made every Greenhouse/Ashby form (which embeds
# an invisible reCAPTCHA v3 for background bot-risk scoring, no interaction)
# hard-block before filling a single field. Distinguishing an invisible v3
# badge from a genuinely visible/blocking challenge requires the LIVE rendered
# page (see _driver._captcha_actively_blocking) -- a raw HTML string alone
# must never trigger a block on class/iframe presence.
# --------------------------------------------------------------------------- #

def test_no_false_positive_on_bare_recaptcha_iframe():
    html = '<div><iframe src="https://www.google.com/recaptcha/api2/anchor?k=abc"></iframe></div>'
    assert classify.detect_captcha(html) is None
    assert classify.classify_hard_block(html) is None


def test_no_false_positive_on_bare_hcaptcha_iframe():
    html = '<iframe src="https://newassets.hcaptcha.com/captcha/v1/xyz/static/hcaptcha.html">'
    assert classify.detect_captcha(html) is None


def test_no_false_positive_on_bare_g_recaptcha_widget_class():
    html = '<form><div class="g-recaptcha" data-sitekey="abc"></div></form>'
    assert classify.detect_captcha(html) is None


def test_no_false_positive_on_bare_hcaptcha_widget_class():
    html = '<div class="h-captcha" data-sitekey="abc"></div>'
    assert classify.detect_captcha(html) is None


def test_no_false_positive_on_bare_cloudflare_turnstile_class():
    html = '<div class="cf-turnstile" data-sitekey="abc"></div>'
    assert classify.detect_captcha(html) is None


def test_no_false_positive_on_invisible_v3_fixture():
    html = (FIX / "captcha_invisible_v3_form.html").read_text()
    assert classify.detect_captcha(html) is None
    assert classify.classify_hard_block(html) is None


def test_no_false_positive_captcha_on_empty_or_none():
    assert classify.detect_captcha("") is None
    assert classify.detect_captcha(None) is None


# --------------------------- login/account wall detection ------------------- #

def test_detect_sign_in_to_apply():
    html = "<p>Please sign in to apply for this role.</p>"
    assert classify.detect_login_wall(html)
    block = classify.classify_hard_block(html)
    assert block is not None
    assert block.kind == "login_wall"
    assert "human 10-second step required" in block.note


def test_detect_create_account_to_apply():
    html = "<div>You must create an account to apply to this job.</div>"
    assert classify.detect_login_wall(html)


def test_detect_workday_auth_wall():
    html = ('<a href="https://acme.myworkday.com/acme/login.htmld?signin=true">'
            "Sign In</a><p>Create Account to continue applying via Workday.</p>")
    assert classify.detect_login_wall(html)


def test_no_false_positive_login_wall_on_plain_form():
    html = (FIX / "greenhouse_form.html").read_text()
    assert classify.detect_login_wall(html) is None


# ------------------------------ priority ordering ---------------------------- #

def test_captcha_takes_priority_over_login_wall_when_both_present():
    html = ('<p>Verify you are human before continuing.</p>'
            '<p>Please sign in to apply.</p>')
    block = classify.classify_hard_block(html)
    assert block is not None
    assert block.kind == "captcha"


# --------------------------- SMS/phone verification detection --------------- #
# This pipeline only auto-fetches EMAIL verification codes (verify_code.py).
# detect_sms_verification lets the driver bail out of an SMS/phone code step
# immediately instead of polling for a code that can never arrive.

def test_detect_sms_texted_code():
    html = "<p>We texted a verification code to your phone number ending in 1904.</p>"
    assert classify.detect_sms_verification(html)


def test_detect_sms_signal_phrase_variants():
    for html in [
        "<p>Enter the code sent to your phone.</p>",
        "<p>We will send you a text message with a verification code.</p>",
        "<p>Please complete phone verification to continue.</p>",
        "<p>Verify your phone number below.</p>",
        "<div>Check your SMS for the code.</div>",
        "<p>We will call or text you a code.</p>",
        "<p>A one-time passcode will be sent via SMS to your registered number.</p>",
    ]:
        assert classify.detect_sms_verification(html), f"expected SMS signal in {html!r}"


def test_no_false_positive_sms_on_email_code_wording():
    html = (FIX / "verification_code_form.html").read_text()
    assert classify.detect_sms_verification(html) is None


def test_no_false_positive_sms_on_plain_greenhouse_form():
    html = (FIX / "greenhouse_form.html").read_text()
    assert classify.detect_sms_verification(html) is None


def test_no_false_positive_sms_on_empty_or_none():
    assert classify.detect_sms_verification("") is None
    assert classify.detect_sms_verification(None) is None


def test_sms_verification_form_fixture_detected():
    html = (FIX / "sms_verification_form.html").read_text()
    assert classify.detect_sms_verification(html)


def test_text_message_consent_is_not_sms_verification():
    # A CONSENT to receive text-message updates about the application is NOT an
    # SMS verification code. Must not be flagged (would wrongly route the whole
    # application to needs_human). Proven live: Abridge.
    consents = [
        "Check Yes or No to indicate your agreement to receive text message "
        "updates from Abridge AI Inc regarding your job application. Frequency "
        "may vary. Message and data rates may apply. Reply STOP to opt out.",
        "Do you consent to receive SMS updates about your application?",
        "I agree to receive text messages regarding recruiting.",
    ]
    for html in consents:
        assert classify.detect_sms_verification(html) is None, html
