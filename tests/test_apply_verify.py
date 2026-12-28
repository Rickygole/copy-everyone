"""Pure-logic tests for post-submit verification and validation detection.

These never touch a browser or a network; they operate on HTML/text strings so
the honesty guardrails (no false 'submitted', catch validation errors) are
locked down deterministically.
"""

from pathlib import Path

from careerops.apply import base

FIX = Path(__file__).parent / "fixtures" / "apply"


# --------------------------- success-signal detection ---------------------- #

def test_detect_success_common_phrases():
    for text in [
        "Thank you for applying!",
        "We have received your application.",
        "Your application was submitted.",
        "Application successfully submitted.",
        "Thanks for applying — we'll be in touch.",
    ]:
        ok, phrase = base.detect_success_signal(text)
        assert ok, f"expected success for {text!r}"
        assert phrase


def test_detect_success_negative():
    for text in [
        "Please complete the form below.",
        "Submit your application to continue.",  # imperative, not a confirmation
        "",
        "An error occurred while processing your request.",
    ]:
        ok, _ = base.detect_success_signal(text)
        assert not ok, f"did not expect success for {text!r}"


def test_success_from_thanks_fixture():
    html = (FIX / "thanks.html").read_text()
    ok, phrase = base.detect_success_signal(html)
    assert ok and "thank you for applying" in phrase.lower()


def test_url_indicates_success():
    assert base.url_indicates_success("https://jobs.lever.co/acme/123/thanks")
    assert base.url_indicates_success("https://x.io/application-received")
    assert not base.url_indicates_success("https://jobs.lever.co/acme/123/apply")


def test_verify_submission_requires_positive_signal():
    # No signal at all -> not verified (the core anti-false-positive guarantee).
    ok, _ = base.verify_submission("Loading...", "https://site/apply", "https://site/apply")
    assert not ok

    # Confirmation text -> verified.
    ok, sig = base.verify_submission("Thank you for applying!", "https://site/apply",
                                     "https://site/apply")
    assert ok and sig

    # URL moved into a confirmation state -> verified.
    ok, sig = base.verify_submission("", "https://site/thanks", "https://site/apply")
    assert ok and "thanks" in sig


def test_verify_submission_same_url_no_text_is_unverified():
    # URL unchanged and no text -> must NOT be treated as success.
    ok, _ = base.verify_submission("", "https://site/apply", "https://site/apply")
    assert not ok


# --------------------------------------------------------------------------- #
# RED-TEAM REGRESSION (FIX 4): a SUCCESS_SIGNALS phrase match with no
# change-detection produced a false 'submitted' when the matched phrase was
# just static page chrome/boilerplate that was ALREADY on the page before the
# click (e.g. "we'll be in touch" in a footer/EEO notice). Passing
# ``page_text_before`` (the pre-click page text) now requires the matched
# signal to be NEWLY present; a phrase that was there both before and after a
# no-op submit must NOT count, while a genuinely new confirmation still does.
# --------------------------------------------------------------------------- #

def test_verify_submission_rejects_preexisting_boilerplate_signal():
    # Static page chrome carrying "we'll be in touch" both BEFORE and AFTER a
    # no-op submit click (e.g. a validation failure that just re-rendered the
    # same page) must NOT be read as a successful submission.
    before = ("Apply now. Questions about our process? We'll be in touch if "
              "you have any questions before your interview.")
    after = before  # unchanged -- the click was a no-op (nothing was submitted)
    ok, sig = base.verify_submission(after, "https://site/apply", "https://site/apply",
                                     page_text_before=before)
    assert not ok, sig


def test_verify_submission_accepts_genuinely_new_confirmation_text():
    # The SAME boilerplate persists, but a genuinely NEW confirmation phrase
    # ("thank you for applying") that was absent before the click and present
    # after it must still count as a verified success.
    before = ("Apply now. Questions about our process? We'll be in touch if "
              "you have any questions before your interview.")
    after = before + " Thank you for applying! We have received your application."
    ok, sig = base.verify_submission(after, "https://site/apply", "https://site/apply",
                                     page_text_before=before)
    assert ok and "thank you for applying" in sig.lower()


def test_verify_submission_without_before_text_falls_back_but_flags_unverified():
    # Backward-compatible default (no page_text_before supplied): still
    # returns True for a matching phrase (unchanged behavior for callers that
    # have not been upgraded to pass it), but the signal description flags it
    # as unverified against change so this is distinguishable in logs.
    ok, sig = base.verify_submission("Thank you for applying!", "https://site/apply",
                                     "https://site/apply")
    assert ok
    assert "unverified" in sig.lower()


# --------------------------- validation-error detection -------------------- #

def test_detect_validation_errors_from_fixture():
    html = (FIX / "validation_error.html").read_text()
    errs = base.detect_validation_errors(html)
    joined = " ".join(errs).lower()
    assert errs
    assert "email is required" in joined or "is required" in joined
    assert any("correct" in e.lower() or "please" in e.lower() for e in errs)


def test_no_errors_on_clean_confirmation():
    html = (FIX / "thanks.html").read_text()
    assert base.detect_validation_errors(html) == []


def test_aria_invalid_detected():
    html = '<div><input aria-invalid="true"><span class="error">Bad value</span></div>'
    errs = base.detect_validation_errors(html)
    assert any("bad value" in e.lower() for e in errs)


# --------------------------------------------------------------------------- #
# Regression: a genuinely successful submit whose thank-you page still shows
# the benign "* indicates a required field" legend must NEVER be reported as a
# validation error (false 'failed' outcome for a real success). Success
# detection must win.
# --------------------------------------------------------------------------- #

def test_benign_required_field_legend_is_not_an_error():
    html = "<h1>Thank you for applying</h1><p>* indicates a required field</p>"
    assert base.detect_validation_errors(html) == []


def test_benign_required_fields_legend_plural_is_not_an_error():
    html = ("<h1>Thank you for applying</h1>"
            "<p>Fields marked with an asterisk (*) are required</p>")
    assert base.detect_validation_errors(html) == []


def test_success_wins_over_benign_legend_on_thank_you_page():
    html = "<h1>Thank you for applying</h1><p>* indicates a required field</p>"
    # No validation error reported...
    assert base.detect_validation_errors(html) == []
    # ...and the success signal (what the driver checks FIRST, before ever
    # looking at detect_validation_errors) is positive.
    ok, _ = base.verify_submission(html, "https://ats.example/thanks",
                                   "https://ats.example/apply")
    assert ok is True


# --------------------------------------------------------------------------- #
# Regression: security-code prompt / per-field "*" marker must NEVER be
# misread as a validation error (root cause of every live Greenhouse
# application being recorded 'failed' right after Greenhouse emailed a real
# security code).
# --------------------------------------------------------------------------- #

def test_looks_like_code_prompt_matches_common_ats_phrasing():
    for text in [
        "Please provide the security code we emailed you below to continue.",
        "We just sent you an email containing a security code.",
        "Enter the code we emailed you to continue with your application.",
        "Check your email for a code and enter it below.",
        "We've emailed you a verification code.",
        # Real Greenhouse split-OTP wording (ground truth from a live
        # screenshot): a passive "code was sent to <email>" clause plus an
        # "enter the N-character code" instruction naming the segmented
        # widget by its box count, with no "we emailed/sent you" phrasing.
        "A verification code was sent to jane@example.com. To submit your "
        "application, enter the 8-character code to confirm you are a human.",
    ]:
        assert base.looks_like_code_prompt(text), f"expected code prompt for {text!r}"


def test_looks_like_code_prompt_negative():
    for text in [
        "Please enter your email address.",
        "Zip code is required.",
        "",
    ]:
        assert not base.looks_like_code_prompt(text)


def test_security_code_page_is_not_a_validation_error():
    # Realistic Greenhouse-shaped security-code step: per-field "*" required
    # markers (class="required"), the "* indicates a required field" legend,
    # and the code-prompt instructional copy -- none of this is an error.
    html = (
        '<div class="field required">'
        '<label for="account_security_code">Security code '
        '<span class="required">*</span></label>'
        '<input type="text" id="account_security_code" '
        'name="account[security_code]" required>'
        '</div>'
        '<p>We just sent you an email containing a security code. Please '
        'provide the security code we emailed you below to continue with '
        'your application.</p>'
        '<p class="required-legend">* indicates a required field</p>'
    )
    assert base.detect_validation_errors(html) == []


def test_bare_required_asterisk_marker_is_not_an_error():
    # A per-field asterisk marker wrapped in a "required"-named class (a
    # common, purely decorative convention) must never surface as an error by
    # itself -- only real error/invalid/danger/alert signals should.
    html = ('<div class="field required">'
            '<label>Email <span class="required">*</span></label>'
            '<input type="email" id="email" required>'
            '</div>')
    assert base.detect_validation_errors(html) == []


def test_real_required_field_error_still_detected_alongside_legend():
    # A genuine validation failure (aria-invalid + role=alert) must still be
    # caught even on a page that ALSO shows the benign legend elsewhere.
    html = (
        '<p>* indicates a required field</p>'
        '<div class="field">'
        '<input aria-invalid="true">'
        '<span class="field-error">Email is required</span>'
        '</div>'
    )
    errs = base.detect_validation_errors(html)
    assert any("email is required" in e.lower() for e in errs)


# --------------------------------------------------------------------------- #
# Regression: the real 11-job "VALIDATION_VISIBLE" incident (Reddit, WHOOP,
# Torc Robotics x2, GRVTY, Binance x2, OpenX, Match Group, Veo, Hive) -- every
# job's pre-submit gate reported "N validation error(s) already visible on the
# page pre-submit" even though the LIVE DOM, fetched and inspected directly
# from each real posting, proved every one was a false positive: none was a
# real, currently-blocking field error. Each pattern below is the EXACT
# boilerplate/markup captured live that produced one of those false
# positives.
# --------------------------------------------------------------------------- #

def test_lever_resume_oversize_boilerplate_is_not_an_error():
    # Verbatim from EVERY Lever posting checked (WHOOP, Binance x2, OpenX,
    # Match Group, Veo, Hive, Agile Defense) -- present from initial page
    # load, gated by a CSS class this function cannot evaluate, and NEVER an
    # actual triggered oversize condition for our normal-sized résumé.
    html = (
        '<span class="resume-upload-oversize">'
        '<p class="error-message">File exceeds the maximum upload size of '
        '<b>100MB</b>. Please try a smaller size.</p></span>'
    )
    assert base.detect_validation_errors(html) == []


def test_lever_hidden_card_json_custom_question_text_is_not_an_error():
    # Verbatim shape from Binance (jobs.lever.co/binance/61081858-...): a
    # custom question's own PROMPT, embedded as JSON in a hidden input's
    # value attribute, legitimately contains "please provide" -- never an
    # error.
    html = (
        '<input type="hidden" value="{&quot;fields0&quot;:{&quot;text&quot;:'
        '&quot;If you have one, please provide your Telegram, Skype and/or '
        'WeChat ID or Whatsapp no.&quot;}}" name="cards[x][baseTemplate]">'
        '<div>ok</div>'
    )
    assert base.detect_validation_errors(html) == []


def test_greenhouse_label_question_text_is_not_an_error():
    # Verbatim from Reddit (job-boards.greenhouse.io/reddit/8029120): a
    # completely normal screener question whose own wording opens with
    # "Please provide" -- duplicated onto aria-label the same way Greenhouse
    # always does.
    html = (
        '<label id="q-label" for="q" class="label label">Please provide the '
        'name of your current (or most recent) company'
        '<span aria-hidden="true">*</span></label>'
        '<input id="q" aria-label="Please provide the name of your current '
        '(or most recent) company" type="text" required>'
    )
    assert base.detect_validation_errors(html) == []


def test_greenhouse_legend_and_description_attr_question_text_is_not_an_error():
    # Verbatim shape from Torc Robotics (job-boards.greenhouse.io/
    # torcrobotics/8567705002): a checkbox GROUP's own <legend> question, and
    # Greenhouse's redundant per-checkbox `description="..."` attribute
    # mirroring it -- both legitimately open with "please provide".
    html = (
        '<fieldset class="checkbox"><legend class="label checkbox__description">'
        'If you checked any of the boxes above, then please provide '
        'additional information regarding your immigration and residency '
        'status.<span class="required">*</span></legend>'
        '<input type="checkbox" required '
        'description="If you checked any of the boxes above, then please '
        'provide additional information regarding your immigration and '
        'residency status."></fieldset>'
    )
    assert base.detect_validation_errors(html) == []


def test_greenhouse_question_description_helptext_is_not_an_error():
    # Verbatim shape from GRVTY (job-boards.greenhouse.io/grvty/
    # jobs/4273921009): Greenhouse's dedicated help-text container for a
    # question, legitimately instructing "please provide ...".
    html = (
        '<div id="q-description" class="question-description">'
        '<p>Please provide your current mailing address. This information '
        'will be kept confidential.</p></div>'
    )
    assert base.detect_validation_errors(html) == []


def test_office_spellcheck_class_is_not_an_error():
    # Verbatim from Torc Robotics: Microsoft Word/Office's own spell-checker
    # squiggly-underline markup, surviving in a job DESCRIPTION pasted from
    # Word, flags the company's own "Torc'rs" team-member slang -- nothing to
    # do with form validation, even though the class name contains "error".
    html = ('<span class="NormalTextRun SpellingErrorV2Themed">'
            "Torc'rs</span>")
    assert base.detect_validation_errors(html) == []


# --------------------------------------------------------------------------- #
# RED-TEAM REGRESSION (FIX 10): _LABEL_TEXT_RE used to blank EVERY <label>/
# <legend>'s inner text unconditionally, including a real error nested
# directly inside one (e.g. `<label class="error">Please enter a valid email
# address</label>`), blinding it to both the structural parser and the
# ERROR_SIGNALS phrase scan. A label/legend that is itself error-flagged (own
# error/invalid/danger class, or a nested role=alert/aria-invalid child) must
# now be left untouched; a normal, benign question-text label must still be
# scrubbed (no false positive).
# --------------------------------------------------------------------------- #

def test_error_class_label_is_detected_not_blinded():
    html = '<label class="error">Please enter a valid email address</label>'
    errs = base.detect_validation_errors(html)
    assert any("valid email" in e.lower() for e in errs), errs


def test_normal_label_still_scrubbed_no_false_positive():
    html = '<label>First name</label><input type="text" name="first_name">'
    assert base.detect_validation_errors(html) == []


def test_legend_with_error_class_is_detected_not_blinded():
    html = ('<fieldset><legend class="error">This field is required'
            '</legend><input type="text"></fieldset>')
    errs = base.detect_validation_errors(html)
    assert any("required" in e.lower() for e in errs), errs


def test_label_wrapping_nested_alert_child_is_detected_not_blinded():
    html = ('<label>Email<span role="alert">Please enter a valid email'
            '</span></label>')
    errs = base.detect_validation_errors(html)
    assert any("valid email" in e.lower() for e in errs), errs


def test_none_of_the_false_positives_blind_a_real_error_on_the_same_page():
    # All five real false-positive patterns above, PLUS one genuine
    # aria-invalid/role=alert error on the SAME page -- the genuine error must
    # still be caught (the gate is tightened, never blinded).
    html = (
        '<span class="resume-upload-oversize"><p class="error-message">File '
        'exceeds the maximum upload size of <b>100MB</b>. Please try a '
        'smaller size.</p></span>'
        '<input type="hidden" value="{&quot;text&quot;:&quot;please provide '
        'your Telegram&quot;}" name="cards[x][baseTemplate]">'
        '<label for="q">Please provide the name of your current employer'
        '<span aria-hidden="true">*</span></label>'
        '<legend class="label">Please provide additional information.</legend>'
        '<div class="question-description"><p>Please provide your current '
        'mailing address.</p></div>'
        '<span class="NormalTextRun SpellingErrorV2Themed">Torc\'rs</span>'
        '<div class="field">'
        '<input aria-invalid="true">'
        '<span class="field-error">Email is required</span>'
        '</div>'
    )
    errs = base.detect_validation_errors(html)
    assert any("email is required" in e.lower() for e in errs)
    joined = " ".join(errs).lower()
    assert "exceeds the maximum upload size" not in joined
    assert "telegram" not in joined
    assert "current employer" not in joined
    assert "additional information" not in joined
    assert "mailing address" not in joined
    assert "torc" not in joined
