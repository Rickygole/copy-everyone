"""Generic Playwright form-fill driver shared by the ATS flows.

Playwright is imported lazily so the package loads without it. If Playwright is
not installed, drive_form returns ApplyResult(status='needs_human') describing
the fill plan, so the pipeline still records what it *would* do.

Honesty guarantees enforced here:
  * A real submit is clicked ONLY when guardrails.submit_allowed() returns True.
  * Before clicking submit, required fields are validated (empty ones abort with
    status='needs_human' — no blind click on an invalid form).
  * After clicking submit, success is VERIFIED (confirmation text or a URL move
    into a confirmation state) before ever returning status='submitted'.
    Visible validation errors -> status='failed'. No positive signal ->
    status='needs_human'. We never report a false 'submitted'.
  * A screenshot is always captured to data/logs/screenshots/<company>-<id>.png
    for both success and failure, so every run is auditable.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from . import classify
from .base import (
    ApplyResult,
    answer_for_field,
    derive_keywords,
    detect_validation_errors,
    extract_form_fields,
    is_edu_end_year_label,
    is_edu_start_year_label,
    is_highest_education_level_question,
    is_writing_sample_label,
    looks_like_code_prompt,
    map_label_to_value,
    reference_slot_and_field,
    verify_submission,
)

log = logging.getLogger(__name__)


@dataclass
class FormSpec:
    ats: str
    # CSS selectors (best-effort; ATS DOMs change). Used as hints, not guarantees.
    resume_input: str
    submit_button: str
    # Selector for question containers with a <label> + input/select/textarea.
    field_container: str = "div, fieldset"
    # Optional extra selectors that identify a confirmation/thank-you element.
    success_selector: str | None = None


def _playwright_available() -> bool:
    try:
        import playwright  # noqa: F401

        return True
    except Exception:
        return False


def _slug(s: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", (s or "").strip().lower())
    return s.strip("-") or "unknown"


def _screenshot_path(job: dict[str, Any]) -> str:
    """data/logs/screenshots/<company>-<jobid>.png (dir created)."""
    from .. import paths  # local import to avoid cycles

    company = _slug(str(job.get("company", "") or "company"))
    jobid = _slug(str(job.get("external_id") or job.get("id") or "job"))
    d = paths.LOGS_DIR / "screenshots"
    d.mkdir(parents=True, exist_ok=True)
    return str(d / f"{company}-{jobid}.png")


def _capture(page, path: str) -> str | None:
    try:
        page.screenshot(path=path, full_page=True)
        return path
    except Exception:
        try:
            page.screenshot(path=path)
            return path
        except Exception:
            return None


# Selectors for reCAPTCHA/hCaptcha CHALLENGE frames (the puzzle a human must
# solve) -- as opposed to the invisible v3 background risk-scoring frame/badge,
# which shares the same domain/classes but is never shown to a human.
_CAPTCHA_CHALLENGE_FRAME_SELECTORS = (
    'iframe[title*="recaptcha challenge" i]',
    'iframe[title*="challenge" i][src*="recaptcha" i]',
    'iframe[src*="hcaptcha.com/captcha" i]',
    'iframe[title*="hcaptcha challenge" i]',
)

# Selectors for the reCAPTCHA v2 / hCaptcha / Turnstile WIDGET container. This
# is only a block when it is genuinely visible AND not explicitly configured
# invisible (``data-size="invisible"``) -- an invisible v3 badge (e.g.
# ``.grecaptcha-badge``) uses the same family of classes but is never shown.
_CAPTCHA_WIDGET_SELECTORS = (".g-recaptcha", ".h-captcha", ".cf-turnstile")

_MIN_VISIBLE_CAPTCHA_PX = 20  # a real widget/challenge renders far larger than this


def _captcha_actively_blocking(page) -> str | None:
    """Return a signal string ONLY if a CAPTCHA challenge is genuinely VISIBLE
    and blocking on the live page right now, else ``None``.

    This is checked against the live, rendered ``page`` (not just its HTML
    text) because "is this actually shown to a human" is a rendering property
    (computed visibility + real on-screen size) that a raw HTML string cannot
    answer. Distinguishes:
      * An invisible reCAPTCHA v3 badge/widget (``data-size="invisible"``, or
        present but zero-sized / not visible -- e.g. ``.grecaptcha-badge``,
        typically ``visibility: hidden`` or parked off-screen) -- background
        risk-scoring only, no interaction possible or required. NEVER a block.
      * A genuinely visible, sized reCAPTCHA/hCaptcha challenge frame or
        widget (a checkbox or image-grid puzzle) -- DOES require a human.
      * Visible (rendered, not hidden) challenge/interstitial TEXT
        (``classify._CAPTCHA_TEXT_RE``) -- a Cloudflare/Datadome interstitial
        or similar full-page challenge.

    Never raises: any Playwright error here means "couldn't determine ->
    don't block" -- the honest post-submit ``verify_submission`` remains the
    backstop if a real challenge slips through undetected.
    """
    try:
        for sel in _CAPTCHA_CHALLENGE_FRAME_SELECTORS:
            try:
                el = page.query_selector(sel)
            except Exception:
                el = None
            if not el:
                continue
            try:
                if not el.is_visible():
                    continue
                box = el.bounding_box()
            except Exception:
                continue
            if box and box.get("width", 0) > _MIN_VISIBLE_CAPTCHA_PX \
                    and box.get("height", 0) > _MIN_VISIBLE_CAPTCHA_PX:
                return f"visible CAPTCHA challenge frame ({sel!r})"

        for sel in _CAPTCHA_WIDGET_SELECTORS:
            try:
                el = page.query_selector(sel)
            except Exception:
                el = None
            if not el:
                continue
            try:
                is_invisible = (el.get_attribute("data-size") or "").strip().lower() == "invisible"
            except Exception:
                is_invisible = False
            if is_invisible:
                continue  # explicitly invisible mode -- never a block
            try:
                if not el.is_visible():
                    continue
                box = el.bounding_box()
            except Exception:
                continue
            if box and box.get("width", 0) > _MIN_VISIBLE_CAPTCHA_PX \
                    and box.get("height", 0) > _MIN_VISIBLE_CAPTCHA_PX:
                return f"visible CAPTCHA widget ({sel!r})"

        # Full-page interstitial / challenge text -- page.inner_text("body")
        # reflects only what's actually rendered (display:none / hidden
        # elements are excluded), so this is a VISIBLE-text check, not a raw
        # HTML-source scan.
        try:
            body_text = page.inner_text("body")
        except Exception:
            body_text = ""
        m = classify._CAPTCHA_TEXT_RE.search(body_text or "")
        if m:
            return f"visible CAPTCHA/challenge text ({m.group(0)!r})"
    except Exception:
        return None
    return None


def _check_hard_block(page, shot_path: str, plan_url: str | None):
    """Classify the live page as a CAPTCHA / login-wall / SMS-verification hard block.

    Returns an ``ApplyResult(status="needs_human", hard_block=...)`` (with a
    screenshot already captured) if the page is a hard block drive_form must
    NEVER attempt to solve or click through, else ``None`` (proceed normally).
    Never raises: a classification failure just proceeds as "no block found"
    rather than wedging the whole apply attempt.

    CAPTCHA is checked FIRST, against the LIVE page via
    ``_captcha_actively_blocking`` -- not the static, HTML-text-only
    ``classify.detect_captcha`` -- so an invisible reCAPTCHA v3 (present on
    nearly every Greenhouse/Ashby form) never false-positives this gate.
    login_wall / sms_verification remain the unchanged, purely text-based
    ``classify`` checks -- they were never the problem.
    """
    try:
        captcha_sig = _captcha_actively_blocking(page)
    except Exception:
        captcha_sig = None
    if captcha_sig:
        shot = _capture(page, shot_path)
        return ApplyResult(
            status="needs_human",
            note=f"CAPTCHA — human 10-second step required ({captcha_sig})",
            hard_block="captcha", screenshot=shot,
            url=getattr(page, "url", None) or plan_url)

    try:
        html = page.content()
    except Exception:
        return None
    # classify.classify_hard_block still runs its own (text-only, non-iframe)
    # detect_captcha here too -- harmless defense-in-depth in case a genuinely
    # visible challenge's text is present in the static HTML but the live
    # visibility check above couldn't be evaluated (e.g. page.inner_text
    # raised). login_wall / sms_verification are unchanged, purely text-based.
    try:
        block = classify.classify_hard_block(html)
    except Exception:
        block = None
    if not block:
        return None
    shot = _capture(page, shot_path)
    return ApplyResult(status="needs_human", note=block.note, hard_block=block.kind,
                       screenshot=shot, url=getattr(page, "url", None) or plan_url)


def _mark_submit_clicked(job: dict[str, Any]) -> int | None:
    """Write-ahead marker: record a ``submit_clicked`` DB row for this job
    BEFORE the real submit button is clicked (anti double-submit).

    If the process crashes between the click and the final outcome being
    recorded, this row remains ``submit_clicked`` and ``guardrails.can_apply`` /
    ``db.already_applied`` refuse to re-submit the job until it is resolved --
    we would rather leave it flagged for a human to check than risk clicking
    submit a second time on a job that may already have gone through.

    Returns the marker row's id (to be finalized with the real outcome by the
    caller), or ``None`` if the job has no DB id or the write itself fails
    (never blocks the live apply attempt -- the click still proceeds).
    """
    job_id = job.get("id")
    if job_id is None:
        return None
    try:
        from .. import db  # local import to avoid cycles

        with db.connect() as conn:
            return db.mark_submit_clicked(conn, int(job_id))
    except Exception as e:
        # NEVER block the live click on a marker-write failure (fail safe) --
        # but this must NOT be silently swallowed: a lost write-ahead marker
        # is exactly the scenario that lets a crash mid-flight double-submit
        # on re-run, so make the failure loud (logged) even though we still
        # let the click proceed.
        log.error(
            "write-ahead submit_clicked marker FAILED for job_id=%s company=%r "
            "(%s: %s) -- proceeding with the click WITHOUT double-submit "
            "protection for this attempt",
            job_id, job.get("company"), type(e).__name__, e,
        )
        return None


def _selector_for(f: dict[str, Any]) -> str | None:
    """Build a Playwright CSS selector that targets a parsed field descriptor."""
    def esc(v: str) -> str:
        return v.replace("\\", "\\\\").replace('"', '\\"')

    if f.get("id"):
        # Target the id via an ATTRIBUTE selector, never a bare `#id`. Ashby (and
        # other React ATSs) use UUID ids that frequently START WITH A DIGIT
        # (e.g. "6c28351c-..."); a bare `#6c28...` is an INVALID CSS selector, so
        # the control could never be located and its required field (Phone Number
        # on Ashby) was left empty. `[id="..."]` is valid for ANY id value.
        return f'[id="{esc(f["id"])}"]'
    if f.get("name"):
        return f'{f["tag"]}[name="{esc(f["name"])}"]'
    if f.get("aria_label"):
        return f'{f["tag"]}[aria-label="{esc(f["aria_label"])}"]'
    if f.get("placeholder"):
        return f'{f["tag"]}[placeholder="{esc(f["placeholder"])}"]'
    return None


_FILLABLE = {"text", "email", "tel", "url", "number", "search", "textarea", "password"}


# JS that sets a control's value through the *native* value setter (the pattern
# React's input value-tracker requires) and dispatches input + change so React
# controlled components update their state. Used as the last-resort fill path.
_JS_SET_VALUE = """(el, value) => {
  const proto = (el.tagName === 'TEXTAREA')
    ? window.HTMLTextAreaElement.prototype
    : window.HTMLInputElement.prototype;
  const desc = Object.getOwnPropertyDescriptor(proto, 'value');
  if (desc && desc.set) { desc.set.call(el, value); } else { el.value = value; }
  el.dispatchEvent(new Event('input', { bubbles: true }));
  el.dispatchEvent(new Event('change', { bubbles: true }));
}"""


def _value_ok(loc, value: str) -> bool:
    """True if the control now holds `value` (exact, or contains for rich text)."""
    try:
        cur = loc.input_value(timeout=2000)
    except Exception:
        return False
    v = (value or "").strip()
    c = (cur or "").strip()
    return c == v or (v != "" and v in c)


def robust_fill(loc, value: str) -> str | None:
    """Fill a text-like control so the value STICKS on React forms.

    Tries three strategies in order and verifies the value took after each:
      1. ``fill()`` (fast; works for plain + most React inputs),
      2. ``click()`` + ``type()`` real keystrokes + input/change dispatch
         (for controlled inputs that ignore programmatic value assignment),
      3. native-setter + event dispatch via JS (React value-tracker pattern).

    Returns the name of the strategy that worked, or None if nothing stuck.
    """
    value = "" if value is None else str(value)

    # 1. fill()
    try:
        loc.fill(value, timeout=4000)
        if _value_ok(loc, value):
            return "fill"
    except Exception:
        pass

    # 2. real keystrokes
    try:
        loc.click(timeout=3000)
        for combo in ("Control+a", "Meta+a"):
            try:
                loc.press(combo, timeout=1000)
            except Exception:
                pass
        try:
            loc.press("Delete", timeout=1000)
        except Exception:
            pass
        loc.type(value, delay=8, timeout=8000)
        # Real keystrokes already fire input events; nudge `change` (fires on
        # blur in browsers) so React onChange/onBlur handlers commit the value.
        try:
            loc.dispatch_event("change")
        except Exception:
            pass
        if _value_ok(loc, value):
            return "type"
    except Exception:
        pass

    # 3. native setter + events (React tracker compatible)
    try:
        loc.evaluate(_JS_SET_VALUE, value)
        if _value_ok(loc, value):
            return "js"
    except Exception:
        pass

    return None


# --------------------------------------------------------------------------- #
# FIX 11: calendar/date-picker widget detection.
#
# A JS-driven calendar widget (flatpickr, react-datepicker, a readonly input
# backed by a popup calendar dialog, ...) is frequently rendered as an
# ordinary `type=text` input, so it passes straight into `_FILLABLE` and gets
# `.fill()`'d by `robust_fill` like any other text control. `.fill()` can set
# the raw DOM `.value` and have `_value_ok` read it back as "stuck" -- but the
# widget's OWN committed state (a paired React value / hidden ISO-date input
# the calendar's click handler actually populates) can stay EMPTY, since a
# real calendar widget expects a click-through, not a typed value. That is a
# FALSE "filled": the control looks answered to us but the ATS never received
# a value. We detect these and skip them entirely rather than drive a
# fragile full datepicker click-through -- an honest abstention (needs_human
# if required, harmlessly blank if not) beats a false positive. A plain
# `type=date` native browser widget is already excluded from `_FILLABLE`
# (never reaches this code at all) and a plain manual "type your own date"
# text input (no calendar JS attached) is UNAFFECTED -- only a control that
# actually names/classes itself as a calendar/date-picker widget matches.
# --------------------------------------------------------------------------- #
_DATEPICKER_CLASS_RE = re.compile(
    r"flatpickr|react-datepicker|ui-datepicker|\bdatepicker\b|date-picker|"
    r"calendar-input|\bpikaday\b", re.IGNORECASE)


def _is_datepicker_field(f: dict[str, Any]) -> bool:
    """Static (no live-DOM) datepicker check from a parsed field descriptor:
    a real native browser date widget (`type=date` -- defensive; already
    excluded from `_FILLABLE` so this rarely fires in practice) or an
    id/name/placeholder naming a known calendar-widget class/library."""
    if (f.get("type") or "").lower() == "date":
        return True
    hay = " ".join(str(f.get(k) or "") for k in ("id", "name", "placeholder"))
    return bool(_DATEPICKER_CLASS_RE.search(hay))


# Live-DOM fallback: classes are frequently added by the widget's OWN JS after
# render (not present in the static HTML `extract_form_fields` parsed), and a
# readonly text input naming a date/calendar concept is the classic tell of a
# "click to pick, don't type" widget.
_JS_IS_DATEPICKER_WIDGET = """(el) => {
  const cls = el.className || '';
  if (/flatpickr|react-datepicker|ui-datepicker|datepicker|date-picker|calendar-input|pikaday/i.test(cls))
    return true;
  const popup = (el.getAttribute('aria-haspopup') || '').toLowerCase();
  const nameish = (el.id || '') + ' ' + (el.name || '') + ' ' +
                  (el.getAttribute('aria-label') || '') + ' ' +
                  (el.getAttribute('placeholder') || '');
  if ((popup === 'dialog' || popup === 'grid' || popup === 'calendar') &&
      /date|calendar|dob|birth/i.test(nameish))
    return true;
  if (el.hasAttribute('readonly') && /date|calendar|dob|birth/i.test(nameish))
    return true;
  return false;
}"""


def _is_datepicker_widget(loc, f: dict[str, Any]) -> bool:
    """True if this control is a real interactive calendar/date-picker widget
    we cannot reliably fill via `.fill()` (FIX 11) -- cheap static descriptor
    check first, falling back to a live-DOM class/attribute check. Never
    raises: a check failure here means "couldn't tell -> don't special-case
    it", same as every other best-effort DOM probe in this module."""
    if _is_datepicker_field(f):
        return True
    try:
        return bool(loc.evaluate(_JS_IS_DATEPICKER_WIDGET))
    except Exception:
        return False


def _fill_text_fields(page, fields, job, keywords, filled, answers, log):
    """Fill every text/email/tel/url/number/textarea control.

    Deterministic profile values win; anything else (including essay textareas)
    is answered via answer_for_field so NO question is left blank.
    """
    # Per-CONTROL identity (id, else name, else the resolved label itself) --
    # NOT the label alone -- decides whether a control was already handled
    # this pass. Two genuinely DIFFERENT controls can resolve to the
    # IDENTICAL label: an ATS's own reused generic placeholder/boilerplate
    # (e.g. Lever's "Type your response" on every custom question, before
    # base._resolve_label's fix), or a form simply repeating the SAME short
    # label twice for two distinct sections (proven live: GRVTY's Greenhouse
    # form has TWO separate e-signature fields both labeled bare
    # "Affirmation" -- one tied to the general application, one to the
    # security-clearance section -- and TWO both labeled "Authorization and
    # Acknowledgement"). Keying the skip-if-already-done guard off the label
    # alone silently treated the SECOND, genuinely different, control as
    # "already filled" and left it blank -- the real incidents behind
    # "required fields empty after fill: Type your response" and "...:
    # Affirmation, Authorization and Acknowledgement". `id`/`name` are always
    # unique per control (that is what `_selector_for` itself relies on to
    # target one specific element), so keying on them here fixes the
    # collision at its root instead of requiring a fix per label pattern.
    seen_controls: set[str] = set()
    for f in fields:
        is_text = f["type"] in _FILLABLE or f["tag"] == "textarea"
        if not is_text:
            continue
        label = f.get("label") or f.get("name") or f.get("id") or ""
        control_id = f.get("id") or f.get("name") or (label or "field")[:40]
        if control_id in seen_controls:
            continue
        seen_controls.add(control_id)
        key = (label or "field")[:40]
        if key in filled:
            # A DIFFERENT control landed on the same display key (see above)
            # -- disambiguate so it is still reported (and counted toward
            # abstention's n_fields_filled) instead of silently overwriting
            # the first control's entry in `filled`.
            key = f"{key} #{control_id}"[:60]
        sel = _selector_for(f)
        if not sel:
            continue
        # Numbered reference CONTACT field ("Reference 1 Name/Email/Phone/
        # ..."). Checked BEFORE map_label_to_value, which is called directly
        # in this loop (NOT via answer_for_field) and would otherwise wrongly
        # fill e.g. "Reference 1 Phone" with the APPLICANT'S OWN phone number
        # via the generic phone/email/name LABEL_HINTS -- see
        # base.reference_slot_and_field's module comment. Truthful and never
        # fabricated: an unconfigured slot resolves to "" via
        # answer_for_field, which the blank-value skip below then handles.
        if reference_slot_and_field(label) is not None:
            value = answer_for_field(label, job=job, keywords=keywords)
            answered = True
        else:
            mapped = map_label_to_value(label)
            if mapped:
                value, answered = mapped, False
            else:
                value = answer_for_field(label, job=job, keywords=keywords)
                answered = True
        if not str(value).strip():
            continue
        try:
            loc = page.locator(sel).first
        except Exception:
            continue
        # react-select combobox inputs are filled by _fill_react_selects (their
        # value lives in .select__single-value, not the input) — never type into
        # them here or we would dump raw text into the search box.
        if _is_react_select_input(loc):
            continue
        # A real JS calendar/date-picker widget (FIX 11): `.fill()` can look
        # like it stuck while the widget's own committed state stays empty --
        # never a false "filled"; leave it for the required-field gate.
        if _is_datepicker_widget(loc, f):
            continue
        # Lever's "Current location" question is a STRUCTURED async typeahead
        # (see apply/lever_fill.py) whose paired hidden `#selected-location`
        # must hold a real place lookup for the ATS to accept it -- a plain
        # `.fill()` here would look like it "stuck" immediately (this is
        # exactly why the bug went undetected at fill time: `robust_fill`'s
        # `.fill()` strategy verifies success before Lever's own JS ever gets a
        # chance to wipe it) but the value evaporates moments later, the
        # moment focus leaves the field (Lever's own JS clears it on blur
        # while its suggestion dropdown is open). Handled authoritatively by
        # the dedicated `lever_fill.fill_location` step instead.
        if f.get("id") == "location-input" and f.get("name") == "location":
            continue
        strat = robust_fill(loc, value)
        if strat:
            filled[key] = value
            log.append(f"{key!r} <- [{strat}]")
            if answered:
                answers[label[:60]] = str(value)[:120]


# --------------------------------------------------------------------------- #
# Writing-sample file upload -- grounded in the applicant's REAL published work.
#
# A file-upload "writing sample" / "research statement" field is generated from
# tailor.writing_sample() (see apply/base.is_writing_sample_label for the label
# detection), rendered to a PDF, and uploaded exactly like the resume. Never
# touches the dedicated resume/cover-letter inputs, and never fabricates
# content (writing_sample() itself never invents a paper/result/number -- see
# tailor.py).
#
# The PDF is rendered against the driver's OWN already-open `browser` (a new
# page in the SAME browser instance), never via render.render_writing_sample's
# standalone `sync_playwright()` launch -- Playwright's sync API raises
# "using Playwright Sync API inside the asyncio loop" if a second
# sync_playwright() context is opened while drive_form's own `with
# sync_playwright() as pw:` block is still active in this thread.
# --------------------------------------------------------------------------- #
def _render_pdf_with_browser(browser, html: str, pdf_path) -> bool:
    """Render `html` to `pdf_path` using an ALREADY-OPEN Playwright browser."""
    try:
        p = browser.new_page()
    except Exception:
        return False
    try:
        p.set_content(html, wait_until="load")
        p.pdf(path=str(pdf_path), print_background=True,
              prefer_css_page_size=True,
              margin={"top": "0", "bottom": "0", "left": "0", "right": "0"})
        return True
    except Exception:
        return False
    finally:
        try:
            p.close()
        except Exception:
            pass


def _fill_writing_sample_files(page, browser, fields, job, filled, log):
    for f in fields:
        if (f.get("type") or "").lower() != "file":
            continue
        label = f.get("label") or f.get("name") or f.get("id") or ""
        if not is_writing_sample_label(label):
            continue
        key = (label or "writing-sample")[:40]
        if key in filled:
            continue
        sel = _selector_for(f)
        if not sel:
            continue
        try:
            from .. import tailor  # local import to avoid cycles

            body = tailor.writing_sample(job)
        except Exception:
            body = ""
        if not str(body).strip():
            continue  # nothing real to ground a sample in -- leave it unfilled

        try:
            from .. import paths, render  # local import to avoid cycles

            html = render.writing_sample_html(body)
            out_dir = paths.RESUMES_DIR
            out_dir.mkdir(parents=True, exist_ok=True)
            base_name = _slug(f"{job.get('company','')}-{job.get('title','')}-"
                              f"{job.get('id','')}-writing-sample")
        except Exception:
            continue

        pdf_path = out_dir / f"{base_name}.pdf"
        path = pdf_path if _render_pdf_with_browser(browser, html, pdf_path) else None
        if path is None:
            # PDF rendering failed -- fall back to a plain HTML artifact so the
            # writing sample still gets uploaded (inspectable, non-fabricated)
            # rather than silently dropping the field.
            try:
                html_path = out_dir / f"{base_name}.html"
                html_path.write_text(html, encoding="utf-8")
                path = html_path
            except Exception:
                continue

        try:
            fi = page.query_selector(sel)
            if fi:
                fi.set_input_files(str(path))
                filled[key] = str(path)
                log.append(f"writing-sample file {key!r} <- {path}")
        except Exception:
            continue


# A field that specifically names an UNDERGRADUATE / bachelor's / high-school
# transcript (FIX 7) -- the ONE configured transcript file is the applicant's
# GRADUATE (Example State M.S.) transcript, so it must never be uploaded here.
_UNDERGRAD_TRANSCRIPT_RE = re.compile(
    r"undergrad(?:uate)?\b|\bbachelor'?s?\b|\bhigh\s*school\b", re.IGNORECASE)


def _fill_transcript_files(page, fields, filled, log):
    """Upload the configured academic-transcript PDF to a GENERIC transcript
    file field ("Transcript", "Academic Transcript", "Graduate Transcript",
    "Official Transcript", "College Transcript").

    FIX 7: the ONE file `config.transcript_path()` resolves to is the
    applicant's GRADUATE (Example State M.S.) transcript -- it is NEVER
    uploaded into a field that specifically asks for an UNDERGRADUATE /
    bachelor's / high-school transcript (`_UNDERGRAD_TRANSCRIPT_RE` below);
    doing so would misrepresent which credential the document actually
    documents. Such a field is left unfilled -> needs_human instead.

    The RESUME is never uploaded into a transcript field either: if no
    transcript is configured (config.transcript_path() == ""), the field is
    left unfilled and surfaces as an honest needs_human, rather than
    attaching the wrong document.
    """
    from .. import config  # local import to avoid cycles
    tpath = config.transcript_path()  # the applicant's GRADUATE transcript
    if not tpath:
        return
    import os as _os
    base = _os.path.basename(tpath)
    # Greenhouse renders a file input's OWN label as the button text "Attach";
    # the real question ("Undergraduate Transcript", "Graduate Transcript") is a
    # sibling label in an ancestor container. So resolve each file input's REAL
    # question label from the DOM (nearest non-"Attach" <label>/.label above it)
    # rather than trusting extract_form_fields' "Attach".
    _LABEL_JS = ("(el) => { let n = el.closest('div'); "
                 "for (let i=0;i<6&&n;i++){ let l=n.querySelector('label,.label'); "
                 "if (l && l.innerText && !/^\\s*attach\\s*$/i.test(l.innerText)) "
                 "return l.innerText.trim(); n = n.parentElement; } return ''; }")
    for fi in page.query_selector_all("input[type=file]"):
        try:
            iid = (fi.get_attribute("id") or "")
            if iid in ("resume", "cover_letter"):
                continue
            try:
                label = (fi.evaluate(_LABEL_JS) or "").strip()
            except Exception:
                label = ""
        except Exception:
            continue
        if not re.search(r"\btranscript\b|academic\s+record", label, re.IGNORECASE):
            continue
        if re.search(r"\bresume\b|\bcv\b|cover\s*letter|writing\s*sample",
                     label, re.IGNORECASE):
            continue
        if _UNDERGRAD_TRANSCRIPT_RE.search(label):
            # This field specifically asks for an UNDERGRADUATE / bachelor's /
            # high-school transcript -- the configured file is the GRADUATE
            # (Example State M.S.) transcript, a different credential. Leave it
            # unfilled (-> needs_human) rather than upload the wrong document.
            log.append(f"transcript field {label!r} left blank "
                       "(configured transcript is the GRADUATE transcript, "
                       "not undergraduate)")
            continue
        key = (label or "transcript")[:40]
        if key in filled:
            continue
        try:
            fi.set_input_files(tpath)
            confirmed = False
            try:
                confirmed = bool(fi.evaluate(
                    "el => !!(el.files && el.files.length > 0)"))
            except Exception:
                confirmed = False
            for _ in range(30):  # up to ~15s for the ATS's own upload UI to register
                try:
                    if page.evaluate(
                            "(b) => document.body.innerText.includes(b)", base):
                        break
                except Exception:
                    pass
                page.wait_for_timeout(500)
            if confirmed:
                filled[key] = tpath
                log.append(f"transcript file {key!r} <- {tpath}")
        except Exception:
            continue


def _fill_selects(page, fields, job, keywords, filled, log):
    """Choose an option in every native <select>."""
    for f in fields:
        if f["tag"] != "select":
            continue
        label = f.get("label") or f.get("name") or f.get("id") or ""
        key = (label or "select")[:40]
        sel = _selector_for(f)
        if not sel:
            continue
        try:
            loc = page.locator(sel).first
            opt_loc = loc.locator("option")
            texts, values = [], []
            for i in range(opt_loc.count()):
                o = opt_loc.nth(i)
                t = (o.inner_text() or "").strip()
                v = o.get_attribute("value") or ""
                # Skip empty placeholder options for the answer choice list.
                if t or v:
                    texts.append(t)
                    values.append(v)
        except Exception:
            continue
        choices = [t for t in texts if t and t.lower() not in
                   ("select...", "select", "choose...", "-", "please select")]
        desired = answer_for_field(label, options=choices or texts, job=job,
                                   keywords=keywords)
        picked = _select_option(loc, desired, texts, values)
        if picked is not None:
            filled[key] = picked
            log.append(f"select {key!r} <- {picked!r}")


def _select_option(loc, desired, texts, values) -> str | None:
    """Select a <select> option matching `desired` by label, then value, then substring."""
    d = (desired or "").strip().lower()
    for attempt in ("label", "value"):
        try:
            if attempt == "label":
                loc.select_option(label=desired, timeout=2500)
            else:
                loc.select_option(value=desired, timeout=2500)
            return desired
        except Exception:
            pass
    # Substring match against option texts.
    for t, v in zip(texts, values):
        if d and (d in t.lower() or t.lower() in d):
            try:
                loc.select_option(value=v, timeout=2500)
                return t
            except Exception:
                try:
                    loc.select_option(label=t, timeout=2500)
                    return t
                except Exception:
                    pass
    return None


# --------------------------------------------------------------------------- #
# react-select custom dropdowns (Greenhouse "job-boards" forms + similar).
#
# These are NOT native <select>. Each dropdown is a `div.select__container`
# holding an `input.select__input[role=combobox]`. The value the user picks is
# NOT reflected in that input (it stays empty) — it is shown as a
# `div.select__single-value`. Filling one requires the proven live sequence:
#   1. click `div.select__control` to open the menu (renders `div.select__option`)
#   2. type the answer into `input.select__input` to filter the options
#   3. click the best-matching `div.select__option` (commits the selection)
# and then VERIFYING `div.select__single-value` appeared. This is the real
# root cause of Country / work-auth / sponsorship being left empty by the old
# native-select-only fill, which then correctly stalled the app at needs_human.
# --------------------------------------------------------------------------- #

# Detect a react-select combobox input so the text/other-combobox passes skip
# it (its value lives in .select__single-value, not the input's value).
_JS_IS_REACT_SELECT = (
    "(el) => !!(el.closest && el.closest('.select__container')) && "
    "!!(el.classList && el.classList.contains('select__input'))")

# Report a react-select's completeness from a member element: 'filled' when a
# non-empty .select__single-value exists, 'empty' when the container has none,
# null when the element is not inside a react-select at all.
_JS_REACT_SELECT_STATE = """(el) => {
  const c = el.closest && el.closest('.select__container');
  if (!c) return null;
  const sv = c.querySelector('.select__single-value');
  const mv = c.querySelector('.select__multi-value');
  const filled = (sv && sv.textContent && sv.textContent.trim()) ||
                 (mv && mv.textContent && mv.textContent.trim());
  return filled ? 'filled' : 'empty';
}"""

# Page-level scan of EVERY required react-select. A `.select__container` counts
# as "required" when ANY of its inner inputs is aria-required / required — this is
# the crux of BUG 1: a real Greenhouse react-select holds TWO inner inputs (the
# primary `input.select__input#<id>` AND a secondary hidden `remix-css-*` input),
# BOTH marked required and BOTH always reporting an empty `.value` (the chosen
# value lives in the sibling `div.select__single-value`, not in either input).
# Judging those inputs individually wrongly flags a fully-filled control as empty.
# We instead judge the CONTAINER once: filled iff it has a non-empty single-value.
# Returns one row per required container: {filled, label}.
_JS_REQUIRED_REACT_SELECTS = """() => {
  const out = [];
  document.querySelectorAll('.select__container').forEach((c) => {
    const inputs = c.querySelectorAll('input');
    let required = false;
    inputs.forEach((i) => {
      if (i.getAttribute('aria-required') === 'true' || i.hasAttribute('required'))
        required = true;
    });
    if (!required) return;
    // Filled iff the container committed a single-value (single-select) OR at
    // least one multi-value chip (multi-select, e.g. "select up to 2 ethnicities").
    const sv = c.querySelector('.select__single-value');
    const mv = c.querySelector('.select__multi-value');
    const filled = !!((sv && sv.textContent && sv.textContent.trim()) ||
                      (mv && mv.textContent && mv.textContent.trim()));
    let label = '';
    const lab = c.querySelector('label.select__label') || c.querySelector('label');
    if (lab && lab.textContent) label = lab.textContent.trim();
    if (!label) {
      const inp = c.querySelector('input.select__input') || inputs[0];
      if (inp) label = inp.getAttribute('aria-label') || inp.id || '';
    }
    out.push({ filled, label });
  });
  return out;
}"""


def _is_react_select_input(loc) -> bool:
    """True if `loc` points at a react-select combobox input (skip in text pass)."""
    try:
        return bool(loc.evaluate(_JS_IS_REACT_SELECT))
    except Exception:
        return False


def _react_select_label(cont, inp) -> str:
    """Resolve a react-select's question: .select__label -> <label for=id> ->
    aria-label -> id.

    SYSTEMIC FIX: this used to match only ``label.select__label`` (a <label>
    element). Greenhouse also renders the question as a NON-<label> element with
    that class (e.g. a <div class="select__label"> -- Samsara's "highest level of
    education" and disability fields), so the <label>-only match found nothing
    and fell through to the meaningless input id ("question_67206212"). A label
    of an opaque id matches NO answer handler (nor the LLM), so those required
    react-selects blanked -> needs_human even though the answer was known. Now
    match ANY element with the select__label class, then an HTML
    ``<label for="<input id>">`` association, before giving up to the id.
    """
    try:
        lab = cont.locator(".select__label").first
        if lab.count() > 0:
            t = (lab.inner_text() or "").strip()
            if t:
                return t
    except Exception:
        pass
    try:
        idv = inp.get_attribute("id")
        if idv:
            lab = inp.page.locator(f'label[for="{idv}"]').first
            if lab.count() > 0:
                t = (lab.inner_text() or "").strip()
                if t:
                    return t
    except Exception:
        pass
    try:
        v = inp.get_attribute("aria-label")
        if v and v.strip():
            return v.strip()
    except Exception:
        pass
    try:
        idv = inp.get_attribute("id")
        if idv:
            return idv
    except Exception:
        pass
    return ""


def _react_option_texts(page, cont) -> list[str]:
    """Read the visible .select__option texts (container-scoped, then page-wide)."""
    texts: list[str] = []
    for scope in (cont, page):
        try:
            opt_loc = scope.locator("div.select__option")
            cnt = opt_loc.count()
        except Exception:
            cnt = 0
        for j in range(cnt):
            try:
                o = opt_loc.nth(j)
                if o.is_visible():
                    t = (o.inner_text() or "").strip()
                    if t:
                        texts.append(t)
            except Exception:
                pass
        if texts:
            break
    seen: set[str] = set()
    out: list[str] = []
    for t in texts:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def _react_wait_options(page, cont, timeout_ms: int = 2500,
                        poll_ms: int = 200) -> list[str]:
    """Poll `_react_option_texts` until options appear or the timeout elapses.

    Async / type-ahead react-selects (e.g. a Location/City autocomplete backed by
    a server query) render NO `.select__option`s synchronously — they arrive a few
    hundred ms after an ``input`` event. A fixed short wait races that fetch and
    finds nothing, so we poll here and return the options as soon as they exist.
    """
    opts = _react_option_texts(page, cont)
    waited = 0
    while not opts and waited < timeout_ms:
        try:
            page.wait_for_timeout(poll_ms)
        except Exception:
            break
        waited += poll_ms
        opts = _react_option_texts(page, cont)
    return opts


# A react-select whose question is a location/city autocomplete: it renders no
# options until you type a query, and its option texts are server-formatted
# ("Anytown, Maryland, United States"), so we type only the profile CITY.
_LOCATION_RE = re.compile(
    r"\blocation\b|\bcity\b|city/town|where.*(?:based|located|live|reside)",
    re.IGNORECASE)


def _is_location_label(label: str) -> bool:
    return bool(_LOCATION_RE.search(label or ""))


def _profile_city() -> str:
    """The profile's city (e.g. 'Anytown') for typing into a city autocomplete."""
    try:
        from .. import config  # local import to avoid cycles

        return str(config.profile().get("address", {}).get("city", "") or "").strip()
    except Exception:
        return ""


# --------------------------------------------------------------------------- #
# Education truthfulness (BUG 2). School / Degree / Discipline react-selects are
# type-ahead autocompletes. The old filler typed a poor query and clicked the
# FIRST returned option, fabricating education ("Adams State University",
# "Associate's Degree", "Accounting"). We instead derive the REAL education from
# the resume/profile, type it, and commit an option ONLY when it reasonably
# matches; otherwise we leave the (optional) field BLANK. Never fabricate.
# --------------------------------------------------------------------------- #

# The candidate's real education (ground truth). Parsed from the master resume at
# runtime; these constants are the authoritative fallback if the file is absent.
_EDU_SCHOOLS = ("Example State University", "Caldwell University")
_EDU_DEGREES = ("Master of Science", "Master's Degree",
                "Bachelor of Science", "Bachelor's Degree")
_EDU_DISCIPLINES = ("Advanced Computing", "Computer Science",
                    "Computer Information Systems", "Financial Economics")

# BUG (Samsara, confirmed live): bare `\bmajor\b` and `\beducation\b` were WAY
# too broad -- they matched the EEO disability question ("...substantially
# limits major life activity?") and the "highest level of education" LEVEL
# question ("...in Computer Science ... or a related technical field?"),
# routing BOTH to _react_fill_education, which types real SCHOOL NAMES
# ("Example State University") into a Yes/No-decline dropdown or a High
# School/Bachelor's/Master's/PhD level dropdown -- no option ever matches, so
# the field is left blank -> needs_human. "major"/"education" now only count
# in an explicit ACADEMIC sense ("your major", "academic major", "major in
# ..."); bare "education" no longer matches at all (a genuine School/Degree/
# Discipline react-select is already caught by the other terms below).
_EDUCATION_RE = re.compile(
    r"\bschool\b|\buniversity\b|\bcollege\b|\bdegree\b|\bdiscipline\b|"
    r"field\s+of\s+study|\balma\s+mater\b|\binstitution\b|"
    r"\b(?:academic|your)\s+major\b|\bmajor\s+in\b",
    re.IGNORECASE)

# Generic education words that carry NO distinguishing signal when matching an
# option to the real answer (so "Example State University" must NOT match "Adams
# State University" — they share only the generic 'state'/'university'). Note:
# degree-level words (master/bachelor/associate/...) are deliberately NOT generic.
_EDU_GENERIC = {
    "the", "of", "in", "and", "a", "an", "at", "for", "s",
    "university", "universities", "college", "colleges", "school", "schools",
    "institute", "institution", "polytechnic", "academy", "state",
    "degree", "degrees", "science", "sciences", "arts", "art",
    "study", "studies", "field", "major", "program", "programs",
}


def _is_education_label(label: str) -> bool:
    """True if a react-select question is a School / Degree / Discipline field.

    Explicitly FALSE for the "highest level of education" LEVEL question (High
    School / Bachelor's / Master's / PhD -- a normal dropdown answered via
    answer_for_field -> "Master's Degree", see
    base.is_highest_education_level_question) even though its label contains
    the word "education": that question must fall through to the generic
    react-select fill path below, never the school-name filler.
    """
    lbl = label or ""
    if is_highest_education_level_question(lbl):
        return False
    # A degree/graduation YEAR question ("year your most recent university degree
    # was conferred / anticipated year of graduation") is answered by the edu-year
    # handler -> a 4-digit year that snaps to a year dropdown, NOT a school-name
    # fill. And a DISABILITY question can carry academic-adjacent words
    # ("cognitive", "learning") -- it is an EEO field. Both must fall through to
    # the generic answer path, never the resume-school filler (proven live:
    # Flatiron's degree-year and Roblox's disability react-selects blanked here).
    if is_edu_end_year_label(lbl) or is_edu_start_year_label(lbl):
        return False
    if re.search(r"\bdisab", lbl, re.IGNORECASE):
        return False
    # "When did you complete ... your bachelor's degree requirements?" is a
    # completion-DATE question (year / 'Other'), answered by answer_for_field,
    # not a school/degree-name field (live: Brattle Group, 2026-12-18).
    if re.search(r"\b(?:when|what\s+year|year)\b.{0,60}\b(?:complete|graduat|finish|earn)",
                 lbl, re.IGNORECASE | re.DOTALL):
        return False
    return bool(_EDUCATION_RE.search(lbl))


def _edu_tokens(s: str) -> set[str]:
    """Distinguishing lowercase tokens of an education string (generic dropped)."""
    return {t for t in re.findall(r"[a-z0-9]+", (s or "").lower())
            if len(t) >= 2 and t not in _EDU_GENERIC}


def _edu_option_matches(query: str, option: str) -> bool:
    """True if `option` reasonably IS the real education value `query`.

    The matching GUARD before committing any education option: an option matches
    only when it contains a distinguishing token of the real value (or vice
    versa) — never on generic words alone. This is what stops a first-option
    fabrication like "Adams State University" for "Example State University".
    """
    ql = (query or "").strip().lower()
    ol = (option or "").strip().lower()
    if not ql or not ol:
        return False
    if ql == ol or ql in ol or ol in ql:
        return True
    qt, ot = _edu_tokens(ql), _edu_tokens(ol)
    if not qt or not ot:
        return False
    for a in qt:
        for b in ot:
            if a == b:
                return True
            if len(a) >= 4 and len(b) >= 4 and (a.startswith(b) or b.startswith(a)):
                return True
    return False


def _real_education() -> dict[str, list[str]]:
    """Ground-truth education candidates (schools / degrees / disciplines).

    Read from ``data/master_resume.json`` (section EDUCATION) with the profile's
    ``highest_degree`` mixed in, falling back to the authoritative constants.
    Ordered most-relevant-first (graduate degree before undergraduate).
    """
    schools: list[str] = []
    degrees: list[str] = []
    disciplines: list[str] = []

    def _add(dst: list[str], val: str) -> None:
        v = (val or "").strip()
        if v and v.lower() not in {x.lower() for x in dst}:
            dst.append(v)

    try:
        import json

        from .. import paths

        raw = paths.MASTER_RESUME_JSON.read_text(encoding="utf-8")
        edu = str((json.loads(raw).get("sections", {}) or {}).get("EDUCATION", "") or "")
        for m in re.finditer(
                r"([A-Z][A-Za-z&'\-]+(?:\s+[A-Z][A-Za-z&'\-]+)*?\s+"
                r"(?:University|College|Institute|Polytechnic))",
                edu):
            _add(schools, re.sub(r"\s+", " ", m.group(1)))
        for m in re.finditer(
                r"\b((?:Master|Bachelor|Associate|Doctor)(?:'s)?"
                r"(?:\s+of\s+(?:Science|Arts|Engineering|Business|Philosophy))?)\b",
                edu):
            _add(degrees, re.sub(r"\s+", " ", m.group(1)))
        for m in re.finditer(
                r"(?:Master|Bachelor|Associate|Doctor)(?:'s)?"
                r"(?:\s+of\s+\w+)?\s+in\s+([A-Z][A-Za-z&\s]+?)"
                r"(?=\s+GPA|\s*[,.;]|\s+\d|$)",
                edu):
            disc = re.sub(r"\s+", " ", m.group(1)).strip()
            _add(disciplines, disc)
            for part in re.split(r"\s*&\s*|\s+and\s+", disc):
                _add(disciplines, part.strip())
    except Exception:
        pass

    try:
        from .. import config

        hd = str(config.profile().get("screener_defaults", {}).get("highest_degree", "") or "")
        m = re.search(r"\b(M\.?S\.?|Master|B\.?S\.?|Bachelor|Ph\.?D\.?|Associate)\b", hd)
        if m:
            _add(degrees, {"M.S": "Master of Science", "MS": "Master of Science",
                           "B.S": "Bachelor of Science", "BS": "Bachelor of Science"}
                  .get(m.group(1).replace(".", ""), m.group(1)))
    except Exception:
        pass

    # Fold in the authoritative constants (keeps synonyms like "Computer Science"
    # for "Advanced Computing", and guarantees a non-empty candidate list).
    for s in _EDU_SCHOOLS:
        _add(schools, s)
    for d in _EDU_DEGREES:
        _add(degrees, d)
    for d in _EDU_DISCIPLINES:
        _add(disciplines, d)

    return {"schools": schools, "degrees": degrees, "disciplines": disciplines}


def _education_candidates(label: str) -> list[str]:
    """Ordered real-education values to try typing for an education field."""
    edu = _real_education()
    low = (label or "").lower()
    if re.search(r"discipline|major|field\s*of\s*study|field\s+of|concentration", low):
        return edu["disciplines"]
    if re.search(r"degree|qualification|education\s*level|level\s*of\s*education", low):
        return edu["degrees"]
    if re.search(r"school|university|college|institution|alma\s*mater", low):
        return edu["schools"]
    # A bare 'education' field is ambiguous — try each real value type (the match
    # guard commits only a truthful hit, so a wrong-type option is never picked).
    return edu["schools"] + edu["degrees"] + edu["disciplines"]


def _react_escape(inp) -> None:
    """Clear a react-select's typed text and close its menu WITHOUT committing."""
    for combo in ("Control+a", "Meta+a"):
        try:
            inp.press(combo, timeout=800)
        except Exception:
            pass
    try:
        inp.press("Delete", timeout=800)
    except Exception:
        pass
    try:
        inp.press("Escape", timeout=800)
    except Exception:
        pass


def _react_fill_education(page, cont, inp, label) -> str:
    """Fill a School / Degree / Discipline react-select TRUTHFULLY, or leave blank.

    Types each real education value in turn; commits an option ONLY when it passes
    ``_edu_option_matches`` (contains a distinguishing token of the real value).
    If NO option reasonably matches any real value, presses Escape and returns ''
    (the field stays blank) — these fields are optional, so a blank never blocks
    submission, and we NEVER click a non-matching first option.
    """
    for query in _education_candidates(label):
        query = str(query or "").strip()
        if not query:
            continue
        for attempt in range(2):
            if attempt == 1 and not _react_open(page, cont, inp):
                break
            _react_type(inp, query)
            options = _react_wait_options(page, cont)
            if not options:
                continue
            match = next((o for o in options if _edu_option_matches(query, o)), None)
            if match and _react_click_option(page, cont, match):
                sv = _react_single_value(cont)
                if sv:
                    return sv
        # This real value produced no reasonable match; try the next one.
    # No configured school matched the dropdown. If this is a SCHOOL field that
    # offers an "Other"/"Not listed" option, select it -- the revealed "specify
    # your school" text field is then filled with the real school name
    # (screener.school_when_other) by the text pass. Honors the user's rule:
    # "if not found use Other and type <school>". Only for school fields (never
    # a degree/discipline, where "Other" would be a guess).
    if re.search(r"school|universit|college|institution|alma\s*mater",
                 (label or "").lower()):
        picked = _react_select_other_option(page, cont, inp)
        if picked:
            return picked
    # Nothing truthful matched -> leave the (optional) field BLANK. Never guess.
    _react_escape(inp)
    return ""


def _react_select_other_option(page, cont, inp) -> str:
    """Open a react-select and click an 'Other' / 'Not listed' option if present.

    Returns the committed value ('Other') or '' if no such option exists. Used by
    the school fill as a last resort when the applicant's real school is absent
    from the dropdown, so the revealed 'specify' text field can carry the real
    name (never a fabricated match on an unrelated option).
    """
    if not _react_open(page, cont, inp):
        return ""
    other_re = re.compile(
        r"^\s*other\b|not\s+listed|none\s+of\s+the\s+above|"
        r"(?:school|institution|university).{0,20}not\s+listed|my\s+school",
        re.IGNORECASE)
    # A big school/university dropdown is a TYPEAHEAD of thousands of options --
    # "OTHER" is NOT among the initially-rendered set and only appears once the
    # list is filtered. So TYPE "other" to surface it (proven live: IntegraFEC's
    # School field, whose on-open options are just A-name colleges and reveals
    # "OTHER" only after typing). Try the already-visible options first, then the
    # typed-filter list.
    for probe in (None, "other", "not listed"):
        if probe is not None:
            _react_type(inp, probe)
            _react_wait_options(page, cont)
        options = _react_option_texts(page, cont)
        match = next((o for o in options if other_re.search(o)), None)
        if match and _react_click_option(page, cont, match):
            return _react_single_value(cont) or match
    _react_escape(inp)
    return ""


def _react_single_value(cont) -> str:
    """Return the committed .select__single-value text ('' if none / empty)."""
    try:
        sv = cont.locator("div.select__single-value").first
        if sv.count() > 0:
            return (sv.inner_text() or "").strip()
    except Exception:
        pass
    return ""


def _react_multi_value(cont) -> str:
    """Return the committed multi-select chips joined ('' if none).

    A react-select in MULTI mode ("select up to N ...") shows each committed value
    as a `.select__multi-value` chip and NEVER populates `.select__single-value`,
    so multi controls must be verified through these chips instead.
    """
    picks: list[str] = []
    try:
        mv = cont.locator("div.select__multi-value")
        for j in range(mv.count()):
            t = (mv.nth(j).inner_text() or "").strip()
            if t:
                picks.append(t)
    except Exception:
        pass
    return ", ".join(picks)


def _react_committed_value(cont) -> str:
    """Committed value of a react-select, single- or multi-select ('' if empty)."""
    return _react_single_value(cont) or _react_multi_value(cont)


def _react_is_multi(cont, inp, label: str) -> bool:
    """True if a react-select accepts MULTIPLE values (a multi-select).

    Detected from the live DOM (react-select renders a `--is-multi` value
    container and/or sets `aria-multiselectable`) with a label-text fallback
    ("select up to N", "select all that apply", "one or more", plural
    "ethnicities/races"), so it works before anything is picked.
    """
    try:
        if inp.get_attribute("aria-multiselectable") == "true":
            return True
    except Exception:
        pass
    try:
        if cont.locator(".select__value-container--is-multi").count() > 0:
            return True
    except Exception:
        pass
    return bool(re.search(
        r"select\s+(?:up\s+to|all|one\s+or\s+more|as\s+many|any\s+that)|"
        r"all\s+that\s+apply|check\s+all|\bethnicities\b|\braces\b|"
        r"select\s+\d+", label or "", re.IGNORECASE))


def _react_fill_multi(page, cont, inp, label, job, keywords) -> str:
    """Fill a MULTI-select react-select truthfully (e.g. ethnicities -> Asian).

    Picks the profile-backed value(s) for the question — for a demographic
    "select up to N" the profile supplies a single truthful value (race=Asian),
    which we type + click, verifying a `.select__multi-value` chip committed.
    Never fabricates: a no-answer demographic yields a decline option (or blank).
    """
    for attempt in range(2):
        if not _react_open(page, cont, inp):
            break
        options = _react_wait_options(page, cont)
        desired = answer_for_field(label, options=options or None, job=job,
                                   keywords=keywords)
        if not str(desired).strip():
            # No truthful value / no decline option -> leave the field blank.
            try:
                inp.press("Escape", timeout=800)
            except Exception:
                pass
            return ""
        # NOTE: deliberately type-to-filter (not a bare direct click) here. A
        # race/ethnicity multi-select often lists GRANULAR options ("Central
        # Asian", "East Asian", "South Asian"); a substring click on the profile
        # value "Asian" would wrongly commit "Central Asian" (Kazakhstan/
        # Uzbekistan) -- a FABRICATED ethnicity. Leaving it blank (-> needs_human)
        # is the honest outcome when no option truthfully matches. (Proven live:
        # Chime's "mark all that apply" race field.)
        _react_type(inp, desired)
        _react_wait_options(page, cont)
        if _react_click_option(page, cont, desired):
            # Close the still-open menu so it can't swallow later interactions.
            try:
                inp.press("Escape", timeout=800)
            except Exception:
                pass
            mv = _react_multi_value(cont)
            if mv:
                return mv
        # Retry once via keyboard (reopen, type, ArrowDown+Enter).
        if _react_open(page, cont, inp):
            _react_type(inp, desired)
            _react_wait_options(page, cont)
            try:
                inp.press("ArrowDown", timeout=800)
                inp.press("Enter", timeout=800)
                inp.press("Escape", timeout=800)
            except Exception:
                pass
            mv = _react_multi_value(cont)
            if mv:
                return mv
    return _react_multi_value(cont)


def _react_open(page, cont, inp) -> bool:
    """Open a react-select menu by clicking its control (fallback: the input)."""
    try:
        ctrl = cont.locator("div.select__control").first
        ctrl.click(timeout=3000)
        page.wait_for_timeout(150)
        return True
    except Exception:
        pass
    try:
        inp.click(timeout=2000)
        page.wait_for_timeout(150)
        return True
    except Exception:
        return False


def _react_click_option(page, cont, desired: str) -> bool:
    """Click the .select__option matching `desired` (exact text, then substring)."""
    d = (desired or "").strip().lower()
    if not d:
        return False
    for scope in (cont, page):
        try:
            opts = scope.locator("div.select__option")
            cnt = opts.count()
        except Exception:
            cnt = 0
        # exact match first
        for j in range(cnt):
            try:
                o = opts.nth(j)
                if o.is_visible() and (o.inner_text() or "").strip().lower() == d:
                    o.click(timeout=2500)
                    return True
            except Exception:
                pass
        # substring / startswith (handles "United States +1" vs "United States",
        # and "Yes"/"No" answers landing on an option that starts with them).
        for j in range(cnt):
            try:
                o = opts.nth(j)
                ot = (o.inner_text() or "").strip().lower()
                if o.is_visible() and ot and (d in ot or ot in d or ot.startswith(d)):
                    o.click(timeout=2500)
                    return True
            except Exception:
                pass
    return False


def _react_type(inp, desired: str) -> None:
    """Type the answer into the combobox input to filter the option list."""
    try:
        inp.click(timeout=2000)
    except Exception:
        pass
    for combo in ("Control+a", "Meta+a"):
        try:
            inp.press(combo, timeout=800)
        except Exception:
            pass
    try:
        inp.press("Delete", timeout=800)
    except Exception:
        pass
    try:
        inp.type(str(desired), delay=12, timeout=6000)
    except Exception:
        pass


def _react_fill_one(page, cont, inp, desired: str, options: list[str]) -> str:
    """Type + click the matching option, verifying .select__single-value stuck.

    Retries once (reopen, type, ArrowDown+Enter, then click-by-index) if the
    first attempt did not commit a single-value.
    """
    # No answer (e.g. a no-answer demographic with no decline option): leave the
    # control BLANK. Never fall through to the ArrowDown+Enter / first-option
    # keyboard path below, which would fabricate an arbitrary (e.g. identity)
    # selection. A required blank correctly surfaces later as needs_human.
    if not str(desired).strip():
        return ""
    # FIRST try a DIRECT click without typing. Typing the answer to filter is
    # only needed for a long option list; for a short list (or a non-searchable
    # react-select) the exact option is already visible, and typing a long option
    # text ("I acknowledge the above policies") instead filters the list to
    # nothing (or breaks selection) even though the option is right there --
    # proven live on Waymo's AI-policy acknowledgment react-select.
    #
    # The caller (_fill_one_react_container) has ALREADY opened this menu, so try
    # clicking the visible option on the CURRENT (open) menu first. Only call
    # _react_open as a fallback -- clicking the control when the menu is already
    # open would TOGGLE it shut, which was exactly why the type-first path failed
    # here. If that direct attempt misses, fall through to type-to-filter.
    if _react_click_option(page, cont, desired):
        sv = _react_single_value(cont)
        if sv:
            return sv
    if _react_open(page, cont, inp):
        _react_wait_options(page, cont)
        if _react_click_option(page, cont, desired):
            sv = _react_single_value(cont)
            if sv:
                return sv
    # Fall back to type-to-filter (needed when the desired option isn't among the
    # initially-rendered set of a long list), then click.
    _react_type(inp, desired)
    _react_wait_options(page, cont)
    _react_click_option(page, cont, desired)
    sv = _react_single_value(cont)
    if sv:
        return sv

    # Retry: reopen, filter, accept the highlighted option via keyboard, else
    # click the first still-visible option by index.
    if _react_open(page, cont, inp):
        _react_type(inp, desired)
        _react_wait_options(page, cont)
        try:
            inp.press("ArrowDown", timeout=800)
            inp.press("Enter", timeout=800)
            page.wait_for_timeout(150)
        except Exception:
            pass
        sv = _react_single_value(cont)
        if sv:
            return sv
        live = _react_option_texts(page, cont) or options
        if live and _react_click_option(page, cont, live[0]):
            sv = _react_single_value(cont)
            if sv:
                return sv
    return ""


def _react_fill_typeahead(page, cont, inp, label, job, keywords) -> str:
    """Fill an async / type-ahead react-select (no options until you type).

    Computes what to type from the label WITHOUT needing options first (the
    deterministic mapping still returns city/country/Yes/No, and the LLM answers
    free-text). For a Location/City autocomplete we type only the profile CITY
    (server options read like "Anytown, Maryland, United States", which the
    combined "Anytown, MD" would never match) and pick the first option that
    starts with that city. Then we poll for the async options and commit,
    verifying `.select__single-value`.
    """
    is_loc = _is_location_label(label)
    if is_loc:
        query = _profile_city()
    else:
        # options=None so the deterministic map / LLM produce the raw answer we
        # type to filter the async list (e.g. "Yes", "No", a country name).
        query = answer_for_field(label, options=None, job=job, keywords=keywords)
    query = str(query or "").strip()
    if not query:
        return ""

    for attempt in range(2):
        if attempt == 1 and not _react_open(page, cont, inp):
            break
        _react_type(inp, query)
        options = _react_wait_options(page, cont)
        if not options:
            continue
        if is_loc:
            # Pick the first option that starts with the typed city.
            low = query.lower()
            target = next((o for o in options if o.lower().startswith(low)),
                          options[0])
        else:
            # Snap the answer to whatever the async list returned, then commit.
            target = answer_for_field(label, options=options, job=job,
                                      keywords=keywords)
        if _react_click_option(page, cont, target):
            sv = _react_single_value(cont)
            if sv:
                return sv
        # Keyboard fallback: accept the highlighted (first) option.
        try:
            inp.press("ArrowDown", timeout=800)
            inp.press("Enter", timeout=800)
            page.wait_for_timeout(150)
        except Exception:
            pass
        sv = _react_single_value(cont)
        if sv:
            return sv
    return ""


def _react_container_ident(cont, inp, index: int) -> str:
    """A STABLE identity for a react-select container across DOM re-renders.

    Greenhouse assigns each combobox `input` a stable `id` (e.g.
    "disability_status", "veteran_status") that survives new SIBLING
    containers being inserted elsewhere on the page -- unlike a plain
    positional index (see ``_fill_react_selects``'s docstring for the bug this
    fixes). Falls back to the resolved question label, then to a positional
    key, so every container still gets *some* usable identity.
    """
    try:
        idv = inp.get_attribute("id")
        if idv:
            return f"id:{idv}"
    except Exception:
        pass
    try:
        label = _react_select_label(cont, inp)
        if label:
            return f"label:{label}"
    except Exception:
        pass
    return f"idx:{index}"


def _fill_one_react_container(page, cont, inp, label: str, index: int, job,
                              keywords, filled, log) -> None:
    """Fill a single react-select container (body of the old per-item loop)."""
    # Already committed (a pre-filled default, or multi-select chips)? Leave it.
    if _react_committed_value(cont):
        return
    # Multi-select (e.g. "Please select up to 2 ethnicities"): pick the
    # truthful profile value(s), verified via .select__multi-value chips.
    if _react_is_multi(cont, inp, label):
        picked = _react_fill_multi(page, cont, inp, label, job, keywords)
        key = (label or f"react-select-{index}")[:40]
        if picked:
            filled[key] = picked
            log.append(f"react-select {key!r} <- {picked!r} [multi]")
        return
    # Education (School/Degree/Discipline): fill from the REAL resume, commit
    # only a matching option, else leave blank. Never fabricate education.
    if _is_education_label(label):
        picked = _react_fill_education(page, cont, inp, label)
        key = (label or f"react-select-{index}")[:40]
        if picked:
            filled[key] = picked
            log.append(f"react-select {key!r} <- {picked!r} [education]")
        else:
            log.append(
                f"react-select {key!r} left blank [education: no truthful match]")
        return
    if not _react_open(page, cont, inp):
        return
    options = _react_option_texts(page, cont)
    if not options:
        # Empty-on-open does NOT mean "no options" — it usually means a
        # type-ahead / async select (Location/City autocomplete, or any
        # server-filtered combobox) that renders options only after you type.
        picked = _react_fill_typeahead(page, cont, inp, label, job, keywords)
        key = (label or f"react-select-{index}")[:40]
        if picked:
            filled[key] = picked
            log.append(f"react-select {key!r} <- {picked!r} [type-ahead]")
        else:
            try:
                inp.press("Escape", timeout=800)
            except Exception:
                pass
        return
    # answer_for_field maps deterministically first (Country/auth/sponsor/
    # EEO/location) and otherwise answers via the LLM, then snaps to options.
    desired = answer_for_field(label, options=options, job=job, keywords=keywords)
    picked = _react_fill_one(page, cont, inp, desired, options)
    if picked:
        key = (label or f"react-select-{index}")[:40]
        filled[key] = picked
        log.append(f"react-select {key!r} <- {picked!r}")
    else:
        try:
            inp.press("Escape", timeout=800)
        except Exception:
            pass


def _fill_react_selects(page, job, keywords, filled, log):
    """Fill every react-select dropdown (the Greenhouse job-boards root cause).

    For each `div.select__container` holding an `input.select__input[role=combobox]`:
      * resolve the question label,
      * open the menu and read the visible option texts,
      * pick the answer (deterministic profile mapping wins, e.g. Country ->
        United States, work-auth -> Yes, sponsorship -> No; free-text-ish
        questions get an LLM answer) SNAPPED to the available options,
      * run the open->type->click sequence and VERIFY .select__single-value.

    CONDITIONALLY-REVEALED CONTAINERS (real bug, proven live against
    PitchBook's Greenhouse EEO block): answering one react-select can make
    Greenhouse insert a BRAND NEW `.select__container` into the DOM -- e.g.
    answering "Are you Hispanic/Latino?" = No inserts a "Please identify your
    race" dropdown right after it, shifting every following container's
    position down by one. The old code snapshotted `n = containers.count()`
    ONCE before the loop and then iterated a FIXED index range
    `containers.nth(i) for i in range(n)`. Once a container was inserted
    mid-loop, everything after the insertion point silently shifted -- the
    loop's last index landed on what used to be the second-to-last question,
    and the true last question (on this exact form: "Disability Status", the
    field this fixes) was never visited at all, leaving it permanently blank
    and tripping the deterministic broken-form gate. We instead loop,
    RE-QUERYING the live container list on every pass and tracking already-
    handled containers by a STABLE identity (`_react_container_ident`: input
    id, else label, else position) so a newly-revealed container is picked up
    on the next pass, until a full pass makes no further progress.
    """
    handled: set[str] = set()
    stagnant_passes = 0
    total_processed = 0
    # Bound: a real form has well under 200 react-selects total; this only
    # stops a pathological infinite loop, never a normal form's fields.
    while stagnant_passes < 2 and total_processed < 200:
        try:
            containers = page.locator("div.select__container")
            n = containers.count()
        except Exception:
            break
        progressed = False
        for i in range(n):
            try:
                cont = containers.nth(i)
                inp = cont.locator("input.select__input[role=combobox]").first
                if inp.count() == 0:
                    continue
                ident = _react_container_ident(cont, inp, i)
            except Exception:
                continue
            if ident in handled:
                continue
            handled.add(ident)
            progressed = True
            total_processed += 1
            try:
                label = _react_select_label(cont, inp)
                _fill_one_react_container(page, cont, inp, label, i, job,
                                          keywords, filled, log)
            except Exception:
                continue
        stagnant_passes = 0 if progressed else stagnant_passes + 1


def _fill_custom_dropdowns(page, job, keywords, filled, log):
    """Set React comboboxes/listboxes (open, then click the option by text)."""
    try:
        combos = page.locator(
            "[role=combobox], [aria-haspopup=listbox], [aria-haspopup=menu]")
        n = combos.count()
    except Exception:
        return
    for i in range(n):
        try:
            c = combos.nth(i)
            if not c.is_visible():
                continue
            # react-select comboboxes are handled by _fill_react_selects; do not
            # re-open them here (that would clear the committed single-value).
            try:
                if c.evaluate("(el) => !!(el.closest && el.closest('.select__container'))"):
                    continue
            except Exception:
                pass
            label = _combobox_label(c)
            c.click(timeout=3000)
            page.wait_for_timeout(150)
            opt_loc = page.locator("[role=option]")
            texts = []
            for j in range(opt_loc.count()):
                o = opt_loc.nth(j)
                try:
                    if o.is_visible():
                        texts.append((o.inner_text() or "").strip())
                except Exception:
                    pass
            texts = [t for t in texts if t]
            if not texts:
                # Close and skip if nothing opened.
                try:
                    c.press("Escape")
                except Exception:
                    pass
                continue
            desired = answer_for_field(label, options=texts, job=job,
                                       keywords=keywords)
            if _click_option(page, desired, texts):
                key = (label or f"dropdown-{i}")[:40]
                filled[key] = desired
                log.append(f"dropdown {key!r} <- {desired!r}")
            else:
                try:
                    c.press("Escape")
                except Exception:
                    pass
        except Exception:
            continue


def _combobox_label(c) -> str:
    """Resolve a combobox's question via aria-label, aria-labelledby, or a title attr."""
    for attr in ("aria-label", "title", "placeholder"):
        try:
            v = c.get_attribute(attr)
            if v and v.strip():
                return v.strip()
        except Exception:
            pass
    try:
        txt = c.evaluate(
            """(el) => {
                const ref = el.getAttribute('aria-labelledby');
                if (ref) {
                  const parts = ref.split(/\\s+/).map(id => {
                    const n = document.getElementById(id);
                    return n ? n.textContent : '';
                  });
                  const j = parts.join(' ').trim();
                  if (j) return j;
                }
                let p = el.closest('label');
                if (p) return p.textContent.trim();
                return '';
            }""")
        if txt and txt.strip():
            return txt.strip()
    except Exception:
        pass
    return ""


def _click_option(page, desired, texts) -> bool:
    """Click the visible listbox option matching `desired` (exact then substring)."""
    d = (desired or "").strip().lower()
    # exact, then substring
    order = [t for t in texts if t.strip().lower() == d]
    order += [t for t in texts if t.strip().lower() != d and
              (d and (d in t.lower() or t.lower() in d))]
    order = order or texts[:1]
    for t in order:
        try:
            opt = page.get_by_role("option", name=t, exact=True)
            if opt.count() == 0:
                opt = page.get_by_role("option", name=t)
            opt.first.click(timeout=2500)
            return True
        except Exception:
            continue
    return False


# --------------------------------------------------------------------------- #
# Checkbox-group decision logic (pure -- no Playwright, easy to unit test).
#
# BUG this fixes: a work-authorization / country-eligibility question rendered
# as one checkbox PER COUNTRY (e.g. "Canada (CA)", "United Kingdom (UK)",
# "United States (USA)", "None of the above") used to be judged independently,
# per checkbox, against its own label -- so EVERY option (including the
# self-contradictory "None of the above") got checked "Yes" and ticked. A real
# LIVE Recursion application went out with Canada + UK + US + "None of the
# above" all checked at once. Checkboxes that share a group ``question`` (the
# same fieldset legend / nearest group label, per ``groupQuestion()`` in
# _JS_CHOICE_GROUPS) must be treated like a radio group: answer the question
# ONCE, then check only the matching option(s).
# --------------------------------------------------------------------------- #

# A "none of the above" / decline-style option -- never auto-checked unless the
# resolved answer itself IS the decline option.
_NONE_OPTION_RE = re.compile(
    r"none\s+of\s+the\s+above|^none$|prefer\s+not|don'?t\s+wish|\bdecline\b",
    re.IGNORECASE)

# The United States, in any of the common label spellings a form uses
# ("United States", "US", "U.S.", "USA", "U.S.A.", "...(USA)").
_US_OPTION_RE = re.compile(r"united\s+states|\bu\.?s\.?a?\.?\b", re.IGNORECASE)

# A representative sample of country names, so a country-eligibility group can
# still be recognized even when its legend text is missing/generic -- matched
# against each OPTION label, not the question.
_COUNTRY_NAMES_RE = re.compile(
    r"\b(canada|united kingdom|united states|mexico|australia|germany|france|"
    r"india|ireland|new zealand|singapore|netherlands|spain|italy|brazil|japan|"
    r"china|philippines|poland|portugal|sweden|switzerland)\b", re.IGNORECASE)
# A trailing 2-3 letter country code in parens, e.g. "Canada (CA)", "United
# Kingdom (UK)", "United States (USA)".
_COUNTRY_CODE_SUFFIX_RE = re.compile(r"\(([a-z]{2,3})\)\s*$", re.IGNORECASE)

# A work-authorization / eligibility / sponsorship style GROUP question.
_WORK_AUTH_GROUP_RE = re.compile(
    r"author|eligib|legal(?:ly)?\s*(?:able|allowed|permitted)|\bpermit\b|"
    r"work.*(?:authoriz|eligib)|sponsor", re.IGNORECASE)

# Consent / attestation checkboxes (EEO data-collection consent, "I certify
# this is accurate", terms-of-service, etc.) -- always affirmed regardless of
# how answer_for_field would otherwise resolve the sentence.
_CONSENT_RE = re.compile(
    r"agree|consent|certif|acknowledg|terms|privacy|confirm|accurate|read and",
    re.IGNORECASE)


def _is_none_option(label: str) -> bool:
    """True for a "none of the above" / decline-to-answer option label."""
    return bool(_NONE_OPTION_RE.search(label or ""))


def _is_us_option(label: str) -> bool:
    """True if `label` names the United States (any common spelling)."""
    return bool(_US_OPTION_RE.search(label or ""))


def _looks_like_country_option(label: str) -> bool:
    """True if `label` names a country (by name, or a trailing "(XX)" code)."""
    label = label or ""
    return bool(_COUNTRY_NAMES_RE.search(label) or _COUNTRY_CODE_SUFFIX_RE.search(label))


def _is_work_auth_group(question: str, labels: list[str]) -> bool:
    """True if a checkbox GROUP is a work-authorization / country-eligibility
    question -- either by its question wording, or (fallback, since some forms
    don't expose a legend) because 2+ of its own options are country names."""
    if _WORK_AUTH_GROUP_RE.search(question or ""):
        return True
    country_like = sum(1 for lbl in labels if _looks_like_country_option(lbl))
    return country_like >= 2


def _choose_checkbox_group(question: str, boxes: list[dict], job, keywords) -> list[dict]:
    """Given one multi-option checkbox GROUP (2+ boxes sharing a question),
    return the subset that should be checked -- never all of them, and never a
    "none of the above" option unless that IS the resolved answer.

    Mirrors the radio-group matching just above: answer the question once,
    snap to the option(s) whose label matches.
    """
    labels = [b.get("label", "") for b in boxes]
    if _is_work_auth_group(question, labels):
        us_boxes = [b for b in boxes if _is_us_option(b.get("label", ""))]
        if us_boxes:
            # The applicant is authorized to work in the US ONLY (no
            # sponsorship needed) -- check the US option and nothing else.
            # Never a non-US country, never "None of the above" alongside it.
            return us_boxes
        # BUG this fixes (LIVE Truveta 10539): a required SINGLE-CHOICE Yes/No
        # sponsorship question ("Do you now OR in the future require visa
        # sponsorship...?") is rendered by Greenhouse as a checkbox GROUP whose
        # options are elaborated Yes/No variants ("Yes, I am on an H1B Visa",
        # "No, I do not require sponsorship either now OR in the future",
        # "Other") -- none of which name a country. `_WORK_AUTH_GROUP_RE`
        # still matches the question (it contains "sponsor"), so this branch
        # used to unconditionally `return []` here (no option is the US),
        # leaving the required group unanswered and blocking the pre-submit
        # gate ("This field is required."). The base.answer_for_field
        # computation was already correct ("No") -- the gap was that a
        # non-country work-auth/sponsorship group with no US-named option
        # never fell through to the generic single-choice resolution below.
        # Falling through here (instead of returning []) lets that happen.

    # Generic multi-select: resolve ONE answer for the shared question, then
    # check only the option(s) whose label matches it (exact, then substring).
    desired = answer_for_field(question, options=labels, job=job, keywords=keywords)
    d = (desired or "").strip().lower()
    if not d:
        return []
    chosen = [b for b in boxes if b.get("label", "").strip().lower() == d]
    if not chosen:
        chosen = [b for b in boxes
                  if d in b.get("label", "").strip().lower()
                  or b.get("label", "").strip().lower() in d]
    if not _is_none_option(d):
        # The resolved answer isn't "none of the above" itself -- so even a
        # loose substring match must never let a none/decline option through.
        chosen = [b for b in chosen if not _is_none_option(b.get("label", ""))]
    return chosen


def _plan_checkbox_checks(checkboxes: list[dict], job, keywords,
                          unresolved: list[str] | None = None) -> list[dict]:
    """Pure decision: given the raw checkbox list from _JS_CHOICE_GROUPS, return
    the subset that should actually be checked.

    Checkboxes are first grouped by their shared ``question`` (the fieldset
    legend / nearest group label). A question shared by 2+ boxes is a real
    multi-option GROUP and is resolved once via _choose_checkbox_group (radio-
    like). Everything else is a SINGLETON: checked when the answer is
    affirmative or it is a consent/attestation box -- guarded so a "none of the
    above" option is never auto-checked, and a non-US country checkbox that
    slipped through un-grouped is never checked (a US one still is).

    ``unresolved`` (optional, mutated in place): FIX 5 -- a true "select all
    that apply" GROUP can resolve to NO confidently-matching option (nothing
    in ``boxes`` matches the resolved answer). Silently leaving a REQUIRED
    group like that unchecked used to sail through the pre-submit gate as if
    it had been handled -- real data loss with no signal at all. When a
    REQUIRED group (any member checkbox marked required/aria-required) comes
    back empty from ``_choose_checkbox_group``, its question text is appended
    to ``unresolved`` here so the caller can fold it into the SAME
    ``missing_fields`` list other required-field handlers report through --
    routing the pipeline to needs_human instead of a false "filled". A
    non-required group left empty is untouched (an honest, harmless blank,
    same as any other optional field nothing matched). We never fabricate an
    extra selection to avoid this -- see _choose_checkbox_group's docstring.
    """
    by_question: dict[str, list[dict]] = {}
    for cb in checkboxes:
        q = (cb.get("question") or "").strip()
        label = cb.get("label", "") or ""
        # A consent/attestation-style label (e.g. the EEO "By checking this box,
        # I consent to...") is NEVER one of several answer options to a shared
        # question -- it is a standalone attestation. Some pages' DOM structure
        # can make an unrelated checkbox inherit a nearby fieldset's legend text
        # as its `question` (a fallback of groupQuestion() in _JS_CHOICE_GROUPS);
        # excluding consent-labeled boxes from grouping here stops that from
        # ever pulling a real attestation checkbox into an unrelated group (and
        # thus silently un-checking it) -- it is always evaluated as a singleton.
        if q and not _CONSENT_RE.search(label):
            by_question.setdefault(q, []).append(cb)

    grouped_ids = {id(b) for boxes in by_question.values() if len(boxes) >= 2
                   for b in boxes}

    chosen: list[dict] = []
    for q, boxes in by_question.items():
        if len(boxes) < 2:
            continue
        picked = _choose_checkbox_group(q, boxes, job, keywords)
        chosen.extend(picked)
        if not picked and unresolved is not None and any(
                b.get("required") for b in boxes):
            unresolved.append((q or "checkbox group")[:60])

    for cb in checkboxes:
        if id(cb) in grouped_ids:
            continue
        label = cb.get("label", "") or ""
        q = label or cb.get("question") or ""
        if not q:
            continue
        if _is_none_option(label):
            continue
        if _looks_like_country_option(label):
            # A stray, un-grouped country checkbox: only the US one is true.
            if _is_us_option(label):
                chosen.append(cb)
            continue
        consent = bool(_CONSENT_RE.search(q))
        desired = answer_for_field(q, options=["Yes", "No"], job=job, keywords=keywords)
        want = desired.strip().lower().startswith("y") or consent
        if want:
            chosen.append(cb)
    return chosen


def _fill_radios_and_checkboxes(page, job, keywords, filled, log, missing=None):
    """Set radio groups and checkboxes from profile-mapped / answered values.

    ``missing`` (optional, mutated in place): FIX 5 -- forwarded to
    ``_plan_checkbox_checks`` as its ``unresolved`` sink, so a REQUIRED
    multi-option checkbox GROUP that nothing confidently matched is reported
    the same way any other required-but-empty control is (the caller folds
    this into the SAME list ``_missing_required_live`` builds), instead of
    silently passing the pre-submit gate unchecked.
    """
    try:
        groups = page.evaluate(_JS_CHOICE_GROUPS)
    except Exception:
        groups = {"radios": [], "checkboxes": []}

    # Radio groups: pick the option whose label matches the resolved answer.
    for g in groups.get("radios", []):
        question = g.get("question") or ""
        opts = g.get("options", [])
        labels = [o.get("label", "") for o in opts if o.get("label")]
        if not labels:
            continue
        desired = answer_for_field(question, options=labels, job=job,
                                   keywords=keywords)
        d = desired.strip().lower()
        chosen = None
        for o in opts:
            if o.get("label", "").strip().lower() == d:
                chosen = o
                break
        if chosen is None:
            for o in opts:
                lo = o.get("label", "").strip().lower()
                if lo and (d in lo or lo in d):
                    chosen = o
                    break
        if chosen and _click_by_id_or_value(page, "radio", chosen):
            filled[(question or "radio")[:40]] = chosen.get("label", "")
            log.append(f"radio {question[:34]!r} <- {chosen.get('label')!r}")

    # Checkboxes: plan which ones to check via the pure, group-aware decision
    # helper below (never per-checkbox in isolation -- see _plan_checkbox_checks),
    # then actually click each chosen one.
    for cb in _plan_checkbox_checks(groups.get("checkboxes", []), job, keywords,
                                    unresolved=missing):
        q = cb.get("question") or cb.get("label") or ""
        if _click_by_id_or_value(page, "checkbox", cb, ensure_checked=True):
            filled[(q or "checkbox")[:40]] = "checked"
            log.append(f"checkbox {q[:34]!r} <- checked")


def _click_by_id_or_value(page, kind, item, ensure_checked=False) -> bool:
    """Click a radio/checkbox located by id, else by name+value."""
    cid = item.get("id") or ""
    name = item.get("name") or ""
    value = item.get("value") or ""
    locs = []
    if cid:
        locs.append(f'input[type={kind}]#{_css_id(cid)}')
    if name and value:
        locs.append(
            f'input[type={kind}][name="{_css_attr(name)}"][value="{_css_attr(value)}"]')
    if name:
        locs.append(f'input[type={kind}][name="{_css_attr(name)}"]')
    for sel in locs:
        try:
            loc = page.locator(sel).first
            if ensure_checked:
                loc.check(timeout=2500)
            else:
                loc.check(timeout=2500)
            return True
        except Exception:
            # Some custom controls need a plain click on the label/input.
            try:
                page.locator(sel).first.click(timeout=2000)
                return True
            except Exception:
                continue
    return False


def _css_id(v: str) -> str:
    return re.sub(r"([^a-zA-Z0-9_-])", r"\\\1", v)


def _css_attr(v: str) -> str:
    return v.replace("\\", "\\\\").replace('"', '\\"')


# JS: collect radio groups (with a best-effort question label per group) and
# checkboxes (with each control's resolved label). Runs in the live page so it
# sees React-rendered DOM, not just the initial HTML.
_JS_CHOICE_GROUPS = r"""() => {
  function labelFor(el) {
    if (el.getAttribute('aria-label')) return el.getAttribute('aria-label').trim();
    if (el.id) {
      const l = document.querySelector('label[for="' + CSS.escape(el.id) + '"]');
      if (l) return l.textContent.trim();
    }
    const wrap = el.closest('label');
    if (wrap) return wrap.textContent.trim();
    if (el.nextSibling && el.nextSibling.nodeType === 3 && el.nextSibling.textContent.trim())
      return el.nextSibling.textContent.trim();
    if (el.nextElementSibling && el.nextElementSibling.textContent.trim())
      return el.nextElementSibling.textContent.trim();
    return el.value || '';
  }
  function groupQuestion(el) {
    const fs = el.closest('fieldset');
    if (fs) {
      const lg = fs.querySelector('legend');
      if (lg && lg.textContent.trim()) return lg.textContent.trim();
    }
    let node = el.closest('[role=radiogroup]') || el.parentElement;
    for (let i = 0; node && i < 4; i++, node = node.parentElement) {
      const al = node.getAttribute && node.getAttribute('aria-label');
      if (al && al.trim()) return al.trim();
      const lab = node.querySelector && node.querySelector('label, legend, .label, [class*=label]');
      if (lab && lab.textContent.trim()) return lab.textContent.trim();
    }
    return '';
  }
  const radios = {};
  document.querySelectorAll('input[type=radio]').forEach(el => {
    const name = el.name || ('__r' + Math.random());
    (radios[name] = radios[name] || {name: el.name || '', question: '', options: []});
    if (!radios[name].question) radios[name].question = groupQuestion(el);
    radios[name].options.push({id: el.id || '', name: el.name || '',
                               value: el.value || '', label: labelFor(el)});
  });
  const checkboxes = [];
  document.querySelectorAll('input[type=checkbox]').forEach(el => {
    // Skip hidden / tabindex=-1 checkboxes: these are the backing store for a
    // custom widget (e.g. Ashby renders a Yes/No question as visible <button>s
    // over a tabindex=-1 hidden checkbox). The generic checkbox filler cannot
    // actuate them and would waste a per-group answer_for_field call (an LLM
    // round-trip for a non-deterministic question) plus a doomed .check()
    // timeout on each -- the Ashby branch handles those authoritatively.
    if (el.tabIndex === -1 || el.offsetParent === null) return;
    // required (FIX 5): a browser-native `required` attribute never really
    // captures "at least one of this group must be checked" semantics for a
    // checkbox, so ATSs commonly signal it via aria-required on the control
    // itself or on the enclosing fieldset instead -- check both, plus the
    // plain HTML5 attribute for whichever form does use it.
    const fs = el.closest('fieldset');
    const required = !!(el.required || el.getAttribute('aria-required') === 'true' ||
                        (fs && (fs.hasAttribute('required') ||
                                fs.getAttribute('aria-required') === 'true')));
    checkboxes.push({id: el.id || '', name: el.name || '', value: el.value || '',
                     label: labelFor(el), question: groupQuestion(el),
                     required});
  });
  return {radios: Object.values(radios), checkboxes};
}"""


def _with_abstain(res: ApplyResult, decision) -> ApplyResult:
    """Stamp `res` with the abstention gate's decision, if one was computed.

    Best-effort observability only (Phase 1: shadow mode) -- this never
    changes `res.status`. `decision` is None whenever the gate was never
    reached (e.g. an exception before the gate, or a caller path that never
    calls it), in which case `res` is returned unchanged.
    """
    if decision is None:
        return res
    # Best-effort stamping: a bug here (e.g. a non-JSON-serializable feature a
    # future Phase-2 conformal predictor might emit, such as numpy.float64) must
    # NEVER escape -- it runs at every post-marker return point AND inside the
    # outer except, so an uncaught raise here would discard an already-'submitted'
    # result and orphan its write-ahead marker (permanently blocking retries on a
    # job that may have actually submitted). Any failure degrades to an unstamped
    # result, matching evaluate()'s own never-raises contract. (gilfoyle+gavin)
    try:
        res.abstain_score = decision.score
        res.abstain_features_json = json.dumps(decision.features, default=str)
        res.abstain_would_block = (
            int(decision.would_block) if decision.score is not None else None)
        res.abstain_mode = decision.mode
        res.abstain_ats = decision.features.get("ats") if decision.features else None
        # Surface a silent gate failure instead of leaving a NULL score with no
        # breadcrumb (which would defeat the shadow-log's whole purpose).
        if decision.score is None and getattr(decision, "note", ""):
            log.warning("abstention gate produced no score: %s", decision.note)
    except Exception as e:  # noqa: BLE001 -- stamping must never crash an apply
        log.warning("abstention stamp skipped (%s): %s", type(e).__name__, e)
    return res


def _strip_dead_node_preload() -> None:
    """Remove a NODE_OPTIONS ``--require``/``--import`` preload whose target file
    no longer exists, so Playwright's Node driver can launch.

    Some host/dev environments inject e.g.
    ``NODE_OPTIONS=--require=/var/folders/.../T/.../restore-node-options.cjs``
    into the shell. When that temp file is later purged (macOS clears
    ``/var/folders/.../T/``), EVERY Node process -- including Playwright's own
    driver -- crashes on startup ("Connection closed while reading from the
    driver"), silently failing every single application. We drop only the dead
    preload tokens from this process's env; any other NODE_OPTIONS (e.g.
    ``--max-old-space-size``) is preserved. No-op when NODE_OPTIONS is unset or
    all preloads still exist.
    """
    import os
    import shlex

    opts = os.environ.get("NODE_OPTIONS")
    if not opts:
        return
    try:
        tokens = shlex.split(opts)
    except ValueError:
        return
    kept: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        m = re.match(r"^--(?:require|import)=(.+)$", tok)
        if m and not os.path.exists(m.group(1)):
            i += 1
            continue
        if tok in ("--require", "--import") and i + 1 < len(tokens) \
                and not os.path.exists(tokens[i + 1]):
            i += 2
            continue
        kept.append(tok)
        i += 1
    new = " ".join(kept)
    if new != opts:
        if new:
            os.environ["NODE_OPTIONS"] = new
        else:
            os.environ.pop("NODE_OPTIONS", None)


_JOB_CLOSED_PHRASES = (
    "no longer open",
    "no longer accepting applications",
    "job you are looking for is no longer",
    "this position has been filled",
    "this job is no longer available",
    "posting has closed",
    "position is closed",
)


def _check_job_closed(page) -> str | None:
    """Return an honest 'closed posting' note if the apply page shows the job is
    no longer open (the ATS redirected to an error page, or renders a closed
    notice instead of a form), else ``None``.

    A posting can expire between when we source it and when we apply; without
    this the driver fills nothing and later reports a MISLEADING "submit button
    not found" failure. We flag only a CLEAR closed signal (an error-redirect
    URL or an explicit closed phrase) so a merely slow-loading form is never
    mislabelled as closed.
    """
    try:
        url = (page.url or "").lower()
    except Exception:
        url = ""
    if "error=true" in url:
        return "job posting no longer open (ATS returned an error page)"
    try:
        body = (page.inner_text("body") or "").lower()
    except Exception:
        return None
    for ph in _JOB_CLOSED_PHRASES:
        if ph in body:
            return f"job posting no longer open (page says: '{ph}')"
    return None


# A genuine DNS/name-resolution failure -- the domain simply does not exist /
# resolve. Deliberately NARROW (FIX 13): a broader match (connection refused,
# reset, generic timeout) would misclassify a possibly-TRANSIENT network
# hiccup as terminal, silently giving up retrying a job that might succeed on
# a later attempt -- only a true lookup failure is deterministic and dead on
# every retry. NOTE: ERR_ADDRESS_UNREACHABLE is deliberately EXCLUDED -- per
# Chromium's net_error_list.h it is a *routing* failure ("no route to host"),
# which can be transient (VPN drop, IPv6 flap), NOT a name-resolution failure;
# it must keep its normal retry budget.
_DNS_FAILURE_RE = re.compile(
    r"ERR_NAME_NOT_RESOLVED|ERR_NAME_RESOLUTION_FAILED|"
    r"getaddrinfo\s+ENOTFOUND",
    re.IGNORECASE)


def _classify_goto_error(exc: Exception) -> str | None:
    """Classify a ``page.goto`` navigation exception (FIX 13).

    Returns ``"url_unreachable"`` for a genuine DNS/name-resolution failure --
    a deterministic, NEVER-retryable dead end (see ``_DNS_FAILURE_RE``) -- so
    the caller can tag the result terminal instead of letting it fall into
    the generic (retryable) exception path. Returns ``None`` for every other
    navigation error (a slow server, connection reset, plain timeout, ...),
    which CAN be transient and must keep its normal retry budget.
    """
    msg = str(exc) or ""
    if _DNS_FAILURE_RE.search(msg):
        return "url_unreachable"
    return None


def _greenhouse_job_id(job: dict[str, Any], url: str | None) -> str | None:
    """The stable Greenhouse job id (``gh_jid``) for a Greenhouse posting.

    Prefers the DB ``external_id`` (Greenhouse's own numeric job id); falls back
    to a ``?gh_jid=<id>`` query param carried by a company-hosted apply URL.
    """
    ext = str(job.get("external_id") or "").strip()
    if ext.isdigit():
        return ext
    m = re.search(r"[?&]gh_jid=(\d+)", url or "")
    return m.group(1) if m else None


def _normalize_greenhouse_apply_url(job: dict[str, Any], url: str | None) -> str | None:
    """Resolve a Greenhouse posting to its DIRECT embed application-form URL.

    Many Greenhouse jobs are surfaced via the company's OWN careers site
    (``pinterestcareers.com/jobs/?gh_jid=...``, ``nuro.ai/careersitem?gh_jid=...``)
    instead of a ``*.greenhouse.io`` page. Those company pages are either a
    job-DESCRIPTION page with NO application form (root cause of Pinterest's
    "submit button not found") or embed the real form inside an IFRAME (so the
    top-page fill/confirmation logic misses it -> Nuro's "submit clicked but no
    confirmation signal"). Greenhouse's ``embed/job_app`` endpoint renders JUST
    the fillable, submittable application form on the TOP page -- the exact shape
    ``drive_form`` handles (stable ``#first_name``/file/submit ids, standard
    "Thank you for applying" confirmation) -- so rewrite to it when we can.

    A URL that is ALREADY on ``*.greenhouse.io`` (the canonical hosted/embed form
    that works today, e.g. Gusto) is left untouched, so this only ever REPAIRS a
    company-hosted URL, never perturbs one that already works. Falls back to the
    original URL if no Greenhouse job id is resolvable.
    """
    if not url:
        return url
    if "greenhouse.io" in url.lower():
        return url  # already a Greenhouse-hosted / embed form -- do not disturb
    gh_jid = _greenhouse_job_id(job, url)
    if not gh_jid:
        return url
    token = str(job.get("company_token") or "").strip()
    if token:
        return (f"https://job-boards.greenhouse.io/embed/job_app"
                f"?for={token}&token={gh_jid}")
    # No company token on file: the classic token-only embed still resolves.
    return f"https://boards.greenhouse.io/embed/job_app?token={gh_jid}"


# --------------------------------------------------------------------------- #
# FIX 6: fields REVEALED by an earlier answer (a conditional/branching
# question -- e.g. "Do you need visa sponsorship?" -> Yes reveals "Visa
# type?") are invisible to every fill pass above, which all iterate the ONE
# `fields = extract_form_fields(page.content())` snapshot taken BEFORE any
# select/checkbox/radio was ever touched. A revealed field that isn't marked
# `required` was never even discovered by that snapshot, so it was never
# filled and never flagged missing -- a silent gap. `drive_form` re-extracts
# the live DOM once after the initial fill passes and diffs it against the
# original snapshot; any genuinely NEW field found here gets one more attempt
# through the same handlers (bounded to a single extra pass -- see
# drive_form's call site).
# --------------------------------------------------------------------------- #

def _field_identity(f: dict[str, Any]) -> str:
    """A control's identity for diffing two field-descriptor snapshots: id,
    else name, else the resolved label -- the same precedence `_selector_for`
    uses to target a specific control."""
    return f.get("id") or f.get("name") or (f.get("label") or "")[:60]


# --------------------------------------------------------------------------- #
# FIX 12: adaptive post-submit settle wait.
#
# A flat `page.wait_for_timeout(1500)` before capturing page text/URL for
# `verify_submission` under-reports real submissions: an SPA that renders its
# "Thank you for applying" confirmation via a slow async re-render (not a hard
# navigation) can take longer than 1.5s to land, so the ONE check at the 1.5s
# mark sees neither a URL change nor confirmation text and the driver reports
# an unverified needs_human for an application that actually went through.
# Polling instead -- breaking out the MOMENT a positive signal appears --
# fixes the false negative without ever re-clicking submit (the write-ahead
# marker already prevents that; this only extends how long we WAIT to
# observe the already-clicked result).
# --------------------------------------------------------------------------- #
_SETTLE_MIN_MS = 500     # always-honored minimum settle, even on an immediate
                         # hit -- avoids reading a fast SPA's confirmation DOM
                         # mid-transition
_SETTLE_POLL_MS = 500    # poll granularity
_SETTLE_MAX_MS = 8000    # total adaptive-wait budget (~7-8s)


def _wait_for_submission_settle(page, url_before: str | None,
                                page_text_before: str) -> None:
    """Adaptively wait, up to ~8s, for a post-submit confirmation to render.

    Polls in `_SETTLE_POLL_MS` increments, re-checking `verify_submission`
    against the LIVE page text/URL each time, and returns as soon as it sees
    a positive signal -- never re-clicking submit, only observing longer.
    Falls through to the caller's own final verification either way (this is
    purely how long we wait beforehand, not a replacement for it), so a
    genuinely unconfirmed submit still correctly times out to needs_human
    after the full budget elapses.
    """
    try:
        page.wait_for_timeout(_SETTLE_MIN_MS)
    except Exception:
        return
    waited = _SETTLE_MIN_MS
    while waited < _SETTLE_MAX_MS:
        try:
            page_text = page.inner_text("body")
            current_url = page.url
        except Exception:
            return
        try:
            ok, _sig = verify_submission(page_text, current_url, url_before,
                                         page_text_before=page_text_before)
        except Exception:
            ok = False
        if ok:
            return
        try:
            page.wait_for_timeout(_SETTLE_POLL_MS)
        except Exception:
            return
        waited += _SETTLE_POLL_MS


def _newly_revealed_fields(old_fields: list[dict[str, Any]],
                          live_fields: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fields present in a fresh live-DOM re-extraction (`live_fields`) that
    were NOT present in the very first pre-fill snapshot (`old_fields`) --
    i.e. fields a conditional/branching answer revealed mid-fill (FIX 6).
    Fields with no usable identity at all (no id/name/label) are skipped --
    there is nothing stable to target or de-dup them by.
    """
    seen = {_field_identity(f) for f in old_fields}
    out: list[dict[str, Any]] = []
    for f in live_fields:
        ident = _field_identity(f)
        if ident and ident not in seen:
            out.append(f)
            seen.add(ident)
    return out


def drive_form(job: dict[str, Any], spec: FormSpec, resume_path, cover_path=None,
               dry_run: bool = True, code_timeout: int = 180,
               code_file=None) -> ApplyResult:
    """Open the posting, fill known fields, upload resume, answer questions.

    Stops before submit unless a real submit is permitted. On any uncertainty it
    flags needs_human/failed rather than clicking blindly or claiming success.

    If, after submitting, the form asks for an emailed verification code, the
    driver polls a handoff file (`code_file`, default paths.VERIFICATION_CODE_FILE)
    for up to `code_timeout` seconds so a human operator can supply the code.
    """
    from . import abstention  # local import to avoid cycles
    from .. import config  # local import to avoid cycles
    from ..guardrails import is_blocklisted, submit_allowed  # local import to avoid cycles

    url = job.get("apply_url") or job.get("url")
    if spec.ats == "greenhouse":
        url = _normalize_greenhouse_apply_url(job, url)
    plan = {"url": url, "resume": str(resume_path) if resume_path else None, "ats": spec.ats}

    if not _playwright_available():
        return ApplyResult(
            status="needs_human",
            note=(f"Playwright not installed; dry-run plan only. Would open "
                  f"{plan['url']} and upload {plan['resume']}. "
                  f"Run scripts/setup.sh to enable browser automation."),
            filled_fields={"_plan_url": plan["url"] or ""},
            url=plan["url"],
        )

    from playwright.sync_api import sync_playwright  # type: ignore

    # A dead NODE_OPTIONS preload (a purged --require temp file) crashes
    # Playwright's Node driver on launch -- silently failing every application.
    # Strip it before opening the browser (see _strip_dead_node_preload).
    _strip_dead_node_preload()

    filled: dict[str, str] = {}
    answers: dict[str, str] = {}
    shot: str | None = None
    shot_path = _screenshot_path(job)
    # Write-ahead marker id (set just before the real submit click, live path
    # only). Declared here (function scope) so the outer except clause can
    # still attach it if an exception hits after the click.
    marker_id: int | None = None
    # Pre-submit abstention decision (see apply/abstention.py), set just before
    # the gate below. Declared here (function scope, None until then) so the
    # outer except clause can always safely stamp it via _with_abstain even if
    # an exception hits before the gate is ever reached.
    decision = None

    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            page = browser.new_page()
            try:
                page.goto(plan["url"], wait_until="domcontentloaded", timeout=45000)
            except Exception as e:
                # FIX 13: classify a DNS/name-resolution failure as a
                # deterministically-dead, NEVER-retryable outcome (the domain
                # simply does not resolve -- retrying 3x just burns wall-clock
                # on an identical failure) instead of falling into the
                # generic outer `except`, which reports a plain retryable
                # 'failed' with no tag `_apply_with_retries` can short-circuit
                # on. A non-DNS navigation error (slow server, connection
                # reset, timeout) is NOT classified here -- those CAN be
                # transient, so they fall through (`raise`) to the normal
                # retryable path unchanged.
                reason = _classify_goto_error(e)
                if reason:
                    browser.close()
                    return ApplyResult(
                        status="failed",
                        note=f"job posting URL unreachable ({reason}): "
                             f"{type(e).__name__}: {e}",
                        hard_block=reason, url=plan["url"])
                raise
            try:
                page.wait_for_load_state("networkidle", timeout=8000)
            except Exception:
                pass

            # Hard-form gate #1: CAPTCHA / login-account wall detected on the
            # freshly-loaded page. NEVER attempt to fill or solve it -- stop
            # here, screenshot, and report it for a human to finish (or skip).
            blocked = _check_hard_block(page, shot_path, plan["url"])
            if blocked:
                browser.close()
                return blocked

            # Hard-form gate #1b: the posting expired between sourcing and now.
            # Report an honest "job no longer open" outcome instead of filling
            # nothing and failing later with a misleading "submit button not
            # found" -- the applicant did nothing wrong; the job just closed.
            closed = _check_job_closed(page)
            if closed:
                shot = _capture(page, shot_path)
                browser.close()
                # FIX 13: tag as a terminal, deterministically-dead outcome
                # (`hard_block="posting_closed"`) so `_apply_with_retries`
                # short-circuits instead of burning its full retry budget on
                # a posting that is externally, permanently closed -- and so
                # this is distinguishable from an our-bug failure in the DB
                # by a stable `hard_block` tag rather than by grepping `note`.
                return ApplyResult(status="failed", note=closed,
                                   screenshot=shot, url=page.url,
                                   hard_block="posting_closed")

            # Role keywords threaded into free-text answers so they stay specific.
            keywords = derive_keywords(job)
            fill_log: list[str] = []

            # Parse the live (React-rendered) DOM into label-resolved descriptors.
            fields = extract_form_fields(page.content())

            # 1. Text-like controls: profile values win; everything else (incl.
            #    essays) is answered so no question is left blank. Each fill is
            #    verified and, if fill() didn't stick, retried via real keystrokes
            #    then a native-setter JS fallback (React-robust).
            _fill_text_fields(page, fields, job, keywords, filled, answers, fill_log)

            # 2. Native <select> menus.
            _fill_selects(page, fields, job, keywords, filled, fill_log)

            # 3. + 4. Custom React dropdowns / comboboxes. Ashby's type-aheads
            #    (role=combobox) are handled AUTHORITATIVELY by the Ashby branch
            #    (step 5b) via ashby_fill.fill_location/fill_combobox, so the
            #    generic passes are SKIPPED for Ashby: letting them also churn
            #    every Ashby combobox (each maxing out open/type/option-poll
            #    timeouts against a widget the generic openers don't understand)
            #    is pure duplicate work that made an Ashby fill take >2 minutes.
            if spec.ats != "ashby":
                # react-select (Greenhouse job-boards): open -> type -> click,
                # verified via .select__single-value (empty Country / work-auth fix).
                _fill_react_selects(page, job, keywords, filled, fill_log)
                # Other custom React dropdowns / comboboxes (open + click option).
                _fill_custom_dropdowns(page, job, keywords, filled, fill_log)

            # 4b. Lever's "Current location" question: a STRUCTURED async
            # typeahead (see apply/lever_fill.py for the full live-DOM
            # writeup) that the generic text-fill pass above deliberately
            # SKIPS (its `.fill()` would look like it "stuck" immediately,
            # then evaporate the moment focus leaves the field -- Lever's own
            # JS wipes it on blur while the suggestion dropdown is open; this
            # is the real incident: "Current location [required] No location
            # found ... / Loading" stuck forever). Handled authoritatively
            # here instead: type -> trigger the search -> wait for a real
            # suggestion -> commit it -> verify. Leaves the field BLANK
            # (never a half-typed query) on no reasonable match, so the
            # required-field gate below correctly stalls at needs_human
            # rather than ever submitting an unresolved location.
            if spec.ats == "lever":
                from . import lever_fill  # local import to avoid cycles

                city, state = lever_fill.profile_city_state()
                picked = lever_fill.fill_location(page, city, state)
                if picked:
                    filled["Current location"[:40]] = picked
                    fill_log.append(f"lever location <- {picked!r}")

            # 5. Radio groups + checkboxes (EEO, work-auth, sponsorship, consent).
            # `checkbox_missing` collects the question text of any REQUIRED
            # multi-option checkbox GROUP that nothing confidently matched
            # (FIX 5) -- merged into `missing` alongside `_missing_required_live`'s
            # own findings a few lines below, instead of letting an unresolved
            # required group sail through as a silent, false "filled".
            checkbox_missing: list[str] = []
            _fill_radios_and_checkboxes(page, job, keywords, filled, fill_log,
                                        missing=checkbox_missing)

            # 5b. Ashby-specific hardening. Ashby marks required-ness on the
            # QUESTION LABEL (never the control's own required/aria-required
            # attribute), renders a Yes/No question as visible Yes/No BUTTONS
            # over a hidden, tabindex=-1 checkbox (the generic checkbox filler
            # tries to .check()/.click() that hidden checkbox directly, which
            # is never actionable and silently fails), and renders Location as
            # a custom type-ahead combobox with NO id (label[for] resolves to
            # nothing). None of that is handled by the generic passes above
            # (proven live against SentiLink/Abridge/Quora Ashby forms -- see
            # apply/ashby_fill.py). `ashby_plan` becomes the AUTHORITATIVE
            # required/kind source used a few lines down instead of the blind,
            # attribute-based `_missing_required_live` scan for this ATS.
            ashby_plan: list[dict[str, Any]] | None = None
            if spec.ats == "ashby":
                from . import ashby_fill  # local import to avoid cycles

                ashby_plan = ashby_fill.ashby_field_plan(page)
                for item in ashby_plan:
                    field_path = item.get("field_path") or ""
                    kind = item.get("kind") or ""
                    label = item.get("label") or field_path
                    if not field_path or not label:
                        continue
                    key = (label or field_path)[:40]
                    if key in filled:
                        continue
                    if kind == "yesno":
                        picked = ashby_fill.fill_yesno(page, field_path, label,
                                                       job=job, keywords=keywords)
                        if picked:
                            filled[key] = picked
                            answers[label[:60]] = picked
                            fill_log.append(f"ashby yesno {key!r} <- {picked!r}")
                    elif kind == "location":
                        picked = ashby_fill.fill_location(
                            page, field_path, ashby_fill.profile_city())
                        if picked:
                            filled[key] = picked
                            fill_log.append(f"ashby location {key!r} <- {picked!r}")
                    elif kind == "combobox":
                        picked = ashby_fill.fill_combobox(page, field_path, label,
                                                          job=job, keywords=keywords)
                        if picked:
                            filled[key] = picked
                            answers[label[:60]] = picked
                            fill_log.append(f"ashby combobox {key!r} <- {picked!r}")
                    elif kind in ("text", "email", "tel", "textarea"):
                        # ID-LESS identity-field fallback (real live incident:
                        # "required fields empty: Email, Phone Number" /
                        # "validation errors: Full Name; Email"). Only ever
                        # reached when the generic id/name-based pass above
                        # (`_fill_text_fields`) did NOT already fill this
                        # control -- see ashby_fill.fill_text_field's module
                        # comment for the full root-cause writeup.
                        picked = ashby_fill.fill_text_field(page, field_path, label,
                                                            job=job, keywords=keywords)
                        if picked:
                            filled[key] = picked
                            answers[label[:60]] = picked
                            fill_log.append(f"ashby text {key!r} <- {picked!r}")
                    elif kind == "select":
                        # ID-LESS dropdown fallback (e.g. a pronouns <select>
                        # with no id/name of its own) -- same rationale as
                        # the text/email/tel branch above; only reached when
                        # the generic `_fill_selects` pass didn't already
                        # fill it.
                        picked = ashby_fill.fill_select_field(page, field_path, label,
                                                              job=job, keywords=keywords)
                        if picked:
                            filled[key] = picked
                            answers[label[:60]] = picked
                            fill_log.append(f"ashby select {key!r} <- {picked!r}")

            # 5c. ONE bounded re-scan-and-fill pass for fields REVEALED by an
            # earlier answer (FIX 6). `fields` above was extracted from the
            # DOM BEFORE any select/checkbox/radio was touched; a
            # conditionally-revealed follow-up question (e.g. "Sponsorship
            # needed?" -> Yes reveals "Visa type?") that is not itself marked
            # `required` would otherwise never be discovered, filled, or
            # flagged -- a silent gap. Re-extracting once and diffing catches
            # it; bounded to a SINGLE extra pass (never a loop) so a
            # pathological form can't cascade this into an unbounded re-scan.
            try:
                rescan_fields = extract_form_fields(page.content())
            except Exception:
                rescan_fields = []
            revealed = _newly_revealed_fields(fields, rescan_fields)
            if revealed:
                fill_log.append(
                    f"re-scan found {len(revealed)} newly-revealed field(s): "
                    + ", ".join((f.get('label') or f.get('name') or f.get('id')
                                 or '?')[:40] for f in revealed))
                _fill_text_fields(page, revealed, job, keywords, filled, answers,
                                  fill_log)
                _fill_selects(page, revealed, job, keywords, filled, fill_log)
                if spec.ats != "ashby":
                    _fill_react_selects(page, job, keywords, filled, fill_log)
                    _fill_custom_dropdowns(page, job, keywords, filled, fill_log)
                _fill_radios_and_checkboxes(page, job, keywords, filled, fill_log,
                                            missing=checkbox_missing)
                # Fold the newly-discovered controls into `fields` so the
                # required-field audit below (`_missing_required_live`) also
                # judges them -- a revealed field this pass STILL can't fill
                # (or is a type we don't handle) is then honestly reported
                # missing rather than silently dropped.
                fields = fields + revealed

            # 6. Upload resume. Prefer the dedicated #resume input (Greenhouse has
            # a separate #cover_letter file input; Ashby's is #_systemfield_resume,
            # matched via spec.resume_input). After setting the file, WAIT for the
            # ATS's own upload UI to register (Greenhouse uploads to storage and
            # then shows the filename); submitting before that yields "Resume/CV is
            # required" even though a file was chosen.
            if resume_path:
                try:
                    fi = (page.query_selector("input#resume[type=file]")
                          or page.query_selector(spec.resume_input)
                          or page.query_selector("input[type=file]"))
                    if fi:
                        fi.set_input_files(str(resume_path))
                        fill_log.append("resume upload attempted")
                        # Independently verify the browser's OWN file input
                        # really holds the selected file before ever recording
                        # it as filled -- set_input_files() RETURNING without
                        # raising is not itself proof of a successful upload
                        # (the selector fallbacks above could have resolved to
                        # a decoy/non-functional input); this synchronous
                        # `.files` check is what stops a silently-failed
                        # attach from ever reading as "resume_uploaded" to the
                        # deterministic hard-correctness gate / abstention
                        # score (apply/abstention.py).
                        confirmed = False
                        try:
                            confirmed = bool(fi.evaluate(
                                "el => !!(el.files && el.files.length > 0)"))
                        except Exception:
                            confirmed = False
                        import os as _os
                        base = _os.path.basename(str(resume_path))
                        for _ in range(40):  # up to ~20s for the ATS's own UI to register
                            try:
                                if page.evaluate(
                                        "(b) => document.body.innerText.includes(b)", base):
                                    fill_log.append("resume upload confirmed (UI)")
                                    break
                            except Exception:
                                pass
                            page.wait_for_timeout(500)
                        if confirmed:
                            filled["_resume"] = str(resume_path)
                            fill_log.append("resume upload confirmed")
                except Exception:
                    pass

            # 6a. Cover letter: only into the dedicated #cover_letter input
            # (Greenhouse), and only when one was generated for this job.
            # cover_path used to be accepted and silently ignored, so a form
            # that REQUIRES a cover letter failed validation after the click.
            if cover_path:
                try:
                    ci = page.query_selector("input#cover_letter[type=file]")
                    if ci:
                        ci.set_input_files(str(cover_path))
                        import os as _os
                        cbase = _os.path.basename(str(cover_path))
                        for _ in range(40):
                            try:
                                if page.evaluate(
                                        "(b) => document.body.innerText.includes(b)", cbase):
                                    break
                            except Exception:
                                pass
                            page.wait_for_timeout(500)
                        if ci.evaluate("el => !!(el.files && el.files.length > 0)"):
                            filled["_cover_letter"] = str(cover_path)
                            fill_log.append("cover letter upload confirmed")
                except Exception:
                    pass

            # 6b. Writing-sample file upload (if the form has one): generate a
            # sample grounded in the applicant's REAL published work and upload
            # it, exactly like the resume above. Re-parse fields first since the
            # DOM may have shifted after the fill/upload passes above.
            try:
                ws_fields = extract_form_fields(page.content())
            except Exception:
                ws_fields = fields
            _fill_writing_sample_files(page, browser, ws_fields, job, filled, fill_log)
            # 6c. Transcript file upload (if the form has a transcript field):
            # upload the configured academic-transcript PDF (never the resume).
            _fill_transcript_files(page, ws_fields, filled, fill_log)

            # Hard-form gate #2: some CAPTCHA widgets (e.g. an invisible
            # reCAPTCHA, or a challenge triggered by form interaction) render
            # only after filling starts. Re-check right before we would submit
            # -- still NEVER attempt to solve it, whatever was already filled.
            blocked = _check_hard_block(page, shot_path, plan["url"])
            if blocked:
                blocked.answers = answers
                blocked.filled_fields = filled
                browser.close()
                return blocked

            allowed, why = submit_allowed(dry_run)

            # 6. Re-verify required fields against LIVE values after the full pass.
            # Ashby marks required-ness on the LABEL, not the control, so the
            # generic attribute-based audit above is blind to it (a blank
            # Yes/No, blank Location, or an unconfirmed résumé would silently
            # pass). `ashby_plan` (built in step 5b) is the authoritative
            # required/kind source for Ashby; this SAME `missing` list also
            # feeds abstention.evaluate()/deterministic_block() below, so
            # fixing it here fixes both the immediate refuse-to-submit gate
            # right below AND the deterministic hard-correctness gate.
            if spec.ats == "ashby" and ashby_plan is not None:
                from . import ashby_fill  # local import to avoid cycles

                missing = ashby_fill.missing_required_ashby(page, ashby_plan)
            else:
                missing = _missing_required_live(page, fields, resume_path)
            # FIX 5: fold in any REQUIRED checkbox GROUP `_fill_radios_and_
            # checkboxes` reported as unresolved (nothing confidently
            # matched) -- `_missing_required_live` itself never judges
            # checkbox/radio controls (see its own type-skip list), so
            # without this a required "select all that apply" group left
            # entirely unchecked would otherwise pass this gate silently.
            for m in checkbox_missing:
                if m not in missing:
                    missing.append(m)

            if not allowed:
                # Safe reviewable artifact: filled + screenshot, no submit.
                shot = _capture(page, shot_path)
                # Diagnostic-only (never blocks dry-run, which never submits
                # regardless): surface whether the SAME deterministic
                # hard-correctness gate the live path enforces (see
                # abstention.deterministic_block) would ALSO refuse this exact
                # fill, and the EXACT detect_validation_errors() strings behind
                # it -- so an operator can see + fix a real gap (or a detector
                # false positive) from a dry-run alone, without ever needing a
                # live attempt to find out. Best-effort: any failure here just
                # omits the diagnostic, it never changes the 'filled' status.
                validation_errors_pre: list[str] = []
                gate_note = ""
                try:
                    validation_errors_pre = detect_validation_errors(page.content())
                except Exception:
                    validation_errors_pre = []
                try:
                    diag_decision = abstention.evaluate(
                        ats=spec.ats, fields=fields, filled=filled, answers=answers,
                        missing=missing, page=page, resume_path=resume_path)
                    if config.enforce_hard_gate():
                        diag_reason = abstention.deterministic_block(diag_decision.features)
                        if diag_reason:
                            gate_note = f"; PRE-SUBMIT GATE WOULD BLOCK LIVE: {diag_reason}"
                            if validation_errors_pre:
                                gate_note += (
                                    f" [errors: {'; '.join(validation_errors_pre[:8])}]")
                except Exception:
                    gate_note = ""
                browser.close()
                note = f"dry-run: form filled ({len(fill_log)} controls), submit skipped ({why})"
                if missing:
                    note += f"; required fields still empty: {', '.join(missing)}"
                note += gate_note
                return ApplyResult(status="filled", note=note, answers=answers,
                                   filled_fields=filled, screenshot=shot,
                                   missing_fields=missing, errors=validation_errors_pre,
                                   url=plan["url"])

            # Live path. Refuse to submit an invalid form.
            if missing:
                shot = _capture(page, shot_path)
                browser.close()
                return ApplyResult(
                    status="needs_human",
                    note=("not submitted: required fields empty after fill: "
                          f"{', '.join(missing)}"),
                    answers=answers, filled_fields=filled, screenshot=shot,
                    missing_fields=missing, url=plan["url"])

            # 7. Locate + click submit. Ashby's real submit button is a plain
            # <button> (never type=submit), so it is routed through the
            # dedicated Ashby locator; every other ATS keeps _find_submit.
            if spec.ats == "ashby":
                from . import ashby_fill  # local import to avoid cycles

                btn = ashby_fill.find_submit_ashby(page)
            else:
                btn = _find_submit(page, spec)
            if not btn:
                shot = _capture(page, shot_path)
                browser.close()
                return ApplyResult(status="needs_human",
                                   note="submit button not found on page",
                                   answers=answers, filled_fields=filled,
                                   screenshot=shot, url=plan["url"])

            # Ashby's submit control can be LOCATED but still genuinely
            # DISABLED (the form considers itself invalid for a reason this
            # module doesn't recognize, e.g. a required control this build
            # doesn't yet classify). Never force a click on it -- abstain
            # honestly with a specific note instead of a blind click attempt
            # that would otherwise surface only as a generic timeout/failure.
            if spec.ats == "ashby":
                from . import ashby_fill  # local import to avoid cycles

                if ashby_fill.is_submit_disabled(btn):
                    shot = _capture(page, shot_path)
                    browser.close()
                    return ApplyResult(
                        status="needs_human",
                        note=("not submitted: Ashby submit button is present "
                              "but disabled -- form still considers itself "
                              "invalid"),
                        answers=answers, filled_fields=filled,
                        screenshot=shot, url=plan["url"])

            # Last-line blocklist guard -- checked again HERE, immediately
            # before the write-ahead marker / real click, even though
            # guardrails.can_apply already refuses a blocklisted company
            # upstream (orchestrate.run_pipeline / apply_one). This is
            # defense-in-depth: drive_form itself must never click submit for
            # a blocklisted company regardless of how/whether a caller
            # bypassed the upstream gate (e.g. a script or test calling
            # drive_form/apply_to directly).
            if is_blocklisted(job.get("company", "")):
                shot = _capture(page, shot_path)
                browser.close()
                return ApplyResult(
                    status="needs_human",
                    note=(f"blocklisted company ({job.get('company')!r}) -- "
                          "refusing to submit; apply manually"),
                    answers=answers, filled_fields=filled, screenshot=shot,
                    url=plan["url"])

            # Pre-submit abstention gate (Phase 1: SHADOW MODE). Computes a
            # transparent risk score over the filled-form state and persists
            # it (via the abstain_* ApplyResult fields, stamped below) for
            # later per-ATS conformal calibration -- see apply/abstention.py.
            # In shadow mode `decision.mode` is "shadow", so the `enforce`
            # branch below is provably dead code and live apply behavior is
            # unchanged; Phase 2 flips config's abstention mode to make it live.
            decision = abstention.evaluate(ats=spec.ats, fields=fields, filled=filled,
                                           answers=answers, missing=missing, page=page,
                                           resume_path=resume_path)

            # DETERMINISTIC hard-correctness gate (NOT the soft score above --
            # see abstention.deterministic_block's docstring). ALWAYS ON,
            # independent of `decision.mode`/config.abstention_mode(): a
            # required field still empty / a validation error already visible
            # on the page / no résumé confirmed uploaded are plain correctness
            # checks, not a calibrated judgment call, so this enforces from
            # day one (config.enforce_hard_gate, default True) rather than
            # waiting for Phase 2 -- this is the check that would have caught
            # the Ashby blank-field submits. Note `missing` (required fields
            # still empty) is ALSO already refused a few lines above this gate
            # (the live-path check right after `_missing_required_live`), so
            # in practice this most commonly fires on condition (2) --
            # decision.features is best-effort ({} if evaluate() itself
            # errored, e.g. a broken config), in which case this gate simply
            # has nothing to check and no-ops, matching evaluate()'s own
            # never-block-on-internal-failure contract.
            if config.enforce_hard_gate():
                reason = abstention.deterministic_block(decision.features)
                if reason:
                    shot = _capture(page, shot_path)
                    browser.close()
                    return _with_abstain(ApplyResult(
                        status="needs_human",
                        note=f"not submitted: form failed a hard correctness check ({reason})",
                        hard_block="broken_form",
                        answers=answers, filled_fields=filled,
                        screenshot=shot, url=plan["url"]), decision)

            if decision.mode == "enforce" and decision.would_block:
                shot = _capture(page, shot_path)
                browser.close()
                # Terminal: an enforce-abstain is NOT retryable. Without a
                # hard_block, orchestrate._apply_with_retries would retry this
                # needs_human result, and because screener answers are
                # non-deterministic a later attempt could score below threshold
                # and actually submit the exact application the gate refused --
                # silently overriding enforce mode (gavin red-team kill shot).
                return _with_abstain(ApplyResult(
                    status="needs_human", note=decision.note,
                    hard_block="abstention",
                    answers=answers, filled_fields=filled,
                    screenshot=shot, url=plan["url"]), decision)

            # Lever-only: its submit button can stay greyed-out/disabled
            # until every required question passes the ATS's OWN
            # client-side validation (see lever_fill.wait_submit_enabled's
            # docstring for the live incident this fixes -- an opaque
            # "submit click failed: TimeoutError" instead of an honest,
            # specific abstain). Checked here, AFTER the hard-correctness/
            # abstention gates above (so their shadow-mode logging still
            # runs unchanged) but BEFORE the write-ahead marker, so a
            # button that never enables is never marked submit_clicked and
            # never force-clicked.
            if spec.ats == "lever":
                from . import lever_fill  # local import to avoid cycles

                if not lever_fill.wait_submit_enabled(page, btn):
                    shot = _capture(page, shot_path)
                    browser.close()
                    return _with_abstain(ApplyResult(
                        status="needs_human",
                        note=("not submitted: Lever submit button stayed "
                              "disabled after fill (a required question the "
                              "ATS itself never accepted as answered) -- "
                              "abstaining rather than forcing a click"),
                        answers=answers, filled_fields=filled,
                        screenshot=shot, url=plan["url"]), decision)

            # Write-ahead marker: recorded BEFORE the real click so a crash
            # after clicking (but before we know the outcome) is remembered as
            # an open, unresolved submit rather than silently lost -- guardrails
            # then refuses to re-submit this job until it is resolved.
            marker_id = _mark_submit_clicked(job)

            url_before = page.url
            # Capture the pre-submit page text so verify_submission can require a
            # success signal to be NEWLY present (a phrase already in the page's
            # static chrome/footer must never read as a confirmation) -- honesty
            # invariant: never record 'submitted' off boilerplate present before
            # the click.
            try:
                page_text_before = page.inner_text("body")
            except Exception:
                page_text_before = ""
            # Anchor for the code-freshness window: the exact moment THIS
            # job's submit is clicked, which is when an ATS actually emails
            # the security code -- see _handle_verification_code /
            # verify_code.wait_for_code's `since` for why this precise anchor
            # (rather than a generic "now minus a wide skew" computed later,
            # inside wait_for_code) is what stops a same-company sibling
            # job's already-emailed code from being mistaken for this job's.
            submit_clicked_at = datetime.now(timezone.utc)
            try:
                btn.click(timeout=8000)
            except Exception as e:
                shot = _capture(page, shot_path)
                browser.close()
                return _with_abstain(ApplyResult(
                    status="failed",
                    note=f"submit click failed: {type(e).__name__}: {e}",
                    answers=answers, filled_fields=filled,
                    screenshot=shot, url=plan["url"], marker_id=marker_id), decision)

            # Let the submission settle (navigation and/or async POST + re-render).
            for waiter in ("networkidle", "load"):
                try:
                    page.wait_for_load_state(waiter, timeout=10000)
                except Exception:
                    pass
            # FIX 12: adaptive poll (up to ~8s) instead of a flat 1.5s wait --
            # see _wait_for_submission_settle's docstring.
            _wait_for_submission_settle(page, url_before, page_text_before)

            # 5b. Attended-mode email verification-code handoff.
            # Only engage if the submit did NOT already land on a confirmation
            # (protects the common no-code happy path). If a code field is
            # present, poll the handoff file for an operator-supplied code, fill
            # it, and click continue/submit before verifying.
            code_outcome = _handle_verification_code(
                page, spec, code_file, code_timeout, url_before,
                answers, filled, shot_path, company=job.get("company", ""),
                page_text_before=page_text_before,
                submit_clicked_at=submit_clicked_at)
            if code_outcome is not None:
                code_outcome.marker_id = marker_id
                browser.close()
                return _with_abstain(code_outcome, decision)

            # 6. VERIFY before claiming success.
            try:
                page_text = page.inner_text("body")
            except Exception:
                page_text = ""
            try:
                page_html = page.content()
            except Exception:
                page_html = ""
            current_url = page.url

            # Explicit success element override (e.g. a known confirmation node).
            explicit_ok = False
            if spec.success_selector:
                try:
                    explicit_ok = page.query_selector(spec.success_selector) is not None
                except Exception:
                    explicit_ok = False

            errors = detect_validation_errors(page_html)
            ok, signal = verify_submission(page_text, current_url, url_before,
                                           page_text_before=page_text_before)

            shot = _capture(page, shot_path)
            browser.close()

            if ok or explicit_ok:
                sig = signal or f"confirmation element {spec.success_selector!r}"
                return _with_abstain(ApplyResult(
                    status="submitted",
                    note=f"submitted (verified): {sig}",
                    answers=answers, filled_fields=filled,
                    screenshot=shot, url=current_url,
                    marker_id=marker_id), decision)

            if errors:
                return _with_abstain(ApplyResult(
                    status="failed",
                    note=("submit attempted but validation errors detected: "
                          + "; ".join(errors[:5])),
                    answers=answers, filled_fields=filled, screenshot=shot,
                    errors=errors, url=current_url, marker_id=marker_id), decision)

            # Clicked, no error, but no positive confirmation -> unverified.
            return _with_abstain(ApplyResult(
                status="needs_human",
                note=("submit clicked but NO confirmation signal detected "
                      "(no thank-you text, no confirmation URL). Treating as "
                      "UNVERIFIED — do not assume it was submitted. "
                      f"Final URL: {current_url}"),
                answers=answers, filled_fields=filled, screenshot=shot,
                url=current_url, marker_id=marker_id), decision)
    except Exception as e:
        return _with_abstain(ApplyResult(
            status="failed", note=f"{type(e).__name__}: {e}",
            answers=answers, filled_fields=filled, screenshot=shot,
            url=plan["url"], marker_id=marker_id), decision)


def _missing_required_live(page, fields: list[dict[str, Any]], resume_path) -> list[str]:
    """Check required controls against their LIVE values in the browser.

    Text-like controls are read via input_value(); a required file input is
    satisfied when a resume was uploaded. Returns human-readable labels of the
    controls that are still empty.
    """
    missing: list[str] = []

    # --- React-select pass (container-aware; fixes BUG 1) -------------------- #
    # Judge every required react-select ONCE at the container level so the two
    # required inner inputs (primary select__input + secondary remix-css-*) never
    # produce a false "still empty". A container is satisfied iff it committed a
    # non-empty .select__single-value; only an empty container is reported.
    try:
        scanned = page.evaluate(_JS_REQUIRED_REACT_SELECTS)
    except Exception:
        scanned = []
    for c in scanned or []:
        if not c.get("filled"):
            missing.append((c.get("label") or "dropdown").strip() or "dropdown")

    # --- Native / file / value-attribute pass ------------------------------- #
    for f in fields:
        if not f.get("required"):
            continue
        label = f.get("label") or f.get("name") or f.get("id") or "unknown field"
        typ = (f.get("type") or "").lower()
        if typ == "file":
            if not resume_path:
                missing.append(label)
            continue
        if typ in ("submit", "button", "reset", "hidden", "image", "checkbox", "radio"):
            continue
        sel = _selector_for(f)
        if not sel:
            # Non-locatable required control. If the parsed value attribute is
            # non-empty it is satisfied (pre-filled). Otherwise we neither judge
            # nor flag it here: it is either a react-select inner input (already
            # accounted for by the container pass above — flagging it would be a
            # false positive) or a control the driver cannot even select to fill
            # (flagging it would only wedge the form forever). React-select
            # completeness is authoritative from the container scan.
            continue
        loc = None
        try:
            loc = page.locator(sel).first
        except Exception:
            loc = None
        # A react-select combobox holds its value in .select__single-value, not in
        # the input's value. If this control is inside a react-select container it
        # was already judged by the container pass — skip it here (do NOT re-check
        # the input's own empty value).
        if loc is not None:
            try:
                rs = loc.evaluate(_JS_REACT_SELECT_STATE)
            except Exception:
                rs = None
            if rs in ("filled", "empty"):
                continue
        try:
            val = loc.input_value(timeout=2000) if loc is not None else (f.get("value") or "")
        except Exception:
            val = f.get("value") or ""
        if not str(val).strip():
            missing.append(label)
    # De-dup preserve order.
    seen: set[str] = set()
    out: list[str] = []
    for m in missing:
        if m not in seen:
            seen.add(m)
            out.append(m)
    return out


# Small clock-drift/send-latency allowance applied to submit_clicked_at when
# it is used as wait_for_code's `since` anchor -- NOT a settling-gap skew (the
# anchor is the click itself, so no settling-gap padding is needed at all;
# see _handle_verification_code's docstring). Deliberately much smaller than
# wait_for_code's own 300s no-anchor default, which is what let a same-company
# sibling job's already-emailed code look "fresh enough" (the Anduril bug).
_CODE_SINCE_SKEW_S = 10


def _handle_verification_code(page, spec: FormSpec, code_file, code_timeout: int,
                              url_before: str | None, answers: dict[str, str],
                              filled: dict[str, str], shot_path: str,
                              company: str = "", page_text_before: str = "",
                              submit_clicked_at: datetime | None = None):
    """Detect + service an emailed verification-code step, if the form has one.

    ``company`` is threaded to ``verify_code.wait_for_code`` as the anti-spoof
    binding: the IMAP source only accepts a code email that also carries this
    job's company signal, so a random "your code: 123456" email from an
    unrelated sender is never mistaken for this application's code.

    ``submit_clicked_at`` -- the exact wall-clock moment THIS job's submit was
    clicked (captured by the caller right before ``btn.click()``), threaded to
    ``verify_code.wait_for_code`` as its freshness anchor (``since``). This
    replaces ``wait_for_code``'s own generic "now minus a wide skew" default
    with the real event that triggers the ATS to send the code, so the
    freshness window can be tight AND correct. That precision is what stops a
    SAME-COMPANY sibling job's code -- requested seconds to a couple of
    minutes earlier by a DIFFERENT job, still sitting fresh-looking in the
    inbox under the wide default skew -- from being mistaken for this job's
    code (the confirmed root cause of the Anduril/GRVTY/Scale AI/Together AI
    "Incorrect security code" failures: two code-requiring jobs at the same
    company, applied back-to-back).

    Detection is deliberately two-layered: (1) a structurally-located code
    INPUT (``verify_code.find_code_field``, keyed off label/name/placeholder
    text) and, failing that, (2) a page-prose signal
    (``looks_like_code_prompt`` -- "please provide the security code we
    emailed you", "enter the code we sent you", ...) that still identifies the
    step even when the input itself has no matching label (e.g. a bare OTP
    box). This ordering is the fix for a real production bug: a security-code
    page was falling through to ``detect_validation_errors``/'failed' instead
    of ever having its code serviced, because the code step was never
    positively recognised -- THIS function (called BEFORE
    ``detect_validation_errors`` in the caller) must always claim the page
    first when it is unmistakably a code step, so a code prompt can never be
    misread as a validation failure.

    Returns:
      * None  -> no code needed (or code supplied + continue clicked): the
                 caller proceeds to the normal success verification.
      * ApplyResult(needs_human) -> a code step is present but no operator/
                 IMAP code arrived within the timeout, or no fillable code
                 input could be located despite an unmistakable code prompt
                 (screenshot already captured either way).
    """
    from .. import paths, verify_code  # local import to avoid cycles

    # If the submit already reached a confirmation, there is no code step.
    try:
        peek_text = page.inner_text("body")
    except Exception:
        peek_text = ""
    already_ok, _ = verify_submission(peek_text, page.url, url_before,
                                      page_text_before=page_text_before)
    if already_ok:
        return None

    # Look for a code field; if absent, try a "send code" button then re-check.
    try:
        fields = extract_form_fields(page.content())
    except Exception:
        fields = []
    code_field = verify_code.find_code_field(fields)
    if not code_field and _click_send_code(page):
        try:
            page.wait_for_load_state("networkidle", timeout=8000)
        except Exception:
            pass
        page.wait_for_timeout(1000)
        try:
            fields = extract_form_fields(page.content())
        except Exception:
            fields = []
        code_field = verify_code.find_code_field(fields)

    if not code_field and looks_like_code_prompt(peek_text):
        # The page text is unmistakably a code-entry prompt, but the field
        # extractor's label-based match missed the input itself (e.g. an OTP
        # box with no code-shaped label/name). Fall back to direct CSS
        # selectors (autocomplete=one-time-code, name/id/placeholder
        # containing "verification"/"security code"/etc.) BEFORE ever
        # conceding there is no code step -- this is the guard that stops a
        # code page from being mistaken for a validation failure.
        for sel in verify_code.code_field_selectors():
            try:
                el = page.query_selector(sel)
            except Exception:
                el = None
            if el:
                code_field = {"_css_selector": sel}
                break

    if not code_field:
        if looks_like_code_prompt(peek_text):
            # Text says this is unmistakably a code step, but no fillable
            # input could be located at all. NEVER let this fall through to
            # detect_validation_errors -- its instructional copy ("please
            # provide the security code we emailed you", the per-field "*"
            # required marker) is not a validation error and must not be
            # reported as 'failed'. Surface it honestly instead.
            shot = _capture(page, shot_path)
            return ApplyResult(
                status="needs_human",
                note=("verification-code prompt detected on the page but no "
                      "fillable code input could be located"),
                answers=answers, filled_fields=filled, screenshot=shot, url=page.url)
        return None  # No code step; proceed to normal verification.

    # SMS / phone verification code: this pipeline only auto-fetches EMAILED
    # codes (verify_code.py polls the file handoff + Gmail INBOX). If the page
    # says the code was/will be texted or called to a phone, do NOT wait/hang
    # for `code_timeout` seconds on a code that can never arrive -- bail out
    # immediately as a hard block for a human to finish (or skip).
    try:
        page_html = page.content()
    except Exception:
        page_html = ""
    sms_sig = classify.detect_sms_verification(page_html)
    if sms_sig:
        shot = _capture(page, shot_path)
        return ApplyResult(
            status="needs_human",
            note=f"SMS/phone code required — email-only supported ({sms_sig})",
            hard_block="sms_verification",
            answers=answers, filled_fields=filled, screenshot=shot, url=page.url)

    cf = code_file or paths.VERIFICATION_CODE_FILE
    # Anchor freshness to THIS job's actual submit click, not wait_for_code's
    # own generic "now minus a wide skew" -- see this function's docstring for
    # why (the same-company sibling-code incident). A small allowance covers
    # only clock drift / the ATS's own send latency, not a settling gap.
    since = None
    if submit_clicked_at is not None:
        since = submit_clicked_at - timedelta(seconds=_CODE_SINCE_SKEW_S)
    # The employer name as the apply page shows it ("Job Application for X at
    # Reflexivity") is an alias for binding the code mail; the page is the
    # job's own ATS page, so this cannot widen binding to an unrelated sender.
    code_company = company
    try:
        m_at = re.search(r"\bat\s+(.+?)\s*$", page.title() or "")
        if m_at and m_at.group(1).strip().lower() != (company or "").strip().lower():
            code_company = f"{company}||{m_at.group(1).strip()}"
    except Exception:
        pass
    code = verify_code.wait_for_code(cf, timeout_s=code_timeout, since=since,
                                      company=code_company)
    if not code:
        shot = _capture(page, shot_path)
        return ApplyResult(
            status="needs_human",
            note=("waiting for email verification code (none supplied within "
                  f"{code_timeout}s). Operator: write the code into "
                  f"{cf} and re-run."),
            answers=answers, filled_fields=filled, screenshot=shot, url=page.url)

    # Fill the code and continue. `code_field` is either a full field
    # descriptor from extract_form_fields (resolved via _selector_for) or the
    # CSS-selector fallback set above (`{"_css_selector": sel}`) when the
    # label-based extractor missed the input but the page prose was
    # unmistakably a code prompt.
    #
    # SEGMENTED / split OTP widget: Greenhouse (and many others) render the
    # security code as a ROW of single-character boxes rather than one input
    # holding the whole code -- `code_field` above only ever resolves to ONE
    # of those boxes (whichever the label/selector heuristics happened to
    # land on), so filling just that box silently drops the rest of the code.
    # Detect the box row directly on the live page and, if present, service
    # it instead of the single-field path.
    otp_boxes = _find_otp_boxes(page)
    if otp_boxes:
        if _fill_otp_boxes(page, otp_boxes, code):
            filled["_verification_code"] = code
    else:
        sel = code_field.get("_css_selector") or _selector_for(code_field)
        if sel:
            try:
                page.locator(sel).first.fill(code, timeout=4000)
                filled["_verification_code"] = code
            except Exception:
                pass
    cont = _find_continue(page, spec)
    if cont:
        try:
            cont.click(timeout=8000)
        except Exception:
            pass
    for waiter in ("networkidle", "load"):
        try:
            page.wait_for_load_state(waiter, timeout=10000)
        except Exception:
            pass
    # FIX 12: same adaptive settle as the no-code path -- the confirmation
    # after clicking Continue can render just as slowly as after the initial
    # submit click.
    _wait_for_submission_settle(page, url_before, page_text_before)
    return None  # Proceed to the existing success verification.


# The reliable signal for a segmented / split OTP box: each box only ever
# accepts ONE character. `[maxlength="1"]` matches with maxlength quoted
# either way ("1" or '1') via Playwright's attribute-value CSS matching.
_OTP_BOX_SELECTOR = 'input[maxlength="1"]'


def _find_otp_boxes(page) -> list:
    """Locate a segmented / split OTP code widget on the live page: 2+
    VISIBLE single-character input boxes that together spell out the emailed
    code, one character per box (Greenhouse's real security-code step is
    shaped exactly this way -- a row of `maxlength="1"` boxes -- rather than
    one field holding the whole code). Returns `[]` if no such group exists
    (single-field code inputs are unaffected -- see the caller's fallback).
    """
    try:
        candidates = page.query_selector_all(_OTP_BOX_SELECTOR)
    except Exception:
        candidates = []
    boxes: list = []
    for el in candidates:
        try:
            if el.is_visible():
                boxes.append(el)
        except Exception:
            continue
    return boxes if len(boxes) >= 2 else []


def _otp_boxes_value(boxes: list) -> str:
    """Concatenate the boxes' current values, in DOM order."""
    parts = []
    for b in boxes:
        try:
            parts.append(b.input_value(timeout=1000) or "")
        except Exception:
            parts.append("")
    return "".join(parts)


def _fill_otp_boxes(page, boxes: list, code: str) -> bool:
    """Enter `code` into a segmented OTP box row; returns True iff it took.

    Primary strategy: focus the FIRST box and type the whole code with
    per-character keystrokes (`keyboard.type(..., delay=...)`) -- this is
    exactly what a human typing the code would do, and is what real
    segmented widgets are built around: each keystroke both fills the
    focused box AND auto-advances focus to the next one. Verified afterwards
    by reading the boxes' values back; if auto-advance didn't happen (some
    widgets need an explicit event, or don't auto-advance at all), FALL BACK
    to distributing one character per box directly via `fill`.

    Codes are mixed-case alphanumeric (e.g. "uI6Gb7m6") -- never upper/lower-
    cased, matched/verified exactly as fetched.
    """
    if not boxes or not code:
        return False

    try:
        boxes[0].click(timeout=4000)
        page.keyboard.type(code, delay=50)
    except Exception:
        pass
    if _otp_boxes_value(boxes) == code:
        return True

    # Fallback: auto-advance didn't take -- fill one character per box.
    for i in range(min(len(boxes), len(code))):
        try:
            boxes[i].fill(code[i], timeout=4000)
        except Exception:
            pass
    return _otp_boxes_value(boxes) == code


_SEND_CODE_TEXTS = ("Email me a code", "Send code", "Send verification code",
                    "Send verification", "Send me a code", "Email code",
                    "Send a code", "Request code")


def _click_send_code(page) -> bool:
    """Click a 'send/email a verification code' button if one exists."""
    for text in _SEND_CODE_TEXTS:
        try:
            loc = page.get_by_role("button", name=re.compile(re.escape(text), re.IGNORECASE))
            if loc.count() > 0:
                loc.first.click(timeout=6000)
                return True
        except Exception:
            continue
    return False


_CONTINUE_TEXTS = ("Verify", "Continue", "Confirm", "Submit", "Next",
                   "Verify code", "Submit code", "Confirm code",
                   "Submit Application", "Verify email")


def _find_continue(page, spec: FormSpec):
    """Locate the button that advances past the verification-code step."""
    for text in _CONTINUE_TEXTS:
        try:
            loc = page.get_by_role("button", name=re.compile(re.escape(text), re.IGNORECASE))
            if loc.count() > 0:
                return loc.first.element_handle()
        except Exception:
            continue
    return _find_submit(page, spec)


def _find_submit(page, spec: FormSpec):
    """Locate the submit control, trying spec selectors then text heuristics."""
    for sel in [s.strip() for s in (spec.submit_button or "").split(",") if s.strip()]:
        try:
            el = page.query_selector(sel)
            if el:
                return el
        except Exception:
            continue
    # Text-based fallbacks for React forms (Ashby) and varied labels.
    for text in ("Submit Application", "Submit application", "Submit", "Apply",
                 "Send application", "Submit my application"):
        try:
            loc = page.get_by_role("button", name=re.compile(text, re.IGNORECASE))
            if loc.count() > 0:
                return loc.first.element_handle()
        except Exception:
            pass
    for sel in ("button[type=submit]", "input[type=submit]"):
        try:
            el = page.query_selector(sel)
            if el:
                return el
        except Exception:
            continue
    return None
