"""Lever-specific form-fill hardening: the "Current location" typeahead.

Grounded in the LIVE Lever DOM (Institute of Foundation Models,
jobs.lever.co/ifm-us/.../apply -- see tests/fixtures/lever_ifm_location.html):

  <li class="application-question" data-qa="structured-contact-location-question">
    <label>
      <div class="application-label">Current location <span class="required">*</span></div>
      <div class="application-field">
        <input class="location-input" data-qa="location-input" id="location-input"
               type="text" maxlength="100" name="location" required="">
        <input id="selected-location" type="hidden" name="selectedLocation">
        <div class="dropdown-container">
          <div class="dropdown-results"></div>
          <div class="dropdown-no-results">No location found. Try entering a different location</div>
          <div class="dropdown-loading-results">...Loading</div>
        </div>
      </div>
    </label>
  </li>

This is a STRUCTURED location question: Lever's own client JS
(``retrieveLocations.js``) debounces (500ms, keyed off ``keydown`` -- NOT
``input``) a call to ``GET /searchLocations?text=...`` and renders each hit as
a ``div.dropdown-location``; picking one (a document-level delegated
``mousedown``) is what populates the paired HIDDEN ``#selected-location``
input with the server's place JSON. The visible ``#location-input`` alone is
NOT enough for Lever to accept "Current location" as answered -- a real
suggestion must be committed.

Two REAL, live-reproduced failure modes make a naive ``.fill()`` (what the
generic text-fill pass in ``_driver.py`` would otherwise do -- see the skip
there) leave this field wiped/blank, which is the live incident this module
fixes ("Current location [required] No location found. Try entering a
different location / Loading" stuck forever, `needs_human`):

  1. The search is triggered by a ``keydown`` listener, not by the ``input``
     event -- setting ``.value`` (or a plain ``.fill()``) never fires that
     ``keydown``, so the search never runs and no suggestion is ever produced
     to commit.
  2. Once ANY keystroke shows the suggestion dropdown, Lever's OWN ``blur``
     handler unconditionally wipes the input (``.val('')``) on the very next
     blur. In headless automation a benign, near-immediate focus hiccup fires
     that blur before the debounce + XHR round-trip (~500ms+) ever completes
     -- this page also carries an hCaptcha widget whose invisible/frictionless
     check expands a page-covering iframe on the first form interaction,
     which both steals window focus (triggering the blur) AND intercepts
     later pointer-coordinate clicks (blocking a normal Playwright click on
     the input or on a suggestion). This reproduces ~100% of the time in a
     plain ``headless=True`` launch (the same launch `_driver.py` uses) and
     is exactly what left the field empty in the reported incident.

The fix below neutralises Lever's own blur-clear handler for this one input
(the search endpoint itself needs no captcha token -- proven live: it returns
real results with an empty ``hcaptchaResponse``, so this changes nothing
about what the ATS itself requires), triggers the search directly rather than
relying on the fragile keydown chain, and commits a suggestion via a
JS-dispatched ``mousedown`` (bypassing the overlay's pointer-event
interception) instead of a real coordinate-based click. Every step is
verified; an unmatched/failed attempt leaves the field BLANK (never a
half-typed query) so the field either reads as answered or the (unchanged)
required-field gate in ``_driver.py`` correctly stalls at ``needs_human`` --
never a fabricated/guessed location.
"""

from __future__ import annotations

import re
from typing import Any

_LOCATION_INPUT_SELECTOR = (
    "input#location-input, input.location-input, input[data-qa='location-input']"
)
_OPTION_SELECTOR = ".dropdown-location"

# --------------------------------------------------------------------------- #
# Pure (no-browser) detector -- offline/fixture-testable equivalent of "is
# there a Lever structured Current-location question on this page, and is it
# required". Mirrors ashby_fill.parse_ashby_plan's role for Ashby.
# --------------------------------------------------------------------------- #
_LOCATION_INPUT_TAG_RE = re.compile(
    r"<input\b[^>]*?(?:\bid=[\"']location-input[\"']|"
    r"\bdata-qa=[\"']location-input[\"'])[^>]*>",
    re.IGNORECASE,
)


def parse_lever_location_field(html: str) -> dict[str, Any] | None:
    """Pure equivalent of the live-page check: detect Lever's structured
    Current-location ``<input>`` in a raw HTML snapshot (e.g. ``page.
    content()`` saved to a fixture, or a static page fetch).

    Returns ``{"selector": ..., "required": bool}`` if the field is present,
    else ``None``. Never touches the browser/network -- used by the offline
    fixture test proving this control is detected.
    """
    m = _LOCATION_INPUT_TAG_RE.search(html or "")
    if not m:
        return None
    tag = m.group(0)
    required = bool(re.search(r"\brequired\b", tag, re.IGNORECASE))
    return {"selector": _LOCATION_INPUT_SELECTOR, "required": required}


# --------------------------------------------------------------------------- #
# Live filler.
# --------------------------------------------------------------------------- #

def profile_city_state() -> tuple[str, str]:
    """(city, state) from the profile, for Lever's Current-location typeahead."""
    try:
        from .. import config  # local import to avoid cycles

        addr = config.profile().get("address", {}) or {}
        city = str(addr.get("city", "") or "").strip()
        state = str(addr.get("state", "") or "").strip()
        return city, state
    except Exception:
        return "", ""


def _neutralise_blur_clear(page) -> None:
    """Unbind Lever's own jQuery ``blur`` handler on the location input.

    That handler unconditionally wipes the field (``.val('')``) on ANY blur
    while the suggestion dropdown is open -- see the module docstring for why
    a benign, near-immediate focus hiccup in headless automation trips this
    before the debounced search ever completes. Best-effort: if jQuery isn't
    present (a future Lever build) this silently no-ops and the fill simply
    falls back to whatever the live keydown/blur behaviour allows.
    """
    try:
        page.evaluate(
            "window.jQuery && window.jQuery('input.location-input').off('blur')"
        )
    except Exception:
        pass


def _trigger_search(page, loc) -> None:
    """Force Lever's location search to run for the CURRENT input value.

    Prefers calling the page's own ``getLocationResultsByInput`` directly
    (robust against the fragile keydown-driven debounce -- typing can race a
    transient focus hiccup and never reliably fire it); falls back to
    dispatching a synthetic ``keydown`` (what the real debounce listens for)
    if that global isn't present, e.g. a future Lever bundle."""
    try:
        triggered = page.evaluate(
            "() => { if (typeof window.getLocationResultsByInput === 'function') "
            "{ window.getLocationResultsByInput(); return true; } return false; }"
        )
    except Exception:
        triggered = False
    if not triggered:
        try:
            loc.dispatch_event("keydown")
        except Exception:
            pass


def _option_texts(page) -> list[str]:
    texts: list[str] = []
    try:
        opt_loc = page.locator(_OPTION_SELECTOR)
        n = opt_loc.count()
    except Exception:
        n = 0
    for i in range(n):
        try:
            t = (opt_loc.nth(i).inner_text() or "").strip()
            if t:
                texts.append(t)
        except Exception:
            pass
    seen: set[str] = set()
    out: list[str] = []
    for t in texts:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def _wait_options(page, timeout_ms: int = 6000, poll_ms: int = 200) -> list[str]:
    """Poll for `.dropdown-location` suggestions, bounded ~6s.

    Stops early (returning ``[]``) once Lever's own "No location found" state
    becomes visible -- no point polling out the full timeout for a query that
    is already a confirmed miss."""
    waited = 0
    while waited < timeout_ms:
        opts = _option_texts(page)
        if opts:
            return opts
        try:
            no_results = page.evaluate(
                "() => { const el = document.querySelector('.dropdown-no-results'); "
                "return !!(el && getComputedStyle(el).display !== 'none'); }"
            )
        except Exception:
            no_results = False
        if no_results:
            return []
        try:
            page.wait_for_timeout(poll_ms)
        except Exception:
            break
        waited += poll_ms
    return []


def _click_option(page, text: str) -> bool:
    """Commit a suggestion via a JS-dispatched `mousedown` on the matching
    `.dropdown-location` element -- NOT a real Playwright coordinate click.

    Lever's own selection handler is a document-level delegated `mousedown`
    listener, so this reproduces the exact event the app listens for; doing
    it this way (rather than a real click) sidesteps this page's hCaptcha
    widget, whose invisible/frictionless check can expand a page-covering
    iframe that intercepts real pointer-coordinate clicks (live-observed;
    see module docstring) -- a JS-level dispatch never hit-tests coordinates
    so it is unaffected by that overlay.
    """
    try:
        return bool(page.evaluate(
            """(target) => {
                const els = Array.from(document.querySelectorAll('.dropdown-location'));
                const el = els.find(e => (e.textContent || '').trim() === target);
                if (!el) return false;
                el.dispatchEvent(new MouseEvent('mousedown', {bubbles: true, cancelable: true}));
                return true;
            }""",
            text,
        ))
    except Exception:
        return False


def _clear_input(page, loc) -> None:
    """Wipe a query that never resolved to a real commit -- never leave a
    half-typed, uncommitted location string masquerading as answered."""
    try:
        loc.fill("", timeout=1500)
    except Exception:
        pass
    try:
        page.evaluate(
            "() => { const el = document.querySelector('#location-input'); "
            "if (el) el.value = ''; }"
        )
    except Exception:
        pass


def _try_query(page, loc, query: str, city_only: str) -> str:
    """One full type -> wait -> commit attempt for a single query string."""
    try:
        loc.click(timeout=3000)
    except Exception:
        pass
    try:
        loc.fill(query, timeout=3000)
    except Exception:
        return ""
    _trigger_search(page, loc)

    opts = _wait_options(page)
    if not opts:
        _clear_input(page, loc)
        return ""

    low = city_only.strip().lower()
    target = next((o for o in opts if o.lower().startswith(low)), None)
    if not target:
        target = next((o for o in opts if low and low in o.lower()), None)
    if not target:
        _clear_input(page, loc)
        return ""

    if not _click_option(page, target):
        _clear_input(page, loc)
        return ""
    try:
        val = loc.input_value(timeout=1500)
    except Exception:
        val = ""
    val = (val or "").strip()
    if not val:
        _clear_input(page, loc)
    return val


# --------------------------------------------------------------------------- #
# Submit-button enable gate.
#
# Lever greys out (and functionally disables) its `button[type=submit]` until
# every required question on the page has passed the app's OWN client-side
# validation; if a required field was left blank (or a required custom
# question never got resolved) the button never enables. Forcing a
# Playwright `.click()` on a control the ATS itself keeps inert either no-ops
# or hangs waiting for it to become actionable -- this is the live incident
# ("submit click failed: TimeoutError ElementHandle.click", 6x): a
# blank-required-field bug surfaced as an opaque click timeout instead of an
# honest, specific "still disabled" signal. Never force-clicks through a
# disabled button and never treats a click timeout on one as anything other
# than an abstain -- see `wait_submit_enabled`'s docstring and its call site
# in `_driver.py` (mirrors how `fill_location` is wired in for the same ATS).
# --------------------------------------------------------------------------- #
_DISABLED_CLASS_RE = re.compile(r"(?:^|\s)(?:disabled|is-disabled)(?:\s|$)")

_JS_SUBMIT_DISABLED = (
    "(el) => el.disabled === true || "
    "el.getAttribute('aria-disabled') === 'true'"
)


def submit_button_disabled(btn) -> bool:
    """True if the located Lever submit control still reads as disabled.

    Checked via the same signals a real browser exposes for an inert
    control -- the boolean `disabled` DOM property or `aria-disabled="true"`
    -- plus Lever's own `disabled`/`is-disabled` CSS class convention, never
    a coordinate/style heuristic (e.g. opacity) that could misfire on an
    ordinary hover/loading-spinner style change. Any check failure (a
    detached handle, a future Lever DOM that removes this entirely) reads as
    "not disabled" -- the pre-existing plain `.click()` behaviour -- so this
    can only make an already-stuck submit MORE honest, never newly block a
    submit that would previously have gone through.
    """
    try:
        if bool(btn.evaluate(_JS_SUBMIT_DISABLED)):
            return True
    except Exception:
        return False
    try:
        cls = btn.evaluate("(el) => el.className || ''") or ""
    except Exception:
        cls = ""
    return bool(_DISABLED_CLASS_RE.search(str(cls)))


def wait_submit_enabled(page, btn, timeout_ms: int = 6000,
                        poll_ms: int = 200) -> bool:
    """Poll up to ``timeout_ms`` (~6s) for Lever's submit button to enable.

    Returns ``True`` immediately for the common case -- a button that was
    never disabled to begin with (most Lever forms; this only ever changes
    behaviour for the minority that DO disable-until-valid). Returns
    ``False`` if it is STILL disabled once the budget is exhausted, meaning
    some required field the fill pass touched never satisfied the ATS's own
    validation -- the caller abstains to ``needs_human`` with a clear note
    instead of attempting a click that would either no-op or hit the
    opaque ``TimeoutError`` seen in the live incident.
    """
    if not submit_button_disabled(btn):
        return True
    waited = 0
    while waited < timeout_ms:
        try:
            page.wait_for_timeout(poll_ms)
        except Exception:
            break
        waited += poll_ms
        if not submit_button_disabled(btn):
            return True
    return False


def fill_location(page, city: str, state: str = "") -> str:
    """Fill Lever's Current-location typeahead and commit a REAL suggestion.

    Tries ``"City, State"`` first (e.g. "Anytown, MD"), then falls back to
    the bare city if that yields no reasonable match. Commits ONLY the first
    suggestion that starts with (or, failing that, contains) the city name --
    never a different metro. Returns the committed value (``#location-input``
    's final value) or ``""`` if nothing could be verified as committed --
    the field is left BLANK rather than a half-typed/guessed location, so the
    driver's required-field gate correctly stalls at ``needs_human`` instead
    of ever submitting an unresolved location.
    """
    city = (city or "").strip()
    if not city:
        return ""
    try:
        loc = page.locator(_LOCATION_INPUT_SELECTOR).first
        if loc.count() == 0:
            return ""
    except Exception:
        return ""

    _neutralise_blur_clear(page)

    state = (state or "").strip()
    queries = ([f"{city}, {state}"] if state else []) + [city]
    for query in queries:
        committed = _try_query(page, loc, query, city)
        if committed:
            return committed
    return ""
