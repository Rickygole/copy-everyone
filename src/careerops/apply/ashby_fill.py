"""Ashby-specific form-fill hardening.

Ashby (jobs.ashbyhq.com) forms are a React SPA whose DOM shape breaks three of
the generic driver's assumptions (grounded in captured live DOM of the
SentiLink/Abridge/Quora Ashby forms -- see tests/fixtures/ashby_*.html):

  * Required-ness lives on the QUESTION LABEL
    (``label.ashby-application-form-question-title`` with a class containing
    ``_required``), never on the control's own ``required``/``aria-required``
    attribute. ``apply/base.extract_form_fields`` only reads control attrs, so
    it silently marks every Ashby question "not required" and the generic
    ``_missing_required_live`` audit is blind to a blank Yes/No, blank
    Location, or an unconfirmed résumé upload.
  * A Yes/No question is a pair of visible ``<button>Yes</button>
    <button>No</button>`` widgets layered over a HIDDEN
    ``input[type=checkbox][tabindex="-1"]`` (no ``id`` -- only a ``name``
    equal to the field's UUID). Clicking the button flips the hidden
    checkbox; the generic checkbox filler tries to ``.check()``/``.click()``
    that hidden checkbox directly, which is never actionable and silently
    fails.
  * Location (and some other questions, e.g. "Where did you learn about this
    job?") is a custom type-ahead ``input[role=combobox][aria-haspopup=
    listbox]`` with NO ``id`` (so ``label[for]``/``get_by_label`` can never
    resolve it) that renders zero ``[role=option]`` items until you type --
    and those options render into a page-level portal, not inside the
    field's own wrapper.

This module is intentionally standalone (no top-level import of ``_driver``
or vice versa -- see the local ``from . import ...`` inside each function
that needs the other module, matching this codebase's established
avoid-import-cycle pattern) so it can be unit-tested and evolved without
touching the shared Greenhouse/Lever driver path in ``_driver.py``.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser
from typing import Any

from .base import answer_for_field, map_label_to_value, reference_slot_and_field

# --------------------------------------------------------------------------- #
# Live-page field plan (page.evaluate) -- the AUTHORITATIVE required/kind
# source for Ashby. See ``parse_ashby_plan`` below for a pure (no-browser)
# HTMLParser equivalent used by the offline fixture tests; keep the two in
# sync if this logic changes.
# --------------------------------------------------------------------------- #

_LOCATION_RE_SRC = (
    r"\blocation\b|\bcity\b|city/town|where.*(?:based|located|live|reside)")

_JS_ASHBY_PLAN = r"""() => {
  function normText(s) {
    return (s || '').replace(/ /g, ' ').replace(/\s+/g, ' ').trim();
  }
  const LOCATION_RE = /\blocation\b|\bcity\b|city\/town|where.*(?:based|located|live|reside)/i;
  const out = [];
  document.querySelectorAll('label.ashby-application-form-question-title').forEach((label) => {
    const required = /_required/.test(label.className || '');
    const text = normText(label.textContent);
    let wrapper = label.closest('[data-field-path]');
    if (!wrapper) wrapper = label.parentElement;
    const fieldPath = wrapper ? (wrapper.getAttribute('data-field-path') || '') : '';
    let kind = 'unknown';
    if (wrapper) {
      if (wrapper.querySelector('input[type="file"]')) {
        kind = 'file';
      } else if (wrapper.querySelector('input[type="checkbox"][tabindex="-1"]')) {
        kind = 'yesno';
      } else if (wrapper.querySelector('input[role="combobox"]')) {
        const isLocation = fieldPath === '_systemfield_location' || LOCATION_RE.test(text);
        kind = isLocation ? 'location' : 'combobox';
      } else {
        const forId = label.getAttribute('for');
        let primary = forId ? document.getElementById(forId) : null;
        if (!primary) {
          // ID-LESS fallback (real live incident: Ashby's Name/Email/Phone
          // system fields on SOME form renders carry NO `id` on the control
          // at all -- the label associates to it only via `aria-labelledby`
          // pointing at the LABEL's own id, or by bare DOM adjacency, never
          // a `for`/`id` pair `getElementById` can resolve). Fall back to the
          // wrapper's own single text-like control -- excluding radio/
          // checkbox inputs, which belong to the radio_group/checkbox_group
          // branches below, never this one.
          primary = wrapper.querySelector(
            'input:not([type="radio"]):not([type="checkbox"]), textarea, select');
        }
        if (primary && primary.tagName === 'TEXTAREA') {
          kind = 'textarea';
        } else if (primary && primary.tagName === 'SELECT') {
          kind = 'select';
        } else if (primary && primary.tagName === 'INPUT') {
          const t = (primary.getAttribute('type') || 'text').toLowerCase();
          kind = (t === 'email' || t === 'tel') ? t : 'text';
        } else if (wrapper.querySelector('input[type="radio"]')) {
          kind = 'radio_group';
        } else if (wrapper.querySelector('input[type="checkbox"]')) {
          kind = 'checkbox_group';
        }
      }
    }
    out.push({field_path: fieldPath, label: text, required: required, kind: kind});
  });
  return out;
}"""


def ashby_field_plan(page) -> list[dict[str, Any]]:
    """Scan the LIVE, rendered Ashby page for {field_path, label, required, kind}.

    One entry per question (anchored on ``label.ashby-application-form-
    question-title``, which is present for every question -- unlike the
    ``.ashby-application-form-field-entry`` wrapper class, which some
    question wrappers omit, e.g. native radio-group fieldsets). This is the
    authoritative required/kind source for Ashby; ``missing_required_ashby``
    and the driver's Ashby fill branch both key off it.
    """
    try:
        plan = page.evaluate(_JS_ASHBY_PLAN)
    except Exception:
        return []
    return plan or []


# --------------------------------------------------------------------------- #
# Pure (no-browser) HTMLParser equivalent of the JS plan above, over a
# page.content() snapshot -- what the offline fixture tests exercise. Mirrors
# _JS_ASHBY_PLAN's logic node-for-node; keep them in sync.
# --------------------------------------------------------------------------- #

_VOID_TAGS = {"input", "br", "img", "hr", "meta", "link", "source", "area",
              "base", "col", "embed", "param", "track", "wbr"}

_LOCATION_RE = re.compile(_LOCATION_RE_SRC, re.IGNORECASE)
_REQUIRED_CLASS_RE = re.compile(r"_required")


class _Node:
    __slots__ = ("tag", "attrs", "parent", "parts")

    def __init__(self, tag: str, attrs: dict[str, str], parent: "_Node | None") -> None:
        self.tag = tag
        self.attrs = attrs
        self.parent = parent
        self.parts: list[Any] = []  # mix of _Node and str, in document order

    def text(self) -> str:
        out: list[str] = []
        for p in self.parts:
            out.append(p if isinstance(p, str) else p.text())
        return "".join(out)

    def find_all(self, tag: str | None = None) -> list["_Node"]:
        out: list[_Node] = []
        for p in self.parts:
            if isinstance(p, _Node):
                if tag is None or p.tag == tag:
                    out.append(p)
                out.extend(p.find_all(tag))
        return out

    def query_first(self, tag: str, **attr_filters: str) -> "_Node | None":
        for n in self.find_all(tag):
            if all((n.attrs.get(k) or "") == v for k, v in attr_filters.items()):
                return n
        return None

    def has_input_type(self, typ: str, extra_attrs: dict[str, str] | None = None) -> bool:
        extra_attrs = extra_attrs or {}
        for n in self.find_all("input"):
            if (n.attrs.get("type") or "").lower() != typ:
                continue
            if all((n.attrs.get(k) or "") == v for k, v in extra_attrs.items()):
                return True
        return False

    def first_primary_control(self) -> "_Node | None":
        """First descendant, in document order, that is a text-like INPUT
        (never radio/checkbox -- those belong to the radio_group/
        checkbox_group classification, never this one) or a TEXTAREA/SELECT.

        Pure-Python equivalent of the JS plan's id-less fallback query
        ``wrapper.querySelector('input:not([type="radio"]):not([type=
        "checkbox"]), textarea, select')`` -- see ``parse_ashby_plan``.
        """
        for n in self.find_all():
            if n.tag == "input":
                if (n.attrs.get("type") or "text").lower() in ("radio", "checkbox"):
                    continue
                return n
            if n.tag in ("textarea", "select"):
                return n
        return None


class _AshbyTreeParser(HTMLParser):
    """Builds a minimal element tree + id map from an Ashby page.content() dump."""

    def __init__(self) -> None:
        super().__init__()
        self.root = _Node("#root", {}, None)
        self.by_id: dict[str, _Node] = {}
        self._stack: list[_Node] = [self.root]

    def _open(self, tag: str, attrs: list[tuple[str, str | None]]) -> _Node:
        a = {k: (v or "") for k, v in attrs}
        node = _Node(tag, a, self._stack[-1])
        self._stack[-1].parts.append(node)
        if a.get("id"):
            self.by_id[a["id"]] = node
        return node

    def handle_starttag(self, tag, attrs):
        node = self._open(tag, attrs)
        if tag not in _VOID_TAGS:
            self._stack.append(node)

    def handle_startendtag(self, tag, attrs):
        self._open(tag, attrs)

    def handle_endtag(self, tag):
        # Pop until (and including) the matching open tag, tolerating
        # unbalanced/void markup exactly like base.py's _FormExtractor does.
        for i in range(len(self._stack) - 1, 0, -1):
            if self._stack[i].tag == tag:
                del self._stack[i:]
                return

    def handle_data(self, data):
        if data:
            self._stack[-1].parts.append(data)


def _closest_with_attr(node: _Node, attr: str) -> _Node | None:
    n: _Node | None = node
    while n is not None:
        if attr in n.attrs:
            return n
        n = n.parent
    return None


def parse_ashby_plan(html: str) -> list[dict[str, Any]]:
    """Pure (no-browser) equivalent of ``ashby_field_plan`` over static HTML.

    Operates on an already-RENDERED Ashby page snapshot (e.g. ``page.
    content()`` saved to a fixture) -- the React app's output is plain HTML
    at that point, so no live DOM/JS execution is required to read it.
    """
    p = _AshbyTreeParser()
    try:
        p.feed(html or "")
    except Exception:
        return []

    out: list[dict[str, Any]] = []
    for label in p.root.find_all("label"):
        cls = label.attrs.get("class", "")
        if "ashby-application-form-question-title" not in cls:
            continue
        required = bool(_REQUIRED_CLASS_RE.search(cls))
        text = re.sub(r"\xa0", " ", label.text())
        text = re.sub(r"\s+", " ", text).strip()

        wrapper = _closest_with_attr(label, "data-field-path") or label.parent
        field_path = (wrapper.attrs.get("data-field-path") or "") if wrapper else ""

        kind = "unknown"
        if wrapper is not None:
            if wrapper.has_input_type("file"):
                kind = "file"
            elif wrapper.has_input_type("checkbox", {"tabindex": "-1"}):
                kind = "yesno"
            elif wrapper.query_first("input", role="combobox") is not None:
                is_location = (field_path == "_systemfield_location"
                              or bool(_LOCATION_RE.search(text)))
                kind = "location" if is_location else "combobox"
            else:
                for_id = label.attrs.get("for", "")
                primary = p.by_id.get(for_id) if for_id else None
                if primary is None:
                    # ID-LESS fallback -- mirrors _JS_ASHBY_PLAN's fallback:
                    # the label has no `for`, or it doesn't resolve to any
                    # element with that id (real live incident: Ashby's
                    # Name/Email/Phone system fields on some form renders
                    # carry no `id` at all, associated only via
                    # `aria-labelledby` on the LABEL's own id, or bare DOM
                    # adjacency). Never matches a radio/checkbox input --
                    # those fall through to the branches below instead.
                    primary = wrapper.first_primary_control() if wrapper else None
                if primary is not None and primary.tag == "textarea":
                    kind = "textarea"
                elif primary is not None and primary.tag == "select":
                    kind = "select"
                elif primary is not None and primary.tag == "input":
                    t = (primary.attrs.get("type") or "text").lower()
                    kind = t if t in ("email", "tel") else "text"
                elif wrapper.has_input_type("radio"):
                    kind = "radio_group"
                elif wrapper.has_input_type("checkbox"):
                    kind = "checkbox_group"

        out.append({"field_path": field_path, "label": text,
                    "required": required, "kind": kind})
    return out


# --------------------------------------------------------------------------- #
# Live fillers -- Yes/No button widget + Location/other type-ahead combobox.
# Text/email/tel/textarea/native-select/radio-group/visible-checkbox-group
# kinds are already filled correctly by the generic passes in _driver.py; do
# NOT duplicate them here.
# --------------------------------------------------------------------------- #

def _esc(v: str) -> str:
    return (v or "").replace("\\", "\\\\").replace('"', '\\"')


def _wrapper_locator(page, field_path: str):
    return page.locator(f'[data-field-path="{_esc(field_path)}"]').first


def fill_yesno(page, field_path: str, label: str, *, job: dict[str, Any] | None = None,
               keywords: list[str] | None = None) -> str:
    """Click the visible Yes/No button matching the resolved answer.

    Verifies the wrapper's hidden ``input[type=checkbox][tabindex="-1"]``
    actually flipped to checked before reporting success -- the click alone
    is not proof (a mis-clicked/re-rendered widget could no-op). Returns the
    committed answer ("Yes"/"No") or "" if nothing could be verified as
    checked (never fabricated, never guessed).
    """
    if not field_path:
        return ""
    desired = answer_for_field(label, options=["Yes", "No"], job=job, keywords=keywords)
    d = (desired or "").strip().lower()
    if not d:
        return ""
    wrapper = _wrapper_locator(page, field_path)
    try:
        buttons = wrapper.locator("button")
        n = buttons.count()
    except Exception:
        return ""
    target = None
    for i in range(n):
        b = buttons.nth(i)
        try:
            t = (b.inner_text() or "").strip().lower()
        except Exception:
            continue
        if t == d:
            target = b
            break
    if target is None:
        return ""
    try:
        target.click(timeout=3000)
    except Exception:
        return ""
    try:
        cb = wrapper.locator('input[type="checkbox"][tabindex="-1"]').first
        if cb.count() > 0 and cb.is_checked(timeout=2000):
            return "Yes" if d.startswith("y") else "No"
    except Exception:
        pass
    return ""


def _option_texts(page) -> list[str]:
    """Visible ``[role=option]`` texts, PAGE-WIDE.

    Ashby renders its type-ahead option list into a page-level portal, not
    inside the combobox's own wrapper -- a container-scoped query finds
    nothing even once options are showing (verified against the live
    SentiLink Location field), so this deliberately searches the whole page.
    """
    texts: list[str] = []
    try:
        opt_loc = page.locator('[role="option"]')
        n = opt_loc.count()
    except Exception:
        n = 0
    for i in range(n):
        try:
            o = opt_loc.nth(i)
            if o.is_visible():
                t = (o.inner_text() or "").strip()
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


def _wait_options(page, timeout_ms: int = 3000, poll_ms: int = 200) -> list[str]:
    opts = _option_texts(page)
    waited = 0
    while not opts and waited < timeout_ms:
        try:
            page.wait_for_timeout(poll_ms)
        except Exception:
            break
        waited += poll_ms
        opts = _option_texts(page)
    return opts


def _click_option(page, text: str) -> bool:
    if not text:
        return False
    try:
        opt = page.get_by_role("option", name=text, exact=True)
        if opt.count() == 0:
            opt = page.get_by_role("option", name=text)
        opt.first.click(timeout=2500)
        return True
    except Exception:
        return False


def _clear_combobox(combo) -> None:
    """Explicitly wipe any typed-but-never-committed text from a combobox.

    Pressing Escape alone is NOT sufficient: on a plain/uncontrolled input
    (or a controlled one whose Escape handler doesn't happen to revert the
    text) the last-typed characters simply stay in ``.value``. Left in place,
    that stray text would later read as a non-empty ``input_value()`` to
    ``missing_required_ashby`` -- i.e. a field the applicant never actually
    committed an answer to would be reported as answered. Always called on
    every "no match" / "nothing rendered" path in ``fill_location`` /
    ``fill_combobox`` so an unmatched attempt never masquerades as filled.
    """
    try:
        combo.press("Escape", timeout=500)
    except Exception:
        pass
    for combo_key in ("Control+a", "Meta+a"):
        try:
            combo.press(combo_key, timeout=500)
        except Exception:
            pass
    try:
        combo.press("Delete", timeout=500)
    except Exception:
        pass
    try:
        combo.press("Escape", timeout=500)
    except Exception:
        pass
    # Belt-and-suspenders: the key presses above can leave characters behind
    # (focus lost, a controlled input that ignores Delete, or a keystroke that
    # raced the DOM). Force the value empty and fire input/change so both a
    # plain input and a React-controlled one settle on "" -- otherwise a
    # never-committed typed query reads as a non-empty input_value() to
    # missing_required_ashby and a half-typed field masquerades as answered
    # (and could be SUBMITTED). VERIFY it actually emptied.
    try:
        if (combo.input_value(timeout=500) or "").strip():
            combo.evaluate(
                "el => { el.value = ''; "
                "el.dispatchEvent(new Event('input', {bubbles: true})); "
                "el.dispatchEvent(new Event('change', {bubbles: true})); }")
    except Exception:
        pass


def _type_into_combobox(combo, query: str) -> bool:
    try:
        combo.click(timeout=3000)
    except Exception:
        return False
    for combo_key in ("Control+a", "Meta+a"):
        try:
            combo.press(combo_key, timeout=500)
        except Exception:
            pass
    try:
        combo.press("Delete", timeout=500)
    except Exception:
        pass
    try:
        combo.type(query, delay=15, timeout=6000)
    except Exception:
        return False
    return True


def profile_city() -> str:
    """The profile's city, for typing into the Location type-ahead combobox."""
    try:
        from .. import config  # local import to avoid cycles

        return str(config.profile().get("address", {}).get("city", "") or "").strip()
    except Exception:
        return ""


def fill_location(page, field_path: str, city: str) -> str:
    """Fill the Location type-ahead combobox with the profile's city.

    Types ``city``, polls for the async ``[role=option]`` list (page-wide --
    see ``_option_texts``), and commits ONLY the first option whose text
    STARTS WITH the typed city (server options read like "Anytown,
    Maryland, United States") -- never a different metro. Leaves the field
    blank (returns "") rather than guess when no option matches.
    """
    city = (city or "").strip()
    if not city or not field_path:
        return ""
    wrapper = _wrapper_locator(page, field_path)
    combo = wrapper.locator('input[role="combobox"]').first
    if not _type_into_combobox(combo, city):
        return ""
    opts = _wait_options(page)
    low = city.lower()
    target = next((o for o in opts if o.lower().startswith(low)), None)
    if not target or not _click_option(page, target):
        _clear_combobox(combo)
        return ""
    try:
        val = combo.input_value(timeout=1500)
    except Exception:
        val = ""
    return val.strip()


def fill_combobox(page, field_path: str, label: str, *, job: dict[str, Any] | None = None,
                  keywords: list[str] | None = None) -> str:
    """Fill a non-Location Ashby type-ahead combobox (e.g. "Where did you
    learn about this job?"). Same open/type/poll/click sequence as
    ``fill_location`` but the typed query and the committed option both come
    from ``answer_for_field`` -- this is a driver extension beyond the
    original closed kind set (``location`` only) because the live DOM shows
    Ashby uses the IDENTICAL type-ahead widget for non-location questions;
    without this, every such question would be silently misclassified as
    ``location`` (typing a city into it) or left permanently unfillable.
    Leaves the field blank on no reasonable match -- never fabricated.
    """
    if not field_path:
        return ""
    query = str(answer_for_field(label, options=None, job=job, keywords=keywords) or "").strip()
    if not query:
        return ""
    wrapper = _wrapper_locator(page, field_path)
    combo = wrapper.locator('input[role="combobox"]').first
    if not _type_into_combobox(combo, query):
        return ""
    opts = _wait_options(page)
    if not opts:
        _clear_combobox(combo)
        return ""
    target = answer_for_field(label, options=opts, job=job, keywords=keywords)
    if not target or not _click_option(page, target):
        _clear_combobox(combo)
        return ""
    try:
        val = combo.input_value(timeout=1500)
    except Exception:
        val = ""
    return val.strip()


# --------------------------------------------------------------------------- #
# ID-LESS text/select fallback fill -- the root-cause fix for the live
# "required fields empty: Email, Phone Number" / "validation errors: Full
# Name; Email" incidents.
#
# The generic driver's own text/select fill passes (``_fill_text_fields`` /
# ``_fill_selects`` in _driver.py) locate a control via ``_selector_for``,
# which can ONLY build a CSS selector from the control's own id, name,
# aria-label, or placeholder. Some Ashby form renders associate a question's
# LABEL to its control with none of those on the control itself -- only
# ``aria-labelledby`` pointing at the LABEL's own id, or bare DOM adjacency
# (no ``for``/``id`` pair at all) -- so ``_resolve_label`` in base.py can
# still correctly read the label text ("Email"), but ``_selector_for`` has
# no way to target the control, and the generic pass silently SKIPS it
# (never fills it, never reports it missing at fill time -- only later, at
# the required-field audit). Every Ashby question wrapper carries a STABLE
# ``data-field-path`` regardless of whether its own control has an id (see
# this module's docstring), so resolving the control relative to THAT --
# exactly like ``fill_yesno``/``fill_location``/``fill_combobox`` above --
# fixes this at the root instead of chasing more id/name/aria-label naming
# conventions. Both functions below are pure safety nets: the driver only
# calls them for a field the generic id/name-based pass has NOT already
# filled (see _driver.py's ``if key in filled: continue`` guard), so a
# normally-id'd Ashby field (the common case, e.g. SentiLink/Abridge's
# ``_systemfield_name``/``_systemfield_email``) is filled once, by the
# generic pass, exactly as before.
# --------------------------------------------------------------------------- #

def fill_text_field(page, field_path: str, label: str, *, job: dict[str, Any] | None = None,
                    keywords: list[str] | None = None) -> str:
    """Fill a plain text/email/tel/textarea Ashby question via its stable
    ``data-field-path`` wrapper -- never id/name-dependent.

    Mirrors the generic text pass's own precedence (deterministic profile
    mapping wins; otherwise the LLM-backed ``answer_for_field``) so an
    id-less identity field resolves TRUTHFULLY from the profile, exactly
    like an id-based one. Returns the committed value, or "" (never
    fabricated) if nothing resolves or the value doesn't stick.
    """
    if not field_path:
        return ""
    if reference_slot_and_field(label) is not None:
        value = answer_for_field(label, job=job, keywords=keywords)
    else:
        mapped = map_label_to_value(label)
        value = mapped if mapped else answer_for_field(label, job=job, keywords=keywords)
    value = str(value or "").strip()
    if not value:
        return ""
    wrapper = _wrapper_locator(page, field_path)
    ctrl = wrapper.locator("input, textarea").first
    try:
        if ctrl.count() == 0:
            return ""
    except Exception:
        return ""
    try:
        from ._driver import robust_fill  # local import to avoid cycles
    except Exception:
        return ""
    strat = robust_fill(ctrl, value)
    return value if strat else ""


def fill_select_field(page, field_path: str, label: str, *, job: dict[str, Any] | None = None,
                      keywords: list[str] | None = None) -> str:
    """Choose an option in an id-less native ``<select>`` via its ``data-
    field-path`` wrapper (the select-kind counterpart to ``fill_text_field``).

    Used for e.g. a pronouns dropdown rendered as a plain ``<select>`` with
    no id/name/aria-label on the element itself. Resolves the desired value
    via ``answer_for_field`` (so it snaps truthfully to whatever options the
    live dropdown actually offers -- e.g. the configured "He/Him" screener
    value) and leaves the field blank (returns "") if nothing reasonably
    matches -- never fabricated.
    """
    if not field_path:
        return ""
    wrapper = _wrapper_locator(page, field_path)
    loc = wrapper.locator("select").first
    try:
        if loc.count() == 0:
            return ""
        opt_loc = loc.locator("option")
        texts, values = [], []
        for i in range(opt_loc.count()):
            o = opt_loc.nth(i)
            t = (o.inner_text() or "").strip()
            v = o.get_attribute("value") or ""
            if t or v:
                texts.append(t)
                values.append(v)
    except Exception:
        return ""
    choices = [t for t in texts if t and t.lower() not in
               ("select...", "select", "choose...", "-", "please select")]
    desired = answer_for_field(label, options=choices or texts, job=job, keywords=keywords)
    if not desired:
        return ""
    try:
        from ._driver import _select_option  # local import to avoid cycles
    except Exception:
        return ""
    picked = _select_option(loc, desired, texts, values)
    return picked or ""


# --------------------------------------------------------------------------- #
# Ashby-authoritative required-field audit -- REPLACES the generic (attribute-
# based, label-blind) _missing_required_live for Ashby forms.
# --------------------------------------------------------------------------- #

def missing_required_ashby(page, plan: list[dict[str, Any]]) -> list[str]:
    """Check every REQUIRED field in ``plan`` against its LIVE committed value.

    Returns the labels of required questions still empty. A required-but-
    unconfirmed résumé (kind ``file`` with no file actually selected in the
    live ``input[type=file]``) is included here too -- this is what lets the
    driver's existing "refuse to submit while `missing` is non-empty" gate
    (and the deterministic hard-correctness gate right after it) correctly
    catch an Ashby form whose résumé, Yes/No, or Location question is still
    blank, instead of the label-blind generic audit silently reporting none.

    An ``unknown``-kind required field (classification could not determine
    what control type it is) is conservatively treated as MISSING -- never
    silently assumed satisfied -- so a DOM shape this module doesn't yet
    understand surfaces as needs_human rather than risking a blank-field
    submit.
    """
    missing: list[str] = []
    for item in plan or []:
        if not item.get("required"):
            continue
        field_path = item.get("field_path") or ""
        label = item.get("label") or field_path or "field"
        kind = item.get("kind") or "unknown"
        ok = False
        try:
            if not field_path:
                ok = False
            elif kind in ("text", "textarea", "email", "tel", "select"):
                # Anchored on the wrapper's stable data-field-path, NOT
                # `[id="field_path"]` -- an id-less control (see
                # fill_text_field/fill_select_field's module comment above)
                # has no id equal to field_path at all, so the old id-based
                # selector would find nothing and always report "still
                # empty" even after a genuinely successful fill.
                wrapper = _wrapper_locator(page, field_path)
                ctrl = wrapper.locator("input, textarea, select").first
                val = ctrl.input_value(timeout=1500)
                ok = bool((val or "").strip())
            elif kind == "file":
                wrapper = _wrapper_locator(page, field_path)
                ctrl = wrapper.locator('input[type="file"]').first
                ok = bool(ctrl.evaluate("el => !!(el.files && el.files.length > 0)"))
            elif kind == "yesno":
                wrapper = _wrapper_locator(page, field_path)
                cb = wrapper.locator('input[type="checkbox"][tabindex="-1"]').first
                ok = cb.count() > 0 and cb.is_checked(timeout=1500)
            elif kind in ("location", "combobox"):
                wrapper = _wrapper_locator(page, field_path)
                combo = wrapper.locator('input[role="combobox"]').first
                val = combo.input_value(timeout=1500) if combo.count() > 0 else ""
                ok = bool((val or "").strip())
            elif kind == "radio_group":
                wrapper = _wrapper_locator(page, field_path)
                ok = wrapper.locator('input[type="radio"]:checked').count() > 0
            elif kind == "checkbox_group":
                wrapper = _wrapper_locator(page, field_path)
                ok = wrapper.locator('input[type="checkbox"]:checked').count() > 0
            else:
                ok = False  # unknown kind: never assume satisfied
        except Exception:
            ok = False
        if not ok:
            missing.append(label)

    seen: set[str] = set()
    out: list[str] = []
    for m in missing:
        if m not in seen:
            seen.add(m)
            out.append(m)
    return out


# --------------------------------------------------------------------------- #
# Submit button.
# --------------------------------------------------------------------------- #

_SUBMIT_TEXTS = ("Submit Application", "Submit application", "Submit")

# The application form's own stable container class (present on every
# captured live Ashby form -- see the module docstring's fixture provenance).
# Scoping the broadened class-prefix search (below) to elements INSIDE this
# container (falling back to the nearest <form>, and finally the whole page)
# is what keeps that broadening safe: matching ANY element whose class merely
# CONTAINS "submit" page-wide could hit an unrelated widget (a footer "submit
# feedback" link, a chat widget, ...); scoped to the application form itself,
# it can only ever match the form's own submit control.
_SUBMIT_FORM_SCOPE_SELECTORS = (".ashby-application-form-container", "form")


def find_submit_ashby(page):
    """Locate Ashby's submit control: the real class first, then a broadened
    class-prefix match scoped to the form, then text/role.

    ``.ashby-application-form-submit-button`` is NOT ``type=submit`` (it is a
    plain ``<button>``), so ``button[type=submit]`` -- the generic driver's
    old first guess -- never matches it; that selector is dropped from
    ``ashby.SPEC.submit_button`` entirely (see apply/ashby.py).

    Real-DB incident ("submit button not found", 4x live, including "after 5
    attempts"): the exact hashed submit-button class Ashby ships alongside
    the stable ``ashby-application-form-submit-button`` name can apparently
    vary enough across form renders/versions that the single fixed selector
    above sometimes doesn't match. Broadened here with two additional,
    scoped-to-the-form fallbacks tried in order: (1) any ``button``/
    ``role=button`` element whose class merely CONTAINS "submit"
    (case-insensitive), scoped to the application form's own container;
    (2) an accessible-name text match ("Submit Application"/"Submit"),
    ALSO scoped to the form first. Only as an absolute last resort does a
    page-wide (unscoped) text match run, preserving the pre-existing
    behavior for a page whose form container this module doesn't recognize
    at all -- everything before that last resort deliberately never
    searches outside the form, so an unrelated page element (a footer
    "submit feedback" button, a chat widget, ...) is never matched ahead of
    it. Never raises: if nothing matches anywhere, returns None so the
    caller abstains to needs_human instead of clicking an unrelated control.
    """
    try:
        el = page.query_selector(".ashby-application-form-submit-button")
    except Exception:
        el = None
    if el is None:
        for scope_sel in _SUBMIT_FORM_SCOPE_SELECTORS:
            try:
                scope = page.query_selector(scope_sel)
            except Exception:
                scope = None
            if scope is None:
                continue
            try:
                el = scope.query_selector(
                    "button[class*='submit' i], [role='button'][class*='submit' i]")
            except Exception:
                el = None
            if el is not None:
                break
    if el is None:
        for scope_sel in _SUBMIT_FORM_SCOPE_SELECTORS:
            try:
                scope_loc = page.locator(scope_sel).first
                if scope_loc.count() == 0:
                    continue
            except Exception:
                continue
            for text in _SUBMIT_TEXTS:
                try:
                    loc = scope_loc.get_by_role(
                        "button", name=re.compile(re.escape(text), re.IGNORECASE))
                    if loc.count() > 0:
                        el = loc.first.element_handle()
                        break
                except Exception:
                    continue
            if el is not None:
                break
    if el is None:
        # Absolute last resort (pre-existing behavior, unscoped): only
        # reached when this module couldn't even find the form's own
        # container/<form> element to scope against.
        for text in _SUBMIT_TEXTS:
            try:
                loc = page.get_by_role("button", name=re.compile(re.escape(text), re.IGNORECASE))
                if loc.count() > 0:
                    el = loc.first.element_handle()
                    break
            except Exception:
                continue
    if el is not None:
        try:
            el.scroll_into_view_if_needed(timeout=3000)
        except Exception:
            pass
    return el


def is_submit_disabled(el) -> bool:
    """True if the located Ashby submit control is genuinely DISABLED right
    now (the ``disabled`` attribute, or ``aria-disabled="true"``).

    Checked by the driver BEFORE attempting a click so a disabled submit
    button (the form still considers itself invalid, or a required control
    this module doesn't yet recognize is unset) routes to an honest,
    specific needs_human note instead of a blind click attempt that
    Playwright would only ever report as a generic timeout/failure. Never
    raises: a check failure here means "couldn't tell -> not disabled",
    same as every other best-effort DOM probe in this module -- the
    subsequent click attempt (or its own timeout) remains the backstop.
    """
    if el is None:
        return False
    try:
        if el.get_attribute("disabled") is not None:
            return True
    except Exception:
        pass
    try:
        aria = (el.get_attribute("aria-disabled") or "").strip().lower()
        if aria == "true":
            return True
    except Exception:
        pass
    return False
