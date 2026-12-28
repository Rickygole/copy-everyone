"""Ashby application flow (dry-run by default).

Ashby forms are a React SPA; selectors are more fragile, so this flow leans on
the generic label-based filler PLUS Ashby-specific hardening in
apply/ashby_fill.py for the DOM shapes that filler is blind to (required-ness
on the question LABEL, the Yes/No button+hidden-checkbox widget, and the
id-less Location type-ahead combobox) -- see apply/_driver.py drive_form's
``spec.ats == "ashby"`` branch and apply/ashby_fill.py's module docstring for
the full, DOM-grounded root-cause writeup.
"""

from __future__ import annotations

from typing import Any

from ._driver import FormSpec, drive_form

# Ashby (jobs.ashbyhq.com) is a React SPA. Controls rarely have stable ids, so
# label/aria-label association (handled by the generic extractor) does the heavy
# lifting for text/email/tel/textarea. Resume is
# input#_systemfield_resume[type=file] (tried first; the aria-label/name
# fallbacks remain for any Ashby variant that names it differently).
#
# FIX (real, reproduced-in-fixture bug): a bare `input[type=file]` used to be
# listed HERE too, in the SAME comma-separated selector string passed to a
# single `page.query_selector(...)` call. That is not a priority list --
# `query_selector` on a multi-part CSS selector returns whichever match comes
# FIRST IN DOCUMENT ORDER across the whole union, not "the first alternative
# that matches anything". Ashby renders its OWN "drag & drop a resume to
# autofill this form" convenience uploader as an EARLIER, id-less
# `<input type=file>` ahead of the real, required `#_systemfield_resume`
# field (see tests/fixtures/ashby_sentilink_form.html) -- so the union
# resolved to that decoy input instead, the driver "confirmed" an upload that
# never reached the actual required field, and `missing_required_ashby`
# (correctly checking the REAL field) then reported "Resume" still empty
# even though `filled_fields["_resume"]` claimed success. Removing the bare
# fallback here restores the intended tiered lookup: the specific
# id/aria-label/name selectors below are tried as ONE unit first, and only if
# NONE of them match does apply/_driver.py's own final
# `page.query_selector("input[type=file]")` last-resort fallback engage.
# The real submit control is `.ashby-application-form-submit-button` -- a
# plain <button>, NEVER type=submit (that selector is deliberately NOT
# listed here; it would only ever match nothing on a real Ashby form) --
# routed through ashby_fill.find_submit_ashby in the driver (broadened with a
# scoped class-prefix + accessible-text fallback -- see its docstring), with
# the text/role guesses below kept only as its own fallback.
SPEC = FormSpec(
    ats="ashby",
    resume_input=("input#_systemfield_resume[type=file], "
                  "input[type=file][aria-label*='Resume' i], "
                  "input[type=file][name*='resume' i]"),
    submit_button=(".ashby-application-form-submit-button, "
                   "button:has-text('Submit Application'), "
                   "button:has-text('Submit application')"),
    # TODO(ashby): pin the real post-submit confirmation node/URL from a live
    # submit (never yet performed for Ashby -- see apply/ashby_fill.py's
    # module docstring). Deliberately LEFT UNSET (None) rather than a guessed
    # class-name selector: _driver.py's drive_form treats a non-None
    # `success_selector` match (`explicit_ok`) as an INDEPENDENT, sufficient
    # "submitted" signal on its own (`if ok or explicit_ok:` -- an OR, not an
    # AND with the real text/URL check) -- so a best-effort guess like
    # `[class*='submitted' i]` could false-positive-match some unrelated
    # element on the page and report a live application as 'submitted' when
    # it never actually confirmed anything server-side. Honesty invariant:
    # never fake a confirmation. Until a real Ashby submit's confirmation DOM
    # is captured and grounded here, `verify_submission`'s SUCCESS_SIGNALS
    # text scan (`ok` -- genuinely ATS-agnostic: post-submit confirmation
    # text or a URL move) is the ONLY "submitted" gate for Ashby; a real
    # submit that it can't verify still lands as an honest needs_human and
    # reconciles later via the confirmation email, never a false positive.
    success_selector=None,
)


def apply(job: dict[str, Any], tailored, resume_path, cover_path=None,
          dry_run: bool = True, code_timeout: int = 180):
    return drive_form(job, SPEC, resume_path, cover_path=cover_path,
                      dry_run=dry_run, code_timeout=code_timeout)
