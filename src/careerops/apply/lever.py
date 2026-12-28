"""Lever application flow (dry-run by default)."""

from __future__ import annotations

from typing import Any

from ._driver import FormSpec, drive_form

# Lever hosted apply pages: jobs.lever.co/<company>/<id>/apply. Core fields are
# input[name=name], input[name=email], input[name=phone]; resume is
# input[name=resume] (type=file). Submit is a button[type=submit] labeled
# "Submit application". Success routes to a /thanks confirmation page.
SPEC = FormSpec(
    ats="lever",
    resume_input=("input[type=file][name=resume], input[name='resume'], "
                  "input[type=file][name*='resume' i], input[type=file]"),
    submit_button=("button[type=submit], .template-btn-submit, #btn-submit, "
                   "button[data-qa='btn-submit']"),
    success_selector=".application-confirmation, .thanks, #thank-you",
)


def apply(job: dict[str, Any], tailored, resume_path, cover_path=None,
          dry_run: bool = True, code_timeout: int = 180):
    return drive_form(job, SPEC, resume_path, cover_path=cover_path,
                      dry_run=dry_run, code_timeout=code_timeout)
