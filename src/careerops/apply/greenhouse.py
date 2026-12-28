"""Greenhouse application flow (dry-run by default)."""

from __future__ import annotations

from typing import Any

from ._driver import FormSpec, drive_form

# Greenhouse hosted boards (job-boards.greenhouse.io) and embedded boards
# (boards.greenhouse.io). Application fields use stable ids: #first_name,
# #last_name, #email, #phone; resume is an input[type=file]; the submit control
# is #submit_app (hosted) or a button[type=submit]. Custom questions live under
# #job_application_answers_attributes_*.
SPEC = FormSpec(
    ats="greenhouse",
    resume_input=("input[type=file][name*=resume], input[id*=resume], "
                  "input[type=file][aria-label*='Resume' i], input[type=file]"),
    submit_button=("#submit_app, input#submit_app, button#submit_app, "
                   "button[type=submit], input[type=submit], "
                   "button[value*='Submit' i]"),
    success_selector="#application_confirmation, .application-confirmation, #confirmation",
)


def apply(job: dict[str, Any], tailored, resume_path, cover_path=None,
          dry_run: bool = True, code_timeout: int = 180):
    return drive_form(job, SPEC, resume_path, cover_path=cover_path,
                      dry_run=dry_run, code_timeout=code_timeout)
