"""Application (form-fill) layer.

SAFETY: every flow defaults to DRY-RUN. A real submit requires ALL of:
  - dry_run=False passed explicitly, AND
  - env CAREEROPS_ALLOW_LIVE_SUBMIT == "true", AND
  - no kill-switch file (STOP) present.
guardrails.submit_allowed() enforces this; the ATS flows call it before clicking
any submit button.
"""

from __future__ import annotations

from typing import Any

from . import ashby, greenhouse, lever

FLOWS = {
    "greenhouse": greenhouse.apply,
    "lever": lever.apply,
    "ashby": ashby.apply,
}


def apply_to(job: dict[str, Any], tailored, resume_path, cover_path=None,
             dry_run: bool = True, code_timeout: int = 180):
    source = job.get("source")
    flow = FLOWS.get(source)
    if flow is None:
        from .base import ApplyResult

        return ApplyResult(status="needs_human",
                           note=f"no automated flow for source={source!r}; apply manually")
    return flow(job, tailored, resume_path, cover_path=cover_path,
                dry_run=dry_run, code_timeout=code_timeout)
