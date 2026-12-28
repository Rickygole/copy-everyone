"""LinkedIn / Indeed: sourcing + ASSISTED fallback only (never auto-submit).

Zero-touch submit on LinkedIn/Indeed is unreliable (CAPTCHA, MFA, bans) and
against their terms, so this module intentionally does NOT auto-apply. It exists
to (a) mark such jobs as needs_human and (b) hold a future assisted flow that
pauses for the human on any login/CAPTCHA/MFA wall.
"""

from __future__ import annotations

from typing import Any

from .base import ApplyResult


def apply(job: dict[str, Any], tailored, resume_path, cover_path=None,
          dry_run: bool = True) -> ApplyResult:
    return ApplyResult(
        status="needs_human",
        note=("LinkedIn/Indeed are sourcing-only. Auto-submit is disabled by "
              "design; apply manually or use the assisted flow. "
              f"Posting: {job.get('url','')}"),
    )
