"""Pre-submit abstention gate: a transparent risk score over the filled-form
state, computed right before the driver clicks the irreversible submit button
and persisted alongside the eventual outcome (see ApplyResult.abstain_* /
db.applications) for later per-ATS conformal calibration.

TWO SEPARATE GATES live in this module -- do not conflate them:

* ``score_features()`` / ``AbstentionDecision`` -- the SOFT, calibrated-in-
  spirit risk score described below (PHASE 1 == shadow-only; see
  ``config.abstention_mode()``).
* ``deterministic_block()`` -- a HARD correctness check (required field still
  empty / a validation error already on the page / no résumé uploaded). It is
  not a judgment call, so it is ALWAYS ON (see ``config.enforce_hard_gate()``)
  regardless of ``abstention_mode()`` -- it does not wait for Phase 2.

PHASE 1 (current -- SHADOW MODE): ``evaluate()`` NEVER blocks a submit on its
own. It is called for observability only; the score/features are logged onto
the ApplyResult and the DB row, but ``apply/_driver.py`` still clicks submit
exactly as it did before this module existed *as far as the soft score is
concerned*. The single ``decision.mode == "enforce"`` branch in ``drive_form``
is the seam for Phase 2 and is provably dead code while
``config.abstention_mode()`` returns ``"shadow"``. (``deterministic_block()``
is evaluated separately, immediately after ``evaluate()`` returns, and CAN
already block -- see apply/_driver.py's drive_form.)

PHASE 2 (implemented, see ``_soft_decision`` / ``apply/conformal.py``):
``evaluate()`` now prefers a REAL per-ATS (Mondrian) split-conformal
predictor, calibrated offline to a target false-submit rate
(``config.abstention_epsilon()``) by ``careerops calibrate-abstention`` (see
``cli.py``) and loaded from ``paths.MODEL_PATH``. It is used ONLY for a
stratum that is CERTIFIED (enough ``bad_fill`` calibration examples -- see
``conformal.N_min``); an uncertified stratum (or no model on disk yet) falls
back to the original ``score_features()`` + ``config.abstention_threshold()``
comparison, and that fallback's ``would_block`` is OBSERVATIONAL ONLY -- it
can never drive an enforce-mode submit -> ``needs_human`` decision on a score
that was never actually calibrated (Option A: honesty over a fake
guarantee). ``config.abstention_mode()`` flipped to ``"enforce"`` only acts
on a CERTIFIED-stratum score. ``evaluate()``'s signature and
``AbstentionDecision`` shape stayed stable across this swap -- no caller
changes were required.

Best-effort by construction: ``evaluate()`` must NEVER raise. Any internal
failure (a bad page, a malformed field dict, a config error, ...) is
swallowed and reported back as an inert decision (``score=None,
would_block=False``), so a bug in this module can never crash -- or block --
a live apply.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .. import config
from . import conformal
from .base import _is_no_answer_demographic, detect_validation_errors, map_label_to_value


@dataclass
class AbstentionDecision:
    """Result of a single pre-submit risk evaluation.

    ``score`` is ``None`` whenever evaluation itself failed (see ``note``) --
    callers must treat ``None`` as "no signal", never as ``0.0`` (a genuine
    "no risk" score).
    """

    score: float | None
    features: dict[str, Any] = field(default_factory=dict)
    would_block: bool = False
    mode: str = "shadow"          # 'shadow' | 'enforce'
    note: str = ""


# Heuristic (not exhaustive) hint that a no-answer-demographic field's value
# reads as a decline rather than a fabricated identity -- e.g. "Prefer not to
# disclose" / "Decline to self-identify". Mirrors the spirit of
# base._DECLINE_RE without importing that private symbol; only used here to
# decide whether an answer counts toward the `n_no_answer_demographic` risk
# feature, never to change what value was actually entered.
_DECLINE_HINT_RE = re.compile(
    r"decline|prefer not|not to (?:disclose|answer|say|respond|identify)",
    re.IGNORECASE,
)


def extract_features(*, ats: str, fields: list[dict[str, Any]], filled: dict[str, str],
                     answers: dict[str, str], missing: list[str],
                     validation_errors: list[str], resume_path) -> dict[str, Any]:
    """Pure feature extraction over data already in scope inside drive_form.

    Reserved ``filled`` keys starting with "_" (e.g. "_resume") are internal
    driver bookkeeping, not a user-facing field: they are excluded from
    ``n_fields_filled`` but still consulted for flags (``resume_uploaded``).
    """
    n_required = sum(1 for f in fields if f.get("required"))
    n_fields_filled = sum(1 for k in filled if not k.startswith("_"))

    n_answers = len(answers)
    n_answers_deterministic = sum(
        1 for label in answers if map_label_to_value(label) is not None
    )
    n_answers_llm = n_answers - n_answers_deterministic
    frac_llm_answers = n_answers_llm / max(1, n_answers)
    n_answers_empty = sum(1 for v in answers.values() if not str(v or "").strip())
    n_no_answer_demographic = sum(
        1 for label, v in answers.items()
        if _is_no_answer_demographic(label)
        and (not str(v or "").strip() or _DECLINE_HINT_RE.search(str(v or "")))
    )

    resume_uploaded = "_resume" in filled
    resume_required = any(
        f.get("required") and (f.get("type") or "").lower() == "file" for f in fields
    )

    return {
        "ats": ats,
        "n_required": n_required,
        "missing_required_count": len(missing),
        "n_fields_filled": n_fields_filled,
        "n_answers": n_answers,
        "n_answers_deterministic": n_answers_deterministic,
        "n_answers_llm": n_answers_llm,
        "frac_llm_answers": frac_llm_answers,
        "n_answers_empty": n_answers_empty,
        "n_no_answer_demographic": n_no_answer_demographic,
        "resume_uploaded": resume_uploaded,
        "resume_required": resume_required,
        "n_validation_errors_pre": len(validation_errors),
    }


# --------------------------------------------------------------------------- #
# Transparent nonconformity-score placeholder (Phase 1).
#
# Fixed, documented weights over binary/fractional badness signals, clipped to
# [0, 1]. This is deliberately simple and auditable -- NOT a calibrated
# predictor. Phase 2 replaces this function's BODY with a per-ATS conformal
# predictor (calibrated against config.abstention_epsilon(), the target
# false-submit rate) while keeping this exact signature (dict -> float in
# [0, 1]), so evaluate() and every caller need no changes when that swap
# happens.
# --------------------------------------------------------------------------- #
_W_LLM = 0.4     # fraction of answers that needed an LLM guess (vs deterministic)
_W_EMPTY = 0.2    # any screener answer came back blank
_W_VAL = 0.3      # any validation error was already visible pre-submit
_W_RES = 0.4      # résumé is required but was never uploaded
_W_MISS = 0.4     # a required field is still missing after the fill pass
_W_DEMO = 0.1     # a demographic question got a no-answer/decline (never fabricated)


def score_features(features: dict[str, Any]) -> float:
    """Transparent, monotone-in-badness risk score in [0, 1]. See module docstring."""
    s = (
        _W_LLM * float(features.get("frac_llm_answers", 0.0) or 0.0)
        + _W_EMPTY * (1.0 if features.get("n_answers_empty", 0) > 0 else 0.0)
        + _W_VAL * (1.0 if features.get("n_validation_errors_pre", 0) > 0 else 0.0)
        + _W_RES * (1.0 if (features.get("resume_required")
                            and not features.get("resume_uploaded")) else 0.0)
        + _W_MISS * (1.0 if features.get("missing_required_count", 0) > 0 else 0.0)
        + _W_DEMO * (1.0 if features.get("n_no_answer_demographic", 0) > 0 else 0.0)
    )
    return max(0.0, min(1.0, s))


# --------------------------------------------------------------------------- #
# Deterministic hard-correctness gate -- NOT the calibrated/soft score above.
#
# score_features() is a transparent-but-still-a-judgment-call risk estimate
# (Phase 1 shadow-only, gated behind config.abstention_mode() == "enforce").
# deterministic_block() is different in kind: each of its three conditions is
# a plain correctness CHECK, not a probabilistic guess -- a required field is
# either empty or it isn't, a validation error is either on the page or it
# isn't, a resume was either uploaded or it wasn't. Because there is nothing
# to calibrate, this enforces unconditionally from day one (see
# config.enforce_hard_gate) instead of waiting for Phase 2 -- it is exactly
# the check that would have caught the Ashby blank-field submits.
# --------------------------------------------------------------------------- #

def deterministic_block(features: dict[str, Any]) -> str | None:
    """Pure predicate over the SAME feature dict extract_features() computes.

    Returns a short human-readable reason the form is demonstrably broken, or
    ``None`` if none of the hard-correctness conditions fire. Side-effect-free
    (no page access, no I/O) so it is trivially unit-testable and can never
    itself crash a live apply -- callers still wrap it defensively anyway.

    Checks, in priority order (first match wins):
      1. one or more required fields are still empty after the fill pass
         (``missing_required_count``) -- note most callers already refuse to
         reach this gate at all once ``missing`` is non-empty (see
         apply/_driver.py's live-path guard right after ``_missing_required_live``);
         this is defense-in-depth for any caller that doesn't.
      2. a validation error is already visible on the page right before
         submit (``n_validation_errors_pre``, from
         ``detect_validation_errors(page.content())``) -- this is the
         condition NOT already covered anywhere else upstream, and the one
         most directly analogous to the Ashby blank-field incident.
      3. the form requires a résumé/CV upload and none was ever confirmed
         uploaded (``resume_required`` and not ``resume_uploaded``) -- distinct
         from "resume_path missing": this also catches a resume_path that WAS
         given but whose upload silently failed (e.g. the file input was never
         found), which a plain "was a path passed in" check would miss.
    """
    missing_n = features.get("missing_required_count", 0) or 0
    if missing_n > 0:
        return f"{missing_n} required field(s) still empty after fill"

    val_n = features.get("n_validation_errors_pre", 0) or 0
    if val_n > 0:
        return f"{val_n} validation error(s) already visible on the page pre-submit"

    if features.get("resume_required") and not features.get("resume_uploaded"):
        return "résumé/CV is required but was never confirmed uploaded"

    return None


# --------------------------------------------------------------------------- #
# Phase 2: the REAL calibrated decision, with an honest fallback.
#
# See the module docstring and apply/conformal.py's module docstring for the
# full design (Option A, locked in by the architect). Summary: use the
# calibrated conformal model ONLY for a stratum that is actually CERTIFIED
# (enough bad_fill calibration examples at config.abstention_epsilon()); for
# everything else (no model on disk, corrupt model, or an uncertified
# stratum) fall back to the original uncalibrated score_features() +
# config.abstention_threshold() comparison -- and that fallback's
# would_block is forced False (OBSERVATIONAL ONLY) so it can never drive an
# enforce-mode submit -> needs_human decision on a score that was never
# actually calibrated. Never raises: any failure degrades to the fallback.
# --------------------------------------------------------------------------- #

def _soft_decision(features: dict[str, Any], ats: str) -> tuple[float, bool, str]:
    """Returns ``(score, would_block, note)`` for the Phase-2 soft gate.

    ``score`` is always a real float (never ``None`` -- ``evaluate()``'s
    outer try/except is what turns a genuine internal failure into
    ``score=None``). ``would_block`` is ``True`` only when a CERTIFIED
    stratum's calibrated threshold is exceeded; the uncertified/fallback path
    always returns ``would_block=False`` regardless of how the naive
    score-vs-threshold comparison would have come out (Option A).
    """
    model = None
    try:
        model = conformal.load_model()
    except Exception:
        model = None

    if model is not None:
        try:
            stratum = model.select_stratum(ats)
        except Exception:
            stratum = None
        if stratum is not None and stratum.certified and stratum.tau is not None:
            try:
                score = model.nonconformity(features)
                would_block = score >= stratum.tau
                note = (f"conformal eps={model.epsilon:.3f} tau={stratum.tau:.3f} "
                        f"n={stratum.n_bad} stratum={stratum.key}")
                return score, would_block, note
            except Exception:
                pass  # fall through to the uncalibrated fallback below

    # No model yet, a corrupt model, or an uncertified stratum: fall back to
    # the transparent uncalibrated score. would_block is ALWAYS False here --
    # this naive score-vs-threshold comparison was never actually calibrated
    # to config.abstention_epsilon(), so it must never be allowed to drive an
    # enforce-mode block (Option A). The naive comparison is still logged in
    # the note for observability/debugging, just never acted on.
    score = score_features(features)
    threshold = config.abstention_threshold()
    naive_would_block = score >= threshold
    note = (f"uncertified/fallback: score={score:.3f} threshold={threshold:.3f} "
            f"naive_would_block={naive_would_block} "
            "(observational only -- not enforced; stratum not yet certified)")
    return score, False, note


def evaluate(*, ats: str, fields: list[dict[str, Any]], filled: dict[str, str],
            answers: dict[str, str], missing: list[str], page=None,
            resume_path=None) -> AbstentionDecision:
    """Compute the pre-submit risk decision. NEVER raises (see module docstring).

    ``page`` (if given) is used ONLY to re-derive any validation errors already
    visible on the live page (``detect_validation_errors(page.content())``)
    inside its OWN try/except, so a page/browser error here can never escape
    and can never prevent the rest of the evaluation from completing.
    """
    mode = "shadow"
    try:
        mode = config.abstention_mode()

        validation_errors: list[str] = []
        try:
            if page is not None:
                # Playwright's sync page.content() takes no timeout of its
                # own; it is bounded by the caller's outer per-job wall-clock
                # budget instead (config.job_timeout_seconds /
                # orchestrate._run_with_timeout), same as every other
                # page.content() call already on this hot path (e.g.
                # extract_form_fields's parse in drive_form). A hang here is
                # therefore not silent -- it surfaces as that job's own
                # "apply timed out" outcome, never an indefinite stall.
                validation_errors = detect_validation_errors(page.content())
        except Exception:
            validation_errors = []

        features = extract_features(
            ats=ats, fields=fields, filled=filled, answers=answers,
            missing=missing, validation_errors=validation_errors,
            resume_path=resume_path,
        )
        score, would_block, soft_note = _soft_decision(features, ats)

        if would_block:
            note = f"abstention: {soft_note} -> would block (mode={mode})"
        else:
            note = f"abstention: {soft_note} (mode={mode})"

        return AbstentionDecision(score=score, features=features,
                                  would_block=would_block, mode=mode, note=note)
    except Exception as e:
        return AbstentionDecision(score=None, features={}, would_block=False,
                                  mode=mode, note=f"abstain-error: {type(e).__name__}: {e}")
