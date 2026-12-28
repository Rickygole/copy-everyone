"""Phase-2 pre-submit abstention gate: a REAL per-ATS (Mondrian) split-
conformal calibration over the risk features already extracted by
``apply/abstention.py`` (``extract_features``).

Design (locked in by the architect -- Option A, do not deviate):

* This module is pure ``numpy``/``json`` -- no network, no Playwright, no
  heavy ML deps. It never touches a live browser or the DB directly (the CLI
  glues it to ``db.abstain_calibration_rows`` -- see ``cli.py``'s
  ``calibrate-abstention`` command).
* A stratum (one ATS, or the pooled fallback) only counts as CERTIFIED once
  it has seen at least ``N_min(epsilon)`` ``bad_fill`` calibration examples
  (see ``N_min`` / ``quantile_tau`` below for the exact split-conformal
  quantile this is derived from). An UNCERTIFIED stratum's ``tau`` is
  ``None`` -- there is deliberately NO way to "relax epsilon" or otherwise
  fake a certification out of too little evidence. Honesty over a fake
  guarantee: ``apply/abstention.py``'s ``evaluate()`` falls back to the old
  uncalibrated ``score_features()`` for any uncertified stratum, and that
  fallback's ``would_block`` is OBSERVATIONAL ONLY -- it must never drive an
  enforce-mode submit -> ``needs_human`` on a score that was never actually
  calibrated (see ``evaluate()``'s docstring for the enforcement wiring).
* The default scorer is the existing, transparent ``score_features()``
  fixed-weight sum (``scorer="weighted_sum"``). A small numpy logistic
  regression is fit as an ALTERNATIVE and only adopted (``scorer="logistic"``)
  if it achieves perfect separation on the calibration set actually given to
  it -- on the real data available at the time this module was written, the
  two classes are feature-identical (see ``calibrate-abstention``'s printed
  report), so this reliably falls back to ``scorer="weighted_sum"``. That
  fallback is the honest, expected outcome, not a bug: a scorer that cannot
  even separate ITS OWN training rows is not a scorer worth shipping.
"""

from __future__ import annotations

import functools
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .. import paths

# --------------------------------------------------------------------------- #
# Frozen numeric feature order. This is the ONLY place the feature vector's
# column order is defined; both the (optional) logistic scorer and its
# standardization stats (means/stds, stored in ConformalModel.scorer_params)
# are indexed against this exact tuple, so it must never be reordered once a
# model has been calibrated against it (append-only if a new feature is ever
# added). "ats" is NOT in here -- it is the Mondrian stratification key, not
# a feature that goes into the nonconformity score itself.
# --------------------------------------------------------------------------- #
FEATURE_ORDER: tuple[str, ...] = (
    "n_required",
    "missing_required_count",
    "n_fields_filled",
    "n_answers",
    "n_answers_deterministic",
    "n_answers_llm",
    "frac_llm_answers",
    "n_answers_empty",
    "n_no_answer_demographic",
    "resume_uploaded",
    "resume_required",
    "n_validation_errors_pre",
)


def N_min(epsilon: float) -> int:
    """Certification floor: the minimum number of ``bad_fill`` calibration
    examples a stratum needs before its threshold counts as genuinely
    calibrated to ``epsilon``.

    Derived directly from the split-conformal quantile index used by
    :func:`quantile_tau` / :func:`calibrate`: with ``k = floor(epsilon *
    (n+1))``, a stratum can only produce a real (non-``None``) ``tau`` once
    ``k >= 1``, i.e. ``n >= ceil(1/epsilon - 1)``.
    """
    if epsilon <= 0:
        raise ValueError(f"epsilon must be > 0, got {epsilon!r}")
    return math.ceil(1.0 / epsilon - 1.0)


def quantile_tau(sorted_bad: Sequence[float], epsilon: float) -> tuple[float | None, bool]:
    """The split-conformal threshold over an ASCENDING-sorted sequence of
    ``bad_fill`` nonconformity scores. Returns ``(tau, certified)``.

    ``k = floor(epsilon * (n+1))``; ``tau = sorted_bad[k-1]`` if ``k >= 1``
    else ``(None, False)``. ``k < 1`` (equivalently ``n < N_min(epsilon)``)
    means there is not enough evidence to certify ANY threshold at this
    epsilon -- this returns ``(None, False)`` rather than silently picking a
    threshold from too little data (see module docstring / Option A).

    ``k`` is clamped to ``n`` (the largest valid 1-based index into
    ``sorted_bad``) before indexing: for ``epsilon >= 1`` (or, at the boundary,
    ``epsilon`` close enough to 1 that ``floor(epsilon * (n+1)) == n+1``),
    the raw formula's ``k`` can reach ``n + 1``, one past the last element,
    which raised ``IndexError`` (``sorted_bad[n]``) instead of returning the
    highest (most conservative) calibrated threshold, ``sorted_bad[n-1]``.
    ``epsilon`` is a false-submit-rate target and is never meaningfully above
    1 (a caller passing >= 1 is asking for "certify at 100%+ error tolerance",
    i.e. use every available data point as the threshold), so clamping -- not
    raising -- is the honest behavior; it does not change anything for the
    normal ``epsilon < 1`` range this is actually used at (default 0.02).

    This exact formula gives the standard split-conformal coverage guarantee:
    for a fresh ``bad_fill`` draw exchangeable with the calibration set,
    ``P(nonconformity(fresh) < tau) <= epsilon`` (mod finite-sample slack) --
    i.e. the empirical FALSE-SUBMIT rate (truly bad, gate does not flag it) is
    bounded by ``epsilon``. See ``tests/test_conformal_coverage.py`` for an
    empirical check of that guarantee.
    """
    n = len(sorted_bad)
    if n == 0:
        return None, False  # no data at all -- no index is ever valid, regardless of epsilon
    k = math.floor(epsilon * (n + 1))
    if k < 1:
        return None, False
    k = min(k, n)
    return float(sorted_bad[k - 1]), True


@dataclass(frozen=True)
class CalibratedStratum:
    """One Mondrian stratum's calibrated threshold.

    ``key`` is ``"ats:<name>"`` (e.g. ``"ats:greenhouse"``) or ``"pooled"``
    (every gate-eligible row, regardless of ATS). ``tau`` is ``None`` exactly
    when ``certified`` is ``False`` (see :func:`quantile_tau`) -- treat
    ``tau is None`` as "do not use this stratum's score to block anything",
    never as ``0.0``.
    """

    key: str
    tau: float | None
    n_bad: int
    certified: bool
    epsilon: float


def _feature_vector(features: dict[str, Any]) -> list[float]:
    """``features`` (a dict, e.g. from ``extract_features``) -> a plain list
    of floats in :data:`FEATURE_ORDER`. Booleans map to 1.0/0.0; anything
    missing or unparseable maps to 0.0 (never raises)."""
    vec: list[float] = []
    for key in FEATURE_ORDER:
        v = features.get(key, 0)
        if isinstance(v, bool):
            vec.append(1.0 if v else 0.0)
            continue
        try:
            vec.append(float(v or 0.0))
        except (TypeError, ValueError):
            vec.append(0.0)
    return vec


def _logistic_nonconformity(features: dict[str, Any], params: dict[str, Any]) -> float:
    """Sigmoid(standardize(x) . weights + bias) for the optional logistic
    scorer -- always in (0, 1). Raises on a malformed ``params`` dict (e.g.
    wrong-length weights); callers (``ConformalModel.nonconformity``) catch
    that and fall back to ``score_features`` so a corrupt/foreign model file
    can never crash or silently misbehave."""
    x = _feature_vector(features)
    weights = params["weights"]
    means = params["means"]
    stds = params["stds"]
    bias = float(params["bias"])
    if len(weights) != len(x) or len(means) != len(x) or len(stds) != len(x):
        raise ValueError("scorer_params shape does not match FEATURE_ORDER")
    z = bias
    for xi, w, m, s in zip(x, weights, means, stds):
        s = s if s and abs(s) > 1e-9 else 1.0
        z += float(w) * ((xi - float(m)) / s)
    return 1.0 / (1.0 + math.exp(-z))


def _try_fit_logistic(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Fit a small L2-regularized logistic regression over
    :data:`FEATURE_ORDER` via batch gradient descent (numpy only -- no
    sklearn/torch). Returns ``{"weights", "bias", "means", "stds"}`` IFF the
    fit achieves perfect separation (100% training accuracy at the 0.5
    decision boundary) on exactly the rows given to it; otherwise ``None``.

    This is a strict, honest bar and nothing more: perfect accuracy on a
    handful of training rows is not a promise of held-out generalization --
    it is only the gate that decides whether :func:`calibrate` even TRIES the
    richer scorer instead of the transparent fixed-weight ``score_features``.
    Needs at least 8 rows with both labels present and at least one feature
    with nonzero variance; anything short of that returns ``None`` outright
    without attempting a fit.
    """
    labels = [r.get("label") for r in rows]
    if len(rows) < 8 or "accepted" not in labels or "bad_fill" not in labels:
        return None

    X = np.array([_feature_vector(r["features"]) for r in rows], dtype=float)
    y = np.array([1.0 if lbl == "bad_fill" else 0.0 for lbl in labels], dtype=float)

    if X.std(axis=0).sum() == 0.0:
        return None  # every row is feature-identical -- nothing to fit

    means = X.mean(axis=0)
    stds = X.std(axis=0)
    stds_safe = np.where(stds > 1e-9, stds, 1.0)
    Xs = (X - means) / stds_safe

    n, d = Xs.shape
    w = np.zeros(d)
    b = 0.0
    lr = 0.5
    l2 = 1e-3
    for _ in range(2000):
        z = Xs @ w + b
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        grad_w = Xs.T @ (p - y) / n + l2 * w
        grad_b = float(np.mean(p - y))
        w = w - lr * grad_w
        b = b - lr * grad_b

    z = Xs @ w + b
    p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
    preds = (p >= 0.5).astype(float)
    if not np.array_equal(preds, y):
        return None  # does not separate on THIS data -- fall back, do not fake it

    return {
        "weights": w.tolist(),
        "bias": float(b),
        "means": means.tolist(),
        "stds": stds_safe.tolist(),
    }


@dataclass(frozen=True)
class ConformalModel:
    """A fully-calibrated Phase-2 abstention model. Immutable; see
    :func:`calibrate` to build one and :func:`load_model` to read one back
    from disk.
    """

    epsilon: float
    scorer: str                       # "weighted_sum" | "logistic"
    scorer_params: dict[str, Any]     # {} for "weighted_sum"
    strata: dict[str, CalibratedStratum]
    created_at: float
    counts: dict[str, Any]            # provenance -- see calibrate()

    def nonconformity(self, features: dict[str, Any]) -> float:
        """Nonconformity score in [0, 1] -- higher means riskier. Never
        raises: a malformed ``scorer_params`` (e.g. from a corrupted/foreign
        model file) falls back to the always-available ``score_features``.
        """
        if self.scorer == "logistic":
            try:
                return _logistic_nonconformity(features, self.scorer_params)
            except Exception:
                pass
        from .abstention import score_features  # lazy: see module docstring

        return score_features(features)

    def select_stratum(self, ats: str | None) -> CalibratedStratum | None:
        """Mondrian ladder: the per-ATS stratum if it exists AND is
        certified, else the pooled stratum (which may itself be
        uncertified), else ``None`` if even ``"pooled"`` is absent (a
        malformed/hand-edited model file).
        """
        if ats:
            per_ats = self.strata.get(f"ats:{ats}")
            if per_ats is not None and per_ats.certified:
                return per_ats
        return self.strata.get("pooled")

    def tau_for(self, ats: str | None) -> float | None:
        """The threshold that would apply to ``ats`` right now, or ``None``
        if no certified stratum (per-ATS or pooled) covers it yet."""
        stratum = self.select_stratum(ats)
        return stratum.tau if stratum is not None else None

    def to_json(self) -> str:
        payload = {
            "epsilon": self.epsilon,
            "scorer": self.scorer,
            "scorer_params": self.scorer_params,
            "strata": {key: asdict(stratum) for key, stratum in self.strata.items()},
            "created_at": self.created_at,
            "counts": self.counts,
        }
        return json.dumps(payload, indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, s: str) -> "ConformalModel":
        payload = json.loads(s)
        strata = {
            key: CalibratedStratum(**val)
            for key, val in (payload.get("strata") or {}).items()
        }
        return cls(
            epsilon=float(payload["epsilon"]),
            scorer=str(payload["scorer"]),
            scorer_params=dict(payload.get("scorer_params") or {}),
            strata=strata,
            created_at=float(payload["created_at"]),
            counts=dict(payload.get("counts") or {}),
        )


def calibrate(
    rows: list[dict[str, Any]], epsilon: float, created_at: float
) -> ConformalModel:
    """Fit a per-ATS (Mondrian) split-conformal abstention model.

    ``rows``: ``[{"features": {...}, "label": "accepted"|"bad_fill", "ats":
    str}, ...]`` -- exactly :func:`careerops.db.abstain_calibration_rows`'s
    shape.

    Steps (Richard's spec, do not deviate):

    1. DROP every row ``deterministic_block(features)`` fires on. The
       conformal calibration is conditioned on "already passed the
       deterministic hard gate" -- a row the hard gate would already have
       caught (empty required field / visible validation error / missing
       résumé) is not evidence about the SOFT score's calibration.
    2. Default scorer is ``score_features`` (``"weighted_sum"``). A numpy
       logistic fit is attempted (:func:`_try_fit_logistic`) and only
       adopted if it perfectly separates the (post-drop) rows; otherwise the
       scorer stays ``"weighted_sum"``.
    3. Per stratum -- each distinct ``ats`` value present, plus ``"pooled"``
       (all rows) -- compute the nonconformity score of every ``bad_fill``
       row, sort ascending, and derive ``tau``/``certified`` via
       :func:`quantile_tau`.
    """
    from .abstention import deterministic_block  # lazy: see module docstring

    n_total = len(rows)
    kept: list[dict[str, Any]] = []
    n_dropped_hard_gate = 0
    for row in rows:
        features = row.get("features") or {}
        if deterministic_block(features):
            n_dropped_hard_gate += 1
            continue
        kept.append(row)

    scorer = "weighted_sum"
    scorer_params: dict[str, Any] = {}
    fit = _try_fit_logistic(kept)
    if fit is not None:
        scorer = "logistic"
        scorer_params = fit

    def _score(features: dict[str, Any]) -> float:
        if scorer == "logistic":
            return _logistic_nonconformity(features, scorer_params)
        from .abstention import score_features  # lazy: see module docstring

        return score_features(features)

    def _ats_of(row: dict[str, Any]) -> str:
        return str(row.get("ats") or (row.get("features") or {}).get("ats") or "unknown")

    ats_values = sorted({_ats_of(row) for row in kept})
    strata: dict[str, CalibratedStratum] = {}
    counts: dict[str, Any] = {
        "n_total_rows": n_total,
        "n_dropped_hard_gate": n_dropped_hard_gate,
        "n_gate_eligible": len(kept),
        "n_min_at_epsilon": N_min(epsilon),
        "strata": {},
    }

    def _build(key: str, subset: list[dict[str, Any]]) -> CalibratedStratum:
        bad_scores = sorted(
            _score(row["features"]) for row in subset if row.get("label") == "bad_fill"
        )
        n_accepted = sum(1 for row in subset if row.get("label") == "accepted")
        tau, certified = quantile_tau(bad_scores, epsilon)
        counts["strata"][key] = {
            "n_bad": len(bad_scores),
            "n_accepted": n_accepted,
            "certified": certified,
            "tau": tau,
        }
        return CalibratedStratum(
            key=key, tau=tau, n_bad=len(bad_scores), certified=certified, epsilon=epsilon
        )

    for ats in ats_values:
        key = f"ats:{ats}"
        subset = [row for row in kept if _ats_of(row) == ats]
        strata[key] = _build(key, subset)

    strata["pooled"] = _build("pooled", kept)

    return ConformalModel(
        epsilon=epsilon,
        scorer=scorer,
        scorer_params=scorer_params,
        strata=strata,
        created_at=created_at,
        counts=counts,
    )


@functools.lru_cache(maxsize=8)
def load_model(path: str | Path | None = None) -> ConformalModel | None:
    """Load the calibrated conformal model from disk, memoized.

    Returns ``None`` if the path doesn't exist or the file is corrupt/
    unreadable -- NEVER raises. Callers (``apply/abstention.py``'s
    ``evaluate()``) must treat ``None`` exactly like "no calibrated model
    available yet" and fall back to the uncalibrated score.

    Memoized with ``functools.lru_cache`` so a hot apply loop doesn't re-read
    + re-parse the model file on every single job. Call
    ``load_model.cache_clear()`` to force a re-read (the
    ``calibrate-abstention`` CLI does this right after writing a new model;
    tests that swap the model file out from under a running process should
    do the same).
    """
    try:
        p = Path(path) if path is not None else paths.MODEL_PATH
        if not p.exists():
            return None
        return ConformalModel.from_json(p.read_text(encoding="utf-8"))
    except Exception:
        return None
