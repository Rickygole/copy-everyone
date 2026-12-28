"""THE statistical guarantee: split-conformal calibration bounds the
empirical FALSE-SUBMIT rate (truly bad_fill, but the gate's score is below
tau so it does NOT flag it) at (approximately) epsilon.

Synthesizes a labeled row set with a scorer that genuinely separates accepted
from bad_fill (unlike the real career.db data today -- see
apply/conformal.py's module docstring), repeatedly splits it into a fresh
calibrate/test partition over many seeds, and asserts the MEAN empirical
false-submit rate across all those trials is <= epsilon + a small
finite-sample slack.
"""

from __future__ import annotations

import random

from careerops.apply import conformal

EPSILON = 0.1
N_BAD_PER_TRIAL = 120     # >> N_min(0.1) == 9, so every trial's split certifies
N_ACCEPTED_PER_TRIAL = 60
N_TRIALS = 300
SLACK = 0.03              # finite-sample wiggle room around the target rate


def _synthetic_features(rng: random.Random, *, bad: bool) -> dict:
    """A feature dict that ALWAYS passes the deterministic hard gate
    (missing_required_count=0, no validation errors, resume not required) --
    the coverage guarantee is conditioned on "already gate-eligible" -- with a
    continuous "badness" (frac_llm_answers) and several binary risk flags
    drawn so bad_fill rows are genuinely, but not deterministically, riskier
    than accepted rows (real distributional overlap, not a point mass).
    """
    if bad:
        frac_llm = rng.uniform(0.4, 1.0)
        empty = 1 if rng.random() < 0.5 else 0
        demo = 1 if rng.random() < 0.5 else 0
    else:
        frac_llm = rng.uniform(0.0, 0.3)
        empty = 1 if rng.random() < 0.05 else 0
        demo = 1 if rng.random() < 0.05 else 0
    return {
        "ats": "synthetic",
        "n_required": 5,
        "missing_required_count": 0,
        "n_fields_filled": 10,
        "n_answers": 4,
        "n_answers_deterministic": 1,
        "n_answers_llm": 3,
        "frac_llm_answers": frac_llm,
        "n_answers_empty": empty,
        "n_no_answer_demographic": demo,
        "resume_uploaded": True,
        "resume_required": False,
        "n_validation_errors_pre": 0,
    }


def _make_rows(rng: random.Random, n_bad: int, n_accepted: int) -> list[dict]:
    rows = []
    for _ in range(n_bad):
        rows.append({"features": _synthetic_features(rng, bad=True),
                     "label": "bad_fill", "ats": "synthetic"})
    for _ in range(n_accepted):
        rows.append({"features": _synthetic_features(rng, bad=False),
                     "label": "accepted", "ats": "synthetic"})
    return rows


def test_scorer_genuinely_separates_the_synthetic_classes():
    """Sanity check on the synthetic generator itself: score_features should
    be, on average, meaningfully higher for bad_fill than for accepted rows
    (a real, if imperfect, separation) -- otherwise this test would not be
    exercising anything like a "genuinely separating scorer" as the task
    requires."""
    rng = random.Random(12345)
    rows = _make_rows(rng, n_bad=200, n_accepted=200)
    from careerops.apply.abstention import score_features

    bad_scores = [score_features(r["features"]) for r in rows if r["label"] == "bad_fill"]
    good_scores = [score_features(r["features"]) for r in rows if r["label"] == "accepted"]
    assert sum(bad_scores) / len(bad_scores) > sum(good_scores) / len(good_scores)


def test_mean_empirical_false_submit_rate_bounded_by_epsilon():
    false_submit_rates = []

    for seed in range(N_TRIALS):
        rng = random.Random(seed)

        calib_rows = _make_rows(rng, n_bad=N_BAD_PER_TRIAL, n_accepted=N_ACCEPTED_PER_TRIAL)
        model = conformal.calibrate(calib_rows, epsilon=EPSILON, created_at=1234.0)

        stratum = model.select_stratum("synthetic")
        assert stratum is not None and stratum.certified, (
            f"trial seed={seed}: expected certification with "
            f"n_bad={N_BAD_PER_TRIAL} >> N_min({EPSILON})={conformal.N_min(EPSILON)}"
        )

        # A FRESH batch of truly-bad rows, exchangeable with (drawn the same
        # way as) the calibration bad_fill rows -- this is exactly the
        # population the coverage guarantee is about.
        test_rng = random.Random(seed + 1_000_000)
        n_test_bad = 200
        false_submits = 0
        for _ in range(n_test_bad):
            feats = _synthetic_features(test_rng, bad=True)
            score = model.nonconformity(feats)
            would_block = score >= stratum.tau
            if not would_block:
                false_submits += 1
        false_submit_rates.append(false_submits / n_test_bad)

    mean_rate = sum(false_submit_rates) / len(false_submit_rates)
    assert mean_rate <= EPSILON + SLACK, (
        f"mean empirical false-submit rate {mean_rate:.4f} exceeds "
        f"epsilon={EPSILON} + slack={SLACK}"
    )
