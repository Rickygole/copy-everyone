"""Option A, the honesty invariant: a stratum with n_bad < N_min(epsilon) must
report UNCERTIFIED (tau=None), and evaluate() in enforce mode must NOT let
that uncertified stratum's score drive would_block=True (observational only).
"""

from __future__ import annotations

import json

from careerops import config, paths
from careerops.apply import abstention, conformal


def _clean_features(**overrides) -> dict:
    base = {
        "ats": "greenhouse",
        "n_required": 5,
        "missing_required_count": 0,
        "n_fields_filled": 5,
        "n_answers": 2,
        "n_answers_deterministic": 0,
        "n_answers_llm": 2,
        "frac_llm_answers": 1.0,   # deliberately "risky" so a real fallback
        "n_answers_empty": 1,      # comparison would flag it if it were ever
        "n_no_answer_demographic": 1,  # allowed to act.
        "resume_uploaded": True,
        "resume_required": False,
        "n_validation_errors_pre": 0,
    }
    base.update(overrides)
    return base


def _rows(n_bad: int, n_accepted: int, ats: str = "greenhouse") -> list[dict]:
    rows = []
    for i in range(n_bad):
        rows.append({"features": _clean_features(n_answers=i), "label": "bad_fill", "ats": ats})
    for i in range(n_accepted):
        rows.append({
            "features": _clean_features(n_answers=i, frac_llm_answers=0.0,
                                        n_answers_empty=0, n_no_answer_demographic=0),
            "label": "accepted", "ats": ats,
        })
    return rows


def test_too_few_bad_examples_is_uncertified():
    epsilon = 0.1
    n_min = conformal.N_min(epsilon)
    rows = _rows(n_bad=n_min - 1, n_accepted=10)
    model = conformal.calibrate(rows, epsilon=epsilon, created_at=0.0)

    stratum = model.strata["ats:greenhouse"]
    assert stratum.certified is False
    assert stratum.tau is None
    assert stratum.n_bad == n_min - 1


def test_enough_bad_examples_certifies():
    epsilon = 0.1
    n_min = conformal.N_min(epsilon)
    rows = _rows(n_bad=n_min, n_accepted=10)
    model = conformal.calibrate(rows, epsilon=epsilon, created_at=0.0)

    stratum = model.strata["ats:greenhouse"]
    assert stratum.certified is True
    assert stratum.tau is not None


def test_evaluate_enforce_mode_never_blocks_on_uncertified_stratum(monkeypatch):
    """The core Option A guardrail: even in enforce mode, a score computed
    from an UNCERTIFIED stratum's naive score>=threshold fallback comparison
    must never set would_block=True."""
    epsilon = 0.1
    n_min = conformal.N_min(epsilon)
    # Deliberately UNDER the certification floor.
    rows = _rows(n_bad=n_min - 1, n_accepted=10)
    model = conformal.calibrate(rows, epsilon=epsilon, created_at=0.0)

    paths.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    paths.MODEL_PATH.write_text(model.to_json(), encoding="utf-8")
    conformal.load_model.cache_clear()

    monkeypatch.setattr(config, "search",
                        lambda: {"abstention": {"mode": "enforce", "provisional_threshold": 0.0}})

    # provisional_threshold=0.0 means score>=threshold is ALWAYS true for any
    # non-negative score -- if the fallback path were allowed to act, this
    # would_block would be True. It must stay False because the stratum is
    # uncertified.
    decision = abstention.evaluate(
        ats="greenhouse", fields=[{"required": True, "type": "text"}] * 5,
        filled={f"f{i}": "x" for i in range(5)}, answers={"Why?": "reason"},
        missing=[], page=None, resume_path=None,
    )
    assert decision.mode == "enforce"
    assert decision.score is not None
    assert decision.would_block is False
    assert "uncertified" in decision.note.lower()


def test_json_round_trip_preserves_uncertified_state():
    epsilon = 0.1
    n_min = conformal.N_min(epsilon)
    rows = _rows(n_bad=n_min - 1, n_accepted=5)
    model = conformal.calibrate(rows, epsilon=epsilon, created_at=42.0)
    restored = conformal.ConformalModel.from_json(model.to_json())

    stratum = restored.strata["ats:greenhouse"]
    assert stratum.certified is False
    assert stratum.tau is None
    # Sanity: to_json is real JSON, not some opaque repr.
    parsed = json.loads(model.to_json())
    assert parsed["strata"]["ats:greenhouse"]["certified"] is False
