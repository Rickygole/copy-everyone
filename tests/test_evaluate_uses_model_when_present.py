"""evaluate() prefers the REAL calibrated conformal model over the
uncalibrated score_features()+threshold comparison when a CERTIFIED stratum
covers the ats being evaluated.
"""

from __future__ import annotations

import pytest

from careerops import paths
from careerops.apply import abstention, conformal


def _write_model(model: conformal.ConformalModel) -> None:
    paths.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    paths.MODEL_PATH.write_text(model.to_json(), encoding="utf-8")
    conformal.load_model.cache_clear()


def _certified_model(epsilon: float = 0.2) -> conformal.ConformalModel:
    n_min = conformal.N_min(epsilon)
    rows = []
    for i in range(n_min + 10):
        rows.append({
            "features": {
                "n_required": 3, "missing_required_count": 0, "n_fields_filled": 3,
                "n_answers": 2, "n_answers_deterministic": 0, "n_answers_llm": 2,
                "frac_llm_answers": 1.0, "n_answers_empty": 1,
                "n_no_answer_demographic": 0, "resume_uploaded": True,
                "resume_required": False, "n_validation_errors_pre": 0,
            },
            "label": "bad_fill", "ats": "greenhouse",
        })
    return conformal.calibrate(rows, epsilon=epsilon, created_at=0.0)


def test_evaluate_shadow_mode_reports_conformal_note_when_certified():
    model = _certified_model()
    assert model.strata["ats:greenhouse"].certified is True
    _write_model(model)

    decision = abstention.evaluate(
        ats="greenhouse",
        fields=[{"required": True, "type": "text"}] * 3,
        filled={"a": "1", "b": "2", "c": "3"},
        answers={"Why do you want to work here?": "reason"},
        missing=[], page=None, resume_path=None,
    )
    assert decision.score is not None
    assert decision.mode == "shadow"
    assert "conformal" in decision.note.lower()
    assert "uncertified" not in decision.note.lower()


def test_evaluate_never_raises_with_a_real_model_present():
    model = _certified_model()
    _write_model(model)

    # Malformed input that would normally raise inside extract_features.
    decision = abstention.evaluate(
        ats="greenhouse", fields=["not-a-dict"], filled={}, answers={},
        missing=[], page=None, resume_path=None,
    )
    assert decision.score is None
    assert decision.would_block is False
    assert "abstain-error" in decision.note


def test_evaluate_deterministic_block_still_fires_with_model_present():
    model = _certified_model()
    _write_model(model)

    fields = [{"required": True, "type": "text"}]
    decision = abstention.evaluate(
        ats="greenhouse", fields=fields, filled={}, answers={},
        missing=["Name"], page=None, resume_path=None,
    )
    # evaluate() itself doesn't call deterministic_block (the driver does,
    # separately) -- but the SAME features it returns must still trip it.
    reason = abstention.deterministic_block(decision.features)
    assert reason is not None
    assert "required" in reason.lower()


def test_evaluate_enforce_mode_blocks_on_certified_high_risk_stratum(monkeypatch):
    from careerops import config

    # epsilon=0.9 with all calibration bad_fill rows sharing the SAME
    # features (score_features == 0.6, see below) -> tau == 0.6 exactly, so
    # a test fill with the identical risk profile lands exactly AT tau and
    # must be flagged deterministically (no hedging on float fuzz).
    model = _certified_model(epsilon=0.9)
    stratum = model.strata["ats:greenhouse"]
    assert stratum.certified is True
    assert stratum.tau == pytest.approx(0.6)
    _write_model(model)

    monkeypatch.setattr(config, "search", lambda: {"abstention": {"mode": "enforce"}})

    # Same risk profile as the calibration rows: fully LLM-answered (2/2),
    # one empty screener answer, resume not required -> score_features==0.6.
    decision = abstention.evaluate(
        ats="greenhouse",
        fields=[{"required": True, "type": "text"}] * 3,
        filled={"a": "1", "b": "2", "c": "3"},
        answers={"Why do you want to work here?": "", "Tell us about yourself": "x"},
        missing=[], page=None, resume_path=None,
    )
    assert decision.mode == "enforce"
    assert "conformal" in decision.note.lower()
    assert decision.score == pytest.approx(0.6)
    assert decision.would_block is True
