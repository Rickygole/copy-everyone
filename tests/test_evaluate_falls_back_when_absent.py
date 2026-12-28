"""evaluate() with NO calibrated model on disk (the out-of-the-box state,
before anyone has ever run `careerops calibrate-abstention`): falls back
cleanly to the uncalibrated score_features()+threshold comparison, never
raises, and (Option A) never sets would_block=True from that fallback even
in enforce mode.
"""

from __future__ import annotations

from careerops import config, paths
from careerops.apply import abstention, conformal


def test_no_model_file_falls_back_and_never_raises():
    assert not paths.MODEL_PATH.exists()
    conformal.load_model.cache_clear()

    decision = abstention.evaluate(
        ats="greenhouse",
        fields=[{"required": True, "type": "text"}] * 2,
        filled={"a": "1", "b": "2"},
        answers={"Why do you want to work here?": "reason"},
        missing=[], page=None, resume_path=None,
    )
    assert decision.score is not None
    assert isinstance(decision.would_block, bool)
    assert "uncertified/fallback" in decision.note.lower()


def test_no_model_file_shape_stable_and_deterministic_block_still_fires():
    fields = [{"required": True, "type": "text"}]
    decision = abstention.evaluate(
        ats="greenhouse", fields=fields, filled={}, answers={},
        missing=["Name"], page=None, resume_path=None,
    )
    assert decision.score is not None
    reason = abstention.deterministic_block(decision.features)
    assert reason is not None
    assert "required" in reason.lower()


def test_corrupt_model_file_falls_back_never_raises(monkeypatch):
    paths.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    paths.MODEL_PATH.write_text("{not valid json", encoding="utf-8")
    conformal.load_model.cache_clear()

    assert conformal.load_model() is None

    decision = abstention.evaluate(
        ats="greenhouse",
        fields=[{"required": True, "type": "text"}],
        filled={"a": "1"}, answers={}, missing=[], page=None, resume_path=None,
    )
    assert decision.score is not None
    assert "uncertified/fallback" in decision.note.lower()


def test_enforce_mode_with_no_model_never_blocks_from_naive_fallback(monkeypatch):
    # provisional_threshold=0.0 -> the naive score>=threshold comparison
    # would ALWAYS be true for a nonzero score. would_block must still stay
    # False -- Option A: the fallback path never drives an enforce block.
    monkeypatch.setattr(
        config, "search",
        lambda: {"abstention": {"mode": "enforce", "provisional_threshold": 0.0}},
    )
    assert not paths.MODEL_PATH.exists()

    decision = abstention.evaluate(
        ats="greenhouse",
        fields=[{"required": True, "type": "text"}] * 2,
        filled={"a": "1", "b": "2"},
        answers={"Why do you want to work here?": ""},
        missing=[], page=None, resume_path=None,
    )
    assert decision.mode == "enforce"
    assert decision.score is not None and decision.score > 0.0
    assert decision.would_block is False
    assert "naive_would_block=True" in decision.note
