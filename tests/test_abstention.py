"""Tests for the pre-submit abstention gate (Phase 1: shadow mode).

Covers the pure feature/score functions directly (no browser), plus the
best-effort guarantee (never raises). Shadow-invariance + no-marker-on-enforce
are exercised in tests/test_apply_driver.py against the real driver, since
those require the full drive_form path.
"""

import logging

import pytest

from careerops import config
from careerops.apply import abstention


def _fields(*, n_required=0, resume_required=False):
    fields = [{"required": True, "type": "text"} for _ in range(n_required)]
    if resume_required:
        fields.append({"required": True, "type": "file"})
    return fields


# --------------------------------------------------------------------------- #
# extract_features
# --------------------------------------------------------------------------- #

def test_extract_features_provenance_deterministic_vs_llm():
    fields = _fields(n_required=2)
    answers = {
        "First Name": "Jane",                      # deterministic (map_label_to_value)
        "Why do you want to work here?": "I ...",    # LLM (no deterministic mapping)
    }
    feats = abstention.extract_features(
        ats="greenhouse", fields=fields, filled={"first_name": "Jane"},
        answers=answers, missing=[], validation_errors=[], resume_path=None,
    )
    assert feats["n_answers"] == 2
    assert feats["n_answers_deterministic"] == 1
    assert feats["n_answers_llm"] == 1
    assert feats["frac_llm_answers"] == 0.5


def test_extract_features_reserved_resume_key_excluded_from_counts():
    fields = _fields(resume_required=True)
    filled = {"first_name": "Jane", "_resume": "/tmp/resume.pdf"}
    feats = abstention.extract_features(
        ats="greenhouse", fields=fields, filled=filled, answers={},
        missing=[], validation_errors=[], resume_path="/tmp/resume.pdf",
    )
    # "_resume" is reserved bookkeeping, not a user field -> excluded from the count.
    assert feats["n_fields_filled"] == 1
    # ...but IS consulted for the resume_uploaded flag.
    assert feats["resume_uploaded"] is True
    assert feats["resume_required"] is True


def test_extract_features_counts_required_missing_and_validation_errors():
    fields = _fields(n_required=3)
    feats = abstention.extract_features(
        ats="lever", fields=fields, filled={}, answers={},
        missing=["Cover Letter"], validation_errors=["This field is required"],
        resume_path=None,
    )
    assert feats["n_required"] == 3
    assert feats["missing_required_count"] == 1
    assert feats["n_validation_errors_pre"] == 1


def test_extract_features_no_answer_demographic_and_empty():
    answers = {
        "What is your sexual orientation?": "",              # no-answer demographic, blank
        "Gender identity": "Male",                            # normal, answered
        "Referral code": "",                                  # generic empty answer
    }
    feats = abstention.extract_features(
        ats="greenhouse", fields=[], filled={}, answers=answers,
        missing=[], validation_errors=[], resume_path=None,
    )
    assert feats["n_no_answer_demographic"] == 1
    assert feats["n_answers_empty"] == 2


# --------------------------------------------------------------------------- #
# score_features
# --------------------------------------------------------------------------- #

def test_score_features_bounds():
    worst = {
        "frac_llm_answers": 1.0, "n_answers_empty": 5, "n_validation_errors_pre": 2,
        "resume_required": True, "resume_uploaded": False,
        "missing_required_count": 3, "n_no_answer_demographic": 2,
    }
    best = {
        "frac_llm_answers": 0.0, "n_answers_empty": 0, "n_validation_errors_pre": 0,
        "resume_required": True, "resume_uploaded": True,
        "missing_required_count": 0, "n_no_answer_demographic": 0,
    }
    assert 0.0 <= abstention.score_features(worst) <= 1.0
    assert 0.0 <= abstention.score_features(best) <= 1.0
    assert abstention.score_features(best) == 0.0


def test_score_features_monotone_in_llm_fraction():
    base = {
        "frac_llm_answers": 0.0, "n_answers_empty": 0, "n_validation_errors_pre": 0,
        "resume_required": False, "resume_uploaded": False,
        "missing_required_count": 0, "n_no_answer_demographic": 0,
    }
    more_llm = dict(base, frac_llm_answers=0.8)
    assert abstention.score_features(more_llm) > abstention.score_features(base)


def test_score_features_monotone_in_empty_and_validation_errors():
    base = {
        "frac_llm_answers": 0.0, "n_answers_empty": 0, "n_validation_errors_pre": 0,
        "resume_required": False, "resume_uploaded": False,
        "missing_required_count": 0, "n_no_answer_demographic": 0,
    }
    with_empty = dict(base, n_answers_empty=1)
    with_val_errors = dict(base, n_validation_errors_pre=1)
    assert abstention.score_features(with_empty) > abstention.score_features(base)
    assert abstention.score_features(with_val_errors) > abstention.score_features(base)


# --------------------------------------------------------------------------- #
# evaluate(): best-effort -- must NEVER raise.
# --------------------------------------------------------------------------- #

class _BoomPage:
    def content(self):
        raise RuntimeError("page crashed")


def test_evaluate_never_raises_on_page_error():
    decision = abstention.evaluate(
        ats="greenhouse", fields=[], filled={}, answers={}, missing=[],
        page=_BoomPage(), resume_path=None,
    )
    # A page.content() error only affects the validation_errors probe (which
    # is wrapped in its own try/except); it must NOT abort the whole
    # evaluation -- a real score is still produced.
    assert decision.score is not None
    assert isinstance(decision.would_block, bool)
    assert isinstance(decision.mode, str)


def test_evaluate_best_effort_on_totally_malformed_input():
    # Fields that are not dicts at all -- extract_features would normally
    # raise AttributeError on `.get`; evaluate() must swallow it.
    decision = abstention.evaluate(
        ats="greenhouse", fields=["not-a-dict"], filled={}, answers={},
        missing=[], page=None, resume_path=None,
    )
    assert decision.score is None
    assert decision.would_block is False
    assert "abstain-error" in decision.note


# --------------------------------------------------------------------------- #
# deterministic_block(): the DETERMINISTIC hard-correctness gate (Fix A --
# separate from, and always-on regardless of, the soft score above).
# --------------------------------------------------------------------------- #

def _clean_features(**overrides):
    base = {
        "missing_required_count": 0,
        "n_validation_errors_pre": 0,
        "resume_required": True,
        "resume_uploaded": True,
    }
    base.update(overrides)
    return base


def test_deterministic_block_clean_fill_passes():
    """CRUCIAL INVARIANT: a complete, correct fill (all required filled,
    resume uploaded, no validation errors) must never be blocked."""
    assert abstention.deterministic_block(_clean_features()) is None


def test_deterministic_block_fires_on_missing_required():
    reason = abstention.deterministic_block(_clean_features(missing_required_count=2))
    assert reason is not None
    assert "2" in reason and "required" in reason.lower()


def test_deterministic_block_fires_on_validation_error_pre_submit():
    reason = abstention.deterministic_block(_clean_features(n_validation_errors_pre=1))
    assert reason is not None
    assert "validation error" in reason.lower()


def test_deterministic_block_fires_on_resume_required_not_uploaded():
    reason = abstention.deterministic_block(
        _clean_features(resume_required=True, resume_uploaded=False))
    assert reason is not None
    assert "résumé" in reason.lower() or "resume" in reason.lower()


def test_deterministic_block_resume_not_required_never_fires_on_upload_flag():
    # A form with no résumé field at all must never be penalized for
    # resume_uploaded=False.
    reason = abstention.deterministic_block(
        _clean_features(resume_required=False, resume_uploaded=False))
    assert reason is None


def test_deterministic_block_missing_features_no_op():
    # evaluate() itself failed (features == {}): the gate must have nothing
    # to check and simply no-op, matching evaluate()'s never-block-on-
    # internal-failure contract -- never crash on a partial/empty dict.
    assert abstention.deterministic_block({}) is None


# --------------------------------------------------------------------------- #
# config.abstention_mode() / config.enforce_hard_gate() (Fix E / Fix A knob).
# --------------------------------------------------------------------------- #

def test_abstention_mode_invalid_value_warns_and_defaults_to_shadow(monkeypatch, caplog):
    monkeypatch.delenv("CAREEROPS_ABSTENTION_MODE", raising=False)
    monkeypatch.setattr(config, "search", lambda: {"abstention": {"mode": "enforcing"}})
    with caplog.at_level(logging.WARNING):
        mode = config.abstention_mode()
    assert mode == "shadow"
    assert "invalid abstention mode" in caplog.text.lower()


def test_abstention_mode_valid_values_pass_through(monkeypatch):
    monkeypatch.delenv("CAREEROPS_ABSTENTION_MODE", raising=False)
    monkeypatch.setattr(config, "search", lambda: {"abstention": {"mode": "enforce"}})
    assert config.abstention_mode() == "enforce"
    monkeypatch.setattr(config, "search", lambda: {"abstention": {"mode": "SHADOW"}})
    assert config.abstention_mode() == "shadow"


def test_abstention_mode_missing_key_defaults_to_shadow_no_warning(monkeypatch, caplog):
    monkeypatch.delenv("CAREEROPS_ABSTENTION_MODE", raising=False)
    monkeypatch.setattr(config, "search", lambda: {})
    with caplog.at_level(logging.WARNING):
        mode = config.abstention_mode()
    assert mode == "shadow"
    assert "invalid abstention mode" not in caplog.text.lower()


def test_enforce_hard_gate_defaults_true(monkeypatch):
    monkeypatch.setattr(config, "search", lambda: {})
    assert config.enforce_hard_gate() is True


def test_enforce_hard_gate_can_be_disabled(monkeypatch):
    monkeypatch.setattr(
        config, "search", lambda: {"abstention": {"enforce_hard_gate": False}})
    assert config.enforce_hard_gate() is False


@pytest.mark.parametrize("bad", [None, 0, "", "false", "no"])
def test_enforce_hard_gate_falsy_nonbool_stays_on_and_warns(monkeypatch, caplog, bad):
    # A YAML-falsy-but-present value (null/0/""/a string) must NOT silently
    # disable the deterministic gate -- only an explicit boolean False does.
    monkeypatch.setattr(
        config, "search", lambda: {"abstention": {"enforce_hard_gate": bad}})
    with caplog.at_level("WARNING"):
        assert config.enforce_hard_gate() is True
    assert any("enforce_hard_gate" in r.message for r in caplog.records)


def test_abstention_block_not_a_mapping_uses_safe_defaults(monkeypatch, caplog):
    # A malformed `abstention:` scalar must not raise; degrade to safe defaults.
    monkeypatch.setattr(
        config, "search", lambda: {"abstention": "enforce_hard_gate: true"})
    with caplog.at_level("WARNING"):
        assert config.enforce_hard_gate() is True      # safe: gate stays ON
        assert config.abstention_mode() == "shadow"    # safe: never enforces
        assert config.abstention_threshold() == 0.5
    assert any("not a mapping" in r.message for r in caplog.records)
