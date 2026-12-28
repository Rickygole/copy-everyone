"""Per-purpose daily sub-cap: inbox classification can't starve fit/tailor."""
from __future__ import annotations

import subprocess

import pytest

from careerops import claude_cli, config, db


def _calls(n, purpose):
    db.init_db()
    with db.connect() as c:
        for _ in range(n):
            c.execute("INSERT INTO claude_calls(purpose, ok, seconds) VALUES (?,1,1)", (purpose,))
        c.commit()


@pytest.fixture(autouse=True)
def _no_spawn(monkeypatch):
    def boom(*a, **k):
        raise claude_cli.ClaudeError("spawned")   # reaching here means the gate let it through
    monkeypatch.setattr(subprocess, "run", boom)
    monkeypatch.setattr(claude_cli, "_binary", lambda: "claude")


def test_default_cap_and_override(monkeypatch):
    assert claude_cli.purpose_cap("outcome_classify") == 25 and claude_cli.purpose_cap("fit") is None
    monkeypatch.setattr(config, "search", lambda: {"budget": {"purpose_caps": {"outcome_classify": 3}}})
    assert claude_cli.purpose_cap("outcome_classify") == 3


def test_outcome_classify_blocked_at_its_cap_but_fit_still_runs(monkeypatch):
    monkeypatch.setattr(config, "search", lambda: {"budget": {"claude_calls_per_day": 150,
                                                              "purpose_caps": {"outcome_classify": 2}}})
    _calls(2, "outcome_classify")
    with pytest.raises(claude_cli.BudgetExceeded, match="outcome_classify"):
        claude_cli.run("x", purpose="outcome_classify")
    with pytest.raises(claude_cli.ClaudeError, match="spawned"):    # not budget-blocked
        claude_cli.run("x", purpose="fit")


def test_overall_budget_still_applies(monkeypatch):
    monkeypatch.setattr(config, "search", lambda: {"budget": {"claude_calls_per_day": 2}})
    _calls(2, "fit")
    with pytest.raises(claude_cli.BudgetExceeded):
        claude_cli.run("x", purpose="tailor_job")
