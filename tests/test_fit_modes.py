from datetime import datetime
from zoneinfo import ZoneInfo

from careerops import fit

ET = ZoneInfo("America/New_York")
CFG = {"fit": {"min_score": 85, "min_score_if_years_over": 90, "min_fully_met_share": 0.8,
               "chrome_min_fit": 80, "night": {"start": "23:50", "end": "09:00"},
               "day": {"min_score": 65, "min_score_if_years_over": 70,
                       "top_candidate_rules": False, "chrome_min_fit": 65}}}


def _patch(monkeypatch):
    monkeypatch.setattr(fit.config, "search", lambda: CFG)


def test_mode_by_eastern_time(monkeypatch):
    _patch(monkeypatch)
    at = lambda h, m: fit.mode(datetime(2026, 12, 18, h, m, tzinfo=ET))  # noqa: E731
    assert at(23, 50) == "night" and at(2, 0) == "night" and at(8, 59) == "night"
    assert at(9, 0) == "day" and at(14, 0) == "day" and at(23, 49) == "day"


FIT = {"fit_score": 72, "hard_gates": {}, "years_asked": 2, "top_candidate": False,
       "requirements": [{"req": "Kubernetes", "met": "no"}, {"req": "Python", "met": "yes"}]}


def test_day_applies_broadly_night_only_top(monkeypatch):
    _patch(monkeypatch)
    assert fit.decide(FIT, at="day")[0] == "fit_scored"
    assert fit.decide(FIT, at="night")[0] == "low_fit"
    assert fit.decide({**FIT, "fit_score": 60}, at="day")[0] == "low_fit"


def test_hard_gates_hold_in_day_mode(monkeypatch):
    _patch(monkeypatch)
    gated = {**FIT, "fit_score": 95, "hard_gates": {"citizenship": True}}
    assert fit.decide(gated, at="day")[0] == "flagged"


def test_fit_cfg_day_overrides(monkeypatch):
    _patch(monkeypatch)
    assert fit.fit_cfg("day")["chrome_min_fit"] == 65
    assert fit.fit_cfg("night")["chrome_min_fit"] == 80
