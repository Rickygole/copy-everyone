"""run_sources orchestration: toggles honored, each source isolated on failure.

No live network — all fetchers/db are monkeypatched.
"""

from careerops import config
from careerops.sources import aggregators, linkedin
from careerops import sources as src


def _patch_db(monkeypatch):
    monkeypatch.setattr("careerops.db.maintain", lambda *a, **k: 0)

    def fake_insert(jobs, *a, **k):
        jobs = list(jobs)
        return {"new": len(jobs), "seen": 0, "total": len(jobs)}

    monkeypatch.setattr("careerops.db.insert_jobs", fake_insert)


def test_sources_enabled_defaults(monkeypatch):
    monkeypatch.setattr(config, "search", lambda: {})
    en = config.sources_enabled()
    assert en["greenhouse"] and en["lever"] and en["ashby"]
    assert en["aggregators"] is False
    assert en["linkedin"] is False
    assert en["indeed"] is False
    assert en["websearch"] is False


def test_sources_enabled_override(monkeypatch):
    monkeypatch.setattr(config, "search",
                        lambda: {"sources": {"greenhouse": False, "aggregators": True}})
    en = config.sources_enabled()
    assert en["greenhouse"] is False
    assert en["aggregators"] is True
    assert en["lever"] is True  # untouched default


def test_run_sources_respects_toggles_and_isolates_failures(monkeypatch):
    _patch_db(monkeypatch)
    monkeypatch.setattr(config, "sources_enabled",
                        lambda: {"greenhouse": True, "lever": False, "ashby": True,
                                 "aggregators": True, "linkedin": False,
                                 "indeed": False, "websearch": False})
    monkeypatch.setattr(config, "search", lambda: {"role_families": ["ML Engineer"]})
    monkeypatch.setattr(config, "companies", lambda: [
        {"name": "GHCo", "ats": "greenhouse", "token": "ghco"},
        {"name": "LeverCo", "ats": "lever", "token": "leverco"},   # disabled -> skipped
        {"name": "AshCo", "ats": "ashby", "token": "ashco"},
    ])

    def fake_fetch_company(c, limit=None):
        if c["ats"] == "ashby":
            raise RuntimeError("board down")  # isolated failure
        return [{"source": c["ats"], "company": c["name"], "title": "ML Engineer",
                 "url": f"u-{c['token']}"}]

    monkeypatch.setattr(src, "fetch_company", fake_fetch_company)

    # aggregator: one good, force the registry to a single deterministic fn
    monkeypatch.setattr(aggregators, "AGGREGATORS",
                        {"ai_jobs_net": lambda limit=None: [
                            {"source": "ai-jobs.net", "company": "X", "title": "MLE",
                             "url": "ax"}]})

    msgs = []
    summary = src.run_sources(discover=False, reporter=msgs.append)

    # greenhouse counted, lever skipped (disabled), ashby errored (isolated)
    assert "greenhouse" in summary["per_source"]
    assert "lever" not in summary["per_source"]
    assert summary["errors"] == 1
    assert any("AshCo" in m for m in msgs)
    # aggregator ran
    assert "aggregator:ai_jobs_net" in summary["per_source"]
    assert summary["new"] >= 2


def test_run_sources_linkedin_only_when_enabled(monkeypatch):
    _patch_db(monkeypatch)
    monkeypatch.setattr(config, "sources_enabled",
                        lambda: {"greenhouse": False, "lever": False, "ashby": False,
                                 "aggregators": False, "linkedin": True,
                                 "indeed": False, "websearch": False})
    monkeypatch.setattr(config, "search",
                        lambda: {"role_families": ["ML Engineer"],
                                 "location": {"countries_allowed": ["United States"]}})
    monkeypatch.setattr(config, "companies", lambda: [])

    called = {}

    def fake_li_fetch(queries=None, location="United States", limit=None):
        called["queries"] = queries
        called["location"] = location
        return [{"source": "linkedin", "company": "Y", "title": "MLE", "url": "ly"}]

    monkeypatch.setattr(linkedin, "fetch", fake_li_fetch)

    summary = src.run_sources(discover=False)
    assert "linkedin" in summary["per_source"]
    assert called["location"] == "United States"
    assert called["queries"] == ["ML Engineer"]


def test_run_sources_discovery_failure_isolated(monkeypatch):
    _patch_db(monkeypatch)
    monkeypatch.setattr(config, "sources_enabled",
                        lambda: {"greenhouse": False, "lever": False, "ashby": False,
                                 "aggregators": False, "linkedin": False,
                                 "indeed": False, "websearch": True})
    monkeypatch.setattr(config, "search", lambda: {})
    monkeypatch.setattr(config, "companies", lambda: [])
    monkeypatch.setattr("careerops.discover_companies.run_discovery",
                        lambda **k: (_ for _ in ()).throw(RuntimeError("boom")))

    summary = src.run_sources(discover=True)
    assert summary["errors"] == 1  # discovery blew up but run continued
