"""Aggregator parsers (ai-jobs.net RSS, HN who-is-hiring) + stub honesty.

No live network — parsers run against saved fixtures.
"""

import json
from pathlib import Path

from careerops.sources import aggregators

FIX = Path(__file__).parent / "fixtures" / "sources"


def _norm_fields(rec):
    # Every record must carry the common normalized shape.
    for k in ("source", "company", "title", "location", "remote", "url",
              "apply_url", "description", "external_id", "raw_json"):
        assert k in rec, f"missing {k}"


def test_ai_jobs_rss_parse():
    xml = (FIX / "ai_jobs.rss").read_text()
    recs = aggregators.parse_ai_jobs_rss(xml)
    assert len(recs) == 3
    for r in recs:
        _norm_fields(r)
        assert r["source"] == "ai-jobs.net"
    # "Company: Role" split
    acme = next(r for r in recs if "Machine Learning" in r["title"])
    assert acme["company"] == "Acme AI"
    assert acme["title"] == "Senior Machine Learning Engineer"
    assert acme["remote"] is True
    assert "<" not in acme["description"]
    # "Role at Company" split
    beacon = next(r for r in recs if r["company"] == "Beacon Labs")
    assert beacon["title"] == "Research Scientist"
    assert beacon["location"] == "New York"


def test_ai_jobs_rss_limit():
    xml = (FIX / "ai_jobs.rss").read_text()
    assert len(aggregators.parse_ai_jobs_rss(xml, limit=1)) == 1


def test_ai_jobs_rss_bad_xml():
    assert aggregators.parse_ai_jobs_rss("not xml <<<") == []


def test_find_latest_hiring_story_id():
    data = json.loads((FIX / "hn_story_search.json").read_text())
    assert aggregators.find_latest_hiring_story_id(data) == "48747976"


def test_find_latest_hiring_story_none():
    assert aggregators.find_latest_hiring_story_id({"hits": [{"title": "unrelated"}]}) is None


def test_hn_comments_extract_ats_linked_leads():
    data = json.loads((FIX / "hn_comments.json").read_text())
    recs = aggregators.parse_hn_comments(data)
    # only comments carrying an ATS link are kept (3 of 4)
    assert len(recs) == 3
    for r in recs:
        _norm_fields(r)
        assert r["source"] == "hn-hiring"
        assert r["apply_url"].startswith("http")
    gh = next(r for r in recs if "greenhouse" in r["apply_url"])
    assert gh["company"] == "Vector Dynamics"
    assert gh["title"] == "Machine Learning Engineer"
    assert gh["remote"] is True
    lever = next(r for r in recs if "lever" in r["apply_url"])
    assert lever["company"] == "Beacon Labs"


def test_hn_comments_limit():
    data = json.loads((FIX / "hn_comments.json").read_text())
    assert len(aggregators.parse_hn_comments(data, limit=1)) == 1


def test_yc_and_wellfound_are_documented_stubs():
    # Stubs must return [] (never fabricate).
    assert aggregators.yc_work_at_a_startup() == []
    assert aggregators.wellfound() == []


def test_aggregators_registry_complete():
    assert set(aggregators.AGGREGATORS) == {
        "ai_jobs_net", "hn_who_is_hiring", "yc_work_at_a_startup", "wellfound"}


def test_ai_jobs_net_network_failure_graceful(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("no net")

    monkeypatch.setattr(aggregators, "get_text", boom)
    assert aggregators.ai_jobs_net() == []


def test_hn_who_is_hiring_network_failure_graceful(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("no net")

    monkeypatch.setattr(aggregators, "get_json", boom)
    assert aggregators.hn_who_is_hiring() == []
