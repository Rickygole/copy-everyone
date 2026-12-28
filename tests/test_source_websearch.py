"""Web-search discovery: token extraction, query building, provider fallback.

No live network — the HTTP provider is exercised via a saved sample response and
a stub provider.
"""

import json
from pathlib import Path

from careerops.sources import websearch

FIX = Path(__file__).parent / "fixtures" / "sources"


def test_extract_ats_tokens_from_urls():
    urls = [
        "https://job-boards.greenhouse.io/foobarai/jobs/456",
        "https://boards.greenhouse.io/quantumminds",
        "https://jobs.lever.co/helixlabs/78-ml-engineer",
        "https://jobs.ashbyhq.com/nimbus/aaa-bbb",
        "https://example.com/blog/not-an-ats",
        "https://job-boards.greenhouse.io/search",  # blocklisted token
    ]
    refs = websearch.extract_ats_tokens(urls)
    pairs = {(r["ats"], r["token"]) for r in refs}
    assert ("greenhouse", "foobarai") in pairs
    assert ("greenhouse", "quantumminds") in pairs
    assert ("lever", "helixlabs") in pairs
    assert ("ashby", "nimbus") in pairs
    # non-ATS + blocklisted are excluded
    assert ("greenhouse", "search") not in pairs
    assert all(r["ats"] in ("greenhouse", "lever", "ashby") for r in refs)


def test_extract_ats_tokens_dedupes():
    urls = [
        "https://job-boards.greenhouse.io/dup/jobs/1",
        "https://job-boards.greenhouse.io/dup/jobs/2",
    ]
    refs = websearch.extract_ats_tokens(urls)
    assert len([r for r in refs if r["token"] == "dup"]) == 1


def test_extract_result_urls_serper_shape():
    data = json.loads((FIX / "serper_response.json").read_text())
    urls = websearch.extract_result_urls(data, "organic", "link")
    assert "https://job-boards.greenhouse.io/foobarai/jobs/456" in urls
    assert "https://example.com/blog/hiring-tips" in urls  # extractor is generic
    assert len(urls) == 6


def test_extract_result_urls_google_cse_shape():
    data = {"items": [{"link": "https://jobs.lever.co/x/1"},
                      {"link": "https://jobs.ashbyhq.com/y/2"}]}
    urls = websearch.extract_result_urls(data, "items", "link")
    assert urls == ["https://jobs.lever.co/x/1", "https://jobs.ashbyhq.com/y/2"]


def test_extract_result_urls_bad_shape():
    assert websearch.extract_result_urls(None) == []
    assert websearch.extract_result_urls({"organic": "nope"}) == []


def test_build_queries_uses_roles_and_hosts():
    cfg = {"role_families": ["Research Engineer", "ML Engineer"],
           "location": {"countries_allowed": ["United States"]}}
    qs = websearch.build_queries(cfg)
    assert any("Research Engineer" in q and "greenhouse.io" in q for q in qs)
    assert any("lever.co" in q for q in qs)
    assert any("ashbyhq.com" in q for q in qs)


def test_get_provider_noop_without_key():
    p = websearch.get_provider(env={})
    assert isinstance(p, websearch.NoopSearchProvider)
    assert p.enabled is False
    assert p.search("anything") == []


def test_get_provider_noop_on_todo_placeholder():
    p = websearch.get_provider(env={"SEARCH_API_KEY": "TODO_set_me"})
    assert isinstance(p, websearch.NoopSearchProvider)


def test_get_provider_http_with_key():
    p = websearch.get_provider(env={"SEARCH_API_KEY": "real-key",
                                    "SEARCH_API_RESULT_PATH": "items"})
    assert isinstance(p, websearch.HttpSearchProvider)
    assert p.enabled is True
    assert p.result_path == "items"


def test_http_provider_search_error_returns_empty(monkeypatch):
    p = websearch.HttpSearchProvider("k")

    def boom(*a, **k):
        raise RuntimeError("network down")

    monkeypatch.setattr(websearch, "post_json", boom)
    assert p.search("q") == []  # graceful, no raise
