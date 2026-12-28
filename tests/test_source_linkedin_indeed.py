"""LinkedIn guest-HTML parsing + Indeed RSS parsing / stub honesty.

No live network — parsers run against saved fixtures. These sources are
SOURCING-ONLY; the apply layer never auto-submits them (asserted at the record
level by the presence of a plain public url, not a special apply endpoint).
"""

from pathlib import Path

from careerops.sources import indeed, linkedin

FIX = Path(__file__).parent / "fixtures" / "sources"


def _norm_fields(rec):
    for k in ("source", "company", "title", "location", "remote", "url",
              "apply_url", "description", "external_id", "raw_json"):
        assert k in rec, f"missing {k}"


def test_linkedin_guest_parse():
    html = (FIX / "linkedin_guest.html").read_text()
    recs = linkedin.parse_guest_html(html)
    assert len(recs) == 2
    for r in recs:
        _norm_fields(r)
        assert r["source"] == "linkedin"
    first = recs[0]
    assert first["title"] == "Machine Learning Engineer"
    assert first["company"] == "Opsium"
    assert first["location"] == "Pasadena, CA"
    assert first["url"].startswith("https://www.linkedin.com/jobs/view/")
    assert "?" not in first["url"]  # tracking querystring stripped
    assert first["external_id"] == "li-4405157871"
    # remote detection from location text
    remote_one = recs[1]
    assert remote_one["remote"] is True


def test_linkedin_guest_parse_limit():
    html = (FIX / "linkedin_guest.html").read_text()
    assert len(linkedin.parse_guest_html(html, limit=1)) == 1


def test_linkedin_guest_empty():
    assert linkedin.parse_guest_html("") == []
    assert linkedin.parse_guest_html("<li></li>") == []


def test_linkedin_search_network_failure_graceful(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("429 rate limited")

    monkeypatch.setattr(linkedin, "get_text", boom)
    # no delay in tests
    monkeypatch.setattr(linkedin, "polite_sleep", lambda *_: None)
    assert linkedin.search("ml engineer") == []


def test_linkedin_fetch_dedupes_across_queries(monkeypatch):
    html = (FIX / "linkedin_guest.html").read_text()
    monkeypatch.setattr(linkedin, "get_text", lambda *a, **k: html)
    monkeypatch.setattr(linkedin, "polite_sleep", lambda *_: None)
    recs = linkedin.fetch(queries=["ml engineer", "research engineer"], limit=10)
    urls = [r["url"] for r in recs]
    assert len(urls) == len(set(urls))  # deduped across queries


def test_linkedin_fetch_no_queries_returns_empty():
    assert linkedin.fetch(queries=None) == []


def test_indeed_rss_parser_works():
    xml = (FIX / "indeed.rss").read_text()
    recs = indeed.parse_indeed_rss(xml)
    assert len(recs) == 2
    for r in recs:
        _norm_fields(r)
        assert r["source"] == "indeed"
    ml = recs[0]
    assert ml["company"] == "Cortex AI"
    assert ml["title"] == "Machine Learning Engineer"
    assert ml["location"] == "Remote"
    assert ml["remote"] is True
    ds = recs[1]
    assert ds["company"] == "Northwind"
    assert ds["location"] == "Boston, MA"


def test_indeed_build_rss_url():
    url = indeed.build_rss_url("ml engineer", "United States")
    assert url.startswith("https://www.indeed.com/rss?")
    assert "q=ml+engineer" in url
    assert "l=United+States" in url


def test_indeed_fetch_is_documented_stub():
    # Default live path is a documented stub: [] , never fabricated.
    assert indeed.fetch(queries=["ml engineer"]) == []
    assert indeed.fetch(queries=None) == []
