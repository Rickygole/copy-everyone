"""Tests for ATS normalization (offline, using sample payloads)."""

from careerops.sources import ashby, base, greenhouse, lever, recruitee, smartrecruiters, workable


def test_html_to_text_unescapes_then_strips():
    # Greenhouse entity-encodes the HTML blob.
    raw = "&lt;div&gt;&lt;p&gt;Hello &amp;amp; welcome&lt;/p&gt;&lt;li&gt;point&lt;/li&gt;&lt;/div&gt;"
    out = base.html_to_text(raw)
    assert "<" not in out and ">" not in out
    assert "Hello" in out and "welcome" in out and "point" in out


def test_is_remote():
    assert base.is_remote("Remote - US")
    assert base.is_remote("New York", "Remote friendly")
    assert not base.is_remote("San Francisco, CA")


def test_greenhouse_normalize():
    j = {
        "id": 123, "title": "Research Engineer",
        "location": {"name": "Remote"},
        "departments": [{"name": "Research"}],
        "content": "&lt;p&gt;Work on LLMs&lt;/p&gt;",
        "absolute_url": "https://boards.greenhouse.io/x/jobs/123",
    }
    n = greenhouse._normalize(j, "acme", "Acme")
    assert n["source"] == "greenhouse"
    assert n["company"] == "Acme" and n["title"] == "Research Engineer"
    assert n["remote"] is True
    assert "<" not in n["description"] and "LLMs" in n["description"]
    assert n["external_id"] == "123"


def test_lever_normalize():
    j = {
        "id": "abc", "text": "ML Engineer",
        "categories": {"location": "Remote (US)", "team": "ML"},
        "descriptionPlain": "Build models",
        "hostedUrl": "https://jobs.lever.co/acme/abc",
        "applyUrl": "https://jobs.lever.co/acme/abc/apply",
    }
    n = lever._normalize(j, "acme", "Acme")
    assert n["source"] == "lever" and n["title"] == "ML Engineer"
    assert n["remote"] is True and n["department"] == "ML"
    assert n["apply_url"].endswith("/apply")


def test_ashby_normalize():
    j = {
        "id": "u1", "title": "Applied Scientist",
        "location": "San Francisco", "isRemote": True,
        "department": "Research",
        "descriptionHtml": "<p>Do research</p>",
        "jobUrl": "https://jobs.ashbyhq.com/acme/u1",
    }
    n = ashby._normalize(j, "acme", "Acme")
    assert n["source"] == "ashby" and n["title"] == "Applied Scientist"
    assert n["remote"] is True
    assert "<" not in n["description"] and "research" in n["description"].lower()


# --------------------------------------------------------------------------- #
# Workable / SmartRecruiters / Recruitee -- sourcing/discovery only (their
# apply forms are not driver-hardened; see orchestrate.AUTO_APPLY_ATS).
# --------------------------------------------------------------------------- #

def test_workable_normalize():
    j = {
        "title": "Research Engineer", "shortcode": "97904BAC90",
        "city": "New York", "state": "New York", "country": "United States",
        "telecommuting": True, "department": "Research",
        "description": "&lt;p&gt;Work on LLMs&lt;/p&gt;",
        "url": "https://apply.workable.com/j/97904BAC90",
        "application_url": "https://apply.workable.com/acme/j/97904BAC90/apply",
        "locations": [{"city": "New York", "country": "United States"}],
    }
    n = workable._normalize(j, "acme", "Acme")
    assert n["source"] == "workable"
    assert n["company"] == "Acme" and n["title"] == "Research Engineer"
    assert n["remote"] is True
    assert "<" not in n["description"] and "LLMs" in n["description"]
    assert n["apply_url"] == "https://apply.workable.com/acme/j/97904BAC90/apply"
    assert n["external_id"] == "97904BAC90"


def test_workable_fetch_skips_malformed_and_applies_limit(monkeypatch):
    data = {"jobs": [
        {"title": "A", "shortcode": "1"},
        "not-a-dict",
        {"title": "B", "shortcode": "2"},
        {"title": "C", "shortcode": "3"},
    ]}
    monkeypatch.setattr(workable, "get_json", lambda *a, **k: data)
    out = workable.fetch("acme", "Acme", limit=2)
    assert len(out) == 2
    assert [j["title"] for j in out] == ["A", "B"]


def test_smartrecruiters_normalize():
    p = {
        "id": "3743990014261126", "name": "Applied Scientist",
        "location": {"city": "Livermore", "region": "CA", "country": "us",
                     "remote": False, "fullLocation": "Livermore, CA, United States"},
        "department": {"label": "Research"},
        "releasedDate": "2026-07-24T00:35:34.150Z",
    }
    n = smartrecruiters._normalize(p, "acme", "Acme", fetch_detail=False)
    assert n["source"] == "smartrecruiters"
    assert n["company"] == "Acme" and n["title"] == "Applied Scientist"
    assert n["remote"] is False
    assert n["location"] == "Livermore, CA, United States"
    assert n["apply_url"] == "https://jobs.smartrecruiters.com/acme/3743990014261126"
    assert n["external_id"] == "3743990014261126"
    assert n["description"] == ""  # no detail fetch requested


def test_smartrecruiters_normalize_with_detail_fetch(monkeypatch):
    p = {"id": "42", "name": "ML Engineer", "location": {"remote": True}}
    detail = {"jobAd": {"sections": {
        "jobDescription": {"title": "Job Description", "text": "&lt;p&gt;Build models&lt;/p&gt;"},
    }}}
    monkeypatch.setattr(smartrecruiters, "get_json", lambda *a, **k: detail)
    n = smartrecruiters._normalize(p, "acme", "Acme", fetch_detail=True)
    assert n["remote"] is True
    assert "<" not in n["description"] and "Build models" in n["description"]


def test_smartrecruiters_fetch_skips_malformed_and_applies_limit(monkeypatch):
    data = {"content": [
        {"id": "1", "name": "A"}, "not-a-dict", {"id": "2", "name": "B"}, {"id": "3", "name": "C"},
    ], "totalFound": 4}
    monkeypatch.setattr(smartrecruiters, "get_json", lambda *a, **k: data)
    out = smartrecruiters.fetch("acme", "Acme", limit=2)
    assert len(out) == 2
    assert [j["title"] for j in out] == ["A", "B"]


def test_recruitee_normalize():
    o = {
        "id": 78, "title": "Data Scientist",
        "location": "London, United Kingdom", "remote": True,
        "department": "Engineering",
        "description": "<p>Build data pipelines</p>",
        "careers_url": "https://acme.recruitee.com/o/data-scientist",
        "careers_apply_url": "https://acme.recruitee.com/o/data-scientist/c/new",
    }
    n = recruitee._normalize(o, "acme", "Acme")
    assert n["source"] == "recruitee"
    assert n["company"] == "Acme" and n["title"] == "Data Scientist"
    assert n["remote"] is True
    assert "<" not in n["description"] and "pipelines" in n["description"]
    assert n["apply_url"].endswith("/c/new")
    assert n["external_id"] == "78"


def test_recruitee_fetch_skips_malformed_and_applies_limit(monkeypatch):
    data = {"offers": [
        {"id": 1, "title": "A"}, "not-a-dict", {"id": 2, "title": "B"}, {"id": 3, "title": "C"},
    ]}
    monkeypatch.setattr(recruitee, "get_json", lambda *a, **k: data)
    out = recruitee.fetch("acme", "Acme", limit=2)
    assert len(out) == 2
    assert [j["title"] for j in out] == ["A", "B"]
