import sqlite3

from careerops import jd_full
from careerops.sources import lever, recruitee, workable


def _conn():
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    c.execute("CREATE TABLE jobs (id INTEGER PRIMARY KEY, description TEXT, url TEXT)")
    c.execute("INSERT INTO jobs VALUES (1, 'short snippet', 'https://x.test/job')")
    c.commit()
    return c


def test_short_description_replaced_with_full_page(monkeypatch):
    c = _conn()
    monkeypatch.setattr(jd_full, "fetch_page_text", lambda url: "Full posting " * 300)
    row = c.execute("SELECT id, description, url FROM jobs").fetchone()
    assert jd_full.ensure(c, 1, row)
    assert len(c.execute("SELECT description FROM jobs").fetchone()[0]) > 3000


def test_long_description_left_alone(monkeypatch):
    c = _conn()
    c.execute("UPDATE jobs SET description = ?", ("x" * 2000,))
    monkeypatch.setattr(jd_full, "fetch_page_text",
                        lambda url: (_ for _ in ()).throw(AssertionError("no fetch")))
    row = c.execute("SELECT id, description, url FROM jobs").fetchone()
    assert not jd_full.ensure(c, 1, row)


def test_lever_keeps_closing_section():
    j = {"text": "RE", "descriptionPlain": "Intro", "lists": [{"text": "Reqs", "content": "<li>Python</li>"}],
         "additionalPlain": "Salary 150k-200k", "categories": {}, "hostedUrl": "u", "id": "1"}
    d = lever._normalize(j, "tok", "Co")["description"]
    assert "Python" in d and "Salary 150k-200k" in d


def test_workable_and_recruitee_keep_requirements():
    if True:
        d = workable._normalize({"title": "RE", "description": "<p>About</p>",
                                 "requirements": "<p>PhD or MS</p>", "benefits": "<p>401k</p>"},
                                "tok", "Co")["description"]
        assert "PhD or MS" in d and "401k" in d
    if hasattr(recruitee, "_normalize"):
        d = recruitee._normalize({"title": "RE", "description_html": "<p>About</p>",
                                  "requirements_html": "<p>3 years Python</p>"}, "tok", "Co")["description"]
        assert "3 years Python" in d


def test_fetch_page_text_survives_non_http_errors(monkeypatch):
    import httpx

    class Boom:
        def __init__(self, *a, **k):
            raise httpx.InvalidURL("bad url")
    monkeypatch.setattr(jd_full.httpx, "Client", Boom)
    assert jd_full.fetch_page_text("http://exa mple") == ""
