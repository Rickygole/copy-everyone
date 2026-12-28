"""Outreach: public sources only, drafts only, never sends."""
from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from careerops import claude_cli, config, db, outreach, pipeline
from careerops.cli import main

MASTER = {"links": {"linkedin": "https://www.linkedin.com/in/jane"},
          "entries": [{"heading": "Research Assistant", "date": "2024",
                       "bullets": ["Built a drug interaction audit pipeline"]}]}

TEAM_HTML = """<html><body><div>Jane Doe</div><div>Research Scientist</div>
<a href="mailto:jane.doe@acme.com">Email</a>
<div>Bob Ray</div><div>Head of Engineering</div></body></html>"""


@pytest.fixture
def conn():
    db.init_db()
    with db.connect() as c:
        yield c


def _job(conn, company="Acme", fit=90, stage="ready"):
    jid, _ = db.upsert_job(conn, {"source": "greenhouse", "company": company,
                                  "title": "ML Research Scientist",
                                  "url": f"https://x/{company}"})
    pipeline.transition(conn, jid, stage, None, fit_score=fit)
    conn.commit()
    return jid


class FakeResp:
    def __init__(self, text, status=200, url="https://acme.com/team"):
        self.text, self.status_code, self.url = text, status, url
        self.headers = {"content-type": "text/html"}


@pytest.fixture
def world(monkeypatch):
    calls = SimpleNamespace(fetched=[], claude=[], prompts=[])

    def fake_search(q, num=8):
        return [
            {"title": "Alan Kay - Staff Researcher - Acme | LinkedIn",
             "snippet": "Example State University alum", "link": "https://www.linkedin.com/in/alan"},
            {"title": "Team", "snippet": "", "link": "https://acme.com/team"},
        ]
    monkeypatch.setattr(outreach, "_search", fake_search)

    def fake_get(url, **kw):
        calls.fetched.append(url)
        if url.endswith("robots.txt"):
            return FakeResp("User-agent: *\nDisallow: /private", url=url)
        return FakeResp(TEAM_HTML, url=url)
    monkeypatch.setattr(outreach, "safe_get", fake_get)

    def fake_run(prompt, **kw):
        calls.prompts.append((prompt, kw))
        return SimpleNamespace(data={"person": "x", "role": "y", "why_them": "z",
                                     "subject": "Question about ML Research Scientist",
                                     "message": "Hi, I saw the ML Research Scientist role — I built a drug interaction audit pipeline. Could we chat for 15 minutes?"})
    monkeypatch.setattr(claude_cli, "run", fake_run)
    monkeypatch.setattr(outreach.fit, "load_master", lambda *a, **k: MASTER)
    monkeypatch.setattr(outreach, "linkedin_url", lambda: "https://www.linkedin.com/in/jane")
    return calls


class FakeIMAP:
    def __init__(self):
        self.appended = []

    def append(self, box, flags, date, raw):
        self.appended.append((box, flags, raw))
        return "OK", [b"[APPENDUID 7 42] (Success)"]

    def logout(self):
        pass


def test_no_smtp_in_module():
    src = inspect.getsource(outreach)
    assert "import smtplib" not in src and "smtplib." not in src
    assert "sendmail" not in src and "send_message" not in src


def test_email_only_verbatim_next_to_name():
    text = outreach.html_to_text(TEAM_HTML)
    assert outreach.email_near_name(text, "Jane Doe") == "jane.doe@acme.com"
    assert outreach.email_near_name(text, "Bob Ray") in ("", "jane.doe@acme.com")
    assert outreach.email_near_name("Carl Poe works here. " + "x" * 400 + " a@b.com", "Carl Poe") == ""
    people = {c.person: c for c in outreach.people_from_page(text, "u", "Acme")}
    assert people["Jane Doe"].email == "jane.doe@acme.com"


def test_no_guessed_email(conn, world):
    jid = _job(conn)
    outreach.outreach_job(conn, jid, fetcher=outreach.Fetcher())
    rows = conn.execute("SELECT person, email FROM outreach").fetchall()
    assert {r["person"] for r in rows} >= {"Alan Kay"}
    for r in rows:
        assert r["email"] in (None, "jane.doe@acme.com")


def test_draft_and_linkedin_copy_and_wrap(conn, world):
    jid = _job(conn)
    imap = FakeIMAP()
    res = outreach.outreach_job(conn, jid, connect=lambda: (imap, None))
    rows = {r["person"]: r for r in conn.execute("SELECT * FROM outreach")}
    jane, alan = rows["Jane Doe"], rows["Alan Kay"]
    assert jane["status"] == "drafted" and jane["draft_id"] == "42"
    assert imap.appended[0][0] == "[Gmail]/Drafts" and imap.appended[0][1] == "\\Draft"
    assert alan["status"] == "linkedin_copy" and alan["email"] is None
    msg = jane["message"]
    assert "—" not in msg and "–" not in msg
    assert msg.endswith("Jane Doe\nhttps://www.linkedin.com/in/jane")
    assert len(msg.split()) <= 120
    for prompt, kw in world.prompts:
        assert claude_cli.DATA_OPEN in prompt and not kw.get("tools")
        assert kw["schema"] is outreach.SCHEMA
    ev = conn.execute("SELECT COUNT(*) FROM events WHERE kind='outreach_drafted'").fetchone()[0]
    assert ev == len(res.created) == len(rows)


def test_never_fetch_linkedin(conn, world):
    outreach.outreach_job(conn, _job(conn), connect=lambda: (FakeIMAP(), None))
    assert world.fetched and not any("linkedin.com" in u for u in world.fetched)
    f = outreach.Fetcher()
    assert f.page_text("https://www.linkedin.com/in/alan") == ""


def test_fetch_cap_and_robots(monkeypatch, world):
    f = outreach.Fetcher(limit=2)
    assert f.page_text("https://acme.com/private/x") == ""     # robots disallow
    assert f.page_text("https://acme.com/team") != ""
    assert f.page_text("https://acme.com/other") == ""          # cap hit
    assert f.used == 2


def test_cap_enforced_and_idempotent(conn, world, monkeypatch):
    monkeypatch.setattr(config, "search", lambda: {"outreach": {"daily_cap": 2}})
    imap = FakeIMAP()
    j1 = _job(conn, "Acme")
    outreach.outreach_job(conn, j1, connect=lambda: (imap, None))
    assert conn.execute("SELECT COUNT(*) FROM outreach").fetchone()[0] == 2
    n = len(world.prompts)
    again = outreach.outreach_job(conn, j1)
    assert again.note == "already has outreach" and len(world.prompts) == n
    j2 = _job(conn, "Beta")
    r2 = outreach.outreach_job(conn, j2)
    assert "daily cap" in r2.note
    assert conn.execute("SELECT COUNT(*) FROM outreach").fetchone()[0] == 2


def test_overlong_message_skipped(conn, world, monkeypatch):
    monkeypatch.setattr(claude_cli, "run", lambda p, **k: SimpleNamespace(
        data={"person": "a", "role": "b", "why_them": "c", "subject": "s",
              "message": "word " * 200}))
    res = outreach.outreach_job(conn, _job(conn))
    assert not res.created


def test_auto_selection(conn):
    a = _job(conn, "A", 90, "submitted")
    _job(conn, "B", 80, "submitted")
    _job(conn, "C", 95, "found")
    _job(conn, "F", 92, "ready")          # not yet applied: never in auto mode
    d = _job(conn, "D", 88, "submitted")
    e = _job(conn, "E", 99, "submitted")
    conn.execute("INSERT INTO outreach(job_id) VALUES (?)", (e,))
    conn.commit()
    assert outreach.auto_job_ids(conn) == [a, d]
    assert len(outreach.auto_job_ids(conn, limit=1)) == 1


def test_no_search_key_graceful(conn, monkeypatch):
    monkeypatch.delenv("SEARCH_API_KEY", raising=False)
    res = outreach.outreach_job(conn, _job(conn))
    assert not res.created and "no public people" in res.note


def test_cli(conn, world):
    r = CliRunner().invoke(main, ["outreach"])
    assert r.exit_code != 0
    jid = _job(conn, stage="submitted")
    r = CliRunner().invoke(main, ["outreach", "--auto", "--limit", "1"])
    assert r.exit_code == 0, r.output
    assert f"job {jid}" in r.output


def test_guess_team_pages_uses_posting_links_and_token():
    from careerops import outreach
    urls = outreach.guess_team_pages(
        "Gauntlet", "gauntlet",
        "Learn more at https://www.gauntlet.xyz/careers or https://jobs.lever.co/gauntlet")
    assert urls[0].startswith("https://www.gauntlet.xyz/")
    assert not any("lever.co" in u for u in urls)
    assert "https://www.gauntlet.com/team" in urls


def test_httpx_get_is_blocked_by_default():
    import httpx
    with pytest.raises(httpx.ConnectError):
        httpx.get("https://www.acme.com/team")
