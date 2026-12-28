import json

from click.testing import CliRunner

from careerops import db
from careerops.cli import main


def test_add_urls_dry_run_finds_boards(monkeypatch):
    from careerops import config
    monkeypatch.setattr(config, "companies", lambda: [{"ats": "lever", "token": "known"}])
    r = CliRunner().invoke(main, ["add-urls", "--dry-run",
                                  "https://jobs.lever.co/known/123",
                                  "https://jobs.ashbyhq.com/newco/abc",
                                  "https://www.google.com/search?q=x"])
    assert r.exit_code == 0, r.output
    out = json.loads(r.output)
    assert out["new"] == ["ashby:newco"] and out["added"] == 0


def test_log_nav_records_event():
    db.init_db()
    with db.connect() as c:
        jid, _ = db.upsert_job(c, {"source": "lever", "company": "NavCo", "title": "ML",
                                   "url": "https://jobs.lever.co/navco/1"})
    r = CliRunner().invoke(main, ["log-nav", str(jid), "https://jobs.lever.co/navco/1/apply"])
    assert r.exit_code == 0
    with db.connect() as c:
        row = c.execute("SELECT detail FROM events WHERE job_id=? AND kind='nav'", (jid,)).fetchone()
    assert row["detail"].endswith("/apply")
    assert CliRunner().invoke(main, ["log-nav", str(jid), "javascript:alert(1)"]).exit_code != 0


def test_add_from_lists_reads_public_lists(monkeypatch):
    import httpx

    from careerops import config
    monkeypatch.setattr(config, "search", lambda: {"job_lists": ["https://raw.example/list.md"]})
    monkeypatch.setattr(config, "companies", lambda: [{"ats": "ashby", "token": "known"}])
    page = ('<a href="https://jobs.ashbyhq.com/known/1">x</a> '
            '<a href="https://jobs.ashbyhq.com/tinyai/abc">y</a> '
            '<a href="https://jobs.lever.co/smallco/9">z</a>')
    monkeypatch.setattr(httpx, "get", lambda u, **k: httpx.Response(
        200, text=page, request=httpx.Request("GET", u)))
    r = CliRunner().invoke(main, ["add-from-lists", "--dry-run"])
    assert r.exit_code == 0, r.output
    out = json.loads(r.output)
    assert out["boards_found"] == 3 and out["new"] == 2 and out["added"] == 0


def test_merge_matches_file_indent_and_never_nests(tmp_path, monkeypatch):
    import yaml

    from careerops import config, discover_companies
    p = tmp_path / "companies.yaml"
    p.write_text("companies:\n- name: Segment\n  ats: greenhouse\n  token: segment\n"
                 "  tags:\n  - expand2\n")
    monkeypatch.setattr(config, "companies", lambda: yaml.safe_load(p.read_text())["companies"])
    config.companies.cache_clear = lambda: None
    n = discover_companies.merge_into_companies_yaml(
        [{"name": "Tiny AI", "ats": "ashby", "token": "tinyai", "tags": ["discovered"]},
         {"name": "84.51", "ats": "lever", "token": "8451", "tags": []}], path=p)
    loaded = yaml.safe_load(p.read_text())["companies"]
    assert n == 2 and [c["name"] for c in loaded] == ["Segment", "Tiny AI", "84.51"]
    assert loaded[0]["tags"] == ["expand2"]
