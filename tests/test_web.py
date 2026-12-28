"""Local website: security gates, profile writes, STOP, and page rendering.

conftest's autouse fixture already points paths.DB_PATH / RESUMES_DIR /
LOGS_DIR / KILL_SWITCH at a per-test tmp dir; profile.yaml is redirected
here too so no test can touch the real one.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner
from starlette.testclient import TestClient

from careerops import config, db, paths
from careerops.web import profile_store
from careerops.web.app import create_app

PORT = 8787
BASE = f"http://127.0.0.1:{PORT}"
ORIGIN = {"Origin": BASE}

PROFILE = """\
# my profile -- comments must survive
identity:
  name: "Test Person"   # inline comment

work_authorization:
  authorized_us: true
  requires_sponsorship: false
  sponsorship_statement: "No, I do not now or in the future require sponsorship."

screener:
  # how I find roles
  how_heard: "Company website"
  confirmed_experience_domains:
    - "risk data science"

references: []
"""


@pytest.fixture
def profile(tmp_path, monkeypatch) -> Path:
    p = tmp_path / "config" / "profile.yaml"
    p.parent.mkdir()
    p.write_text(PROFILE)
    monkeypatch.setattr(paths, "PROFILE_YAML", p)
    config.clear_cache()
    yield p
    config.clear_cache()


@pytest.fixture
def client(profile) -> TestClient:
    return TestClient(create_app(PORT), base_url=BASE, follow_redirects=False)


def token(c: TestClient, page: str = "/controls") -> str:
    r = c.get(page)
    assert r.status_code == 200
    m = re.search(r'name="csrf_token" value="([^"]+)"', r.text)
    assert m, "page has no CSRF field"
    return m.group(1)


# ---------------------------------------------------------------- seeding
def _job(conn, jid, company, title, source="greenhouse", desc="", url="https://boards.example.com/j"):
    now = time.time()
    conn.execute(
        "INSERT INTO jobs(id, dedup_hash, source, company, title, url, apply_url, description, "
        "first_seen, last_seen) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (jid, f"h{jid}", source, company, title, url, url, desc, now - 3600, now))


def _pipe(conn, jid, stage, **cols):
    cols = {"stage": stage, "company_norm": None, **cols}
    keys = ", ".join(["job_id", *cols])
    conn.execute(f"INSERT INTO pipeline({keys}) VALUES ({', '.join('?' * (len(cols) + 1))})",
                 (jid, *cols.values()))


FIT = {"fit_score": 88, "startup": True, "summary": "Strong RL + eval match.",
       "hard_gates": {"clearance": False, "citizenship": False, "degree_conferred_required": False,
                      "phd_required": False, "ai_ban": False},
       "requirements": [{"req": "PyTorch", "met": "yes", "evidence_entry": "BIO-DQNA",
                         "evidence_quote": "trained in PyTorch"},
                        {"req": "Kubernetes", "met": "no"}]}


@pytest.fixture
def seeded(client):
    resumes = paths.RESUMES_DIR / "1"
    resumes.mkdir(parents=True)
    pdf = resumes / "Jane Doe Acme ML Engineer.pdf"
    pdf.write_bytes(b"%PDF-1.4\n%fake\n")
    shots = paths.LOGS_DIR / "screenshots"
    shots.mkdir(parents=True)
    shot = shots / "acme.png"
    shot.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    with db.connect() as conn:
        _job(conn, 1, "Acme AI", "ML Engineer",
             desc="<p>Build <b>models</b>.</p><script>alert('posting')</script><img src=x onerror=alert(1)>")
        _pipe(conn, 1, "awaiting_approval", fit_score=88, fit_json=json.dumps(FIT),
              resume_pdf=str(pdf), screen_score=74,
              tailor_json=json.dumps({"keywords": {"present": ["PyTorch"], "missing": ["Kubernetes"]},
                                      "recruiter_score": 85}))
        _job(conn, 2, "<script>alert('xss')</script> Corp", "Research Scientist",
             url="javascript:alert(1)")
        _pipe(conn, 2, "needs_review", reason="unknown_question: What is your notice period?")
        _job(conn, 3, "Visa Co", "Applied Scientist")
        _pipe(conn, 3, "needs_review",
              reason="unknown_question: Will you now or in the future require visa sponsorship?")
        _job(conn, 4, "Captcha Inc", "Data Scientist", url="https://jobs.captcha.example/apply")
        _pipe(conn, 4, "needs_review", reason="captcha on apply page")
        _job(conn, 5, "Lowfit LLC", "Sales Engineer")
        _pipe(conn, 5, "low_fit", reason="prefilter: non-ML title")
        _job(conn, 6, "Shipped Co", "Machine Learning Engineer", source="lever")
        conn.execute("INSERT INTO applications(job_id, dry_run, status, created_at, answers_json, "
                     "screenshot, verified, verify_note) VALUES (6, 0, 'submitted', ?, ?, ?, 1, 'conf 123')",
                     (time.time() - 86400, json.dumps({"Why us?": "Because <b>evals</b>."}), str(shot)))
        conn.execute("INSERT INTO outcomes(msg_id, job_id, label, subject, sender, received_at) "
                     "VALUES ('m1', 6, 'interview', 'Next steps', 'hr@shipped.example', '2026-12-10 10:00')")
        conn.execute("INSERT INTO events(job_id, kind, detail) VALUES (6, 'navigate', 'https://jobs.lever.co/shipped/1')")
        conn.execute("INSERT INTO claude_calls(purpose, ok, seconds) VALUES ('fit', 1, 3.2)")
        conn.execute("INSERT INTO outreach(job_id, person, role, source_url, message) "
                     "VALUES (6, 'Dana', 'ML Lead', 'javascript:alert(2)', 'Hi Dana <3')")
    return client


# ---------------------------------------------------------------- host / origin
@pytest.mark.parametrize("host", ["evil.example", "evil.example:8787", "127.0.0.1",
                                  "127.0.0.1:9999", "localhost", "0.0.0.0:8787", "[::1]:8787"])
def test_wrong_host_rejected(client, host):
    r = client.get("/", headers={"Host": host})
    assert r.status_code == 400


@pytest.mark.parametrize("host", ["127.0.0.1:8787", "localhost:8787"])
def test_local_hosts_allowed(client, host):
    assert client.get("/", headers={"Host": host}).status_code == 200


@pytest.mark.parametrize("origin", [None, "http://evil.example", "null", "http://127.0.0.1:8787.evil.example",
                                    "https://127.0.0.1:8787", "http://localhost:8787", "http://127.0.0.1"])
def test_cross_origin_post_rejected(client, origin):
    tok = token(client)
    headers = {"Origin": origin} if origin else {}
    r = client.post("/controls/stop", data={"csrf_token": tok}, headers=headers)
    assert r.status_code == 403
    assert not paths.KILL_SWITCH.exists()


def test_origin_must_match_the_host_used(client):
    tok = token(client)
    r = client.post("/controls/stop", data={"csrf_token": tok},
                    headers={"Host": "localhost:8787", "Origin": "http://localhost:8787"})
    assert r.status_code == 303
    assert paths.KILL_SWITCH.exists()


def test_other_methods_rejected(client):
    for method in ("PUT", "DELETE", "PATCH"):
        assert client.request(method, "/controls/stop", headers=ORIGIN).status_code == 405


# ---------------------------------------------------------------- csrf
def _post_routes(client):
    fa = client.app.app
    return [r.path for r in fa.routes if "POST" in getattr(r, "methods", set())]


def test_every_post_route_requires_csrf(seeded):
    routes = _post_routes(seeded)
    assert set(routes) == {"/approvals/{job_id}", "/needs-you/{job_id}/answer", "/controls/stop",
                           "/outreach/{row_id}/{action}"}
    good = token(seeded)
    for path in routes:
        url = path.replace("{job_id}", "1").replace("{row_id}", "1").replace("{action}", "approve")
        form = {"decision": "approve", "answer": "x"}
        # no token
        assert seeded.post(url, data=form, headers=ORIGIN).status_code == 403, url
        # wrong token
        assert seeded.post(url, data={**form, "csrf_token": "A" * 43}, headers=ORIGIN).status_code == 403, url
        # right token but no cookie (a different browser session)
        fresh = TestClient(seeded.app, base_url=BASE, follow_redirects=False)
        assert fresh.post(url, data={**form, "csrf_token": good}, headers=ORIGIN).status_code == 403, url
    assert not paths.KILL_SWITCH.exists()
    with db.connect() as conn:
        assert conn.execute("SELECT stage FROM pipeline WHERE job_id = 1").fetchone()[0] == "awaiting_approval"


def test_csrf_cookie_flags(client):
    r = client.get("/")
    cookie = r.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie and "path=/" in cookie


def test_no_state_changing_get(client):
    fa = client.app.app
    for r in fa.routes:
        methods = getattr(r, "methods", None) or set()
        assert not ({"POST"} & methods and {"GET"} & methods), r.path
    assert client.get("/controls/stop").status_code in (404, 405)
    assert not paths.KILL_SWITCH.exists()


def test_security_headers(client):
    r = client.get("/")
    assert "script-src 'self'" in r.headers["content-security-policy"]
    assert r.headers["x-content-type-options"] == "nosniff"


# ---------------------------------------------------------------- files
@pytest.mark.parametrize("path", [
    "/files/resumes/../career.db",
    "/files/resumes/..%2Fcareer.db",
    "/files/resumes/%2e%2e/%2e%2e/STOP",
    "/files/resumes/%2Fetc%2Fpasswd",
    "/files/resumes/1/..%2F..%2F..%2Fsecret.pdf",
    "/files/screenshots/..%2F..%2Fcareer.db",
    "/files/logs/apply_run.log",
    "/files/resumes/1/notes.txt",
    "/files/resumes/1/link.pdf",
    "/files/resumes/1/missing.pdf",
])
def test_file_route_rejects_traversal(seeded, tmp_path, path):
    (paths.DATA_DIR / "career.db").exists()
    (tmp_path / "secret.pdf").write_bytes(b"%PDF secret")
    (paths.RESUMES_DIR / "1" / "notes.txt").write_text("nope")
    link = paths.RESUMES_DIR / "1" / "link.pdf"
    if not link.exists():
        link.symlink_to(tmp_path / "secret.pdf")
    r = seeded.get(path)
    assert r.status_code == 404
    assert b"secret" not in r.content and b"SQLite" not in r.content


def test_file_route_serves_allowed_files(seeded):
    r = seeded.get("/files/resumes/1/Jane%20Doe%20Acme%20ML%20Engineer.pdf")
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/pdf"
    assert r.headers["content-disposition"].startswith("inline")
    r = seeded.get("/files/screenshots/acme.png")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"


# ---------------------------------------------------------------- profile writes
def test_profile_write_appends_and_keeps_comments(profile):
    backup = profile_store.add_custom_answer("What is your notice period?", "Available immediately.")
    text = profile.read_text()
    assert "# my profile -- comments must survive" in text
    assert "# inline comment" in text and "# how I find roles" in text
    data = yaml.safe_load(text)
    assert data["screener"]["custom_answers"] == [
        {"label": "What is your notice period?", "answer": "Available immediately."}]
    assert data["screener"]["how_heard"] == "Company website"
    assert data["work_authorization"]["requires_sponsorship"] is False
    assert backup.read_text() == PROFILE
    assert backup.parent == paths.DATA_DIR / "backups"
    assert oct(backup.stat().st_mode & 0o777) == "0o600"
    # same question again (case/space-insensitive) replaces, a new one appends
    profile_store.add_custom_answer("what is your  notice period?", "Two weeks.\n\nNegotiable.")
    profile_store.add_custom_answer("Preferred office: NYC or SF?", "Either.")
    got = yaml.safe_load(profile.read_text())["screener"]["custom_answers"]
    assert got == [{"label": "what is your notice period?", "answer": "Two weeks.\n\nNegotiable."},
                   {"label": "Preferred office: NYC or SF?", "answer": "Either."}]
    assert not list(profile.parent.glob(".profile.*.tmp"))


@pytest.mark.parametrize("label,answer,msg", [
    ("x" * 301, "ok", "longer than 300"),
    ("Q?", "y" * 2001, "longer than 2000"),
    ("Q?", "   ", "Type an answer"),
    ("", "ok", "empty"),
    ("Q?", "bad\x00byte", "control"),
    (None, "ok", "must be text"),
    ("Q?", ["list"], "must be text"),
    ("Are you legally authorized to work in the United States?", "Yes", "can't be set"),
    ("Will you now or in the future require sponsorship?", "No", "can't be set"),
    ("Do you require a visa?", "No", "can't be set"),
    ("Are you a US citizen?", "Yes", "can't be set"),
    ("Do you hold an active security clearance?", "No", "can't be set"),
    ("Are you on OPT?", "No", "can't be set"),
    ("work_authorization", "x", "can't be set"),
])
def test_profile_write_validation(profile, label, answer, msg):
    with pytest.raises(profile_store.ProfileError, match=msg):
        profile_store.add_custom_answer(label, answer)
    assert profile.read_text() == PROFILE
    assert not (paths.DATA_DIR / "backups").exists()


def test_profile_write_allows_ordinary_opt_in(profile):
    profile_store.add_custom_answer("Would you like to opt in to SMS updates?", "No")
    assert yaml.safe_load(profile.read_text())["screener"]["custom_answers"][0]["answer"] == "No"


def test_profile_write_refuses_malformed_existing_block(profile):
    profile.write_text(PROFILE.replace("references: []", "references: []\n").replace(
        "  how_heard:", "  custom_answers: \"not a list\"\n  how_heard:"))
    before = profile.read_text()
    with pytest.raises(profile_store.ProfileError, match="not a list"):
        profile_store.add_custom_answer("Q?", "A")
    assert profile.read_text() == before


def test_profile_write_creates_screener_block_when_missing(profile):
    profile.write_text("identity:\n  name: x\n")
    profile_store.add_custom_answer("Q?", "A")
    assert yaml.safe_load(profile.read_text()) == {
        "identity": {"name": "x"}, "screener": {"custom_answers": [{"label": "Q?", "answer": "A"}]}}


def test_profile_missing_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "PROFILE_YAML", tmp_path / "nope.yaml")
    with pytest.raises(profile_store.ProfileError, match="does not exist"):
        profile_store.add_custom_answer("Q?", "A")


# ---------------------------------------------------------------- answer flow (web)
def test_answer_saves_profile_and_requeues(seeded, profile):
    tok = token(seeded, "/needs-you")
    r = seeded.post("/needs-you/2/answer", headers=ORIGIN,
                    data={"csrf_token": tok, "answer": "Available immediately.",
                          "label": "Are you authorized to work in the US?"})  # client label is ignored
    assert r.status_code == 303 and r.headers["location"] == "/needs-you?done=answered"
    data = yaml.safe_load(profile.read_text())
    assert data["screener"]["custom_answers"] == [
        {"label": "What is your notice period?", "answer": "Available immediately."}]
    with db.connect() as conn:
        assert conn.execute("SELECT stage FROM pipeline WHERE job_id = 2").fetchone()[0] == "ready"
        ev = conn.execute("SELECT kind, detail FROM events WHERE job_id = 2 ORDER BY id").fetchall()
    assert [tuple(e) for e in ev] == [("ready", None), ("answered", "on web: What is your notice period?")]


def test_saved_answer_is_what_the_applier_uses(seeded, profile):
    from careerops.apply import base

    tok = token(seeded, "/needs-you")
    seeded.post("/needs-you/2/answer", headers=ORIGIN,
                data={"csrf_token": tok, "answer": "Available immediately."})
    # same label as the form shows it: trailing asterisk / spacing / case don't matter
    assert base.answer_for_field("What is your notice  period? *") == "Available immediately."
    assert config.custom_answer("what is your notice period?") == "Available immediately."
    # never reused for a different question
    assert config.custom_answer("What is your notice period at your current job?") == ""


def test_saved_answer_snaps_to_options(profile):
    from careerops.apply import base

    profile_store.add_custom_answer("Which office would you join?", "New York")
    opts = ["San Francisco", "New York", "Remote"]
    assert base.answer_for_field("Which office would you join?", opts) == "New York"


def test_legacy_submit_marker_also_blocks_requeue(seeded, profile):
    with db.connect() as conn:
        conn.execute("INSERT INTO applications(job_id, dry_run, status, created_at, resolved_from_marker) "
                     "VALUES (2, 0, 'needs_human', ?, 1)", (time.time(),))
    tok = token(seeded, "/needs-you")
    r = seeded.post("/needs-you/2/answer", headers=ORIGIN, data={"csrf_token": tok, "answer": "Now"})
    assert r.status_code == 422
    assert profile.read_text() == PROFILE


def test_circuit_breaker_is_shown_not_reset(client):
    with db.connect() as conn:
        for _ in range(5):
            conn.execute("INSERT INTO events(job_id, kind, detail) VALUES (1, 'submit_result', 'failed')")
    assert "Submits paused" in client.get("/").text
    page = client.get("/controls").text
    assert "careerops circuit-reset" in page
    assert not [r.path for r in client.app.app.routes if "circuit" in r.path]


def test_answer_for_forbidden_question_is_refused(seeded, profile):
    page = seeded.get("/needs-you").text
    assert 'action="/needs-you/3/answer"' not in page
    assert "eligibility question" in page
    tok = token(seeded, "/needs-you")
    r = seeded.post("/needs-you/3/answer", headers=ORIGIN, data={"csrf_token": tok, "answer": "No"})
    assert r.status_code == 422
    assert profile.read_text() == PROFILE
    with db.connect() as conn:
        assert conn.execute("SELECT stage FROM pipeline WHERE job_id = 3").fetchone()[0] == "needs_review"


def test_answer_refused_when_submit_may_have_happened(seeded, profile):
    with db.connect() as conn:
        conn.execute("INSERT INTO events(job_id, kind) VALUES (2, 'submit_clicked')")
    tok = token(seeded, "/needs-you")
    r = seeded.post("/needs-you/2/answer", headers=ORIGIN, data={"csrf_token": tok, "answer": "Now"})
    assert r.status_code == 422 and "submit may already have gone through" in r.text
    assert profile.read_text() == PROFILE


def test_answer_validation_error_keeps_the_typed_text(seeded, profile):
    tok = token(seeded, "/needs-you")
    r = seeded.post("/needs-you/2/answer", headers=ORIGIN, data={"csrf_token": tok, "answer": "z" * 2001})
    assert r.status_code == 422 and "longer than 2000" in r.text
    assert 'aria-invalid="true"' in r.text
    assert profile.read_text() == PROFILE


def test_captcha_rows_get_open_posting_link(seeded):
    page = seeded.get("/needs-you").text
    assert 'href="https://jobs.captcha.example/apply"' in page


# ---------------------------------------------------------------- approvals
def test_approve_moves_to_ready_and_counts(seeded):
    page = seeded.get("/approvals").text
    assert "0</span> of 20 approved" in page
    assert '/files/resumes/1/Jane%20Doe%20Acme%20ML%20Engineer.pdf' in page
    tok = token(seeded, "/approvals")
    r = seeded.post("/approvals/1", headers=ORIGIN, data={"csrf_token": tok, "decision": "approve"})
    assert r.status_code == 303
    with db.connect() as conn:
        row = conn.execute("SELECT stage, approval FROM pipeline WHERE job_id = 1").fetchone()
    assert tuple(row) == ("ready", "approved")
    assert "1</span> of 20 approved" in seeded.get("/approvals").text
    # second click on a stale page
    r = seeded.post("/approvals/1", headers=ORIGIN, data={"csrf_token": tok, "decision": "approve"})
    assert r.status_code == 409


def test_approve_refused_without_a_resume_pdf(seeded):
    with db.connect() as conn:
        _job(conn, 7, "NoPdf Co", "ML Engineer")
        _pipe(conn, 7, "awaiting_approval", resume_pdf="/etc/passwd")
        _job(conn, 8, "Missing Co", "ML Engineer")
        _pipe(conn, 8, "awaiting_approval", resume_pdf=str(paths.RESUMES_DIR / "8" / "gone.pdf"))
    page = seeded.get("/approvals").text
    assert 'value="approve"' in page.split('id="job-7"')[0]           # job 1 still has its button
    assert 'value="approve"' not in page.split('id="job-7"')[1].split('</li>')[0]
    tok = token(seeded, "/approvals")
    for jid in (7, 8):
        r = seeded.post(f"/approvals/{jid}", headers=ORIGIN, data={"csrf_token": tok, "decision": "approve"})
        assert r.status_code == 409 and "no resume PDF" in r.text
    with db.connect() as conn:
        stages = [r[0] for r in conn.execute("SELECT stage FROM pipeline WHERE job_id IN (7, 8)")]
    assert stages == ["awaiting_approval", "awaiting_approval"]


def test_reject_needs_a_note(seeded):
    tok = token(seeded, "/approvals")
    r = seeded.post("/approvals/1", headers=ORIGIN, data={"csrf_token": tok, "decision": "reject"})
    assert r.status_code == 409 and "Say what" in r.text
    r = seeded.post("/approvals/1", headers=ORIGIN,
                    data={"csrf_token": tok, "decision": "reject", "note": "Summary too generic"})
    assert r.status_code == 303
    with db.connect() as conn:
        row = conn.execute("SELECT stage, approval, approval_note, reason FROM pipeline WHERE job_id = 1").fetchone()
    assert tuple(row) == ("tailor_failed", "rejected", "Summary too generic",
                          "rejected at approval: Summary too generic")


# ---------------------------------------------------------------- STOP
def test_stop_creates_file_and_cannot_be_cleared_from_web(client):
    tok = token(client)
    r = client.post("/controls/stop", data={"csrf_token": tok}, headers=ORIGIN)
    assert r.status_code == 303
    assert paths.KILL_SWITCH.exists()
    page = client.get("/controls").text
    assert f"rm {paths.KILL_SWITCH}" in page
    assert 'action="/controls/stop"' not in page
    assert "STOP is on" in client.get("/").text
    # posting again is harmless; nothing on the site removes it
    client.post("/controls/stop", data={"csrf_token": tok}, headers=ORIGIN)
    assert paths.KILL_SWITCH.exists()
    paths_with_clear = [r.path for r in client.app.app.routes if "clear" in r.path or "start" in r.path]
    assert paths_with_clear == []


# ---------------------------------------------------------------- rendering
PAGES = ["/", "/approvals", "/needs-you", "/outcomes", "/controls"]


@pytest.mark.parametrize("page", PAGES)
def test_pages_render_with_empty_db(client, page):
    r = client.get(page)
    assert r.status_code == 200
    assert "<h1" in r.text and 'lang="en"' in r.text


@pytest.mark.parametrize("page", PAGES + ["/jobs/1", "/jobs/2", "/jobs/6", "/?company=acme",
                                          "/?source=lever&since=2020-01-01", "/?since=garbage"])
def test_pages_render_with_seeded_rows(seeded, page):
    r = seeded.get(page)
    assert r.status_code == 200
    assert "<script>alert" not in r.text
    assert "onerror=alert" not in r.text or "&lt;img" in r.text


def test_board_groups_by_stage_and_outcome(seeded):
    page = seeded.get("/").text
    assert "Acme AI" in page and "Shipped Co" in page
    assert "&lt;script&gt;alert(&#39;xss&#39;)&lt;/script&gt; Corp" in page
    assert 'id="lane-interview"' in page
    filtered = seeded.get("/?company=shipped").text
    assert "Shipped Co" in filtered and "Acme AI" not in filtered


def test_job_page_shows_evidence_and_escapes_everything(seeded):
    page = seeded.get("/jobs/1").text
    assert "PyTorch" in page and "trained in PyTorch" in page and "BIO-DQNA" in page
    assert "Kubernetes" in page
    assert "<b>models</b>" not in page and "Build models." in page
    assert "<script>alert('posting')" not in page
    six = seeded.get("/jobs/6").text
    assert "Because &lt;b&gt;evals&lt;/b&gt;." in six
    assert "/files/screenshots/acme.png" in six
    assert "navigate" in six and "https://jobs.lever.co/shipped/1" in six
    assert "Next steps" in six and "conf 123" in six
    assert 'href="javascript:' not in six and "Hi Dana &lt;3" in six
    two = seeded.get("/jobs/2").text
    assert 'href="javascript:' not in two


def test_unknown_job_is_404(client):
    assert client.get("/jobs/999").status_code == 404


def test_stats_counts_callbacks(seeded):
    page = seeded.get("/outcomes").text
    assert "100.0%" in page          # 1 submitted, 1 interview
    assert "Machine Learning Engineer" not in page or "ML / AI engineer" in page
    assert "1</span> of" in page     # one Claude call today


# ---------------------------------------------------------------- command
def test_web_command_binds_localhost_only(monkeypatch, tmp_path, profile):
    import uvicorn

    from careerops.cli import main

    seen = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: seen.update(kw))
    dbfile = tmp_path / "copy.db"
    db.init_db(dbfile)
    res = CliRunner().invoke(main, ["web", "--port", "8799", "--db", str(dbfile)])
    assert res.exit_code == 0, res.output
    assert seen["host"] == "127.0.0.1" and seen["port"] == 8799


# ---------------------------------------------------------------- outreach
def _outreach_row(status="awaiting_approval"):
    from careerops import outreach_queue as oq
    with db.connect() as conn:
        return oq._insert(conn, job_id=1, company_norm="x", person="Pat Q", role="Recruiter",
                          email="pat@x.com", message="Dear Pat\n\nbody\n\n" + oq.SIGN_OFF, subject="Applied: T",
                          status=status, kind="initial", email_source="published", evidence="{}")


def test_outreach_page_lists_and_post_needs_csrf(seeded, tmp_path):
    rid = _outreach_row()
    page = seeded.get("/outreach")
    assert page.status_code == 200 and "pat@x.com" in page.text and "Applied: T" in page.text
    assert seeded.post(f"/outreach/{rid}/approve", data={}, headers=ORIGIN).status_code == 403
    assert seeded.post(f"/outreach/{rid}/approve", data={"csrf_token": token(seeded)},
                       headers={"Origin": "http://evil.example"}).status_code == 403
    with db.connect() as conn:
        assert conn.execute("SELECT status FROM outreach WHERE id=?", (rid,)).fetchone()[0] == "awaiting_approval"


def test_outreach_approve_edit_hold_cancel(seeded, tmp_path, monkeypatch):
    from careerops import outreach_queue as oq
    monkeypatch.setattr(paths, "CONFIG_DIR", tmp_path / "cfg")
    rid = _outreach_row()
    with db.connect() as conn:
        conn.execute("UPDATE pipeline SET stage = 'submitted' WHERE job_id = 1")
    tok = token(seeded)
    body = "Hello Pat\n\nedited body\n\n" + oq.SIGN_OFF
    r = seeded.post(f"/outreach/{rid}/edit", headers=ORIGIN,
                    data={"csrf_token": tok, "subject": "Applied: T2", "body": body, "note": "less formal"})
    assert r.status_code == 303
    assert "less formal" in (tmp_path / "cfg" / "outreach_style.md").read_text()
    bad = seeded.post(f"/outreach/{rid}/edit", headers=ORIGIN,
                      data={"csrf_token": tok, "subject": "", "body": "x"})
    assert bad.status_code == 409
    assert seeded.post(f"/outreach/{rid}/hold", headers=ORIGIN, data={"csrf_token": tok}).status_code == 303
    assert seeded.post(f"/outreach/{rid}/approve", headers=ORIGIN, data={"csrf_token": tok}).status_code == 303
    with db.connect() as conn:
        row = conn.execute("SELECT status, approved_at, send_after, subject FROM outreach WHERE id = ?",
                           (rid,)).fetchone()
    assert row["status"] == "queued" and row["approved_at"] and row["send_after"] and row["subject"] == "Applied: T2"
    assert seeded.post(f"/outreach/{rid}/cancel", headers=ORIGIN, data={"csrf_token": tok}).status_code == 303
