"""Tests for daily-digest rendering (pure functions, no SMTP/IMAP)."""

from careerops import digest


def _app(**over):
    base = {
        "company": "Acme", "title": "Research Engineer", "status": "filled",
        "dry_run": 1, "note": "", "resume_path": None, "screenshot": None,
        "url": "https://acme/jobs/1", "outcome": "filled",
    }
    base.update(over)
    return base


def test_empty_digest():
    txt, html = digest._build_digest_html("2026-07-22", [])
    assert "No applications" in txt
    assert "2026-07-22" in html and "No applications" in html


def test_outcome_labels():
    assert digest._outcome_label(_app(status="submitted", dry_run=0)) == "SUBMITTED (LIVE)"
    assert digest._outcome_label(_app(status="needs_human")) == "needs human"
    assert digest._outcome_label(_app(status="failed")) == "failed"
    assert digest._outcome_label(_app(status="filled", dry_run=1)) == "filled (dry-run)"
    assert "LIVE" in digest._outcome_label(_app(status="filled", dry_run=0))


def test_digest_distinguishes_live_vs_dryrun_vs_failed():
    apps = [
        _app(company="Live Co", status="submitted", dry_run=0),
        _app(company="Dry Co", status="filled", dry_run=1),
        _app(company="Broke Co", status="failed", dry_run=1, note="boom"),
        _app(company="Manual Co", status="needs_human", dry_run=1),
    ]
    txt, html = digest._build_digest_html("2026-07-22", apps)
    # All four companies present.
    for c in ("Live Co", "Dry Co", "Broke Co", "Manual Co"):
        assert c in txt and c in html
    # Distinct outcome labels rendered.
    assert "SUBMITTED (LIVE)" in html
    assert "filled (dry-run)" in html
    assert "failed" in html and "needs human" in html
    # Failure note surfaces.
    assert "boom" in txt and "boom" in html


def test_digest_includes_artifacts_and_counts():
    apps = [
        _app(resume_path="/data/resumes/acme.pdf", screenshot="/data/shots/acme.png"),
        _app(company="Beta", status="submitted", dry_run=0),
    ]
    txt, html = digest._build_digest_html("2026-07-22", apps)
    # Count summary line + per-app resume/screenshot basenames.
    assert "acme.pdf" in txt and "acme.png" in txt
    assert "acme.pdf" in html and "acme.png" in html
    # Counter summary present in html list.
    assert "<ul>" in html


def test_html_is_escaped():
    apps = [_app(company="A & B <script>", note="<b>x</b>")]
    _, html = digest._build_digest_html("2026-07-22", apps)
    assert "<script>" not in html
    assert "&lt;b&gt;x&lt;/b&gt;" in html or "&lt;b&gt;" in html


def test_counts_helper():
    apps = [
        _app(status="submitted", dry_run=0),
        _app(status="submitted", dry_run=0),
        _app(status="failed"),
    ]
    counts = digest._counts(apps)
    assert counts["SUBMITTED (LIVE)"] == 2 and counts["failed"] == 1


# --------------------------------------------------------------------------- #
# Sectioned digest: applied&verified / needs-you (CAPTCHA-login) / failed /
# skipped / other. Every application row lands in exactly one section.
# --------------------------------------------------------------------------- #

def test_bucket_needs_you_for_hard_block():
    a = _app(status="needs_human", hard_block="captcha", dry_run=1)
    assert digest._bucket(a) == "needs_you"
    assert digest._outcome_label(a) == "needs you (10s)"


def test_bucket_skipped_for_no_automated_flow_source():
    a = _app(status="needs_human", dry_run=1,
             note="no automated flow for source='linkedin'; apply manually")
    assert digest._bucket(a) == "skipped"


def test_bucket_verified_requires_live_submitted_and_verified_flag():
    verified = _app(status="submitted", dry_run=0, verified=1)
    unverified = _app(status="submitted", dry_run=0, verified=0)
    assert digest._bucket(verified) == "verified"
    assert digest._bucket(unverified) == "other"  # not yet confirmed -> not "verified"


def test_bucket_failed_for_plain_failure():
    a = _app(status="failed", note="submit click failed: TimeoutError")
    assert digest._bucket(a) == "failed"


def test_bucket_other_catch_all():
    assert digest._bucket(_app(status="filled", dry_run=1)) == "other"
    assert digest._bucket(_app(status="needs_human", dry_run=1)) == "other"


def test_digest_needs_you_section_has_apply_url_and_screenshot():
    apps = [_app(company="GateCo", status="needs_human", hard_block="login_wall",
                note="login/account wall — human 10-second step required",
                url="https://gateco.example/apply", screenshot="/data/shots/gateco.png")]
    txt, html = digest._build_digest_html("2026-07-22", apps)
    assert "Needs you" in txt and "GateCo" in txt
    assert "https://gateco.example/apply" in txt
    assert "gateco.png" in txt
    assert "Needs you" in html and "GateCo" in html
    assert "finish this application" in html
    assert "gateco.png" in html


def test_digest_failed_section_shows_retry_count():
    apps = [_app(company="FlakyCo", status="failed", attempts=3,
                note="submit click failed: TimeoutError", screenshot="/data/shots/flaky.png")]
    txt, html = digest._build_digest_html("2026-07-22", apps)
    assert "failed after 3 attempt(s)" in txt
    assert "3 attempt" in html


def test_digest_skipped_section_for_manual_apply_source():
    apps = [_app(company="LinkedInCo", status="needs_human", source="linkedin",
                note="no automated flow for source='linkedin'; apply manually")]
    txt, html = digest._build_digest_html("2026-07-22", apps)
    assert "Skipped" in txt and "LinkedInCo" in txt
    assert "source: linkedin" in txt
    assert "Skipped" in html and "LinkedInCo" in html


def test_digest_verified_section_present_for_confirmed_live_submission():
    apps = [_app(company="Verified Co", status="submitted", dry_run=0, verified=1)]
    txt, html = digest._build_digest_html("2026-07-22", apps)
    assert "Applied & verified" in txt and "Verified Co" in txt
    assert "Applied &amp; verified" in html


def test_digest_sections_are_additive_full_detail_table_unchanged():
    """The sectioned summary is prepended; the existing full-detail per-row
    table/lines must still be present (back-compat with the old digest)."""
    apps = [
        _app(company="Live Co", status="submitted", dry_run=0, verified=1),
        _app(company="Broke Co", status="failed", dry_run=1, note="boom"),
    ]
    txt, html = digest._build_digest_html("2026-07-22", apps)
    assert "full detail" in txt
    assert "<h3>Full detail</h3>" in html
    # Old-style per-row lines/table cells still present.
    assert "[SUBMITTED (LIVE)]" in txt or "SUBMITTED (LIVE)" in txt
    assert "boom" in txt and "boom" in html


# --------------------------------------------------------------------------- #
# "Apply yourself" recommendation section -- top-scored ELIGIBLE roles at
# BLOCKLISTED companies (Anthropic/Meta/Apple/Microsoft), never auto-submitted.
# --------------------------------------------------------------------------- #

def _recommended(**over):
    base = {"company": "Anthropic", "title": "Research Engineer", "score": 92.0,
           "apply_url": "https://anthropic.example/jobs/1"}
    base.update(over)
    return base


def test_recommended_section_lists_blocklisted_best_fit_roles():
    recommended = [
        _recommended(),
        _recommended(company="Meta", title="ML Engineer", score=85.0,
                    apply_url="https://meta.example/jobs/2"),
    ]
    apps = [_app(company="Acme", status="submitted", dry_run=0)]
    txt, html = digest._build_digest_html("2026-07-22", apps, recommended)

    assert "Recommended" in txt and "apply yourself" in txt.lower()
    assert "Anthropic" in txt and "Research Engineer" in txt
    assert "https://anthropic.example/jobs/1" in txt
    assert "Recommended" in html and "Anthropic" in html
    assert 'href="https://meta.example/jobs/2"' in html


def test_recommended_jobs_never_land_in_applied_or_attempted_buckets():
    recommended = [_recommended()]
    apps = [
        _app(company="Acme", status="submitted", dry_run=0, verified=1),
        _app(company="BrokeCo", status="failed"),
    ]
    _txt, _html = digest._build_digest_html("2026-07-22", apps, recommended)
    # The recommended list is separate from `apps` -- it can never appear in
    # any of the applied/attempted buckets built from `apps`.
    buckets = digest._bucket_apps(apps)
    for rows in buckets.values():
        assert all(r.get("company") != "Anthropic" for r in rows)


def test_recommended_section_renders_even_with_no_applications_today():
    recommended = [_recommended(company="Apple", title="Applied Scientist",
                                score=77.0, apply_url="https://apple.example/jobs/3")]
    txt, html = digest._build_digest_html("2026-07-22", [], recommended)
    assert "No applications" in txt
    assert "Apple" in txt and "Applied Scientist" in txt
    assert "Apple" in html


def test_no_recommended_section_when_none_present():
    txt, html = digest._build_digest_html("2026-07-22", [_app()])
    assert "Recommended" not in txt
    assert "Recommended" not in html


def test_run_digest_preview_includes_recommended_section(capsys):
    from careerops import db as _db

    _db.init_db()
    with _db.connect() as conn:
        jid, _ = _db.upsert_job(conn, {"source": "greenhouse", "company": "Anthropic",
                                       "title": "Research Engineer", "url": "u1"})
        _db.set_score(conn, jid, 95.0, "great fit", "eligible")

    digest.run_digest(send=False, date_str="2026-07-22")
    out = capsys.readouterr().out
    assert "Recommended" in out
    assert "Anthropic" in out
    assert "Research Engineer" in out


# --------------------------------------------------------------------------- #
# Per-application detail: company/title/outcome/tailored-résumé filename must
# be visible in the sectioned buckets (not just the old full-detail table).
# --------------------------------------------------------------------------- #

def test_section_shows_resume_and_cover_filenames():
    apps = [_app(company="Verified Co", status="submitted", dry_run=0, verified=1,
                resume_path="/data/resumes/verified-co.pdf",
                cover_path="/data/resumes/verified-co-cover.pdf")]
    txt, html = digest._build_digest_html("2026-07-22", apps)
    assert "verified-co.pdf" in txt and "verified-co-cover.pdf" in txt
    assert "verified-co.pdf" in html and "verified-co-cover.pdf" in html
    # Section bullet includes company, title and outcome label together.
    assert "Verified Co" in txt and "Research Engineer" in txt
    assert "SUBMITTED (LIVE)" in txt or "verified" in txt.lower()


def test_section_shows_resume_for_failed_and_needs_you_rows_too():
    apps = [
        _app(company="FlakyCo", status="failed", note="boom",
            resume_path="/data/resumes/flaky.pdf"),
        _app(company="GateCo", status="needs_human", hard_block="captcha",
            resume_path="/data/resumes/gate.pdf"),
    ]
    txt, html = digest._build_digest_html("2026-07-22", apps)
    assert "flaky.pdf" in txt and "flaky.pdf" in html
    assert "gate.pdf" in txt and "gate.pdf" in html


# --------------------------------------------------------------------------- #
# Résumé-attachment selection (dedup, missing/html skip, size cap).
# --------------------------------------------------------------------------- #

def test_select_resume_attachments_builds_from_real_pdf_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(digest.config, "profile",
                        lambda: {"identity": {"full_name": "Jane Doe"}})
    pdf1 = tmp_path / "acme.pdf"
    pdf1.write_bytes(b"%PDF-1.4 acme resume bytes")
    pdf2 = tmp_path / "beta.pdf"
    pdf2.write_bytes(b"%PDF-1.4 beta resume bytes")

    apps = [
        _app(company="Acme", title="Research Engineer", resume_path=str(pdf1)),
        _app(company="Beta Co", title="ML Engineer", resume_path=str(pdf2)),
    ]
    selected, omitted = digest._select_resume_attachments(apps)
    assert omitted == 0
    names = [n for n, _p in selected]
    assert names == ["Jane Doe Resume - Acme.pdf", "Jane Doe Resume - Beta Co.pdf"]
    paths = [p for _n, p in selected]
    assert str(pdf1) in paths and str(pdf2) in paths


def test_select_resume_attachments_dedups_identical_paths(tmp_path):
    pdf = tmp_path / "shared.pdf"
    pdf.write_bytes(b"%PDF-1.4 shared resume")
    apps = [
        _app(company="Acme", resume_path=str(pdf)),
        _app(company="Acme2", resume_path=str(pdf)),  # same file reused
    ]
    selected, omitted = digest._select_resume_attachments(apps)
    assert len(selected) == 1
    assert omitted == 0


def test_select_resume_attachments_skips_missing_and_html_fallback(tmp_path):
    missing = tmp_path / "gone.pdf"  # never written
    html_fallback = tmp_path / "fallback.html"
    html_fallback.write_text("<html>resume</html>")
    real_pdf = tmp_path / "real.pdf"
    real_pdf.write_bytes(b"%PDF-1.4 real")

    apps = [
        _app(company="Ghost", resume_path=str(missing)),
        _app(company="Fallback Co", resume_path=str(html_fallback)),
        _app(company="Real Co", resume_path=str(real_pdf)),
        _app(company="No Resume Co", resume_path=None),
    ]
    selected, omitted = digest._select_resume_attachments(apps)
    assert len(selected) == 1
    assert selected[0][1] == str(real_pdf)
    assert omitted == 0


def test_select_resume_attachments_size_cap_omits_and_notes(tmp_path):
    big1 = tmp_path / "big1.pdf"
    big1.write_bytes(b"x" * 700)
    big2 = tmp_path / "big2.pdf"
    big2.write_bytes(b"x" * 700)
    big3 = tmp_path / "big3.pdf"
    big3.write_bytes(b"x" * 700)

    apps = [
        _app(company="One", resume_path=str(big1)),
        _app(company="Two", resume_path=str(big2)),
        _app(company="Three", resume_path=str(big3)),
    ]
    # Cap small enough that only the first two fit.
    selected, omitted = digest._select_resume_attachments(apps, max_total_bytes=1500)
    assert len(selected) == 2
    assert omitted == 1

    note = digest._attachment_note(selected, omitted, attaching=True)
    assert "2 résumés attached" in note
    assert "1 résumé omitted for size" in note
    assert "data/resumes" in note


def test_attachment_note_empty_when_nothing_to_attach():
    assert digest._attachment_note([], 0, attaching=True) == ""


def test_attachment_note_preview_mode_wording():
    note = digest._attachment_note([("a.pdf", "/tmp/a.pdf")], 0, attaching=False)
    assert "would be attached" in note
    assert "preview" in note.lower()


# --------------------------------------------------------------------------- #
# run_digest send path: attaches real PDFs, mocks SMTP (never sends real mail).
# --------------------------------------------------------------------------- #

class _FakeSMTP:
    """Records the sent MIME message instead of talking to a real server."""

    instances: list["_FakeSMTP"] = []

    def __init__(self, *args, **kwargs):
        self.sent = None
        _FakeSMTP.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def starttls(self, context=None):
        pass

    def login(self, user, pw):
        pass

    def send_message(self, msg):
        self.sent = msg


def _setup_send_creds(monkeypatch):
    monkeypatch.setenv("SMTP_USERNAME", "you@example.com")
    monkeypatch.setenv("SMTP_APP_PASSWORD", "fake-app-password")
    monkeypatch.setenv("DIGEST_TO", "jane.doe@example.edu")


def test_run_digest_send_attaches_real_resume_pdfs(monkeypatch, tmp_path):
    from careerops import db as _db

    _setup_send_creds(monkeypatch)
    _FakeSMTP.instances = []
    monkeypatch.setattr(digest.smtplib, "SMTP", _FakeSMTP)

    resume1 = tmp_path / "acme-resume.pdf"
    resume1.write_bytes(b"%PDF-1.4 acme")
    resume2 = tmp_path / "beta-resume.pdf"
    resume2.write_bytes(b"%PDF-1.4 beta")
    fallback_html = tmp_path / "gamma-resume.html"
    fallback_html.write_text("<html>gamma</html>")
    monkeypatch.setattr(digest.config, "profile",
                        lambda: {"identity": {"full_name": "Jane Doe"}})

    _db.init_db()
    with _db.connect() as conn:
        j1, _ = _db.upsert_job(conn, {"source": "greenhouse", "company": "Acme",
                                      "title": "Research Engineer", "url": "u1"})
        j2, _ = _db.upsert_job(conn, {"source": "greenhouse", "company": "Beta",
                                      "title": "ML Engineer", "url": "u2"})
        j3, _ = _db.upsert_job(conn, {"source": "greenhouse", "company": "Gamma",
                                      "title": "SWE", "url": "u3"})
        _db.record_application(conn, {
            "job_id": j1, "dry_run": 0, "status": "submitted", "verified": 1,
            "resume_path": str(resume1), "applied_date": "2026-07-22",
        })
        _db.record_application(conn, {
            "job_id": j2, "dry_run": 0, "status": "submitted", "verified": 1,
            "resume_path": str(resume2), "applied_date": "2026-07-22",
        })
        _db.record_application(conn, {
            "job_id": j3, "dry_run": 1, "status": "failed",
            "resume_path": str(fallback_html), "applied_date": "2026-07-22",
        })

    result = digest.run_digest(send=True, date_str="2026-07-22")

    assert result["sent"] is True
    assert result["attachments"] == 2
    assert result["attachments_omitted"] == 0
    assert len(_FakeSMTP.instances) == 1
    sent_msg = _FakeSMTP.instances[0].sent
    assert sent_msg is not None

    pdf_parts = [
        p for p in sent_msg.walk()
        if p.get_content_type() == "application/pdf"
    ]
    assert len(pdf_parts) == 2
    filenames = sorted(p.get_filename() for p in pdf_parts)
    assert filenames == ["Jane Doe Resume - Acme.pdf", "Jane Doe Resume - Beta.pdf"]


def test_run_digest_preview_mode_never_attaches_or_sends(monkeypatch, tmp_path, capsys):
    from careerops import db as _db

    _setup_send_creds(monkeypatch)
    _FakeSMTP.instances = []
    monkeypatch.setattr(digest.smtplib, "SMTP", _FakeSMTP)

    resume1 = tmp_path / "acme-resume.pdf"
    resume1.write_bytes(b"%PDF-1.4 acme")

    _db.init_db()
    with _db.connect() as conn:
        j1, _ = _db.upsert_job(conn, {"source": "greenhouse", "company": "Acme",
                                      "title": "Research Engineer", "url": "u1"})
        _db.record_application(conn, {
            "job_id": j1, "dry_run": 0, "status": "submitted", "verified": 1,
            "resume_path": str(resume1), "applied_date": "2026-07-22",
        })

    result = digest.run_digest(send=False, date_str="2026-07-22")
    out = capsys.readouterr().out

    assert result["sent"] is False
    assert not _FakeSMTP.instances  # SMTP never touched in preview mode
    assert "1 résumé would be attached" in out


# --------------------------------------------------------------------------- #
# send_email: the shared SMTP-send helper factored out of run_digest, reused
# by the per-application notification below.
# --------------------------------------------------------------------------- #

def test_send_email_no_creds_skips_without_raising(monkeypatch):
    monkeypatch.setattr(digest, "_creds_ready", lambda: False)
    result = digest.send_email("subject", "text", "<p>html</p>")
    assert result["sent"] is False
    assert "not set" in result["reason"]


def test_send_email_sends_with_attachments(monkeypatch, tmp_path):
    _setup_send_creds(monkeypatch)
    _FakeSMTP.instances = []
    monkeypatch.setattr(digest.smtplib, "SMTP", _FakeSMTP)

    pdf = tmp_path / "resume.pdf"
    pdf.write_bytes(b"%PDF-1.4 stuff")

    result = digest.send_email("Test Subject", "plain body", "<p>html body</p>",
                               attachments=[("resume.pdf", str(pdf))],
                               to="someone@example.com")
    assert result["sent"] is True
    assert result["attachments"] == 1
    assert len(_FakeSMTP.instances) == 1
    msg = _FakeSMTP.instances[0].sent
    assert msg["Subject"] == "Test Subject"
    assert msg["To"] == "someone@example.com"
    pdf_parts = [p for p in msg.walk() if p.get_content_type() == "application/pdf"]
    assert len(pdf_parts) == 1
    assert pdf_parts[0].get_filename() == "resume.pdf"


def test_send_email_smtp_failure_returns_not_raises(monkeypatch):
    _setup_send_creds(monkeypatch)

    class _BoomSMTP:
        def __init__(self, *a, **k):
            raise ConnectionRefusedError("no network")

    monkeypatch.setattr(digest.smtplib, "SMTP", _BoomSMTP)
    result = digest.send_email("subject", "text", "<p>html</p>")
    assert result["sent"] is False
    assert "ConnectionRefusedError" in result["reason"]


# --------------------------------------------------------------------------- #
# Per-application email: Q&A merge (filled_fields + answers) + résumé
# attachment, sent the moment ONE application finishes.
# --------------------------------------------------------------------------- #

def test_qa_lines_merges_filled_fields_and_answers_no_dupes():
    filled = {"First Name": "Jane", "Email": "jane@example.com", "Blank": ""}
    answers = {"Why us?": "Great mission fit", "email": "duplicate-should-be-dropped"}
    pairs = digest._qa_lines(filled, answers)
    keys = [k for k, _ in pairs]
    assert "First Name" in keys and "Email" in keys and "Why us?" in keys
    assert "Blank" not in keys  # blank values dropped
    # "email" (case-insensitive dup of "Email") from answers is NOT duplicated.
    assert keys.count("Email") == 1
    assert not any(k.lower() == "email" and v == "duplicate-should-be-dropped"
                  for k, v in pairs)


def test_send_application_email_subject_and_qa_section(monkeypatch, tmp_path):
    _setup_send_creds(monkeypatch)
    _FakeSMTP.instances = []
    monkeypatch.setattr(digest.smtplib, "SMTP", _FakeSMTP)
    monkeypatch.setattr(digest.config, "profile",
                        lambda: {"identity": {"full_name": "Jane Doe"}})

    resume = tmp_path / "acme-resume.pdf"
    resume.write_bytes(b"%PDF-1.4 acme resume")

    app = {
        "company": "Acme", "title": "Research Engineer",
        "url": "https://acme.example/apply/1", "status": "submitted",
        "note": "", "resume_path": str(resume),
        "filled_fields": {"First Name": "Jane", "Email": "jane@example.com",
                          "Requires Sponsorship": "No"},
        "answers": {"Why do you want to work here?": "Great mission fit."},
    }
    result = digest.send_application_email(app)

    assert result["sent"] is True
    assert result["attachments"] == 1
    assert len(_FakeSMTP.instances) == 1
    msg = _FakeSMTP.instances[0].sent
    assert msg["Subject"] == "Applied: Acme - Research Engineer"

    text_part = next(p for p in msg.walk() if p.get_content_type() == "text/plain")
    body = text_part.get_payload(decode=True).decode()
    assert "Acme" in body and "Research Engineer" in body
    assert "https://acme.example/apply/1" in body
    assert "First Name -> Jane" in body
    assert "Requires Sponsorship -> No" in body
    assert "Why do you want to work here? -> Great mission fit." in body

    html_part = next(p for p in msg.walk() if p.get_content_type() == "text/html")
    html_body = html_part.get_payload(decode=True).decode()
    assert "Acme" in html_body and "Requires Sponsorship" in html_body

    pdf_parts = [p for p in msg.walk() if p.get_content_type() == "application/pdf"]
    assert len(pdf_parts) == 1
    assert pdf_parts[0].get_filename() == "Jane Doe Resume - Acme.pdf"


def test_send_application_email_skips_html_fallback_attachment(monkeypatch, tmp_path):
    _setup_send_creds(monkeypatch)
    _FakeSMTP.instances = []
    monkeypatch.setattr(digest.smtplib, "SMTP", _FakeSMTP)

    fallback = tmp_path / "acme-resume.html"
    fallback.write_text("<html>resume</html>")

    app = {"company": "Acme", "title": "Research Engineer", "status": "submitted",
          "resume_path": str(fallback), "filled_fields": {}, "answers": {}}
    result = digest.send_application_email(app)
    assert result["sent"] is True
    assert result["attachments"] == 0
    msg = _FakeSMTP.instances[0].sent
    pdf_parts = [p for p in msg.walk() if p.get_content_type() == "application/pdf"]
    assert pdf_parts == []


def test_send_application_email_missing_resume_skips_gracefully(monkeypatch, tmp_path):
    _setup_send_creds(monkeypatch)
    _FakeSMTP.instances = []
    monkeypatch.setattr(digest.smtplib, "SMTP", _FakeSMTP)

    app = {"company": "Acme", "title": "Research Engineer", "status": "failed",
          "note": "boom", "resume_path": str(tmp_path / "gone.pdf"),
          "filled_fields": {}, "answers": {}}
    result = digest.send_application_email(app)
    assert result["sent"] is True
    assert result["attachments"] == 0


def test_send_application_email_never_raises_on_smtp_failure(monkeypatch):
    _setup_send_creds(monkeypatch)

    class _BoomSMTP:
        def __init__(self, *a, **k):
            raise OSError("network down")

    monkeypatch.setattr(digest.smtplib, "SMTP", _BoomSMTP)
    result = digest.send_application_email({"company": "Acme", "title": "RE",
                                            "status": "failed"})
    assert result["sent"] is False
    assert "network down" in result["reason"]


# --------------------------------------------------------------------------- #
# Bug 1 regression: NO test may ever reach a real SMTP/IMAP connection, even
# one that forgets to mock smtplib itself (see conftest._block_real_smtp).
# --------------------------------------------------------------------------- #

def test_conftest_blocks_real_smtp_even_with_real_looking_creds(monkeypatch):
    """A test that sets real-looking creds and does NOT mock smtplib.SMTP
    must still be structurally unable to open a real socket -- this proves
    the global conftest safety net (not per-test discipline) is what
    guarantees no real send, matching the "belt-and-suspenders" requirement.
    """
    monkeypatch.setenv("SMTP_USERNAME", "you@example.com")
    monkeypatch.setenv("SMTP_APP_PASSWORD", "a-real-looking-app-password")
    # Deliberately NOT patching digest.smtplib.SMTP here.
    result = digest.send_email("subject", "text", "<p>html</p>")
    assert result["sent"] is False
    assert "RealNetworkBlocked" in result["reason"]
    assert "blocked a REAL" in result["reason"]


def test_conftest_clears_real_smtp_creds_by_default():
    """Without a test explicitly opting in via monkeypatch, _creds_ready() is
    False (the global fixture clears SMTP_USERNAME/SMTP_APP_PASSWORD), so
    send_email short-circuits before ever constructing smtplib.SMTP."""
    assert digest._creds_ready() is False
    result = digest.send_email("subject", "text", "<p>html</p>")
    assert result["sent"] is False
    assert "not set" in result["reason"]
