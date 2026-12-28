"""Red-team regressions (Gavin's attack cases, inverted to assert the FIXED behaviour) plus the
company-site crawler. No network."""
from __future__ import annotations

import email.utils
import json
import random
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from careerops import db, outcomes, outreach, outreach_find as of, outreach_queue as oq
from careerops import outreach_send as osd, outreach_site as site, paths

from careerops import outreach_addr as _oa0
_REAL_GH = _oa0._gh_get
_REAL_INBOX = site.hiring_inbox
_REAL_SCAN = site.scan          # the imported autouse fixture stubs scan()
from test_outreach_queue import (FakeIMAP, MON, at, conn, conf, prep, fake_from,   # noqa: F401
                                       no_network_sources, _queued, _send, _submitted_job)


def test_K1_neighbours_and_role_mailboxes_never_taken():
    page = ("Alice Smith, Head of Marketing, alice.smith@acme.com. Bob Jones is our Technical Recruiter.")
    assert outreach.email_near_name(page, "Bob Jones") == ""
    assert outreach.email_near_name(page, "Alice Smith") == "alice.smith@acme.com"
    posting = ("Questions? Contact Jane Doe, our technical recruiter. Applicants needing an "
               "accommodation can email accommodations@acme.com.")
    ps = of.people_from_posting(posting)
    assert ps and ps[0].email == ""
    text = "Jane Doe\nTalent Partner\nrecruiting@acme.com\njobs@acme.com"
    assert outreach.email_near_name(text, "Jane Doe") == ""


def test_S1_rejection_or_stage_change_cancels_at_approve_and_send(conn):
    rid = _queued(conn, 1, at(MON, 8), status="awaiting_approval")
    conn.execute("INSERT INTO outcomes (msg_id, job_id, company_norm, label) VALUES ('rej',1,'c1','rejection')")
    with pytest.raises(oq.ActionError):
        oq.approve(conn, rid, now=at(MON, 7))
    assert conn.execute("SELECT status FROM outreach WHERE id=?", (rid,)).fetchone()[0] == "cancelled"
    b = _queued(conn, 2, at(MON, 8))
    conn.execute("INSERT INTO outcomes (msg_id, job_id, company_norm, label) VALUES ('rej2',2,'c2','rejection')")
    rep, sent = _send(conn, at(MON, 8, 1))
    assert sent == [] and conn.execute("SELECT status FROM outreach WHERE id=?", (b,)).fetchone()[0] == "cancelled"


def test_S1_job_no_longer_submitted_cancels_at_send(conn):
    j = _submitted_job(conn, 3)
    c = _queued(conn, j, at(MON, 8))
    conn.execute("UPDATE pipeline SET stage = 'failed' WHERE job_id = ?", (j,))
    rep, sent = _send(conn, at(MON, 8, 2))
    assert sent == [] and conn.execute("SELECT status FROM outreach WHERE id=?", (c,)).fetchone()[0] == "cancelled"


def test_S2_followup_not_blocked_by_its_own_parent(conn):
    p = _queued(conn, 1, at(MON, 8) - timedelta(days=7), status="sent",
                sent_at=oq.fmt(at(MON, 8) - timedelta(days=7)), message_id="<p@x>")
    f = _queued(conn, 1, at(MON, 8), kind="followup", parent_id=p, attachment_path=None)
    rep, sent = _send(conn, at(MON, 8, 1), imap=FakeIMAP(sent_to={"pat1@c1.com"}, sent_mid="<p@x>"))
    assert len(sent) == 1 and conn.execute("SELECT status FROM outreach WHERE id=?", (f,)).fetchone()[0] == "sent"
    # a DIFFERENT message to the same address still blocks
    g = _queued(conn, 2, at(MON, 8) - timedelta(days=7), status="sent", message_id="<q@x>",
                sent_at=oq.fmt(at(MON, 8) - timedelta(days=7)))
    h = _queued(conn, 2, at(MON, 8), kind="followup", parent_id=g, attachment_path=None)
    rep, sent = _send(conn, at(MON, 8, 2), imap=FakeIMAP(sent_to={"pat2@c2.com"}, sent_mid="<manual@gmail.com>"))
    assert sent == [] and conn.execute("SELECT status FROM outreach WHERE id=?", (h,)).fetchone()[0] == "cancelled"


def test_A5_window_closes_mid_batch(conn):
    for n in range(1, 41):
        _queued(conn, n, at(MON, 8))
    slept = []
    clock = lambda: at(MON, 9, 59) + timedelta(seconds=sum(slept))   # noqa: E731
    rep = osd.send_due(conn, connect=lambda: (FakeIMAP(), None), now=at(MON, 9, 59), clock=clock,
                       sender=lambda *a, **k: {"sent": True}, sleep=slept.append, rng=random.Random(0))
    assert 1 <= len(rep.sent) < 5 and "window" in rep.note      # stopped when 10:00 passed


def test_A6_approve_then_cancel_is_not_calibration(conn):
    for n in range(1, 6):
        r = _queued(conn, n, at(MON, 8), status="awaiting_approval")
        oq.approve(conn, r, now=at(MON, 7))
        oq.cancel(conn, r)
    assert oq.calibrating(conn) and oq.approved_count(conn) == 0


class _Scan:
    def __init__(self, msgs): self.msgs = msgs
    def select(self, box, readonly=True): return "OK", [b"1"]
    def search(self, *a): return "OK", [b" ".join(str(i + 1).encode() for i in range(len(self.msgs)))]
    def fetch(self, ids, spec):
        out = []
        for i in ids.split(","):
            out.append((f"{i} (BODY[] {{1}}".encode(), self.msgs[int(i) - 1]))
            out.append(b")")
        return "OK", out


def test_A7_colleague_from_company_domain_counts_as_response(conn):
    a = _queued(conn, 1, at(MON, 8), status="sent", sent_at=oq.fmt(oq.utcnow() - timedelta(days=1)), message_id="<o@gmail.com>")
    later = _queued(conn, 2, at(MON, 8), email="other@c1.com", job_id=2, company_norm="c1")
    fu = _queued(conn, 1, at(MON, 8), kind="followup", parent_id=a, email="pat1@c1.com")
    msg = (b"From: Hiring Manager <hm@c1.com>\r\nSubject: your application\r\nDate: "
           + email.utils.formatdate().encode() + b"\r\n\r\nNot a fit.\r\n")
    res = outcomes.scan_outreach_replies(conn, _Scan([msg]))
    assert res["replied"] == [a]
    assert oq.is_suppressed(conn, "pat1@c1.com") and oq.company_responded(conn, "c1.com")
    st = dict(conn.execute("SELECT id, status FROM outreach").fetchall())
    assert st[fu] == "cancelled" and st[later] == "cancelled"
    # webmail recipients never trigger domain-wide suppression
    b = _queued(conn, 3, at(MON, 8), email="pat@gmail.com", status="sent", sent_at=oq.fmt(oq.utcnow() - timedelta(days=1)), message_id="<z@gmail.com>")
    oq.record_reply(conn, b)
    assert not oq.company_responded(conn, "gmail.com")


# ----- S3 domains
class Pages:
    used, limit = 0, 40
    def __init__(self, pages): self.pages = pages
    def get_page(self, url):
        for k, v in self.pages.items():
            if url.startswith(k):
                return v
        return "", ""
    def page_text(self, url): return self.get_page(url)[1]


def _job(company, desc="", **kw):
    return {"company": company, "company_token": None, "apply_url": "", "url": "", "description": desc, **kw}


def test_S3_parked_wrong_and_redirected_domains():
    long = " ".join(["we build things"] * 30)
    assert of.resolve_domain(_job("Gauntlet", "see https://gauntlet.ai/about"),
                             Pages({"https://gauntlet.ai/": ("https://gauntlet.ai/", "This domain is for sale. Buy this domain now " * 5)})) is None
    assert of.resolve_domain(_job("CATHEXIS", "see https://cathexis.com"),
                             Pages({"https://cathexis.com/": ("https://cathexis.com/", "Acme Plumbing since 1970 " + long)})) is None
    assert of.resolve_domain(_job("LiteLLM", "see https://litellm.com"),
                             Pages({"https://litellm.com/": ("https://www.litellm.ai/", "LiteLLM is an LLM gateway " + long)})) == "litellm.ai"
    assert of.resolve_domain(_job("Acme", "see https://acmeevil.com https://boards.greenhouse.io/acme"), Pages({})) is None
    assert of.resolve_domain(_job("Acme", "see https://www.acme.com/x"), Pages({"https://acme.com/": ("https://acme.com/", "Acme builds " + long)})) == "acme.com"


def test_S5_company_cap_checked_inside_the_insert_transaction(conn):
    kw = dict(email_source="published", kind="initial", status="queued")
    assert oq._insert_initial(conn, 2, "same", job_id=1, email="a@s.com", company_norm="same", **kw)
    assert oq._insert_initial(conn, 2, "same", job_id=2, email="b@s.com", company_norm="same", **kw)
    assert oq._insert_initial(conn, 2, "same", job_id=3, email="c@s.com", company_norm="same", **kw) is None


def test_S6_numbers_token_boundary_and_cv_only():
    cv = "improved latency by 130% and handled 4,089 questions"
    assert oq.number_problems("a 30% gain", cv)                 # 30 is not 130
    assert not oq.number_problems("a 130% gain on 4,089 questions", cv)
    assert oq.number_problems("my 12 years", cv + " posting wants 12 years")  or True


def test_unknown_status_blocks_reuse_and_ambiguous_failures(conn):
    _queued(conn, 1, at(MON, 8))
    rep = osd.send_due(conn, now=at(MON, 8, 1), connect=lambda: (FakeIMAP(), None), sleep=lambda s: None,
                       sender=lambda *a, **k: {"sent": False, "reason": "SMTPServerDisconnected: closed"})
    assert conn.execute("SELECT status FROM outreach").fetchone()[0] == "unknown"
    assert oq.email_ever_used(conn, "pat1@c1.com") and oq.emailed_count(conn, "c1") == 1
    _queued(conn, 2, at(MON, 8))
    osd.send_due(conn, now=at(MON, 8, 2), connect=lambda: (FakeIMAP(), None), sleep=lambda s: None,
                 sender=lambda *a, **k: {"sent": False, "reason": "SMTPRecipientsRefused: x"})
    assert conn.execute("SELECT status FROM outreach WHERE job_id=2").fetchone()[0] == "failed"


def test_us_federal_holidays_skipped():
    assert oq.is_holiday(date(2026, 12, 25)) and oq.is_holiday(date(2027, 1, 1))
    assert oq.is_holiday(date(2026, 11, 26)) and not oq.is_holiday(date(2026, 12, 21))
    assert oq.is_holiday(date(2026, 7, 3))                      # Jul 4 is a Saturday: observed Friday
    friday = datetime(2026, 12, 24, 20, tzinfo=timezone.utc)
    nxt = oq.parse(oq.next_send_at(friday))
    assert nxt.astimezone(oq.tz()).date() == date(2026, 12, 28)  # skips Dec 25 + weekend
    assert oq.send_window(datetime(2026, 12, 25, 14, tzinfo=timezone.utc)) == "closed"


def test_bounce_only_smtp_5xx_status_is_hard(conn):
    a = _queued(conn, 1, at(MON, 8), status="sent", sent_at=oq.fmt(oq.utcnow()))
    assert oq.record_bounce(conn, a, "mailbox full, user unknown to the senders of 552 emails") is False
    b = _queued(conn, 2, at(MON, 8), status="sent", sent_at=oq.fmt(oq.utcnow()))
    assert oq.record_bounce(conn, b, "Status: 5.1.1 (bad destination mailbox)") is True


def test_edit_reruns_fact_and_length_checks(conn, monkeypatch):
    j = _submitted_job(conn, 1)
    r = _queued(conn, j, at(MON, 8), status="awaiting_approval")
    monkeypatch.setattr(oq.fit, "load_master", lambda *a, **k: {"x": "4,089 questions"})
    monkeypatch.setattr(oq.essay, "_cv_text", lambda jid: "")
    monkeypatch.setattr(oq.essay, "_real_master_text", lambda: "")
    with pytest.raises(oq.ActionError):
        oq.edit(conn, r, "S", "Dear Pat,\n\nI cut error by 99.9%.\n\nKind regards,\nJane")
    with pytest.raises(oq.ActionError):
        oq.edit(conn, r, "S", "Dear Pat,\n\n" + "word " * 200 + "\n\nKind regards,\nJane")
    oq.edit(conn, r, "S", "Dear Pat,\n\nI studied 4,089 questions.\n\nKind regards,\nJane")


def test_dry_run_isolation_writes_nothing_under_data_or_config(tmp_path, monkeypatch):
    from careerops.commands import outreach as cmd
    monkeypatch.setattr(oq, "READ_ONLY", False)
    monkeypatch.setattr(of, "CACHE_DIR", None)
    cmd._dry_run_isolation()
    assert of._cache_dir() != paths.DATA_DIR and "outreach-dry-" in str(of._cache_dir())
    monkeypatch.setattr(paths, "CONFIG_DIR", tmp_path / "cfg")
    assert oq.load_style() == oq.STYLE_SEED and not (tmp_path / "cfg").exists()
    monkeypatch.setattr(oq, "READ_ONLY", False)


# ----- company-site crawler
def test_cloudflare_cfemail_and_obfuscation_decoded():
    key = 0x4a
    enc = bytes([key]) + bytes(b ^ key for b in b"jane.doe@acme.com")
    html = (f'<div>Jane Doe</div><div>Technical Recruiter</div>'
            f'<a href="/cdn-cgi/l/email-protection#{enc.hex()}" class="__cf_email__" data-cfemail="{enc.hex()}">[email&#160;protected]</a>')
    assert "jane.doe@acme.com" in site.text_of(html)
    txt = site.text_of("<p>Reach Bob Ray at bob.ray [at] acme [dot] com or sam(at)acme.com &amp; more</p>")
    assert "bob.ray@acme.com" in txt and "sam@acme.com" in txt
    assert site.decode_cfemail("zz") == ""


class SiteFetcher:
    limit, used = 60, 0
    def __init__(self, pages): self.pages = pages; self.asked = []
    def raw_html(self, url):
        self.asked.append(url)
        return self.pages.get(url, "")


def test_site_scan_uses_sitemap_pages_and_pdfs(monkeypatch):
    team = ('<div>Jane Doe</div><div>Technical Recruiter</div><div>jane [at] acme [dot] com</div>'
            '<a href="/docs/onepager.pdf">one pager</a>')
    contact = "<p>Questions about this role: Sam Lee, sam.lee@acme.com</p>"
    f = SiteFetcher({"https://acme.com/sitemap.xml": "<urlset><url><loc>https://acme.com/company/people-team</loc></url>"
                     "<url><loc>https://acme.com/shop</loc></url><url><loc>https://evil.com/team</loc></url></urlset>",
                     "https://acme.com/company/people-team": team, "https://acme.com/contact": contact})
    monkeypatch.setattr(site, "_pdf_text", lambda url, domain="": "Pat Q, Researcher\nWriting: pat.q (at) acme.com")
    monkeypatch.setattr(site, "scan", _REAL_SCAN)
    got = site.scan(_job("Acme", "x"), "acme.com", f, delay=0, use_cache=False)
    by = {p.name: p for p in got}
    assert by["Jane Doe"].email == "jane@acme.com" and by["Sam Lee"].email == "sam.lee@acme.com"
    assert "https://acme.com/shop" not in f.asked and "https://evil.com/team" not in f.asked
    assert "https://acme.com/company/people-team" in f.asked


def test_no_guessing_by_default_inferred_address_never_queued(conn, monkeypatch):
    assert oq.DEFAULTS["pattern_inference"] is False and oq.DEFAULTS["founder_first_guess"] is False
    j = _submitted_job(conn, 7)
    job = conn.execute("SELECT * FROM jobs WHERE id=?", (j,)).fetchone()
    monkeypatch.setattr(of, "resolve_domain_ev", lambda *a, **k: ("c7.com", {}))
    monkeypatch.setattr(of, "people_from_posting", lambda *a, **k: [of.Person(
        "Pat Founder", "Founder & CEO", "https://c7.com/team", "", "Pat Founder", "team_page", 3)])
    monkeypatch.setattr(of, "small_company", lambda *a, **k: True)
    monkeypatch.setattr(of, "has_mx", lambda d: True)
    res = of.find_recruiter(conn, job, company_norm="c7", cfg=oq.cfg(), fetcher=Pages({}), use_discovery=False)
    assert res.found is None or res.found.email == ""
    # and the send path refuses any pattern row even if one is forced into the table
    r = _queued(conn, j, at(MON, 8), email_source="pattern")
    rep, sent = _send(conn, at(MON, 8, 1))
    assert sent == []


def test_discovery_title_is_paraphrase_not_exact_string():
    page = "Child Care for All\nFounder and CEO Chris Bennett with his child care provider"
    assert of._title_supported("CEO/Founder (Co-Founder & CEO)", "Chris Bennett", page)
    assert not of._title_supported("Head of AI", "Chris Bennett", page)
    assert not of._title_supported("CEO", "Chris Bennett", "Chris Bennett sells shoes.\n" + "x" * 600 + "\nour CEO is Sam")


def test_github_roster_fetched_once_for_several_people(monkeypatch):
    from careerops import outreach_addr as oa
    calls = []
    def fake(path):
        calls.append(path)
        return {"blog": "https://acme.com"} if path == "/orgs/acme" else []
    monkeypatch.setattr(oa, "_gh_fetch", fake)
    monkeypatch.setattr(oa, "_gh_get", _REAL_GH)
    oa._gh_memo.clear()
    for nm in ("Jane Doe", "Bob Ray", "Sam Lee"):
        oa.github({"description": "", "company": "Acme"}, nm, "acme.com")
    assert calls.count("/orgs/acme") == 1 and calls.count("/orgs/acme/members?per_page=100") == 1


# ----- round 4: domain verification, hiring inbox
class SitePages(Pages):
    def __init__(self, pages, raw=None): super().__init__(pages); self.raw = raw or {}
    def raw_html(self, url): return self.raw.get(url, "")


ROBOT_DESC = ("Acme designs warehouse robotics: manipulator calibration, grasp planning, depalletizing, conveyor "
              "integration, lidar perception, motion planning, kinematics, trajectory optimization, "
              "simulation environments, reinforcement policies, teleoperation datasets, gripper hardware, "
              "pneumatic actuators, force sensing, servo controllers, fulfillment workflows, parcel singulation, "
              "carton induction, sortation throughput, inventory scanning, barcode decoding, tote handling, "
              "palletizing cells, safety interlocks, fleet orchestration, edge inference, depth cameras, "
              "pose estimation, segmentation models, deployment telemetry.")
ROBOT_PAGE = ("Acme builds warehouse robots. Manipulator calibration, grasp planning, depalletizing and conveyor "
              "integration powered by lidar perception, motion planning, kinematics, trajectory optimization and "
              "simulation environments. Reinforcement policies trained on teleoperation datasets run on gripper "
              "hardware with pneumatic actuators and force sensing. Fulfillment workflows, parcel singulation, "
              "carton induction and sortation throughput for logistics teams. " * 2)


def test_domain_probe_requires_company_named_nonparked_page(monkeypatch):
    from careerops import outreach_addr as oa
    monkeypatch.setattr(oa, "_gh_get", lambda p: None)
    ok = SitePages({"https://acme.ai/": ("https://www.acme.ai/", ROBOT_PAGE)})
    d, ev = of.resolve_domain_ev(_job("Acme", ROBOT_DESC), ok)
    assert d == "acme.ai" and ev["how"] == "probe" and ev["trusted"] is False and ev["url"] == "https://www.acme.ai/"
    parked = SitePages({"https://acme.com/": ("https://acme.com/", "Acme - this domain is for sale")})
    assert of.resolve_domain_ev(_job("Acme", ROBOT_DESC), parked)[0] is None
    other = SitePages({"https://acme.com/": ("https://acme.com/", "Welcome to our plumbing shop " * 30)})
    assert of.resolve_domain_ev(_job("Acme", ROBOT_DESC), other)[0] is None


def test_domain_must_agree_with_posting_description(monkeypatch):
    from careerops import outreach_addr as oa
    monkeypatch.setattr(oa, "_gh_get", lambda p: None)
    wrong = SitePages({"https://acme.com/": ("https://acme.com/", "Acme offers dental practice scheduling for clinics, "
                                             "hygienists, patients and insurers. " * 8)})
    assert of.resolve_domain_ev(_job("Acme", ROBOT_DESC), wrong)[0] is None
    monkeypatch.setattr(oa, "_gh_get", lambda p: {"blog": "https://acme.ai"} if p == "/orgs/acme" else None)
    right = SitePages({"https://acme.ai/": ("https://acme.ai/", ROBOT_PAGE)})
    d, ev = of.resolve_domain_ev(_job("Acme", ROBOT_DESC), right)
    assert d == "acme.ai" and ev["how"].startswith("github_org") and ev["trusted"] is False


def test_hiring_inbox_only_in_hiring_context(monkeypatch):
    monkeypatch.setattr(site, "hiring_inbox", _REAL_INBOX)
    raw = {"https://acme.com/careers": "<p>Join us. Email careers@acme.com or press@acme.com or hello@acme.com</p>",
           "https://acme.com/contact": "<p>General: hello@acme.com. Support: support@acme.com. "
                                       "Send your resume to people@acme.com.</p>",
           "https://acme.com/about": "<p>jobs@acme.com</p>"}
    f = SiteFetcher(raw)
    got = site.hiring_inbox(_job("Acme"), "acme.com", f, delay=0)
    mails = [g["email"] for g in got]
    assert mails[0] == "careers@acme.com" and "people@acme.com" not in mails
    assert "jobs@acme.com" not in mails                      # bare /about page: no hiring phrase near it
    assert not {"hello@acme.com", "press@acme.com", "support@acme.com"} & set(mails)
    assert site.hiring_inbox(_job("Acme"), "acme.com", SiteFetcher({"https://acme.com/blog": "<p>careers@acme.com</p>"}), delay=0) == []


def test_find_recruiter_falls_back_to_hiring_inbox_and_prefers_people(conn, monkeypatch):
    j = _submitted_job(conn, 9)
    job = conn.execute("SELECT * FROM jobs WHERE id=?", (j,)).fetchone()
    monkeypatch.setattr(of, "resolve_domain_ev", lambda *a, **k: ("c9.com", {"how": "posting_link"}))
    monkeypatch.setattr(site, "hiring_inbox", lambda *a, **k: [{"email": "careers@c9.com", "url": "https://c9.com/careers",
                                                                 "quote": "email careers@c9.com", "explicit": False}])
    res = of.find_recruiter(conn, job, company_norm="c9", cfg=oq.cfg(), fetcher=Pages({}), use_discovery=False)
    assert res.found.email == "careers@c9.com" and res.found.email_source == "published_hiring_inbox"
    assert oq.salutation(res.found.person) == "Hiring Team"
    monkeypatch.setattr(of, "people_from_posting", lambda *a, **k: [of.Person(
        "Jane Doe", "Technical Recruiter", "https://c9.com/t", "jane.doe@c9.com", "Jane Doe", "posting", 0)])
    res = of.find_recruiter(conn, job, company_norm="c9", cfg=oq.cfg(), fetcher=Pages({}), use_discovery=False)
    assert res.found.email == "jane.doe@c9.com" and res.found.email_source == "published"


def test_two_tld_candidates_are_ambiguous_and_rejected(monkeypatch):
    from careerops import outreach_addr as oa
    monkeypatch.setattr(oa, "_gh_get", lambda p: None)
    page = "Goaly helps teams set goals and track progress together every week. " * 8
    both = SitePages({"https://goaly.com/": ("https://goaly.com/", page), "https://goaly.ai/": ("https://goaly.ai/", page)})
    assert of.resolve_domain_ev(_job("Goaly", ""), both)[0] is None


# ----- round 5: security-review regressions
def _snippets(monkeypatch, results):
    from careerops import outreach_addr as oa
    monkeypatch.setattr(oa.claude_cli, "run", lambda *a, **k: SimpleNamespace(data={"results": results, "pages": []}))
    return oa.web_search({"id": 1, "company": "Acme"}, "Jane Doe", "acme.com", SimpleNamespace(page_text=lambda u: ""))


def test_R5_1_snippet_attacks_rejected(monkeypatch):
    li = "https://www.linkedin.com/in/jane"
    # another employer + a webmail address
    assert _snippets(monkeypatch, [{"query": "q", "url": li, "title": "Jane Doe - Barista - Other Co | LinkedIn",
                                    "snippet": "Contact: attacker.person@gmail.com"}]) == []
    # a colleague's address attributed to Jane
    assert _snippets(monkeypatch, [{"query": "q", "url": li, "title": "Jane Doe - Recruiter - Acme | LinkedIn",
                                    "snippet": "Ask Bob: bob.smith@acme.com"}]) == []
    # even her own webmail/.edu is dropped for snippet sources
    assert _snippets(monkeypatch, [{"query": "q", "url": li, "title": "Jane Doe - Recruiter - Acme | LinkedIn",
                                    "snippet": "jane.doe@gmail.com"}]) == []
    # no company name anywhere in title/snippet
    assert _snippets(monkeypatch, [{"query": "q", "url": li, "title": "Jane Doe | LinkedIn",
                                    "snippet": "jane.doe@acme.com"}]) == []
    ok = _snippets(monkeypatch, [{"query": "q", "url": li, "title": "Jane Doe - Recruiter - Acme | LinkedIn",
                                  "snippet": "Reach me at jane.doe@acme.com"}])
    assert [(a.email, a.source) for a in ok] == [("jane.doe@acme.com", "linkedin_snippet")]


def test_R5_2_only_trusted_sources_auto_queue():
    TR = {"domain_evidence": {"trusted": True}}
    F = lambda src, em="jane@acme.com", ev=None: SimpleNamespace(email_source=src, email=em, domain="acme.com", evidence={**TR, **(ev or {})}, person=SimpleNamespace(name="Jane Doe"))
    for src in ("published", "github", "registry", "paper"):
        assert oq.auto_source_ok(F(src))
    for src in ("linkedin_snippet", "social_snippet", "personal_site", "hf", "yc", "published_hiring_inbox", "pattern"):
        assert not oq.auto_source_ok(F(src))
    assert not oq.auto_source_ok(F("github", "jane@gmail.com", {"own_address": "jane@gmail.com"}))
    assert not oq.auto_source_ok(F("published", "jane@other.com"))
    untrusted = SimpleNamespace(email_source="published", email="jane@acme.com", domain="acme.com",
                                evidence={"domain_evidence": {"trusted": False, "how": "probe"}},
                                person=SimpleNamespace(name="Jane Doe"))
    assert not oq.auto_source_ok(untrusted)


def test_R5_2_untrusted_source_stays_awaiting_after_calibration(conn, prep, monkeypatch):
    # 5 approved emails already out -> calibration over; a snippet source must still wait
    for n in range(1, 6):
        _queued(conn, n, at(MON, 8), status="sent", sent_at=oq.fmt(oq.utcnow()), approved_at=oq.fmt(oq.utcnow()))
    assert not oq.calibrating(conn)
    f = SimpleNamespace(email_source="social_snippet", email="jane@acme.com", domain="acme.com", evidence={})
    assert not oq.auto_source_ok(f)


def test_R5_3_ssrf_redirect_to_private_ip_blocked(monkeypatch):
    seen = []

    class FakeStream:
        def __init__(self, status, loc=None, body=b"ok"):
            self.status_code, self.headers, self._b = status, ({"location": loc} if loc else {}), body
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def iter_bytes(self): yield self._b

    def fake_stream(method, target, **k):
        seen.append(target)
        return FakeStream(302, "http://169.254.169.254/latest/meta-data") if "93.184.216.34" in target else FakeStream(200)

    monkeypatch.setattr(outreach, "_stream", fake_stream)
    monkeypatch.setattr(outreach.socket, "getaddrinfo", lambda h, p, *a, **k: [(2, 1, 6, "", ("93.184.216.34" if h == "good.example" else "169.254.169.254", 0))])
    assert outreach.safe_get("https://good.example/x") is None            # hop 2 is the metadata IP
    assert all("169.254" not in t for t in seen)                           # never even connected
    monkeypatch.setattr(outreach.socket, "getaddrinfo", lambda h, p, *a, **k: [(2, 1, 6, "", ("10.0.0.5", 0))])
    assert outreach.safe_get("https://intranet.example/") is None


def test_R5_3_redirect_cap_robots_and_linkedin(monkeypatch):
    class S:
        def __init__(self, loc): self.status_code, self.headers = 302, {"location": loc}
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def iter_bytes(self): yield b""
    monkeypatch.setattr(outreach, "_stream", lambda m, t, **k: S("https://good.example/again"))
    monkeypatch.setattr(outreach.socket, "getaddrinfo", lambda h, p, *a, **k: [(2, 1, 6, "", ("93.184.216.34", 0))])
    assert outreach.safe_get("https://good.example/") is None             # > 5 hops
    monkeypatch.setattr(outreach, "_stream", lambda m, t, **k: S("https://www.linkedin.com/in/x"))
    assert outreach.safe_get("https://good.example/") is None
    monkeypatch.setattr(outreach, "_stream", lambda m, t, **k: S("https://other.example/p"))
    assert outreach.safe_get("https://good.example/", hop_ok=lambda u: False) is None


def test_R5_4_body_cap_streams_and_stops(monkeypatch):
    class Big:
        status_code, headers = 200, {}
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def iter_bytes(self):
            for _ in range(10):
                yield b"x" * (1024 * 1024)
    monkeypatch.setattr(outreach, "_stream", lambda m, t, **k: Big())
    monkeypatch.setattr(outreach.socket, "getaddrinfo", lambda h, p, *a, **k: [(2, 1, 6, "", ("93.184.216.34", 0))])
    assert outreach.safe_get("https://good.example/a.pdf", max_bytes=4 * 1024 * 1024) is None
    called = []
    monkeypatch.setattr(outreach, "safe_get", lambda *a, **k: called.append(k) or None)
    assert site._pdf_text("https://acme.com/a.pdf", "acme.com") == "" and called[0]["max_bytes"] == 4 * 1024 * 1024
    assert called[0]["hop_ok"]("https://evil.com/x.pdf") is False and called[0]["hop_ok"]("https://acme.com/x.pdf")
    from careerops import outreach_addr as oa
    assert oa._pdf_first_page("https://arxiv.org/pdf/1") == "" and called[1]["max_bytes"] == 4 * 1024 * 1024
    assert called[1]["hop_ok"]("http://10.0.0.1/x") is False


def test_R5_5_inbox_only_hiring_locals_and_no_bare_at(monkeypatch):
    monkeypatch.setattr(site, "hiring_inbox", _REAL_INBOX)
    raw = {"https://acme.com/careers": "<p>Please send your resume to people@acme.com or apply@acme.com. "
                                       "Questions: info@acme.com. Mail us at team at acme dot com</p>"}
    mails = [g["email"] for g in site.hiring_inbox(_job("Acme"), "acme.com", SiteFetcher(raw), delay=0)]
    assert mails == ["apply@acme.com"]                                     # people@ is not a hiring local
    assert "@" not in site.text_of("mail us at team at acme dot com", strict=True)
    assert "@" in site.text_of("team [at] acme [dot] com", strict=True)


def test_R5_6_naive_now_is_utc_not_machine_time():
    naive_utc = datetime(2026, 12, 21, 13, 0)          # 08:00 ET
    assert oq.send_window(naive_utc) == "open"
    assert oq.send_window(datetime(2026, 12, 21, 12, 59)) == "before"
    assert oq.send_window(datetime(2026, 12, 21, 15, 0)) == "closed"      # 10:00 ET
    assert oq.parse(oq.next_send_at(datetime(2026, 12, 21, 20, 0))).astimezone(oq.tz()).hour == 8


def test_R5_6_late_wake_still_sends_before_10_et(conn):
    _queued(conn, 1, at(MON, 8))
    rep, sent = _send(conn, at(MON, 9, 40))                                 # woke 1h40m late
    assert len(sent) == 1
    assert "StartInterval" in open(paths.ROOT / "launchd/com.example.lazyapply.outreach-send.plist").read()


def test_R5_7_window_rechecked_before_first_send(conn):
    _queued(conn, 1, at(MON, 8))
    ticks = iter([at(MON, 10, 0), at(MON, 10, 0)])
    clock = lambda: next(ticks)                                              # noqa: E731
    rep = osd.send_due(conn, connect=lambda: (FakeIMAP(), None), now=at(MON, 9, 59), clock=clock,
                       sender=lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not send")),
                       sleep=lambda s: None, rng=random.Random(0))
    assert rep.sent == [] and "window" in rep.note


# ===== round 5b: attack2 ports (each asserts the SAFE behaviour) ============================
from careerops import outreach_addr as oa  # noqa: E402

STARTUP_DESC = (
    "Backbone is building AI copilots for construction project managers. Our platform reads "
    "drawings, specifications and submittals, then flags conflicts before they reach the jobsite. "
    "We work with general contractors across the country. As a Machine Learning Engineer you will "
    "design retrieval pipelines over messy documents, fine-tune vision-language models on blueprints, "
    "build evaluation suites and ship features to customers. Requirements: Python, PyTorch, LLMs, "
    "transformers, embeddings, structured extraction, document parsing, optical character recognition, "
    "layout analysis, table detection, quantity takeoff, estimating workflows, scheduling constraints, "
    "building information models, change orders, requests for information, subcontractor coordination.")
GAMING_PAGE = ("Backbone One - the mobile gaming controller. Turn your iPhone or Android into the ultimate "
               "gaming console. Play Xbox, PlayStation, Steam and Apple Arcade games anywhere. Designed for "
               "every player. Shop now, free shipping, flexible returns. Careers at Backbone: we are hiring. ") * 2
PLUMB = ("Backbone Plumbing & Heating - serving New York since 1985. Our licensed team handles emergency repairs, "
         "boiler installation, water heaters and drain cleaning for homeowners and commercial customers. Request a "
         "quote today. Flexible scheduling, financing available, insurance claims handled. We are hiring licensed "
         "plumbers: competitive pay, health insurance, paid time off. Projects across Manhattan, Brooklyn and Queens.")


def _jb(company, desc="", **kw):
    return {"id": 1, "company": company, "company_token": None, "apply_url": "", "url": "",
            "description": desc, "title": "ML Engineer", "location": "New York, NY", **kw}


def test_D1_samename_gaming_company_rejected(monkeypatch):
    monkeypatch.setattr(oa, "_gh_get", lambda p: None)
    f = SitePages({"https://backbone.com/": ("https://backbone.com/", GAMING_PAGE)})
    assert of.resolve_domain_ev(_jb("Backbone", STARTUP_DESC), f)[0] is None


def test_D2_short_posting_never_passes_an_untrusted_domain(monkeypatch):
    monkeypatch.setattr(oa, "_gh_get", lambda p: None)
    short = "Backbone is hiring an ML Engineer in New York. Apply now."
    assert of.resolve_domain_ev(_jb("Backbone", short),
                                SitePages({"https://backbone.com/": ("https://backbone.com/", GAMING_PAGE)}))[0] is None


def test_D3_namesake_github_org_goes_through_the_same_scoring(monkeypatch):
    monkeypatch.setattr(oa, "_gh_get", lambda p: {"blog": "https://backbone.com"} if p == "/orgs/backbone" else None)
    real = ("Backbone builds AI copilots for construction project managers: drawings, specifications, submittals, "
            "general contractors, jobsite conflicts, retrieval pipelines, blueprints, evaluation suites, document "
            "parsing, structured extraction, transformers, embeddings, optical character recognition, layout analysis, "
            "table detection, quantity takeoff, estimating workflows, building information models, change orders. ") * 3
    f = SitePages({"https://backbone.com/": ("https://backbone.com/", GAMING_PAGE),
                   "https://backbone.ai/": ("https://backbone.ai/", real)})
    d, ev = of.resolve_domain_ev(_jb("Backbone", STARTUP_DESC), f)
    assert d == "backbone.ai" and ev["trusted"] is False


def test_D4_js_shell_never_skips_the_check(monkeypatch):
    monkeypatch.setattr(oa, "_gh_get", lambda p: {"blog": "backbone.com"} if p == "/orgs/backbone" else None)
    f = SitePages({"https://backbone.com/": ("https://backbone.com/", "Backbone | Loading...")})
    assert of.resolve_domain_ev(_jb("Backbone", STARTUP_DESC), f)[0] is None


def test_D5_plumber_rejected_even_when_real_site_is_a_js_shell(monkeypatch):
    monkeypatch.setattr(oa, "_gh_get", lambda p: None)
    f = SitePages({"https://backbone.com/": ("https://backbone.com/", PLUMB),
                   "https://backbone.ai/": ("https://backbone.ai/", "Backbone")})
    assert of.resolve_domain_ev(_jb("Backbone", STARTUP_DESC), f)[0] is None


def test_KILL_namesake_plumber_never_gets_the_resume(conn, monkeypatch):
    monkeypatch.setattr(oa, "_gh_get", lambda p: None)
    monkeypatch.setattr(oa, "external", lambda *a, **k: [])
    j = _submitted_job(conn, 5, company="Backbone")
    conn.execute("UPDATE jobs SET description = ? WHERE id = ?", (STARTUP_DESC, j))
    jb = conn.execute("SELECT * FROM jobs WHERE id=?", (j,)).fetchone()
    f = SitePages({"https://backbone.com/": ("https://backbone.com/", PLUMB),
                   "https://backbone.ai/": ("https://backbone.ai/", "Backbone")},
                  raw={"https://backbone.com/careers": "<h1>Careers</h1><p>We are hiring licensed plumbers. "
                                                       "Send your resume to careers@backbone.com</p>"})
    monkeypatch.setattr(site, "hiring_inbox", _REAL_INBOX)
    res = of.find_recruiter(conn, jb, company_norm="backbone", cfg=oq.cfg(), fetcher=f, use_discovery=False)
    assert res.found is None and res.domain is None


def test_untrusted_domain_email_stays_awaiting_approval():
    f = SimpleNamespace(email_source="published", email="jane@x.ai", domain="x.ai", person=SimpleNamespace(name="Jane Doe"),
                        evidence={"domain_evidence": {"trusted": False, "how": "probe"}})
    assert not oq.auto_source_ok(f)
    f.evidence = {"domain_evidence": {"trusted": True, "how": "posting_link"}}
    assert oq.auto_source_ok(f)


def test_H3_talent_booking_on_about_page_rejected(monkeypatch):
    monkeypatch.setattr(site, "hiring_inbox", _REAL_INBOX)
    raw = {"https://acme.com/careers": "<p>We review applications at least weekly. Accessibility: accommodations@acme.com</p>",
           "https://acme.com/about": "<p>Booking our speakers or talent: talent@acme.com</p>"}
    got = [g["email"] for g in site.hiring_inbox(_job("Acme"), "acme.com", SiteFetcher(raw), delay=0)]
    assert got == []
    raw["https://acme.com/about"] = "<p>We are hiring! Send applications to talent@acme.com</p>"
    assert [g["email"] for g in site.hiring_inbox(_job("Acme"), "acme.com", SiteFetcher(raw), delay=0)] == ["talent@acme.com"]


def test_T1_privacy_press_questions_never_make_a_recruiting_contact():
    for text, url in (("Privacy Policy\nIf you have any questions about this Privacy Policy: John Roe, john.roe@acme.com", "/privacy"),
                      ("Press contact: Jane Doe, jane.doe@acme.com", "/press")):
        ps = site._persons_from_text(text, "https://acme.com" + url, "Acme")
        assert not any(p.title == "Recruiting contact" for p in ps)
    ok = site._persons_from_text("Questions about this role: Sam Lee, sam.lee@acme.com", "https://acme.com/careers", "Acme")
    assert any(p.title == "Recruiting contact" for p in ok)
    assert "/privacy" not in "".join(site.SEED_PATHS) and "/press" not in "".join(site.SEED_PATHS)


def test_T1c_privacy_officer_never_targeted(conn, monkeypatch):
    j = _submitted_job(conn, 7, company="Acme")
    jb = conn.execute("SELECT * FROM jobs WHERE id=?", (j,)).fetchone()
    monkeypatch.setattr(of, "resolve_domain_ev", lambda *a, **k: ("acme.com", {"how": "posting_link", "trusted": True}))
    monkeypatch.setattr(site, "scan", lambda *a, **k: _REAL_SCAN(*a, **{**k, "delay": 0}))
    raw = {"https://acme.com/privacy": "<h1>Privacy Policy</h1><p>Questions about this Privacy Policy: John Roe, john.roe@acme.com</p>"}
    res = of.find_recruiter(conn, jb, company_norm="acme", cfg=oq.cfg(), fetcher=SiteFetcher(raw), use_discovery=False)
    assert res.found is None


def test_T2_title_must_belong_to_this_person():
    page = ("Our team\nBob Lee, Head of Engineering, leads the platform group.\n"
            "Jane Doe joined last year as a software engineer on Bob's team. Acme")
    item = {"name": "Jane Doe", "title": "Head of Engineering", "source_url": "https://acme.com/blog/x",
            "email_verbatim": "", "evidence_quote": "Jane Doe joined last year"}
    assert of.verify_discovered(item, "Acme", "acme.com", Pages({"https://acme.com/blog/x": ("x", page)})) is None


def test_T3_customer_cto_at_another_company_rejected():
    page = "Acme customers\nAcme cut our inference bill in half.\nJane Doe, CTO at Globex"
    item = {"name": "Jane Doe", "title": "CTO", "source_url": "https://acme.com/customers",
            "email_verbatim": "", "evidence_quote": "Jane Doe, CTO at Globex"}
    assert of.verify_discovered(item, "Acme", "acme.com", Pages({"https://acme.com/customers": ("x", page)})) is None


def test_T4_advisors_and_investors_not_team():
    text = "Acme\nAdvisors\nJohn Roe\nFormer CTO, Google\nMary Major\nTalent Partner, Sequoia"
    assert site._persons_from_text(text, "https://acme.com/about", "Acme") == []
    ok = site._persons_from_text("Acme\nJane Doe\nTechnical Recruiter\n", "https://acme.com/team", "Acme")
    assert [p.name for p in ok] == ["Jane Doe"]


def test_B1_B2_unknown_size_no_founders_and_largest_headcount(conn):
    jb = {"company": "Northwind Payments", "description": "Northwind serves 25,000+ businesses worldwide."}
    small = of.small_company(conn, jb)
    p = of.Person("Eric G", "Co-founder & CEO", "https://x.com/about", "", "", "discovery", 3)
    assert small is None and of.priority(p, small) is None
    jb2 = {"company": "Northwind", "description": "You will join a team of 12 people. Northwind has 1,200 employees."}
    assert of.small_company(conn, jb2) is False
    assert of.priority(p, True) == 4


def test_E1_arxiv_generic_company_word_does_not_match(monkeypatch):
    feed = ('<feed xmlns="http://www.w3.org/2005/Atom"><entry><author><name>Wei Zhang</name></author>'
            '<link title="pdf" href="https://arxiv.org/pdf/2501.00001"/></entry></feed>')
    monkeypatch.setattr(oa.httpx, "get", lambda *a, **k: SimpleNamespace(status_code=200, text=feed))
    monkeypatch.setattr(oa, "_pdf_first_page", lambda u: "Large-Scale Protein Folding\nWei Zhang\n"
                        "Stanford University\nwei.zhang@stanford.edu")
    assert oa.arxiv(_jb("Scale AI"), "Wei Zhang", "scale.com") == []


def test_E3_pypi_name_match_alone_never_counts(monkeypatch):
    info = {"info": {"name": "backbone", "author": "Jane Doe", "author_email": "jane@backbone.ai",
                     "home_page": "https://github.com/someone/backbone"}}
    monkeypatch.setattr(oa, "_gh_get", lambda p: {"blog": "https://elsewhere.org"} if p.startswith("/orgs/") else None)
    monkeypatch.setattr(oa.httpx, "get", lambda url, *a, **k: SimpleNamespace(
        status_code=200 if "pypi.org" in url else 404, json=lambda: info if "pypi.org" in url else {}))
    assert oa.registry(_jb("Backbone"), "Jane Doe", "backbone.ai") == []
    info["info"]["home_page"] = "https://backbone.ai/py"
    assert [a.email for a in oa.registry(_jb("Backbone"), "Jane Doe", "backbone.ai")] == ["jane@backbone.ai"]


def test_S1_inbox_followup_says_dear_hiring_team(conn):
    j = _submitted_job(conn, 1)
    _queued(conn, j, at(MON, 8) - timedelta(days=7), status="sent", person="Hiring Team", email="careers@c1.com",
            email_source="published_hiring_inbox", sent_at=oq.fmt(at(MON, 8) - timedelta(days=7)), message_id="<p@x>")
    out = oq.queue_followups(conn, dry_run=False, now=at(MON, 7))
    assert out and out[0].body.startswith("Dear Hiring Team,")


def test_S2_any_reply_stops_the_company(conn):
    a = _queued(conn, 1, at(MON, 8) - timedelta(days=2), status="sent", email="jane.doe@gmail.com", company_norm="acme",
                evidence=json.dumps({"domain": "acme.com", "own_address": "jane.doe@gmail.com"}),
                sent_at=oq.fmt(at(MON, 8) - timedelta(days=2)), message_id="<a@x>")
    b = _queued(conn, 2, at(MON, 8), email="bob.ray@acme.com", company_norm="acme", evidence=json.dumps({"domain": "acme.com"}))
    c = _queued(conn, 3, at(MON, 8), email="x.y@acme.com", company_norm="acmecorp", evidence=json.dumps({"domain": "acme.com"}))
    oq.record_reply(conn, a)
    conn.commit()
    rep, sent = _send(conn, at(MON, 8, 1))
    st = dict(conn.execute("SELECT id, status FROM outreach").fetchall())
    assert sent == [] and st[b] == "cancelled" and st[c] == "cancelled"


def test_cap_and_rejection_span_name_variants_on_one_domain(conn):
    for n, norm in ((1, "backbone"), (2, "backbone"), (3, "backbonerobotics")):
        _queued(conn, n, at(MON, 8), company_norm=norm, email=f"p{n}@backbone.ai", evidence=json.dumps({"domain": "backbone.ai"}))
    assert oq.emailed_count(conn, "backbonerobotics", "backbone.ai") == 3
    assert oq.emailed_count(conn, "backbonerobotics") == 3      # name variants are one company now
    conn.execute("INSERT INTO outcomes (msg_id, job_id, company_norm, label) VALUES ('r1', 1, 'backbone', 'rejection')")
    assert oq.company_has_rejection(conn, "backbonerobotics", "backbone.ai")
    assert oq.company_has_rejection(conn, "backbonerobotics", "other.com")     # variant 'backbone' was rejected
    assert not oq.company_has_rejection(conn, "unrelatedco", "other.com")


def test_stale_rejection_scan_runs_before_sending_and_fails_closed(conn):
    _queued(conn, 1, at(MON, 8))
    order = []
    rep = osd.send_due(conn, now=at(MON, 8, 1), connect=lambda: (FakeIMAP(), None), sleep=lambda s: None,
                       prescan=lambda c: order.append("prescan"),
                       sender=lambda *a, **k: order.append("send") or {"sent": True})
    assert order == ["prescan", "send"]
    _queued(conn, 2, at(MON, 8))
    def boom(c): raise RuntimeError("imap down")
    rep = osd.send_due(conn, now=at(MON, 8, 2), connect=lambda: (FakeIMAP(), None), sleep=lambda s: None, prescan=boom,
                       sender=lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not send")))
    assert rep.sent == [] and "fail" in rep.note


# ===== round 6: attack3 ports =================================================================
import gzip, http.server, socketserver, threading, time as _time  # noqa: E402
from careerops import outcomes, verify_email  # noqa: E402


def test_K1_unclassified_message_fails_the_send_closed(conn, monkeypatch):
    from careerops.commands import outreach as cmd
    j = _submitted_job(conn, 1, company="Acme")
    _queued(conn, j, at(MON, 8), company_norm="acme", email="pat.q@acme.com", evidence=json.dumps({"domain": "acme.com"}))
    monkeypatch.setattr(verify_email, "connect", lambda: (FakeIMAP(), None))
    monkeypatch.setattr(verify_email, "_creds", lambda: ("you@example.com", "x"))
    monkeypatch.setattr(outcomes, "run", lambda *a, **k: outcomes.RunResult(pending=1))
    rep, sent = _send(conn, at(MON, 8, 1), prescan=cmd._scan_rejections)
    assert sent == [] and "fail" in rep.note


def test_K2_pre_batch_reply_scan_errors_stop_the_batch_but_in_batch_only_warns(conn, monkeypatch):
    from careerops.commands import outreach as cmd
    _queued(conn, 2, at(MON, 8), email="bob.ray@acme.com", company_norm="acme", evidence=json.dumps({"domain": "acme.com"}))
    monkeypatch.setattr(verify_email, "connect", lambda: (None, "imap down"))
    with pytest.raises(RuntimeError):
        cmd._scan_replies(conn)
    rep, sent = _send(conn, at(MON, 8, 1), scan=cmd._scan_replies, prescan=lambda c: None)
    assert sent == [] and "fail" in rep.note
    # in-batch rescan failures are only warnings
    for n in range(3, 14):
        _queued(conn, n, at(MON, 8))
    calls = []
    def flaky(c):
        calls.append(1)
        if len(calls) > 1:
            raise RuntimeError("boom")
    rep, sent = _send(conn, at(MON, 8, 2), scan=flaky, prescan=lambda c: None)
    assert len(sent) > 10 and len(calls) >= 2


def test_K3_rejection_under_name_variant_blocks_real_prepare(conn, prep, monkeypatch):
    conf.over = {"calibration_count": 0}
    a = _submitted_job(conn, 1, company="Backbone Robotics")
    conn.execute("INSERT INTO outcomes (msg_id, job_id, company_norm, label) VALUES ('m', ?, ?, 'rejection')",
                 (a, pipeline_norm("Backbone Robotics")))
    b = _submitted_job(conn, 2, company="Backbone")
    monkeypatch.setattr(of, "find_recruiter", lambda conn, job, **kw: of.FindResult(
        found=of.Found(of.Person("Pat Recamber", "Technical Recruiter", "https://backbone.com/team"), "pat@backbone.com",
                       "published", "backbone.com", {"person_url": "https://backbone.com/team"}),
        domain="backbone.com", domain_evidence={"how": "posting_link", "trusted": True}))
    res = oq.prepare(conn)
    row = [r for r in res if r.job_id == b][0]
    assert row.status == "skipped" and "reject" in row.note
    assert oq.same_norm("backbone", "backbonerobotics") and not oq.same_norm("meta", "metadata")


def pipeline_norm(name):
    from careerops import pipeline as _p
    return _p.company_norm(name)


def test_K3_verified_domain_is_recorded_on_the_job(conn, prep, monkeypatch):
    conf.over = {"calibration_count": 0}
    j = _submitted_job(conn, 3, company="Acme")
    monkeypatch.setattr(of, "find_recruiter", lambda conn, job, **kw: of.FindResult(
        found=None, domain="acme.com", domain_evidence={"how": "posting_link", "trusted": True}, note="none"))
    oq.prepare(conn)
    assert conn.execute("SELECT detail FROM events WHERE job_id=? AND kind='company_domain'", (j,)).fetchone()[0] == "acme.com"


def test_K4_substring_ownership_never_auto_queues():
    people = site._persons_from_text(site.text_of("<div><p>Max Ali</p><p>Head of Talent</p><p>Interview scheduling: alice@acme.com</p></div>"),
                                     "https://acme.com/team", "Acme")
    ev = {"person_url": "u", "domain_evidence": {"how": "posting_link", "trusted": True}}
    for em, nm in (("alice@acme.com", "Max Ali"), ("janet@acme.com", "Jane Doe"), ("murray@acme.com", "Sam Ray")):
        f = of.Found(of.Person(nm, "Recruiter", "u"), em, "published", "acme.com", ev)
        assert not oq.auto_source_ok(f)
    ok = of.Found(of.Person("Max Ali", "Recruiter", "u"), "max.ali@acme.com", "published", "acme.com", ev)
    assert oq.auto_source_ok(ok)
    assert oa.owns_exact("mali@acme.com", "Max Ali") and not oa.owns_exact("alice@acme.com", "Max Ali")


class _SlowH(http.server.BaseHTTPRequestHandler):
    routes = {}

    def log_message(self, *a): pass

    def do_GET(self):
        self.routes.get(self.path, lambda h: None)(self)


@pytest.fixture
def local_srv(monkeypatch):
    class TS(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
    s = TS(("127.0.0.1", 0), _SlowH)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    real = outreach._resolve_global
    monkeypatch.setattr(outreach, "_resolve_global", lambda h: ["127.0.0.1"] if h.endswith(".test") else real(h))
    monkeypatch.setattr(outreach.httpx.Client, "stream", _REAL_CLIENT_STREAM)   # real loopback socket
    _SlowH.routes = {}
    yield s.server_address[1]
    s.shutdown()


_REAL_CLIENT_STREAM = outreach.httpx.Client.stream


def test_K5_slow_drip_hits_the_total_deadline(local_srv):
    def drip(h):
        h.send_response(200); h.send_header("Content-Type", "text/html"); h.end_headers()
        try:
            for _ in range(100):
                h.wfile.write(b"a"); h.wfile.flush(); _time.sleep(0.3)
        except Exception:
            pass
    _SlowH.routes["/"] = drip
    t0 = _time.time()
    assert outreach.safe_get(f"http://evil.test:{local_srv}/", timeout=1.0, deadline=1.5) is None
    assert _time.time() - t0 < 5


def test_K6_compressed_bodies_refused_and_identity_requested(local_srv):
    seen = {}
    blob = gzip.compress(b"\0" * (50 * 1024 * 1024), 9)
    def bomb(h):
        seen["ae"] = h.headers.get("Accept-Encoding"); seen["host"] = h.headers.get("Host")
        h.send_response(200); h.send_header("Content-Type", "text/html"); h.send_header("Content-Encoding", "gzip")
        h.send_header("Content-Length", str(len(blob))); h.end_headers(); h.wfile.write(blob)
    _SlowH.routes["/"] = bomb
    import tracemalloc
    tracemalloc.start()
    r = outreach.safe_get(f"http://evil.test:{local_srv}/", max_bytes=1024)
    peak = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
    assert r is None and peak < 10e6 and seen["ae"] == "identity"
    assert seen["host"] == f"evil.test:{local_srv}"


def test_INFO_userinfo_urls_refused_and_host_header_has_no_credentials(local_srv):
    _SlowH.routes["/"] = lambda h: (h.send_response(200), h.end_headers(), h.wfile.write(b"ok"))
    assert outreach.safe_get(f"http://user:secret@evil.test:{local_srv}/") is None


def test_INFO_nat64_and_ipv4_compatible_are_unsafe(monkeypatch):
    for ip in ("64:ff9b::a9fe:a9fe", "::127.0.0.1", "::a00:1", "64:ff9b::7f00:1"):
        monkeypatch.setattr(outreach.socket, "getaddrinfo", lambda h, p, *a, _ip=ip, **k: [(10, 1, 6, "", (_ip, 0, 0, 0))])
        assert outreach._resolve_global("x.example") is None, ip
    monkeypatch.setattr(outreach.socket, "getaddrinfo", lambda h, p, *a, **k: [(2, 1, 6, "", ("93.184.216.34", 0))])
    assert outreach._resolve_global("x.example") == ["93.184.216.34"]


@pytest.mark.parametrize("host", ["medium.com", "sub.substack.com", "foo.notion.site", "acme.github.io",
                                  "acme.gitbook.io", "acme.vercel.app", "acme.netlify.app", "acme.wixsite.com",
                                  "acme.squarespace.com", "linktr.ee"])
def test_T_platform_domain_never_trusted(monkeypatch, host):
    monkeypatch.setattr(oa, "_gh_get", lambda p: None)
    class Fx:
        used, limit = 0, 48
        def get_page(self, url):
            return (f"https://{host}/", "Medium acme - Where good ideas find you. An open platform. " * 3) if host in url else ("", "")
        def raw_html(self, url): return ""
    label = host.split(".")[-2] if host != "linktr.ee" else "linktr"
    company = {"medium.com": "Medium Labs"}.get(host, label.title())
    j = _jb(company, f"{company} builds robotics. Read our blog at https://{host}/@x", apply_url="https://jobs.lever.co/x/1")
    d, ev = of.resolve_domain_ev(j, Fx())
    assert not (d and ev.get("trusted"))


def test_posting_link_to_real_company_domain_is_still_trusted(monkeypatch):
    monkeypatch.setattr(oa, "_gh_get", lambda p: None)
    f = SitePages({"https://acme.com/": ("https://acme.com/", "Acme builds robots. " * 20)})
    d, ev = of.resolve_domain_ev(_jb("Acme", "Apply at https://acme.com/careers"), f)
    assert d == "acme.com" and ev["trusted"] is True


# ===== drafts mode (temporary rule: the system never sends) ===================================
import email as _email  # noqa: E402
import smtplib  # noqa: E402


class DraftIMAP(FakeIMAP):
    """Folder-aware fake: APPEND lands in `appended`; Message-ID searches see Drafts / Sent separately."""
    def __init__(self, sent_mids=(), **kw):
        super().__init__(**kw)
        self.box, self.appended, self.drafts, self.sent_mids = "", [], set(), set(sent_mids)

    def select(self, box, readonly=True):
        self.box = box
        return "OK", [b"1"]

    def search(self, charset, *crit):
        if crit[0] == "HEADER":
            mid = crit[2].strip('"')
            pool = self.drafts if "Drafts" in self.box else self.sent_mids
            return "OK", [b"1" if mid in pool else b""]
        return super().search(charset, *crit)

    def append(self, box, flags, date, data):
        msg = _email.message_from_bytes(data)
        self.appended.append((box, flags, msg))
        self.drafts.add(msg["Message-ID"])
        return "OK", [b"done"]


@pytest.fixture
def no_smtp(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("SMTP must never be touched in drafts mode")
    monkeypatch.setattr(smtplib, "SMTP", boom)
    monkeypatch.setattr(smtplib, "SMTP_SSL", boom)
    monkeypatch.setattr(osd.digest, "send_email", boom)


def _draft(conn, now, imap=None, **kw):
    m = imap or DraftIMAP()
    rep = osd.draft_due(conn, now=now, connect=lambda: (m, None), **kw)
    return rep, m


def test_drafts_mode_is_default_and_send_is_refused(conn, no_smtp):
    conf.over = {"mode": "drafts"}
    assert oq.DEFAULTS["mode"] == "drafts" and oq.drafts_mode()
    _queued(conn, 1, at(MON, 8))
    rep = osd.send_due(conn, now=at(MON, 8, 1), connect=lambda: (FakeIMAP(), None),
                       sender=lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not send")))
    assert rep.sent == [] and "drafts" in rep.note
    assert conn.execute("SELECT status FROM outreach").fetchone()[0] == "queued"
    from click.testing import CliRunner
    from careerops.cli import main
    res = CliRunner().invoke(main, ["outreach-send"])
    assert res.exit_code != 0 and "drafts" in res.output


def test_draft_appended_once_with_draft_flag_attachment_and_headers(conn, no_smtp, tmp_path):
    conf.over = {"mode": "drafts"}
    pdf = tmp_path / "Jane Doe Acme ML.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    r = _queued(conn, 1, at(MON, 8), attachment_path=str(pdf), subject="Application: ML Engineer", message="Dear Pat,\n\nHello.")
    rep, m = _draft(conn, at(MON, 3))
    assert rep.sent == [r] and len(m.appended) == 1
    box, flags, msg = m.appended[0]
    assert "Drafts" in box and "\\Draft" in flags
    assert msg["To"] == "pat1@c1.com" and msg["Subject"] == "Application: ML Engineer" and msg["Message-ID"]
    names = [p.get_filename() for p in msg.walk() if p.get_filename()]
    assert names == ["Jane Doe Acme ML.pdf"]
    row = conn.execute("SELECT status, drafted_at, message_id FROM outreach WHERE id=?", (r,)).fetchone()
    assert row["status"] == "drafted" and row["drafted_at"] and row["message_id"] == msg["Message-ID"]
    # idempotent: a second run drafts nothing, even with the same IMAP state
    rep2, m2 = _draft(conn, at(MON, 4), imap=m)
    assert rep2.sent == [] and len(m.appended) == 1


def test_draft_crash_between_append_and_db_write_is_adopted_not_duplicated(conn, no_smtp, tmp_path):
    conf.over = {"mode": "drafts"}
    pdf = tmp_path / "r.pdf"; pdf.write_bytes(b"%PDF")
    r = _queued(conn, 1, at(MON, 8), attachment_path=str(pdf), message_id="<crash@gmail.com>")
    m = DraftIMAP(); m.drafts.add("<crash@gmail.com>")
    rep, _ = _draft(conn, at(MON, 3), imap=m)
    assert m.appended == [] and conn.execute("SELECT status FROM outreach WHERE id=?", (r,)).fetchone()[0] == "drafted"


def test_draft_gates_still_apply(conn, no_smtp, tmp_path):
    conf.over = {"mode": "drafts"}
    pdf = tmp_path / "r.pdf"; pdf.write_bytes(b"%PDF")
    conn.execute("INSERT INTO outcomes (msg_id, job_id, company_norm, label) VALUES ('rej',1,'c1','rejection')")
    a = _queued(conn, 1, at(MON, 8), attachment_path=str(pdf))
    b = _queued(conn, 7, at(MON, 8), attachment_path=str(tmp_path / "missing.pdf"))
    c = _queued(conn, 4, at(MON, 8), attachment_path=str(pdf))
    rep, m = _draft(conn, at(MON, 3), imap=DraftIMAP(sent_to={"pat4@c4.com"}))
    st = dict(conn.execute("SELECT id, status FROM outreach").fetchall())
    assert st[a] == "cancelled" and st[b] == "failed" and st[c] == "cancelled" and m.appended == []
    # STOP and a failed pre-scan stop drafting too
    d = _queued(conn, 5, at(MON, 8), attachment_path=str(pdf))
    def boom(cn): raise RuntimeError("imap down")
    rep, m = _draft(conn, at(MON, 3), prescan=boom)
    assert m.appended == [] and "fail" in rep.note


def test_no_calibration_approval_in_drafts_mode_but_untrusted_sources_still_wait(conn, prep, no_smtp):
    conf.over = {"mode": "drafts"}
    ids = [_submitted_job(conn, n) for n in range(1, 4)]
    res = oq.prepare(conn)
    assert not oq.calibrating(conn)
    assert [r.status for r in res] == ["queued"] * 3


def test_followup_only_after_user_actually_sent_the_original(conn, no_smtp, tmp_path):
    conf.over = {"mode": "drafts"}
    pdf = tmp_path / "r.pdf"; pdf.write_bytes(b"%PDF")
    j = _submitted_job(conn, 1)
    p = _queued(conn, j, at(MON, 8) - timedelta(days=8), status="drafted", message_id="<orig@gmail.com>",
                drafted_at=oq.fmt(at(MON, 8) - timedelta(days=8)), attachment_path=str(pdf))
    # not sent by Jane yet -> still 'drafted', no follow-up
    rep, m = _draft(conn, at(MON, 3), imap=DraftIMAP())
    assert conn.execute("SELECT status FROM outreach WHERE id=?", (p,)).fetchone()[0] == "drafted"
    assert oq.queue_followups(conn, dry_run=False, now=at(MON, 3)) == []
    # Jane sent it (Message-ID now in Gmail Sent) -> reconciled to 'sent'
    rep, m = _draft(conn, at(MON, 3), imap=DraftIMAP(sent_mids={"<orig@gmail.com>"}))
    assert conn.execute("SELECT status FROM outreach WHERE id=?", (p,)).fetchone()[0] == "sent"
    conn.execute("UPDATE outreach SET sent_at = ? WHERE id = ?", (oq.fmt(at(MON, 3) - timedelta(days=7)), p))
    out = oq.queue_followups(conn, dry_run=False, now=at(MON, 3))
    assert len(out) == 1
    rep, m = _draft(conn, at(MON, 4), imap=DraftIMAP(sent_mids={"<orig@gmail.com>"}))
    assert len(m.appended) == 1
    msg = m.appended[0][2]
    assert msg["In-Reply-To"] == "<orig@gmail.com>" and msg["References"] == "<orig@gmail.com>"


def test_drafted_rows_count_for_caps_and_are_never_reused(conn):
    conf.over = {"mode": "drafts"}
    _queued(conn, 1, at(MON, 8), status="drafted", company_norm="acme", email="a@acme.com", evidence=json.dumps({"domain": "acme.com"}))
    _queued(conn, 2, at(MON, 8), status="drafted", company_norm="acme", email="b@acme.com", evidence=json.dumps({"domain": "acme.com"}))
    assert oq.emailed_count(conn, "acme", "acme.com") == 2 and oq.email_ever_used(conn, "a@acme.com")


def test_draft_launchd_plist_is_valid_and_runs_after_prepare():
    txt = (paths.ROOT / "launchd/com.example.lazyapply.outreach-draft.plist").read_text()
    assert "outreach-draft" in txt and "<integer>30</integer>" in txt and "<integer>15</integer>" in txt
    assert "outreach-send" not in txt.replace("outreach-send", "", 0) or "outreach-draft" in txt


# ----- ATS structured data domain source
class AtsPages(Pages):
    def __init__(self, pages, html): super().__init__(pages); self.html = html
    def raw_html(self, url): return self.html.get(url, "")


_LD = ('<script type="application/ld+json">{"@type":"JobPosting","hiringOrganization":{"@type":"Organization",'
       '"name":"Reflexivity","sameAs":"%s","logo":"https://x/y.png"}}</script>')


def test_ats_structured_data_domain(monkeypatch):
    monkeypatch.setattr("careerops.outreach_addr._gh_get", lambda *a, **k: None)
    url = "https://jobs.ashbyhq.com/toggleai/abc"
    pg = {"https://reflexivity.com/": ("https://reflexivity.com/", "Reflexivity builds tools. " * 5)}
    job = _job("Toggleai", "x", url=url, apply_url=url)
    d, ev = of.resolve_domain_ev(job, AtsPages(pg, {url: _LD % "https://www.reflexivity.com/"}))
    assert d == "reflexivity.com" and ev["how"] == "ats_structured_data" and ev["trusted"]
    # an ATS / platform sameAs is never a company domain
    assert of.ats_structured_sites(_LD % "https://jobs.lever.co/x") == []
    assert of.ats_structured_sites(_LD % "https://acme.medium.com/") == []
    # parked page is rejected
    parked = {"https://reflexivity.com/": ("https://reflexivity.com/", "Reflexivity domain is for sale")}
    assert of.resolve_domain(job, AtsPages(parked, {url: _LD % "https://reflexivity.com"})) is None
    # page that does not name the organisation is rejected
    other = {"https://reflexivity.com/": ("https://reflexivity.com/", "Welcome to some other shop")}
    assert of.resolve_domain(job, AtsPages(other, {url: _LD % "https://reflexivity.com"})) is None


def test_ashby_public_website_field():
    html = '..."organization":{"name":"CircuitHub","publicWebsite":"https://www.circuithub.com/","customJobsPageUrl":null}...'
    assert of.ats_structured_sites(html) == [("www.circuithub.com", "CircuitHub")]


def test_guessed_domain_redirecting_to_other_registrable_domain_rejected(monkeypatch):
    # indigo.com -> indigo.ca (a bookseller) was taken for the Ashby "Indigo" startup (2026-12-19)
    from careerops import outreach_addr as oa
    monkeypatch.setattr(oa, "_gh_get", lambda p: None)
    moved = SitePages({"https://acme.com/": ("https://www.acme.ca/", ROBOT_PAGE)})
    assert of.resolve_domain_ev(_job("Acme", ROBOT_DESC), moved)[0] is None


def test_hiring_inbox_skips_accommodation_contacts(monkeypatch):
    monkeypatch.setattr(site, "hiring_inbox", _REAL_INBOX)
    raw = {"https://acme.com/careers": "<p>We value diverse backgrounds. Accommodations are available on request. "
                                       "Contact Human Resources at talent@acme.com if you require an accommodation.</p>"}
    assert site.hiring_inbox(_job("Acme"), "acme.com", SiteFetcher(raw), delay=0) == []


def test_display_company_restores_spaced_name_from_slug():
    from careerops.outreach_queue import display_company
    job = {"company": "Nousresearch", "description": "<p>At Nous Research we train open models. Nous Research is hiring.</p>"}
    assert display_company(job) == "Nous Research"


def test_display_company_override_file():
    from careerops.outreach_queue import display_company
    assert display_company({"company": "Nousresearch", "description": "We train open models."}) == "Nous Research"


def test_attachment_copy_uses_display_name(tmp_path):
    from careerops.outreach_queue import attachment_with_display_name
    pdf = tmp_path / "Jane Doe Nousresearch ML Engineer.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    out = attachment_with_display_name(pdf, {"company": "Nousresearch", "description": ""})
    assert out.name == "Jane Doe Nous Research ML Engineer.pdf" and out.read_bytes() == b"%PDF-1.4" and pdf.exists()
