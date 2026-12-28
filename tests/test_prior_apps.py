"""Gmail prior-applications index: confirmation detection, storage, duplicate guard."""
from __future__ import annotations

from datetime import date

import pytest

from careerops import db, outcomes as oc, pipeline, prior_apps
from test_outcomes import FakeIMAP, mail

IFM = "Institute of Foundation Models <no-reply@hire.lever.co>"
IFM_SUBJ = "Thank you for your application to the Institute of Foundation Models"


@pytest.fixture
def conn():
    db.init_db()
    with db.connect() as c:
        yield c


def _inbox():
    return [
        mail(IFM, IFM_SUBJ, "We received your application.", "<ifm@x>", "Mon, 23 Nov 2026 10:00:00 +0000"),
        mail("Deepgram <no-reply@ashbyhq.com>", "Thank you for applying to Deepgram!", "hi", "<dg@x>"),
        mail("Acme <no-reply@acme.com>", "Your security code is 123456", "code", "<sc@x>"),
        mail("Acme <no-reply@greenhouse.io>", "Verification code for your application", "123", "<vc@x>"),
        mail("Newsletter <n@foo.com>", "Weekly digest", "blah", "<n@x>"),
    ]


def test_scan_indexes_confirmations(conn):
    M = FakeIMAP(_inbox())
    res = prior_apps.scan(conn, M, since=date(2026, 1, 1), folders=("INBOX",))
    assert res["found"] == 2 and res["stored"] == 2
    cns = {r[0] for r in conn.execute("SELECT company_norm FROM outcomes WHERE method='prior_index'")}
    assert cns == {pipeline.company_norm("Institute of Foundation Models"), "deepgram"}
    row = conn.execute("SELECT * FROM outcomes WHERE company_norm='deepgram'").fetchone()
    assert (row["label"], row["job_id"], row["confidence"]) == ("confirmation", None, 1.0)
    assert not any(c[0] in ("STORE", "COPY", "APPEND", "EXPUNGE") for c in M.calls)


def test_scan_idempotent_and_dry_run(conn):
    dry = prior_apps.scan(conn, FakeIMAP(_inbox()), folders=("INBOX",), write=False)
    assert dry["found"] == 2 and conn.execute("SELECT count(*) FROM outcomes").fetchone()[0] == 0
    prior_apps.scan(conn, FakeIMAP(_inbox()), folders=("INBOX",))
    again = prior_apps.scan(conn, FakeIMAP(_inbox()), folders=("INBOX",))
    assert again["found"] == 0
    assert conn.execute("SELECT count(*) FROM outcomes").fetchone()[0] == 2


def test_security_code_ignored():
    assert not prior_apps.is_confirmation("Acme <a@greenhouse.io>", "Your security code is 123")
    assert not prior_apps.is_confirmation("Acme <a@greenhouse.io>", "Update on your application")


@pytest.mark.parametrize("sender,subj,want", [
    (IFM, IFM_SUBJ, "Institute of Foundation Models"),
    ("x <a@b.com>", "Thank you for applying to Deepgram!", "Deepgram"),
    ("Acme Recruiting Team <a@acme.com>", "Application received", "Acme"),
    ("Scale <a@greenhouse.io>", "Your application to Scale AI - ML Engineer", "Scale AI"),
])
def test_company_extraction(sender, subj, want):
    assert prior_apps.is_confirmation(sender, subj)
    assert prior_apps.extract_company(sender, subj) == want


def _job(conn, company, title):
    cur = conn.execute("INSERT INTO jobs(dedup_hash, source, company, title, status, first_seen, last_seen) "
        "VALUES (?,?,?,?,'eligible','2026-12-01','2026-12-01')",
        (f"{company}/{title}", "greenhouse", company, title))
    conn.commit()
    return cur.lastrowid


def test_index_counts_for_company_guard(conn):
    prior_apps.scan(conn, FakeIMAP(_inbox()), folders=("INBOX",))
    cn = pipeline.company_norm("Institute of Foundation Models")
    assert len(pipeline.applied_company_jobs(conn, cn)) == 1
    assert pipeline.already_applied_company(conn, cn) is None  # one hit, cap is 2


def test_title_match_blocks_exact_job_regardless_of_cap(conn):
    subj = "Thank you for applying to Deepgram: Research Engineer"
    prior_apps.scan(conn, FakeIMAP([mail("Deepgram <a@ashbyhq.com>", subj, "x", "<t@x>")]),
                    folders=("INBOX",))
    same = _job(conn, "Deepgram", "Research Engineer")
    other = _job(conn, "Deepgram", "Sales Lead")
    assert pipeline.already_applied_company(conn, "deepgram", exclude_job_id=same)
    assert pipeline.already_applied_company(conn, "deepgram", exclude_job_id=other) is None
    assert pipeline.prior_confirmation_for_job(conn, "deepgram", "Research Engineer")
    assert pipeline.prior_confirmation_for_job(conn, "deepgram", "Sales Lead") is None
