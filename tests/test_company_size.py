import pytest

from careerops import company_size, config, db, pipeline


@pytest.fixture
def conn(monkeypatch):
    real = config.search
    monkeypatch.setattr(config, "search", lambda: {**real(), "company_size": {
        "max_big_per_day": 2, "big_if_open_postings_at_least": 40,
        "big_companies": ["Stripe", "OpenAI", "Databricks", 84.51]}})
    db.init_db()
    with db.connect() as c:
        yield c


def _job(conn, company):
    jid, _ = db.upsert_job(conn, {"source": "greenhouse", "company": company, "title": "ML",
                                  "url": f"https://x/{company}"})
    return jid


def test_listed_and_numeric_names(conn):
    assert company_size.is_big(conn, "Stripe")
    assert company_size.is_big(conn, "84.51")
    assert not company_size.is_big(conn, "Tiny Startup")


def test_many_open_postings_means_big(conn):
    for i in range(40):
        db.upsert_job(conn, {"source": "lever", "company": "Hiring Machine", "title": f"Role {i}",
                             "url": f"https://x/hm/{i}"})
    assert company_size.is_big(conn, "Hiring Machine")


def test_small_first_is_stable(conn):
    rows = [{"company": "OpenAI", "n": 1}, {"company": "Tiny", "n": 2},
            {"company": "Stripe", "n": 3}, {"company": "Small Co", "n": 4}]
    assert [r["n"] for r in company_size.small_first(conn, rows)] == [2, 4, 1, 3]


def test_two_big_starts_then_stop(conn):
    for co in ("Stripe", "OpenAI"):
        assert company_size.can_start_big(conn)
        pipeline.transition(conn, _job(conn, co), "fit_scored", "ok")
    assert not company_size.can_start_big(conn)
    pipeline.transition(conn, _job(conn, "Tiny"), "fit_scored", "ok")   # small never counts
    assert company_size.big_started_today(conn) == 2


def test_two_big_submits_then_stop(conn):
    for co in ("Stripe", "Databricks"):
        pipeline.log_event(conn, _job(conn, co), "submit_clicked", "x")
    assert not company_size.can_submit_big(conn)
