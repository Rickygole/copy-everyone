"""next-job: one job carried start to finish before the next is touched."""
from types import SimpleNamespace

import pytest

from careerops import db, pipeline
from careerops.commands import next_job


@pytest.fixture
def conn():
    db.init_db()
    with db.connect() as c:
        yield c


def _job(conn, company, source="greenhouse"):
    jid, _ = db.upsert_job(conn, {"source": source, "company": company, "title": "ML Engineer",
                                  "url": f"https://x/{company}", "description": "d" * 200})
    return jid


def test_fit_pass_goes_straight_to_tailor_same_job(conn, monkeypatch):
    from careerops import fit, tailor_external
    a = _job(conn, "AlphaCo")
    b = _job(conn, "BetaCo")
    pipeline.transition(conn, a, "found", None)
    pipeline.transition(conn, b, "found", None)
    conn.commit()
    rows = fit.found_rows(conn)
    best = [r for r in rows if r["job_id"] == a]
    monkeypatch.setattr(fit, "prefilter", lambda c, r, top_n=None: SimpleNamespace(
        skipped=None, kept=best + [r for r in rows if r["job_id"] == b], dropped={}, flagged={}))
    monkeypatch.setattr(fit, "load_master", lambda: {})
    scored = []
    monkeypatch.setattr(fit, "score_job", lambda row, m: scored.append(row["job_id"]) or {"fit_score": 88})

    def rec(c, row, result):
        pipeline.transition(c, row["job_id"], "fit_scored", "ok", fit_score=88)
        return "fit_scored", "ok", 88
    monkeypatch.setattr(fit, "record_fit", rec)
    tailored = []

    def tj(jid, **kw):
        tailored.append(jid)
        with db.connect() as c:
            pipeline.transition(c, jid, "awaiting_approval", "ok")
        return SimpleNamespace(stage="awaiting_approval", reason="")
    monkeypatch.setattr(tailor_external, "tailor_job", tj)

    out = next_job.run_one(live=False)
    assert scored == [a] and tailored == [a]          # only ONE job touched, carried through
    assert out["final_stage"] == "awaiting_approval"
    assert pipeline.get(conn, b)["stage"] == "found"   # the other job untouched


def test_low_fit_stops_that_job_only(conn, monkeypatch):
    from careerops import fit, tailor_external
    a = _job(conn, "LowCo")
    pipeline.transition(conn, a, "found", None)
    conn.commit()
    rows = fit.found_rows(conn)
    monkeypatch.setattr(fit, "prefilter", lambda c, r, top_n=None: SimpleNamespace(
        skipped=None, kept=rows, dropped={}, flagged={}))
    monkeypatch.setattr(fit, "load_master", lambda: {})
    monkeypatch.setattr(fit, "score_job", lambda row, m: {"fit_score": 40})
    monkeypatch.setattr(fit, "record_fit", lambda c, row, r: ("low_fit", "fit 40 < 70", 0))
    monkeypatch.setattr(tailor_external, "tailor_job", lambda j: pytest.fail("must not tailor"))
    out = next_job.run_one(live=False)
    assert out["final_stage"] == "low_fit"


def test_ready_not_submitted_when_live_off(conn, monkeypatch):
    from careerops import orchestrate, tailor_external
    a = _job(conn, "ReadyCo")
    pipeline.transition(conn, a, "fit_scored", None, fit_score=90)
    conn.commit()

    def tj(jid, **kw):
        with db.connect() as c:
            pipeline.transition(c, jid, "ready", "ok", resume_pdf="/tmp/x.pdf")
        return SimpleNamespace(stage="ready", reason="")
    monkeypatch.setattr(tailor_external, "tailor_job", tj)
    monkeypatch.setattr(orchestrate, "run_ready_greenhouse", lambda **k: pytest.fail("no submit"))
    out = next_job.run_one(live=False)
    assert out["final_stage"] == "ready" and "live submit is off" in out["note"]


def test_nothing_to_do(conn):
    assert next_job.run_one(live=False)["job_id"] is None


def test_tailor_step_fetches_full_jd_for_a_snippet_job(conn, monkeypatch):
    """A fit_scored job whose description is still a snippet (day-mode readmit / `fit`
    command path) gets its full page before tailoring, not 'no job description'."""
    from careerops import jd_full, tailor_external
    jid, _ = db.upsert_job(conn, {"source": "ashby", "company": "SnipCo", "title": "ML Engineer",
                                  "url": "https://x/snip", "description": "short"})
    pipeline.transition(conn, jid, "fit_scored", None, fit_score=90)
    conn.commit()
    monkeypatch.setattr(jd_full, "fetch_page_text", lambda url, timeout=20.0: "Full posting text. " * 200)
    seen = []

    def tj(j, **kw):
        with db.connect() as c:
            seen.append(len(db.get_job(c, j)["description"]))
            pipeline.transition(c, j, "awaiting_approval", "ok")
        return SimpleNamespace(stage="awaiting_approval", reason="")
    monkeypatch.setattr(tailor_external, "tailor_job", tj)
    next_job.run_one(live=False)
    assert seen and seen[0] > 3000


def test_live_allowed_reads_dotenv(monkeypatch):
    from careerops import config
    from careerops.commands import next_job
    monkeypatch.delenv("CAREEROPS_ALLOW_LIVE_SUBMIT", raising=False)
    monkeypatch.setattr(config, "env", lambda k, d=None: "true" if k == "CAREEROPS_ALLOW_LIVE_SUBMIT" else d)
    assert next_job._live_allowed() is True
