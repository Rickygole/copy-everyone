"""Tests for dedup-key normalization, backfill/merge, and schema migration."""

import os
import sqlite3
import tempfile

import pytest

from careerops import db


@pytest.fixture()
def tmpdb():
    path = os.path.join(tempfile.mkdtemp(), "test.db")
    db.init_db(path)
    return path


# ---- normalization ---------------------------------------------------------

def test_trailing_space_title_dedupes():
    a = db.dedup_hash("Cresta", "Senior Machine Learning Engineer")
    b = db.dedup_hash("Cresta", "Senior Machine Learning Engineer ")
    assert a == b


def test_internal_whitespace_collapses():
    a = db.dedup_hash("Cresta", "Senior Machine Learning Engineer")
    b = db.dedup_hash("Cresta", "Senior  Machine\tLearning\nEngineer")
    assert a == b


def test_case_folding():
    assert db.dedup_hash("ANTHROPIC", "Research Engineer") == \
           db.dedup_hash("anthropic", "research engineer")


def test_url_is_ignored():
    # Same role reposted under a different req id / URL must dedupe.
    a = db.dedup_hash("Cresta", "Senior ML Engineer", "https://x/jobs/111")
    b = db.dedup_hash("Cresta", "Senior ML Engineer", "https://x/jobs/222")
    assert a == b


def test_nbsp_normalized():
    a = db.dedup_hash("Co", "Data Scientist")
    b = db.dedup_hash("Co", "Data Scientist")
    assert a == b


def test_distinct_titles_differ():
    assert db.dedup_hash("Co", "Research Engineer") != db.dedup_hash("Co", "Data Scientist")


def test_canonical_url_helper():
    assert db._canonical_url("https://WWW.x.com/a/?utm=1#frag") == "x.com/a"
    assert db._canonical_url("http://x.com/a/") == "x.com/a"
    assert db._canonical_url("") == ""


# ---- upsert dedup ----------------------------------------------------------

def test_upsert_dedupes_trailing_space_different_url(tmpdb):
    job = {"source": "greenhouse", "company": "Cresta",
           "title": "Senior Machine Learning Engineer", "url": "https://x/jobs/111"}
    with db.connect(tmpdb) as conn:
        id1, new1 = db.upsert_job(conn, job)
        # trailing-space title AND a different URL: still the same role.
        id2, new2 = db.upsert_job(conn, {**job, "title": "Senior Machine Learning Engineer ",
                                         "url": "https://x/jobs/222"})
    assert new1 is True and new2 is False and id1 == id2


# ---- backfill / merge ------------------------------------------------------

def test_backfill_merges_and_preserves_applications(tmpdb):
    # Simulate a legacy DB where two duplicate rows slipped in with distinct
    # stored hashes (as happened when URL was part of the key).
    with db.connect(tmpdb) as conn:
        conn.execute(
            "INSERT INTO jobs (dedup_hash, source, company, title, url, status, "
            "first_seen, last_seen) VALUES (?,?,?,?,?,?,?,?)",
            ("legacyhash1", "greenhouse", "Cresta", "Senior ML Engineer",
             "https://x/1", "eligible", 0, 0),
        )
        keep_id = conn.execute("SELECT id FROM jobs").fetchone()["id"]
        conn.execute(
            "INSERT INTO jobs (dedup_hash, source, company, title, url, status, "
            "first_seen, last_seen) VALUES (?,?,?,?,?,?,?,?)",
            ("legacyhash2", "greenhouse", "Cresta", "Senior ML Engineer ",
             "https://x/2", "eligible", 0, 0),
        )
        dup_id = conn.execute("SELECT id FROM jobs WHERE dedup_hash='legacyhash2'").fetchone()["id"]
        # An application recorded against the duplicate row.
        db.record_application(conn, {"job_id": dup_id, "dry_run": True,
                                     "status": "filled", "applied_date": "2026-07-22"})

    merged = db.maintain(tmpdb)
    assert merged == 1
    with db.connect(tmpdb) as conn:
        jobs = conn.execute("SELECT id FROM jobs").fetchall()
        assert len(jobs) == 1 and jobs[0]["id"] == keep_id
        # The application was repointed to the surviving job, not lost.
        app = conn.execute("SELECT job_id FROM applications").fetchone()
        assert app["job_id"] == keep_id


def test_maintain_is_idempotent(tmpdb):
    with db.connect(tmpdb) as conn:
        db.upsert_job(conn, {"source": "s", "company": "A", "title": "T", "url": "u"})
    assert db.maintain(tmpdb) == 0
    assert db.maintain(tmpdb) == 0


# ---- migration + new columns ----------------------------------------------

def test_migration_adds_columns_to_legacy_table():
    path = os.path.join(tempfile.mkdtemp(), "legacy.db")
    conn = sqlite3.connect(path)
    # The original schema: everything EXCEPT outcome/screenshot.
    conn.execute(
        "CREATE TABLE applications (id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "job_id INTEGER NOT NULL, dry_run INTEGER, status TEXT, resume_path TEXT, "
        "cover_path TEXT, answers_json TEXT, note TEXT, created_at REAL, applied_date TEXT)"
    )
    conn.commit()
    conn.close()
    # init_db should ALTER-in the new columns without error.
    db.init_db(path)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(applications)")}
    conn.close()
    assert "outcome" in cols and "screenshot" in cols


def test_record_application_stores_outcome_and_screenshot(tmpdb):
    with db.connect(tmpdb) as conn:
        jid, _ = db.upsert_job(conn, {"source": "s", "company": "A", "title": "T", "url": "u"})
        db.record_application(conn, {
            "job_id": jid, "dry_run": True, "status": "needs_human",
            "outcome": "needs_human", "screenshot": "/tmp/shot.png",
            "applied_date": "2026-07-22",
        })
        row = conn.execute("SELECT outcome, screenshot FROM applications").fetchone()
    assert row["outcome"] == "needs_human" and row["screenshot"] == "/tmp/shot.png"
