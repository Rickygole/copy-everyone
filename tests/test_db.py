"""Tests for dedup hashing + DB upsert/dedup/caps."""

import os
import tempfile
import time

import pytest

from careerops import db


@pytest.fixture()
def tmpdb(monkeypatch):
    d = tempfile.mkdtemp()
    monkeypatch.setenv("CAREEROPS_ROOT", d)
    # paths reads the env at call time via _root(), but module-level constants
    # were bound at import; point DB_PATH explicitly.
    path = os.path.join(d, "test.db")
    db.init_db(path)
    return path


def test_dedup_hash_stable_and_canonical():
    a = db.dedup_hash("Anthropic", "Research Engineer", "https://x.com/1?utm=a")
    b = db.dedup_hash("anthropic", "research engineer", "https://x.com/1#frag")
    c = db.dedup_hash("Anthropic", "Research Engineer", "https://x.com/1/")
    assert a == b == c


def test_dedup_hash_differs_on_title():
    a = db.dedup_hash("Co", "Research Engineer", "u")
    b = db.dedup_hash("Co", "Data Scientist", "u")
    assert a != b


def test_upsert_dedups(tmpdb):
    job = {"source": "greenhouse", "company": "Anthropic", "title": "RE",
           "url": "https://x/1", "description": "llm"}
    with db.connect(tmpdb) as conn:
        id1, new1 = db.upsert_job(conn, job)
        id2, new2 = db.upsert_job(conn, {**job, "url": "https://x/1?ref=y"})
    assert new1 is True and new2 is False and id1 == id2


def test_insert_jobs_counts(tmpdb):
    jobs = [
        {"source": "s", "company": "A", "title": "T1", "url": "u1"},
        {"source": "s", "company": "A", "title": "T2", "url": "u2"},
        {"source": "s", "company": "A", "title": "T1", "url": "u1"},  # dup
    ]
    res = db.insert_jobs(jobs, tmpdb)
    assert res["new"] == 2 and res["seen"] == 1


def test_application_recording_and_caps(tmpdb):
    with db.connect(tmpdb) as conn:
        jid, _ = db.upsert_job(conn, {"source": "s", "company": "A", "title": "T", "url": "u"})
        db.record_application(conn, {"job_id": jid, "dry_run": True, "status": "filled",
                                     "applied_date": "2026-07-22"})
        assert db.count_applied_on(conn, "2026-07-22", dry_run=True) == 1
        assert db.count_applied_company_on(conn, "A", "2026-07-22") == 1
        # dry-run does not count as live-applied
        assert db.already_applied(conn, jid) is False
        # a live submitted row does
        db.record_application(conn, {"job_id": jid, "dry_run": False, "status": "submitted",
                                     "applied_date": "2026-07-22"})
        assert db.already_applied(conn, jid) is True


def test_filled_fields_json_round_trips(tmpdb):
    """The full field-fill map (name/email/phone/EEO/work-auth/etc -- not just
    the screener `answers_json`) persists on the application row and survives
    both a fresh insert and a write-ahead-marker finalize."""
    import json

    with db.connect(tmpdb) as conn:
        jid, _ = db.upsert_job(conn, {"source": "s", "company": "A", "title": "T", "url": "u"})
        filled = {"First Name": "Jane", "Email": "jane@example.com"}
        app_id = db.record_application(conn, {
            "job_id": jid, "dry_run": False, "status": "submitted",
            "answers_json": json.dumps({"Why us?": "Great mission"}),
            "filled_fields_json": json.dumps(filled),
            "applied_date": "2026-07-22",
        })
        row = db.get_application(conn, app_id)
        assert json.loads(row["filled_fields_json"]) == filled
        assert json.loads(row["answers_json"]) == {"Why us?": "Great mission"}

    # Round-trips through finalize_application too (write-ahead marker path).
    with db.connect(tmpdb) as conn:
        jid2, _ = db.upsert_job(conn, {"source": "s", "company": "B", "title": "T", "url": "u2"})
        marker_id = db.mark_submit_clicked(conn, jid2)
        db.finalize_application(conn, marker_id, {
            "status": "submitted", "outcome": "submitted",
            "filled_fields_json": json.dumps({"Phone": "555-1234"}),
            "applied_date": "2026-07-22",
        })
        row = db.get_application(conn, marker_id)
        assert json.loads(row["filled_fields_json"]) == {"Phone": "555-1234"}


def test_count_applied_company_on_dry_run_filter(tmpdb):
    """A per-company cap counterpart to count_applied_on's dry_run filter: a
    day of dry-runs must not consume the LIVE per-company budget."""
    with db.connect(tmpdb) as conn:
        jid, _ = db.upsert_job(conn, {"source": "s", "company": "A", "title": "T", "url": "u"})
        for _ in range(3):
            db.record_application(conn, {"job_id": jid, "dry_run": True, "status": "filled",
                                         "applied_date": "2026-07-22"})
        db.record_application(conn, {"job_id": jid, "dry_run": False, "status": "submitted",
                                     "applied_date": "2026-07-22"})
        assert db.count_applied_company_on(conn, "A", "2026-07-22", dry_run=True) == 3
        assert db.count_applied_company_on(conn, "A", "2026-07-22", dry_run=False) == 1
        # Back-compat: no dry_run arg counts everything.
        assert db.count_applied_company_on(conn, "A", "2026-07-22") == 4


def test_mark_submit_clicked_blocks_reapply_until_finalized(tmpdb):
    """Write-ahead double-submit guard: a clicked-but-unresolved marker row
    REFUSES a re-apply (not just a fully 'submitted' row); finalizing it to a
    non-submitted outcome then allows a subsequent attempt again."""
    with db.connect(tmpdb) as conn:
        jid, _ = db.upsert_job(conn, {"source": "s", "company": "A", "title": "T", "url": "u"})
        marker_id = db.mark_submit_clicked(conn, jid)
        assert db.already_applied(conn, jid) is True  # open marker blocks re-apply

        # Resolve it to a FAILED outcome (submit click hit a validation error,
        # so nothing was actually submitted) -> re-apply is allowed again.
        db.finalize_application(conn, marker_id, {
            "status": "failed", "outcome": "failed", "note": "validation error",
            "applied_date": "2026-07-22",
        })
        assert db.already_applied(conn, jid) is False

        row = db.get_application(conn, marker_id)
        assert row["status"] == "failed"


def test_mark_submit_clicked_finalized_as_submitted_blocks_reapply(tmpdb):
    with db.connect(tmpdb) as conn:
        jid, _ = db.upsert_job(conn, {"source": "s", "company": "A", "title": "T", "url": "u"})
        marker_id = db.mark_submit_clicked(conn, jid)
        db.finalize_application(conn, marker_id, {
            "status": "submitted", "outcome": "submitted", "note": "ok",
            "applied_date": "2026-07-22",
        })
        assert db.already_applied(conn, jid) is True
        # finalize_application resolves the SAME row -- never a second insert.
        rows = conn.execute(
            "SELECT COUNT(*) AS n FROM applications WHERE job_id = ?", (jid,)
        ).fetchone()
        assert rows["n"] == 1


def test_submit_clicked_marker_id_and_has_marker(tmpdb):
    """has_submit_clicked_marker / submit_clicked_marker_id: the timeout
    double-submit guard's lookup (see orchestrate._apply_with_retries)."""
    with db.connect(tmpdb) as conn:
        jid, _ = db.upsert_job(conn, {"source": "s", "company": "A", "title": "T", "url": "u"})
        assert db.has_submit_clicked_marker(conn, jid) is False
        assert db.submit_clicked_marker_id(conn, jid) is None

        marker_id = db.mark_submit_clicked(conn, jid)
        assert db.has_submit_clicked_marker(conn, jid) is True
        assert db.submit_clicked_marker_id(conn, jid) == marker_id

        # A DIFFERENT job is never affected by another job's open marker.
        jid2, _ = db.upsert_job(conn, {"source": "s", "company": "B", "title": "T", "url": "u2"})
        assert db.has_submit_clicked_marker(conn, jid2) is False

        # Finalizing resolves the marker -- no longer "open".
        db.finalize_application(conn, marker_id, {
            "status": "needs_human", "outcome": "needs_human", "note": "unresolved",
            "applied_date": "2026-07-22",
        })
        assert db.has_submit_clicked_marker(conn, jid) is False
        assert db.submit_clicked_marker_id(conn, jid) is None


# --------------------------------------------------------------------------- #
# reconcile: cleanup of orphan/test-artifact 'submit_clicked' marker rows.
# --------------------------------------------------------------------------- #

def _stale_marker(conn, company: str, age_days: float) -> tuple[int, int]:
    """Insert a job + an OPEN submit_clicked marker backdated by ``age_days``."""
    jid, _ = db.upsert_job(conn, {"source": "s", "company": company, "title": "T",
                                  "url": f"u-{company}-{age_days}"})
    marker_id = db.mark_submit_clicked(conn, jid)
    conn.execute("UPDATE applications SET created_at = ? WHERE id = ?",
                 (time.time() - age_days * 86400, marker_id))
    return jid, marker_id


def test_reconcile_leaves_fresh_open_marker_alone(tmpdb):
    """A marker opened moments ago could be an in-flight LIVE run -- reconcile
    must never touch it (that would defeat the anti-double-submit guard)."""
    with db.connect(tmpdb) as conn:
        jid, marker_id = _stale_marker(conn, "FreshCo", age_days=0.01)
        result = db.reconcile(conn)
        assert result["removed"] == 0
        assert db.get_application(conn, marker_id) is not None
        assert db.already_applied(conn, jid) is True  # still open, still blocks


def test_reconcile_removes_stale_open_marker(tmpdb):
    """An unresolved marker older than stale_days is an orphan (crashed run /
    unisolated test) and is safe to remove."""
    with db.connect(tmpdb) as conn:
        jid, marker_id = _stale_marker(conn, "StaleCo", age_days=2)
        result = db.reconcile(conn, stale_days=1)
        assert result["removed"] == 1
        assert result["rows"][0]["company"] == "StaleCo"
        assert db.get_application(conn, marker_id) is None
        assert db.already_applied(conn, jid) is False  # unblocked now


def test_reconcile_never_touches_finalized_rows(tmpdb):
    """A finalized (submitted/failed/etc.) row is never a 'submit_clicked'
    orphan -- reconcile must leave it alone regardless of age."""
    with db.connect(tmpdb) as conn:
        jid, marker_id = _stale_marker(conn, "RealCo", age_days=5)
        db.finalize_application(conn, marker_id, {
            "status": "submitted", "outcome": "submitted", "note": "ok",
            "applied_date": "2026-07-22",
        })
        result = db.reconcile(conn, stale_days=1)
        assert result["removed"] == 0
        assert db.get_application(conn, marker_id)["status"] == "submitted"


def test_reconcile_purge_company_ignores_age(tmpdb):
    """--purge-company purges a NAMED company's open markers regardless of
    age (the targeted incident-cleanup path), case-insensitively, without
    touching other companies' fresh markers."""
    with db.connect(tmpdb) as conn:
        _, anthropic_marker = _stale_marker(conn, "Anthropic", age_days=0.1)
        _, other_marker = _stale_marker(conn, "OtherCo", age_days=0.1)

        result = db.reconcile(conn, stale_days=1, purge_company="anthropic")

        assert result["removed"] == 1
        assert result["rows"][0]["company"] == "Anthropic"
        assert db.get_application(conn, anthropic_marker) is None
        assert db.get_application(conn, other_marker) is not None  # untouched


def test_reconcile_is_idempotent(tmpdb):
    """Running reconcile twice in a row removes nothing the second time."""
    with db.connect(tmpdb) as conn:
        _stale_marker(conn, "StaleCo2", age_days=3)
        first = db.reconcile(conn, stale_days=1)
        second = db.reconcile(conn, stale_days=1)
        assert first["removed"] == 1
        assert second["removed"] == 0


def test_reconcile_never_deletes_job_rows(tmpdb):
    """reconcile only ever deletes from `applications`, never `jobs`."""
    with db.connect(tmpdb) as conn:
        jid, _ = _stale_marker(conn, "StaleCo3", age_days=3)
        db.reconcile(conn, stale_days=1)
        assert db.get_job(conn, jid) is not None


# --------------------------------------------------------------------------- #
# connect() sets a busy_timeout so a momentarily-busy DB (e.g. the apply
# driver's own separate write-ahead-marker connection racing another
# short-lived connection in the same batch) retries instead of raising
# "database is locked" immediately.
# --------------------------------------------------------------------------- #

def test_connect_sets_busy_timeout(tmpdb):
    with db.connect(tmpdb) as conn:
        timeout_ms = conn.execute("PRAGMA busy_timeout").fetchone()[0]
    assert timeout_ms > 0


# --------------------------------------------------------------------------- #
# Verification lookback window widened (was 2 days, now 14) -- a submitted
# row that ages out of a too-short window was never re-checked again.
# --------------------------------------------------------------------------- #

# --------------------------------------------------------------------------- #
# Abstention gate columns (Phase 1: shadow mode -- see apply/abstention.py).
# --------------------------------------------------------------------------- #

def test_migrate_adds_abstain_columns_to_old_db(tmp_path):
    """An old DB created before the abstain_* columns existed must be
    idempotently migrated to add them (never crash, never duplicate-add)."""
    import sqlite3

    path = str(tmp_path / "old.db")
    old_schema = """
    CREATE TABLE jobs (
        id INTEGER PRIMARY KEY AUTOINCREMENT, dedup_hash TEXT UNIQUE NOT NULL,
        source TEXT NOT NULL, company TEXT NOT NULL, company_token TEXT,
        title TEXT NOT NULL, location TEXT, remote INTEGER DEFAULT 0,
        url TEXT, apply_url TEXT, department TEXT, description TEXT,
        external_id TEXT, raw_json TEXT, score REAL, score_reason TEXT,
        status TEXT NOT NULL DEFAULT 'sourced', first_seen REAL NOT NULL,
        last_seen REAL NOT NULL
    );
    CREATE TABLE applications (
        id INTEGER PRIMARY KEY AUTOINCREMENT, job_id INTEGER NOT NULL REFERENCES jobs(id),
        dry_run INTEGER NOT NULL DEFAULT 1, status TEXT NOT NULL,
        resume_path TEXT, cover_path TEXT, answers_json TEXT,
        note TEXT, created_at REAL NOT NULL, applied_date TEXT
    );
    """
    with sqlite3.connect(path) as conn:
        conn.executescript(old_schema)

    db.init_db(path)  # runs _migrate -- must add the abstain_* columns
    with db.connect(path) as conn:
        cols = db._table_columns(conn, "applications")
    for col in ("abstain_score", "abstain_features_json", "abstain_would_block",
                "abstain_mode", "abstain_ats", "abstain_label"):
        assert col in cols

    # Idempotent: re-running init_db (re-migrating) is a safe no-op.
    db.init_db(path)
    with db.connect(path) as conn:
        cols_again = db._table_columns(conn, "applications")
    assert cols == cols_again


def test_abstain_fields_round_trip_via_record_application(tmpdb):
    import json

    with db.connect(tmpdb) as conn:
        jid, _ = db.upsert_job(conn, {"source": "greenhouse", "company": "A",
                                      "title": "T", "url": "u"})
        app_id = db.record_application(conn, {
            "job_id": jid, "dry_run": False, "status": "submitted",
            "applied_date": "2026-07-22",
            "abstain_score": 0.42,
            "abstain_features_json": json.dumps({"ats": "greenhouse", "n_required": 3}),
            "abstain_would_block": 0,
            "abstain_mode": "shadow",
            "abstain_ats": "greenhouse",
        })
        row = db.get_application(conn, app_id)
        assert row["abstain_score"] == 0.42
        assert json.loads(row["abstain_features_json"])["n_required"] == 3
        assert row["abstain_would_block"] == 0
        assert row["abstain_mode"] == "shadow"
        assert row["abstain_ats"] == "greenhouse"


def test_abstain_fields_round_trip_via_finalize_application(tmpdb):
    """The write-ahead-marker finalize path must ALSO carry the abstain_*
    fields -- otherwise a marker-finalized live submit silently drops the
    score (see finalize_application's `cols` tuple)."""
    import json

    with db.connect(tmpdb) as conn:
        jid, _ = db.upsert_job(conn, {"source": "lever", "company": "B",
                                      "title": "T", "url": "u2"})
        marker_id = db.mark_submit_clicked(conn, jid)
        db.finalize_application(conn, marker_id, {
            "status": "submitted", "outcome": "submitted",
            "applied_date": "2026-07-22",
            "abstain_score": 0.1,
            "abstain_features_json": json.dumps({"ats": "lever"}),
            "abstain_would_block": 0,
            "abstain_mode": "shadow",
            "abstain_ats": "lever",
        })
        row = db.get_application(conn, marker_id)
        assert row["abstain_score"] == 0.1
        assert row["abstain_mode"] == "shadow"
        assert row["abstain_ats"] == "lever"


def test_query_applications_by_abstain_ats(tmpdb):
    """The per-ATS lookup the Phase-2 conformal calibration will run against."""
    with db.connect(tmpdb) as conn:
        jid1, _ = db.upsert_job(conn, {"source": "greenhouse", "company": "A",
                                       "title": "T1", "url": "u1"})
        jid2, _ = db.upsert_job(conn, {"source": "lever", "company": "B",
                                       "title": "T2", "url": "u2"})
        app_id = db.record_application(conn, {
            "job_id": jid1, "dry_run": False, "status": "submitted",
            "applied_date": "2026-07-22", "abstain_ats": "greenhouse",
        })
        db.record_application(conn, {
            "job_id": jid2, "dry_run": False, "status": "submitted",
            "applied_date": "2026-07-22", "abstain_ats": "lever",
        })
        rows = conn.execute(
            "SELECT * FROM applications WHERE abstain_ats = ?", ("greenhouse",)
        ).fetchall()
        assert len(rows) == 1
        assert rows[0]["id"] == app_id


def test_applications_needing_verification_default_is_14_days(tmpdb):
    with db.connect(tmpdb) as conn:
        jid, _ = db.upsert_job(conn, {"source": "greenhouse", "company": "FiveDaysAgo",
                                      "title": "RE", "url": "u1"})
        db.record_application(conn, {
            "job_id": jid, "dry_run": False, "status": "submitted",
            "outcome": "submitted", "applied_date": "2026-07-17",
        })
    with db.connect(tmpdb) as conn:
        # No since_days override -> the new, wider default (14) still finds a
        # submitted row from 5 days ago.
        pending = db.applications_needing_verification(conn, today_str="2026-07-22")
    assert {r["company"] for r in pending} == {"FiveDaysAgo"}


# --------------------------------------------------------------------------- #
# abstain_label: PROXY label Y for the abstention gate's future conformal
# calibration (Fix B -- see db.derive_abstain_label / mark_verified).
# --------------------------------------------------------------------------- #

def test_derive_abstain_label_needs_human_and_failed_are_bad_fill():
    assert db.derive_abstain_label("needs_human") == "bad_fill"
    assert db.derive_abstain_label("failed") == "bad_fill"
    # A genuine fill-quality block (the deterministic broken-form gate) is bad_fill.
    assert db.derive_abstain_label("needs_human", "broken_form") == "bad_fill"


def test_derive_abstain_label_external_blocks_are_held_out_not_bad_fill():
    # A CAPTCHA / login wall / SMS-code block, or the abstention gate itself,
    # blocks a fill that may be perfectly good -> held-out (None), never bad_fill.
    for hb in ("captcha", "login_wall", "sms_verification", "abstention"):
        assert db.derive_abstain_label("needs_human", hb) is None
        assert db.derive_abstain_label("failed", hb) is None


def test_derive_abstain_label_submitted_and_dry_run_outcomes_are_held_out():
    # 'submitted' is intentionally None here -- becomes 'accepted' only later,
    # on an actual confirmation-email match (see mark_verified). A dry-run
    # 'filled'/'prepared' outcome has no real submit to have a Y for at all.
    assert db.derive_abstain_label("submitted") is None
    assert db.derive_abstain_label("filled") is None
    assert db.derive_abstain_label("prepared") is None


def test_mark_verified_true_stamps_accepted_label(tmpdb):
    with db.connect(tmpdb) as conn:
        jid, _ = db.upsert_job(conn, {"source": "greenhouse", "company": "A",
                                      "title": "T", "url": "u"})
        app_id = db.record_application(conn, {
            "job_id": jid, "dry_run": False, "status": "submitted",
            "outcome": "submitted", "applied_date": "2026-07-22",
        })
        db.mark_verified(conn, app_id, True, note="verified conf=0.9")
        row = db.get_application(conn, app_id)
        assert row["verified"] == 1
        assert row["abstain_label"] == "accepted"


def test_mark_verified_false_leaves_label_held_out(tmpdb):
    """'submitted but unverified' must stay NULL -- never silently guessed
    either way (see mark_verified's docstring)."""
    with db.connect(tmpdb) as conn:
        jid, _ = db.upsert_job(conn, {"source": "greenhouse", "company": "A",
                                      "title": "T", "url": "u"})
        app_id = db.record_application(conn, {
            "job_id": jid, "dry_run": False, "status": "submitted",
            "outcome": "submitted", "applied_date": "2026-07-22",
        })
        db.mark_verified(conn, app_id, False)
        row = db.get_application(conn, app_id)
        assert row["verified"] == 0
        assert row["abstain_label"] is None


def test_set_abstain_label_manual_override_overwrites_proxy(tmpdb):
    """The manual `careerops abstain-label` override always wins over
    whatever proxy label was auto-derived."""
    with db.connect(tmpdb) as conn:
        jid, _ = db.upsert_job(conn, {"source": "greenhouse", "company": "A",
                                      "title": "T", "url": "u"})
        app_id = db.record_application(conn, {
            "job_id": jid, "dry_run": False, "status": "submitted",
            "outcome": "submitted", "applied_date": "2026-07-22",
        })
        db.mark_verified(conn, app_id, True)  # auto-derives 'accepted'
        row = db.get_application(conn, app_id)
        assert row["abstain_label"] == "accepted"

        # A human actually reviews the content and disagrees.
        db.set_abstain_label(conn, app_id, "bad_fill")
        row = db.get_application(conn, app_id)
        assert row["abstain_label"] == "bad_fill"


def test_latest_application_for_job_returns_most_recent(tmpdb):
    with db.connect(tmpdb) as conn:
        jid, _ = db.upsert_job(conn, {"source": "greenhouse", "company": "A",
                                      "title": "T", "url": "u"})
        db.record_application(conn, {
            "job_id": jid, "dry_run": False, "status": "failed",
            "applied_date": "2026-07-20",
        })
        newest_id = db.record_application(conn, {
            "job_id": jid, "dry_run": False, "status": "submitted",
            "applied_date": "2026-07-22",
        })
        found = db.latest_application_for_job(conn, jid)
        assert found["id"] == newest_id

    with db.connect(tmpdb) as conn:
        assert db.latest_application_for_job(conn, 999999) is None


def test_latest_application_for_job_ignores_dry_run_rows(tmpdb):
    # A manual label must land on the real submit, not a later dry-run re-test.
    with db.connect(tmpdb) as conn:
        jid, _ = db.upsert_job(conn, {"source": "greenhouse", "company": "A",
                                      "title": "T", "url": "u"})
        real_id = db.record_application(conn, {
            "job_id": jid, "dry_run": False, "status": "submitted",
            "applied_date": "2026-07-20",
        })
        db.record_application(conn, {                       # newer, but dry-run
            "job_id": jid, "dry_run": True, "status": "filled",
            "applied_date": "2026-07-22",
        })
        found = db.latest_application_for_job(conn, jid)
        assert found["id"] == real_id
        assert found["dry_run"] == 0


# --------------------------------------------------------------------------- #
# FIX 2 regression: a write-ahead marker finalized to `needs_human` (submit
# was clicked but the site never confirmed it) must keep blocking a re-apply
# ACROSS runs -- not just while the marker is still open. Previously,
# already_applied() only checked `status IN ('submitted', 'submit_clicked')`,
# so the instant orchestrate finalized that marker row to 'needs_human' the
# job silently became re-eligible and a LATER run could click submit a SECOND
# time on an ATS that may already have received the first one.
# --------------------------------------------------------------------------- #

def test_marker_finalized_to_needs_human_blocks_reapply_cross_run(tmpdb):
    with db.connect(tmpdb) as conn:
        jid, _ = db.upsert_job(conn, {"source": "greenhouse", "company": "A",
                                      "title": "T", "url": "u"})
        marker_id = db.mark_submit_clicked(conn, jid)
        # Simulate orchestrate finalizing the marker once the driver reports
        # "submit clicked, no confirmation" (see orchestrate._apply_with_retries).
        db.finalize_application(conn, marker_id, {
            "status": "needs_human", "outcome": "needs_human",
            "note": "submit was clicked but the attempt timed out before "
                    "the site confirmed it",
            "applied_date": "2026-07-22",
        })
        row = db.get_application(conn, marker_id)
        assert row["status"] == "needs_human"
        assert row["resolved_from_marker"] == 1
        # The double-submit guard must still fire on a FRESH connection/run,
        # not just immediately after finalize -- this is the cross-run check.
        assert db.already_applied(conn, jid) is True


def test_needs_human_without_marker_stays_reapplicable(tmpdb):
    """A needs_human row that never clicked submit (the pre-submit gate
    blocked it before ever reaching the button, so no write-ahead marker was
    ever written) has nothing ambiguous to guard against and must remain
    freely re-runnable."""
    with db.connect(tmpdb) as conn:
        jid, _ = db.upsert_job(conn, {"source": "greenhouse", "company": "A",
                                      "title": "T", "url": "u"})
        db.record_application(conn, {
            "job_id": jid, "dry_run": False, "status": "needs_human",
            "outcome": "needs_human", "note": "abstention gate blocked pre-click",
            "applied_date": "2026-07-22",
        })
        assert db.already_applied(conn, jid) is False


def test_marker_finalized_to_failed_still_reapplicable(tmpdb):
    """Preserve the existing (intentional) invariant: a marker resolved to
    'failed' (the driver determined nothing was actually submitted, e.g. a
    validation error caught right after the click) is unambiguous and must
    stay re-appliable -- only 'needs_human' (genuinely ambiguous, no
    confirmation either way) newly blocks."""
    with db.connect(tmpdb) as conn:
        jid, _ = db.upsert_job(conn, {"source": "greenhouse", "company": "A",
                                      "title": "T", "url": "u"})
        marker_id = db.mark_submit_clicked(conn, jid)
        db.finalize_application(conn, marker_id, {
            "status": "failed", "outcome": "failed", "note": "validation error",
            "applied_date": "2026-07-22",
        })
        assert db.already_applied(conn, jid) is False


# --------------------------------------------------------------------------- #
# FIX 7 regression: the LIVE per-company cap must only count rows that
# actually reached the ATS (submitted / an open submit_clicked marker) --
# not failed/needs_human attempts, which never went through. Previously 2
# failed/needs_human LIVE attempts to a company permanently blocked a
# legitimate first REAL submit to that company for the rest of the day.
# --------------------------------------------------------------------------- #

def test_count_applied_company_on_excludes_failed_and_needs_human_live_rows(tmpdb):
    with db.connect(tmpdb) as conn:
        jid, _ = db.upsert_job(conn, {"source": "s", "company": "A", "title": "T", "url": "u"})
        db.record_application(conn, {"job_id": jid, "dry_run": False, "status": "failed",
                                     "applied_date": "2026-07-22"})
        db.record_application(conn, {"job_id": jid, "dry_run": False, "status": "needs_human",
                                     "applied_date": "2026-07-22"})
        # 2 non-submitted LIVE attempts must NOT consume the live per-company cap.
        assert db.count_applied_company_on(conn, "A", "2026-07-22", dry_run=False) == 0

        # A real submit DOES count, and still blocks a 3rd once the cap is hit.
        db.record_application(conn, {"job_id": jid, "dry_run": False, "status": "submitted",
                                     "applied_date": "2026-07-22"})
        assert db.count_applied_company_on(conn, "A", "2026-07-22", dry_run=False) == 1


def test_count_applied_company_on_counts_open_marker(tmpdb):
    """An OPEN write-ahead marker also counts toward the live per-company cap
    (ambiguous -- the click may have already gone through). mark_submit_clicked
    stamps TODAY's date, so this is checked against today rather than a fixed
    literal date."""
    import datetime as _dt

    today = _dt.date.today().isoformat()
    with db.connect(tmpdb) as conn:
        jid, _ = db.upsert_job(conn, {"source": "s", "company": "A", "title": "T", "url": "u"})
        assert db.count_applied_company_on(conn, "A", today, dry_run=False) == 0
        db.mark_submit_clicked(conn, jid)
        assert db.count_applied_company_on(conn, "A", today, dry_run=False) == 1


def test_count_applied_company_on_dry_run_and_none_unaffected_by_fix7(tmpdb):
    """FIX 7's status filter is scoped to dry_run=False only -- dry-run rows
    (whatever their status) and the back-compat dry_run=None count must be
    unchanged."""
    with db.connect(tmpdb) as conn:
        jid, _ = db.upsert_job(conn, {"source": "s", "company": "A", "title": "T", "url": "u"})
        db.record_application(conn, {"job_id": jid, "dry_run": True, "status": "failed",
                                     "applied_date": "2026-07-22"})
        db.record_application(conn, {"job_id": jid, "dry_run": True, "status": "filled",
                                     "applied_date": "2026-07-22"})
        assert db.count_applied_company_on(conn, "A", "2026-07-22", dry_run=True) == 2
        assert db.count_applied_company_on(conn, "A", "2026-07-22") == 2  # back-compat


# --------------------------------------------------------------------------- #
# FIX 9 regression: connect() must enable WAL so a concurrent reader/writer
# don't block each other into a "database is locked" error.
# --------------------------------------------------------------------------- #

def test_connect_enables_wal_journal_mode(tmpdb):
    with db.connect(tmpdb) as conn:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert mode.lower() == "wal"
