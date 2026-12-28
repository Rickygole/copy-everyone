"""End-to-end test for the `careerops abstain-label` CLI command (Fix B: a
manual ground-truth override for the abstention gate's proxy label).

Relies on the autouse `_isolate_careerops_data` fixture in conftest.py to
redirect `paths.DB_PATH` (and friends) to a per-test tmp dir.
"""

from click.testing import CliRunner

from careerops import db
from careerops.cli import main


def test_abstain_label_cli_good_sets_accepted():
    db.init_db()
    with db.connect() as conn:
        jid, _ = db.upsert_job(conn, {"source": "greenhouse", "company": "A",
                                      "title": "T", "url": "u"})
        app_id = db.record_application(conn, {
            "job_id": jid, "dry_run": False, "status": "submitted",
            "applied_date": "2026-07-22",
        })

    runner = CliRunner()
    result = runner.invoke(main, ["abstain-label", str(jid), "good"])
    assert result.exit_code == 0
    assert "accepted" in result.output.lower()

    with db.connect() as conn:
        row = db.get_application(conn, app_id)
    assert row["abstain_label"] == "accepted"


def test_abstain_label_cli_bad_sets_bad_fill_and_overrides_proxy():
    db.init_db()
    with db.connect() as conn:
        jid, _ = db.upsert_job(conn, {"source": "greenhouse", "company": "B",
                                      "title": "T", "url": "u2"})
        app_id = db.record_application(conn, {
            "job_id": jid, "dry_run": False, "status": "submitted",
            "applied_date": "2026-07-22",
        })
        # Auto-derived proxy label from a matched confirmation email.
        db.mark_verified(conn, app_id, True)
        row = db.get_application(conn, app_id)
        assert row["abstain_label"] == "accepted"

    runner = CliRunner()
    result = runner.invoke(main, ["abstain-label", str(jid), "bad"])
    assert result.exit_code == 0
    assert "bad_fill" in result.output.lower()

    with db.connect() as conn:
        row = db.get_application(conn, app_id)
    # The human's manual judgment OVERWRITES the auto-derived 'accepted'.
    assert row["abstain_label"] == "bad_fill"


def test_abstain_label_cli_unknown_job_reports_error():
    db.init_db()
    runner = CliRunner()
    result = runner.invoke(main, ["abstain-label", "999999", "good"])
    assert result.exit_code != 0
    assert "no application found" in result.output.lower()


def test_abstain_label_cli_rejects_invalid_label_choice():
    db.init_db()
    runner = CliRunner()
    result = runner.invoke(main, ["abstain-label", "1", "maybe"])
    assert result.exit_code != 0
