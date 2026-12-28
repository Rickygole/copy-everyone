"""End-to-end test for the `careerops reconcile` CLI command.

Relies on the autouse `_isolate_careerops_data` fixture in conftest.py to
redirect `paths.DB_PATH` (and friends) to a per-test tmp dir -- this test
never touches the real data/career.db.
"""

import time

from click.testing import CliRunner

from careerops import db
from careerops.cli import main


def _stale_marker(conn, company: str, age_days: float) -> int:
    jid, _ = db.upsert_job(conn, {"source": "s", "company": company, "title": "T",
                                  "url": f"u-{company}"})
    marker_id = db.mark_submit_clicked(conn, jid)
    conn.execute("UPDATE applications SET created_at = ? WHERE id = ?",
                 (time.time() - age_days * 86400, marker_id))
    return marker_id


def test_reconcile_cli_reports_nothing_on_clean_db():
    db.init_db()
    runner = CliRunner()
    result = runner.invoke(main, ["reconcile"])
    assert result.exit_code == 0
    assert "Nothing to reconcile" in result.output


def test_reconcile_cli_removes_stale_marker_and_prints_summary():
    db.init_db()
    with db.connect() as conn:
        marker_id = _stale_marker(conn, "StaleCo", age_days=3)

    runner = CliRunner()
    result = runner.invoke(main, ["reconcile", "--stale-days", "1", "--apply"])
    assert result.exit_code == 0
    assert "Removed 1 orphan application row" in result.output
    assert "StaleCo" in result.output

    with db.connect() as conn:
        assert db.get_application(conn, marker_id) is None


def test_reconcile_cli_dry_run_does_not_delete():
    db.init_db()
    with db.connect() as conn:
        marker_id = _stale_marker(conn, "PreviewCo", age_days=3)

    runner = CliRunner()
    result = runner.invoke(main, ["reconcile", "--stale-days", "1", "--dry-run"])
    assert result.exit_code == 0
    assert "Would remove 1 orphan application row" in result.output

    with db.connect() as conn:
        assert db.get_application(conn, marker_id) is not None  # untouched


def test_reconcile_cli_purge_company_flag():
    db.init_db()
    with db.connect() as conn:
        marker_id = _stale_marker(conn, "Anthropic", age_days=0.1)

    runner = CliRunner()
    result = runner.invoke(main, ["reconcile", "--purge-company", "Anthropic", "--apply"])
    assert result.exit_code == 0
    assert "Removed 1 orphan application row" in result.output

    with db.connect() as conn:
        assert db.get_application(conn, marker_id) is None


# --------------------------------------------------------------------------- #
# FIX 3 regression: `reconcile` with NO flags at all must be dry-run (delete
# NOTHING) even when stale/purge-eligible candidates exist -- only an
# explicit --apply may delete. Previously the no-arg invocation defaulted to
# --apply (i.e. deleted unconditionally), with no proof the ATS ever rejected
# the submit behind an orphaned marker.
# --------------------------------------------------------------------------- #

def test_reconcile_cli_no_args_deletes_nothing_but_prints_candidates():
    db.init_db()
    with db.connect() as conn:
        marker_id = _stale_marker(conn, "NoFlagCo", age_days=3)

    runner = CliRunner()
    result = runner.invoke(main, ["reconcile"])  # no --dry-run / --apply at all
    assert result.exit_code == 0
    assert "Would remove 1 orphan application row" in result.output
    assert "NoFlagCo" in result.output

    with db.connect() as conn:
        assert db.get_application(conn, marker_id) is not None  # untouched -- ZERO rows deleted


def test_reconcile_cli_purge_company_no_args_is_also_dry_run():
    # --purge-company alone (no --apply) must still be a preview, not a delete.
    db.init_db()
    with db.connect() as conn:
        marker_id = _stale_marker(conn, "Anthropic", age_days=0.1)

    runner = CliRunner()
    result = runner.invoke(main, ["reconcile", "--purge-company", "Anthropic"])
    assert result.exit_code == 0
    assert "Would remove 1 orphan application row" in result.output

    with db.connect() as conn:
        assert db.get_application(conn, marker_id) is not None
