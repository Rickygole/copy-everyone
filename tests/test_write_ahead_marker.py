"""Pure/DB-only tests for the driver's write-ahead double-submit marker.

No browser/Playwright needed: `_mark_submit_clicked` only touches the DB, so
these exercise it directly against a temp DB.
"""

import os
import tempfile

import pytest

from careerops import db, paths
from careerops.apply._driver import _mark_submit_clicked


@pytest.fixture()
def tmpdb(monkeypatch):
    d = tempfile.mkdtemp()
    monkeypatch.setenv("CAREEROPS_ROOT", d)
    path = os.path.join(d, "test.db")
    monkeypatch.setattr(paths, "DB_PATH", path)
    db.init_db(path)
    return path


def test_mark_submit_clicked_noop_without_job_id(tmpdb):
    # No "id" key (e.g. a hand-built job dict in a browser-fixture test) ->
    # returns None and never touches the DB.
    assert _mark_submit_clicked({"company": "TestCo"}) is None


def test_mark_submit_clicked_writes_marker_row(tmpdb):
    with db.connect(tmpdb) as conn:
        jid, _ = db.upsert_job(conn, {"source": "greenhouse", "company": "Acme",
                                     "title": "RE", "url": "u1"})

    marker_id = _mark_submit_clicked({"id": jid, "company": "Acme"})
    assert isinstance(marker_id, int)

    with db.connect(tmpdb) as conn:
        row = db.get_application(conn, marker_id)
        assert row["status"] == "submit_clicked"
        assert row["dry_run"] == 0
        # The open marker blocks a re-apply until it is finalized.
        assert db.already_applied(conn, jid) is True


def test_mark_submit_clicked_swallows_db_errors(tmpdb, monkeypatch):
    # A DB failure must never block the live apply attempt -- the click still
    # proceeds; the caller just loses the write-ahead protection for this run.
    def boom(*a, **k):
        raise RuntimeError("disk full")

    monkeypatch.setattr(db, "connect", boom)
    assert _mark_submit_clicked({"id": 1, "company": "Acme"}) is None
