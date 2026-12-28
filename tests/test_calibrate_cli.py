"""End-to-end test for the `careerops calibrate-abstention` CLI command.

Relies on the autouse `_isolate_careerops_data` fixture in conftest.py to
redirect `paths.DB_PATH`/`paths.MODEL_PATH` (and friends) to a per-test tmp
dir.
"""

from __future__ import annotations

import json

from click.testing import CliRunner

from careerops import db, paths
from careerops.apply import conformal
from careerops.cli import main


def _clean_features(**overrides) -> dict:
    base = {
        "ats": "greenhouse",
        "n_required": 3,
        "missing_required_count": 0,
        "n_fields_filled": 3,
        "n_answers": 2,
        "n_answers_deterministic": 0,
        "n_answers_llm": 2,
        "frac_llm_answers": 1.0,
        "n_answers_empty": 0,
        "n_no_answer_demographic": 0,
        "resume_uploaded": True,
        "resume_required": False,
        "n_validation_errors_pre": 0,
    }
    base.update(overrides)
    return base


def _seed_labeled_rows(n_bad: int, n_accepted: int) -> None:
    db.init_db()
    with db.connect() as conn:
        for i in range(n_bad):
            jid, _ = db.upsert_job(conn, {"source": "greenhouse", "company": f"Bad{i}",
                                          "title": "T", "url": f"bad-{i}"})
            db.record_application(conn, {
                "job_id": jid, "dry_run": False, "status": "needs_human",
                "applied_date": "2026-07-22",
                "abstain_features_json": json.dumps(_clean_features(n_answers=i)),
                "abstain_ats": "greenhouse",
                "abstain_label": "bad_fill",
            })
        for i in range(n_accepted):
            jid, _ = db.upsert_job(conn, {"source": "greenhouse", "company": f"Good{i}",
                                          "title": "T", "url": f"good-{i}"})
            db.record_application(conn, {
                "job_id": jid, "dry_run": False, "status": "submitted",
                "applied_date": "2026-07-22",
                "abstain_features_json": json.dumps(_clean_features(
                    n_answers=i, frac_llm_answers=0.0)),
                "abstain_ats": "greenhouse",
                "abstain_label": "accepted",
            })


def test_dry_run_writes_nothing_and_prints_report():
    _seed_labeled_rows(n_bad=3, n_accepted=3)  # far below N_min at the default epsilon
    assert not paths.MODEL_PATH.exists()

    runner = CliRunner()
    result = runner.invoke(main, ["calibrate-abstention", "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "dry-run" in result.output.lower()
    assert "uncertified" in result.output.lower()
    assert not paths.MODEL_PATH.exists()


def test_real_run_writes_loadable_round_tripping_json():
    epsilon = 0.2
    n_min = conformal.N_min(epsilon)
    _seed_labeled_rows(n_bad=n_min + 5, n_accepted=5)

    runner = CliRunner()
    result = runner.invoke(main, ["calibrate-abstention", "--epsilon", str(epsilon)])
    assert result.exit_code == 0, result.output
    assert "CERTIFIED" in result.output
    assert paths.MODEL_PATH.exists()

    conformal.load_model.cache_clear()
    loaded = conformal.load_model()
    assert loaded is not None
    assert loaded.epsilon == epsilon
    stratum = loaded.strata["ats:greenhouse"]
    assert stratum.certified is True
    assert stratum.tau is not None

    # Round-trip fidelity: re-serializing the loaded model matches a fresh
    # from_json of its own to_json (nothing silently lost/changed).
    again = conformal.ConformalModel.from_json(loaded.to_json())
    assert again.to_json() == loaded.to_json()


def test_dry_run_flag_takes_precedence_over_writing_even_when_certified():
    epsilon = 0.2
    n_min = conformal.N_min(epsilon)
    _seed_labeled_rows(n_bad=n_min + 5, n_accepted=5)

    runner = CliRunner()
    result = runner.invoke(
        main, ["calibrate-abstention", "--epsilon", str(epsilon), "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "CERTIFIED" in result.output
    assert "not written" in result.output.lower()
    assert not paths.MODEL_PATH.exists()


def test_custom_out_path(tmp_path):
    epsilon = 0.2
    n_min = conformal.N_min(epsilon)
    _seed_labeled_rows(n_bad=n_min + 5, n_accepted=5)
    out_path = tmp_path / "custom_model.json"

    runner = CliRunner()
    result = runner.invoke(
        main, ["calibrate-abstention", "--epsilon", str(epsilon), "--out", str(out_path)])
    assert result.exit_code == 0, result.output
    assert out_path.exists()
    assert not paths.MODEL_PATH.exists()  # default location untouched
