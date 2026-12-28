"""Mondrian ladder: an ATS whose OWN stratum is too thin to certify (a
"lever-like" stratum -- 0 accepted / few bad_fill, exactly the shape a small,
newer ATS integration has in career.db today) falls back to the coarser
"pooled" stratum instead of either faking a per-ATS certification or refusing
to use the model at all.
"""

from __future__ import annotations

from careerops.apply import conformal


def _feat(**overrides) -> dict:
    base = {
        "n_required": 3,
        "missing_required_count": 0,
        "n_fields_filled": 3,
        "n_answers": 2,
        "n_answers_deterministic": 0,
        "n_answers_llm": 2,
        "frac_llm_answers": 1.0,
        "n_answers_empty": 1,
        "n_no_answer_demographic": 0,
        "resume_uploaded": True,
        "resume_required": False,
        "n_validation_errors_pre": 0,
    }
    base.update(overrides)
    return base


def _row(label: str, ats: str, **overrides) -> dict:
    return {"features": _feat(**overrides), "label": label, "ats": ats}


def test_thin_per_ats_stratum_is_uncertified_but_pooled_certifies():
    epsilon = 0.2
    n_min = conformal.N_min(epsilon)
    assert n_min < 20  # sanity: keep this test's row counts small and readable

    rows = []
    # "greenhouse": plenty of both labels -- easily certifies on its own.
    for i in range(n_min + 5):
        rows.append(_row("bad_fill", "greenhouse", n_answers=i))
    for i in range(10):
        rows.append(_row("accepted", "greenhouse", n_answers=i, frac_llm_answers=0.0,
                         n_answers_empty=0))

    # "lever": a lever-like thin stratum -- 0 accepted, only 1 bad_fill (well
    # under N_min at this epsilon).
    rows.append(_row("bad_fill", "lever", n_answers=999))

    model = conformal.calibrate(rows, epsilon=epsilon, created_at=0.0)

    gh_stratum = model.strata["ats:greenhouse"]
    lever_stratum = model.strata["ats:lever"]
    pooled_stratum = model.strata["pooled"]

    assert gh_stratum.certified is True
    assert lever_stratum.certified is False
    assert lever_stratum.n_bad == 1
    assert pooled_stratum.certified is True  # pooled combines everyone -> plenty of bad_fill

    # The Mondrian ladder: greenhouse uses ITS OWN certified stratum...
    assert model.select_stratum("lever") is pooled_stratum
    assert model.tau_for("lever") == pooled_stratum.tau

    # ...while greenhouse (already certified on its own) does NOT fall back to pooled.
    assert model.select_stratum("greenhouse") is gh_stratum


def test_unknown_ats_falls_back_to_pooled():
    epsilon = 0.2
    n_min = conformal.N_min(epsilon)
    rows = [_row("bad_fill", "greenhouse", n_answers=i) for i in range(n_min + 5)]
    rows += [_row("accepted", "greenhouse", n_answers=i, frac_llm_answers=0.0,
                  n_answers_empty=0) for i in range(10)]
    model = conformal.calibrate(rows, epsilon=epsilon, created_at=0.0)

    # An ATS never seen during calibration at all (no "ats:workday" key ever
    # created) must still resolve to the pooled stratum, not None/crash.
    stratum = model.select_stratum("workday")
    assert stratum is model.strata["pooled"]


def test_select_stratum_none_ats_uses_pooled():
    epsilon = 0.2
    n_min = conformal.N_min(epsilon)
    rows = [_row("bad_fill", "greenhouse", n_answers=i) for i in range(n_min + 5)]
    model = conformal.calibrate(rows, epsilon=epsilon, created_at=0.0)
    assert model.select_stratum(None) is model.strata["pooled"]
    assert model.select_stratum("") is model.strata["pooled"]
