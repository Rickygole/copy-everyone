"""Local prescreen: calibration, verdicts, shadow/auto modes, exploration, readmit, CLI."""
from __future__ import annotations

import json
import math

import click
import pytest
from click.testing import CliRunner

from careerops import claude_cli, config, db, fit, pipeline, prescreen, rank

MASTER = {"skills": {"Languages": ["Python", "PyTorch"]}}
GOOD = ("You will build LLM evaluation harnesses and benchmarks for agents, run ablations, "
        "and publish. Python and PyTorch. RAG and prompt work. " * 5)
BAD = ("Own distributed training on multi-node GPU clusters (FSDP, DeepSpeed, NCCL). "
       "Write CUDA and Triton kernels. Kubernetes and Spark. "
       "7+ years of experience in ML infrastructure required. PhD required. " * 3)

CFG = {"mode": "shadow", "positive_fit": 65, "min_labeled": 150, "min_positive": 30,
       "min_recall": 0.98, "margin": 5.0, "explore_every": 8}


@pytest.fixture
def conn():
    db.init_db()
    with db.connect() as c:
        yield c


@pytest.fixture
def search(monkeypatch):
    block: dict = {}
    monkeypatch.setattr(config, "search", lambda: {
        "fit": {}, "include_title_keywords": [], "exclude_title_keywords": ["senior"],
        "prescreen": block})
    return block


def _add(conn, title, company, desc, stage="found", sim=None, fit_score=None):
    jid, _ = db.upsert_job(conn, {"source": "greenhouse", "company": company, "title": title,
                                  "location": "Remote, US", "remote": 1,
                                  "url": f"http://x/{company}", "description": desc})
    conn.execute("INSERT OR IGNORE INTO pipeline(job_id, stage, company_norm) VALUES (?,?,?)",
                 (jid, stage, fit._company_norm(company)))
    if sim is not None:
        conn.execute("UPDATE pipeline SET prefilter_score = ? WHERE job_id = ?", (sim, jid))
    if fit_score is not None:
        conn.execute("UPDATE pipeline SET fit_score = ?, fit_json = ? WHERE job_id = ?",
                     (fit_score, json.dumps({"fit_score": fit_score}), jid))
    return jid


def _fake_ollama(monkeypatch):
    monkeypatch.setattr(fit, "ollama_up", lambda: True)
    monkeypatch.setattr(fit, "_embed", lambda texts: [[1.0, 0.0] for _ in texts])
    monkeypatch.setattr(fit, "extract_fields", lambda row: {})


def _cal(threshold, eligible=True, **kw):
    return prescreen.Calibration(n=200, n_pos=40, threshold=threshold, recall=0.99,
                                 eligible=eligible, why="test", **kw)


def _scores():
    terms = rank.master_terms(MASTER)
    g = rank.rank_score({"title": "Machine Learning Engineer", "description": GOOD}, terms, 1.0).score
    b = rank.rank_score({"title": "Machine Learning Engineer", "description": BAD}, terms, 1.0).score
    assert g > b + 20
    return g, b


# ---- config ----
def test_cfg_defaults_and_overrides(search):
    assert prescreen.cfg() == CFG
    search.update({"mode": "auto", "margin": 2.0})
    c = prescreen.cfg()
    assert c["mode"] == "auto" and c["margin"] == 2.0 and c["min_labeled"] == 150


def test_repo_search_yaml_has_prescreen_block():
    assert (config.search().get("prescreen") or {}).get("mode") == "shadow"


# ---- calibration (pure) ----
def _data(n_pos=50, n_neg=100):
    return [(float(i), True) for i in range(n_pos)] + [(float(i) - 100, False) for i in range(n_neg)]


def test_threshold_is_positive_at_allowed_miss_index_minus_margin():
    c = dict(CFG, margin=0.0)
    cal = prescreen.calibrate_scores(_data(), c)          # 50 pos -> floor(.02*50) = 1 allowed miss
    assert cal.threshold == 1.0 and cal.n == 150 and cal.n_pos == 50
    assert cal.recall == pytest.approx(49 / 50)           # the 0.0 positive is the one miss
    assert cal.eligible and cal.why == "eligible"         # 0.98 recall is exactly the bar


def test_calibration_eligible_with_margin():
    cal = prescreen.calibrate_scores(_data(), CFG)        # threshold 1 - 5 = -4 -> no positive missed
    assert cal.threshold == -4.0 and cal.recall == 1.0 and cal.eligible and cal.why == "eligible"
    assert cal.labeled_skip_rate == pytest.approx(sum(1 for s, _ in _data() if s < -4) / 150)


def test_allowed_misses_floor():
    c = dict(CFG, margin=0.0, min_recall=0.9)
    pos = [(float(i), True) for i in range(25)]
    cal = prescreen.calibrate_scores(pos, c)              # floor(.1 * 25) = 2 -> threshold = pos[2]
    assert cal.threshold == 2.0 and cal.recall == pytest.approx(23 / 25)


def test_not_eligible_without_enough_labels():
    small = prescreen.calibrate_scores(_data(50, 20), CFG)            # n=70 < 150
    assert not small.eligible and "n 70" in small.why
    few_pos = prescreen.calibrate_scores(_data(10, 200), CFG)         # 10 < 30 positives
    assert not few_pos.eligible and "positives 10" in few_pos.why


def test_no_positives_never_skips():
    cal = prescreen.calibrate_scores([(1.0, False)] * 200, CFG)
    assert cal.threshold == -math.inf and not cal.eligible and cal.as_dict()["threshold"] is None


def test_active_needs_auto_and_eligible(search):
    assert not prescreen.active(_cal(0.0))
    search["mode"] = "auto"
    assert prescreen.active(_cal(0.0)) and not prescreen.active(_cal(0.0, eligible=False))


# ---- verdict ----
def test_verdict_pass_skip_abstain():
    terms = rank.master_terms(MASTER)
    row = {"title": "Machine Learning Engineer", "description": GOOD}
    rk = rank.rank_score(row, terms, 1.0)
    assert prescreen.verdict(row, rk, _cal(rk.score - 1)) == "pass"
    assert prescreen.verdict(row, rk, _cal(rk.score + 1)) == "skip"
    short = {"title": "Machine Learning Engineer", "description": "Build things."}
    assert prescreen.verdict(short, rank.rank_score(short, terms, 1.0), _cal(1e9)) == "abstain"
    nosim = rank.rank_score(row, terms, None)
    assert prescreen.verdict(row, nosim, _cal(1e9)) == "abstain"


# ---- labels / calibrate from the DB ----
def test_labels_rescored_from_scored_rows(conn, search):
    a = _add(conn, "Machine Learning Engineer", "A", GOOD, "fit_scored", sim=0.9, fit_score=88)
    _add(conn, "Machine Learning Engineer", "B", GOOD, "low_fit", sim=None, fit_score=50)  # no similarity
    _add(conn, "Machine Learning Engineer", "C", GOOD, "found", sim=0.9)                   # unscored
    got = prescreen.labels(conn, MASTER)
    assert [(j, f) for j, _, f in got] == [(a, 88.0)]
    assert got[0][1] == rank.rank_score({"title": "Machine Learning Engineer", "description": GOOD,
                                         "prefilter_score": 0.9}, rank.master_terms(MASTER)).score
    assert prescreen.calibrate(conn, master=MASTER).n == 1


# ---- prefilter: shadow vs auto ----
def _pool(conn):
    g, b = _scores()
    good = _add(conn, "Machine Learning Engineer", "Good", GOOD)
    bad1 = _add(conn, "Machine Learning Engineer", "Bad1", BAD)
    bad2 = _add(conn, "Machine Learning Engineer", "Bad2", BAD)
    conn.commit()
    return good, bad1, bad2, (g + b) / 2


def _no_explore(monkeypatch):
    monkeypatch.setattr(prescreen, "explore_due", lambda conn, c=None: False)


def test_shadow_logs_events_and_never_transitions(conn, search, monkeypatch):
    _fake_ollama(monkeypatch)
    _no_explore(monkeypatch)
    good, bad1, bad2, thr = _pool(conn)
    monkeypatch.setattr(prescreen, "calibrate", lambda conn, c=None, master=None: _cal(thr))
    res = fit.prefilter(conn, fit.found_rows(conn), master=MASTER)
    assert set(res.shadow) == {bad1, bad2} and not res.prescreened
    assert {r["job_id"] for r in res.kept} == {good, bad1, bad2}   # shadow keeps everything
    fit.apply_prefilter(conn, res)
    fit.apply_prefilter(conn, fit.prefilter(conn, fit.found_rows(conn), master=MASTER))
    stages = {r["job_id"]: r["stage"] for r in conn.execute("SELECT job_id, stage FROM pipeline")}
    assert set(stages.values()) == {"found"}
    ev = conn.execute("SELECT job_id FROM events WHERE kind='prescreen'").fetchall()
    assert sorted(e["job_id"] for e in ev) == sorted([bad1, bad2])    # once per job
    row = conn.execute("SELECT local_score, local_json FROM pipeline WHERE job_id=?", (good,)).fetchone()
    assert row["local_score"] == pytest.approx(res.ranked[good].score)
    assert fit.local_state(row["local_json"])["rank"]["similarity"] == pytest.approx(35.0)


def test_auto_skips_to_low_fit_with_null_fit_json(conn, search, monkeypatch):
    _fake_ollama(monkeypatch)
    _no_explore(monkeypatch)
    search["mode"] = "auto"
    good, bad1, bad2, thr = _pool(conn)
    monkeypatch.setattr(prescreen, "calibrate", lambda conn, c=None, master=None: _cal(thr))
    res = fit.prefilter(conn, fit.found_rows(conn), master=MASTER)
    assert [r["job_id"] for r in res.kept] == [good] and set(res.prescreened) == {bad1, bad2}
    fit.apply_prefilter(conn, res)
    row = conn.execute("SELECT stage, reason, fit_json FROM pipeline WHERE job_id=?", (bad1,)).fetchone()
    assert row["stage"] == "low_fit" and row["fit_json"] is None
    assert row["reason"].startswith("local prescreen: rank ") and "n=200, pos=40, recall 0.990" in row["reason"]
    assert fit.readmit_for_day(conn) == 0
    assert conn.execute("SELECT COUNT(*) FROM events WHERE kind='prescreen'").fetchone()[0] == 0


def test_auto_but_not_eligible_only_shadows(conn, search, monkeypatch):
    _fake_ollama(monkeypatch)
    _no_explore(monkeypatch)
    search["mode"] = "auto"
    good, bad1, bad2, thr = _pool(conn)
    monkeypatch.setattr(prescreen, "calibrate",
                        lambda conn, c=None, master=None: _cal(thr, eligible=False))
    res = fit.prefilter(conn, fit.found_rows(conn), master=MASTER)
    assert not res.prescreened and set(res.shadow) == {bad1, bad2} and len(res.kept) == 3


def test_snippets_abstain(conn, search, monkeypatch):
    _fake_ollama(monkeypatch)
    _no_explore(monkeypatch)
    search["mode"] = "auto"
    snip = _add(conn, "Machine Learning Engineer", "Snip", "Short snippet.")
    conn.commit()
    monkeypatch.setattr(prescreen, "calibrate", lambda conn, c=None, master=None: _cal(1e9))
    res = fit.prefilter(conn, fit.found_rows(conn), master=MASTER)
    assert [r["job_id"] for r in res.kept] == [snip] and not res.prescreened and not res.shadow


# ---- exploration ----
def _calls(conn, n):
    for _ in range(n):
        conn.execute("INSERT INTO claude_calls(purpose, ok, seconds) VALUES ('fit', 1, 1)")
    conn.commit()


def test_exploration_sends_best_would_skip_first_in_auto(conn, search, monkeypatch):
    _fake_ollama(monkeypatch)
    search["mode"] = "auto"
    good, bad1, bad2, thr = _pool(conn)
    _calls(conn, 8)                                                   # 8 % 8 == 0 -> explore
    monkeypatch.setattr(prescreen, "calibrate", lambda conn, c=None, master=None: _cal(thr))
    res = fit.prefilter(conn, fit.found_rows(conn), master=MASTER)
    assert res.audit and res.audit[0] in (bad1, bad2)
    assert [r["job_id"] for r in res.kept] == [res.audit[0], good]    # head of kept
    assert res.audit[0] not in res.prescreened and len(res.prescreened) == 1
    fit.apply_prefilter(conn, res)
    assert conn.execute("SELECT COUNT(*) FROM events WHERE kind='prescreen_audit' AND job_id=?",
                        (res.audit[0],)).fetchone()[0] == 1


def test_shadow_mode_never_reorders_even_on_explore_cycle(conn, search, monkeypatch):
    _fake_ollama(monkeypatch)
    good, bad1, bad2, thr = _pool(conn)
    _calls(conn, 8)
    monkeypatch.setattr(prescreen, "calibrate", lambda conn, c=None, master=None: _cal(thr))
    shadow = fit.prefilter(conn, fit.found_rows(conn), master=MASTER)
    search["mode"] = "auto"
    monkeypatch.setattr(prescreen, "explore_due", lambda conn, c=None: False)
    fit.prefilter(conn, fit.found_rows(conn), master=MASTER)
    monkeypatch.setattr(prescreen, "calibrate", lambda conn, c=None, master=None: _cal(-math.inf))
    baseline = fit.prefilter(conn, fit.found_rows(conn), master=MASTER)
    assert shadow.audit == []
    assert [r["job_id"] for r in shadow.kept] == [r["job_id"] for r in baseline.kept]


def test_no_exploration_off_cycle(conn, search, monkeypatch):
    _fake_ollama(monkeypatch)
    good, bad1, bad2, thr = _pool(conn)
    _calls(conn, 3)
    monkeypatch.setattr(prescreen, "calibrate", lambda conn, c=None, master=None: _cal(thr))
    assert not fit.prefilter(conn, fit.found_rows(conn), master=MASTER).audit
    assert not prescreen.explore_due(conn, {"explore_every": 0})


def test_exploration_noop_without_would_skips(conn, search, monkeypatch):
    _fake_ollama(monkeypatch)
    _add(conn, "Machine Learning Engineer", "Good", GOOD)
    conn.commit()
    res = fit.prefilter(conn, fit.found_rows(conn), master=MASTER)    # 0 calls -> due, nothing to skip
    assert res.audit == [] and len(res.kept) == 1


# ---- readmit ----
def test_readmit_by_threshold_all_and_job(conn, search):
    search["mode"] = "auto"
    lo = _add(conn, "ML Engineer", "Lo", GOOD, "low_fit")
    hi = _add(conn, "ML Engineer", "Hi", GOOD, "low_fit")
    other = _add(conn, "ML Engineer", "Other", GOOD, "low_fit")
    for jid, sc in ((lo, 10.0), (hi, 60.0)):
        pipeline.transition(conn, jid, "low_fit", "local prescreen: rank x < y (n=1, pos=1, recall 1.000)",
                            local_score=sc)
    pipeline.transition(conn, other, "low_fit", "fit 50 < 85", local_score=99.0)
    assert prescreen.readmit(conn, _cal(40.0)) == 1                  # only hi
    st = {r["job_id"]: r["stage"] for r in conn.execute("SELECT job_id, stage FROM pipeline")}
    assert st == {lo: "low_fit", hi: "found", other: "low_fit"}      # never touches non-prescreen skips
    assert prescreen.readmit(conn, _cal(40.0), job_id=lo) == 1
    assert prescreen.readmit(conn, _cal(40.0), everything=True) == 0
    assert conn.execute("SELECT stage FROM pipeline WHERE job_id=?", (other,)).fetchone()[0] == "low_fit"


def test_next_job_run_one_readmits_lifted_skips(conn, search, monkeypatch):
    from careerops.commands import next_job
    jid = _add(conn, "ML Engineer", "Lo", GOOD, "low_fit")
    pipeline.transition(conn, jid, "low_fit", "local prescreen: rank 1.0 < 5.0 (n=1, pos=1, recall 1.000)",
                        local_score=10.0)
    conn.commit()
    monkeypatch.setattr(prescreen, "calibrate", lambda conn, c=None, master=None: _cal(5.0))
    monkeypatch.setattr(prescreen, "readmit", lambda conn, cal, **k: 2)
    monkeypatch.setattr(next_job, "_pick", lambda conn, live: ("score", None, "x"))
    monkeypatch.setattr(fit, "found_rows", lambda conn: [])
    out = next_job.run_one(False)
    assert any("prescreen: 2 skipped" in s for s in out["steps"]) and out["note"] == "no new jobs to score"


# ---- CLI ----
def _main():
    from careerops.commands import prescreen as cmd

    @click.group()
    def main(): ...
    cmd.register(main)
    return main


def test_cli_calibrate_prints_and_writes(conn, search, monkeypatch, tmp_path):
    from careerops import paths
    for i in range(3):
        _add(conn, "Machine Learning Engineer", f"S{i}", GOOD, "fit_scored", sim=0.9, fit_score=80)
    for i in range(3):
        _add(conn, "Machine Learning Engineer", f"F{i}", BAD, "found", sim=0.9)
    conn.commit()
    monkeypatch.setattr(rank, "load_terms", lambda: rank.master_terms(MASTER))
    r = CliRunner().invoke(_main(), ["prescreen-calibrate", "--write"])
    assert r.exit_code == 0, r.output
    for needle in ("mode", "labeled (n)     3", "threshold", "recall", "found pool", "audit misses",
                   "eligible        False"):
        assert needle in r.output
    data = json.loads((paths.DATA_DIR / "prescreen_calibration.json").read_text())
    assert data["n"] == 3 and data["n_pos"] == 3 and data["eligible"] is False and data["found"] == 3


def test_cli_calibrate_warns_when_over_half_would_skip(conn, search, monkeypatch):
    for i in range(3):
        _add(conn, "Machine Learning Engineer", f"S{i}", GOOD, "fit_scored", sim=0.9, fit_score=80)
    for i in range(4):
        _add(conn, "Machine Learning Engineer", f"F{i}", BAD, "found", sim=0.9)
    conn.commit()
    monkeypatch.setattr(rank, "load_terms", lambda: rank.master_terms(MASTER))
    search["margin"] = 0.0
    r = CliRunner().invoke(_main(), ["prescreen-calibrate"])
    assert "WARNING" in r.output and "4/4" in r.output


def test_cli_readmit(conn, search):
    jid = _add(conn, "ML Engineer", "Lo", GOOD, "found")
    pipeline.transition(conn, jid, "low_fit", "local prescreen: rank 1.0 < 5.0 (n=1, pos=1, recall 1.000)",
                        local_score=1.0)
    conn.commit()
    r = CliRunner().invoke(_main(), ["prescreen-readmit", "--job", str(jid)])
    assert r.exit_code == 0 and "re-admitted 1" in r.output
    with db.connect() as c:
        assert c.execute("SELECT stage FROM pipeline WHERE job_id=?", (jid,)).fetchone()[0] == "found"


def test_prescreen_never_calls_claude(conn, search, monkeypatch):
    _fake_ollama(monkeypatch)
    monkeypatch.setattr(claude_cli, "run", lambda *a, **k: pytest.fail("claude called"))
    _pool(conn)
    fit.prefilter(conn, fit.found_rows(conn), master=MASTER)


def test_readmit_everything_when_not_active(conn, search):
    ids = []
    for i, sc in enumerate((1.0, 90.0)):
        jid = _add(conn, "ML Engineer", f"C{i}", GOOD, "found")
        pipeline.transition(conn, jid, "low_fit", "local prescreen: rank 1.0 < 5.0 (n=1, pos=1, recall 1.000)",
                            local_score=sc)
        ids.append(jid)
    # shadow mode (not active): even a row far below the threshold comes back
    assert prescreen.readmit(conn, _cal(50.0)) == 2


def test_active_false_after_audit_miss(conn, search):
    search["mode"] = "auto"
    cal = _cal(50.0)
    assert prescreen.active(cal)
    cal.audit_misses = 1
    assert not prescreen.active(cal)


def test_calibrate_counts_audit_misses_from_events(conn, search):
    search["mode"] = "auto"
    jid = _add(conn, "ML Engineer", "Aud", GOOD, "fit_scored", sim=0.9, fit_score=80)
    conn.execute("UPDATE pipeline SET local_score = -50 WHERE job_id = ?", (jid,))
    pipeline.log_event(conn, jid, "prescreen_audit", "explore")
    cal = prescreen.calibrate(conn, master=MASTER)
    assert cal.audit_misses == 1 and not prescreen.active(cal)
