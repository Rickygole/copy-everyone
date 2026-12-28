"""Local job ranking: which found job goes to the Claude fit score next."""
from __future__ import annotations

import time

import pytest

from careerops import config, db, fit, pipeline, rank

MASTER = {"skills": {"Languages": ["Python", "PyTorch", "FastAPI"],
                     "LLMs": ["retrieval-augmented generation (RAG)", "prompt engineering"]}}
GOOD_DESC = ("You will build LLM evaluation harnesses and benchmarks for agents, run ablations, "
             "and publish. Python and PyTorch. RAG and prompt work. " * 5)
BAD_DESC = ("Own distributed training on multi-node GPU clusters (FSDP, DeepSpeed, NCCL). "
            "Write CUDA and Triton kernels. Kubernetes and Spark. "
            "7+ years of experience in ML infrastructure required. PhD required. " * 3)


def _row(title, desc=GOOD_DESC, sim=None, job_id=1):
    return {"job_id": job_id, "title": title, "description": desc, "prefilter_score": sim}


# ---- pure scoring ----
def test_target_titles_outrank_unmet_stacks():
    t = rank.master_terms(MASTER)
    good = rank.rank_score(_row("Research Engineer, LLM Evaluation"), t).score
    mid = rank.rank_score(_row("Machine Learning Engineer, Perception"), t).score
    bad = rank.rank_score(_row("GPU Kernel Engineer, Pre-training", BAD_DESC), t).score
    assert good > mid > bad


def test_unmet_requirements_years_and_phd_penalised():
    r = rank.rank_score(_row("Machine Learning Engineer", BAD_DESC))
    assert r.parts["unmet_stack"] < 0 and r.parts["years"] < 0 and r.parts["phd"] < 0


def test_title_only_posting_ranks_low():
    full = rank.rank_score(_row("Research Engineer")).score
    bare = rank.rank_score(_row("Research Engineer", desc="")).score
    assert bare < full and rank.rank_score(_row("x", desc="")).parts["short_posting"] < 0


@pytest.mark.parametrize("text,years", [
    ("5+ years of experience with Python", 5),
    ("4–12 years of experience building ML systems", 4),
    ("At least 10 years of professional experience in data science", 10),
    ("M.S. with 5+ years in ML model optimization", 5),
    ("New grad through ~5-6 years of experience, with ML research", None),
    ("We were founded 10 years ago.", None),
    ("2+ years of industry experience; 6+ years of experience preferred", 6),
])
def test_years_asked(text, years):
    assert rank.years_asked(text) == years


@pytest.mark.parametrize("text,req", [
    ("A PhD is required.", True),
    ("Requires a PhD in machine learning.", True),
    ("PhD or equivalent industry experience.", False),
    ("PhD preferred but not required.", False),
    ("Master's or PhD in CS.", False),
])
def test_phd_required(text, req):
    assert rank.phd_required(text) is req


def test_similarity_counts_but_does_not_dominate():
    hi_sim_bad = rank.rank_score(_row("ML Engineer, Recommendations & Ads", BAD_DESC, sim=0.72)).score
    lo_sim_good = rank.rank_score(_row("Research Engineer, Evals", GOOD_DESC, sim=0.62)).score
    assert lo_sim_good > hi_sim_bad
    a = rank.rank_score(_row("Research Engineer", sim=0.70)).score
    b = rank.rank_score(_row("Research Engineer", sim=0.60)).score
    assert a > b


def test_master_terms_and_cv_skill_overlap():
    t = rank.master_terms(MASTER)
    assert {"python", "pytorch", "fastapi", "rag", "prompt engineering"} <= set(t)
    with_hits = rank.rank_score(_row("Data Scientist", "We use FastAPI and PyTorch. " * 20), t)
    assert with_hits.parts["cv_skills"] > 0


def test_order_is_stable_and_uses_scores():
    rows = [_row("Research Engineer", job_id=1), _row("Research Engineer", job_id=2),
            _row("Robotics Perception Engineer", job_id=3)]
    assert [r["job_id"] for r in rank.order(rows, MASTER)] == [1, 2, 3]
    out = rank.order(rows, MASTER, scores={2: 0.80, 1: 0.55})
    assert [r["job_id"] for r in out][:2] == [2, 1]


# ---- prefilter uses the rank order ----
@pytest.fixture
def conn():
    db.init_db()
    with db.connect() as c:
        yield c


def _add(conn, title, company, desc=GOOD_DESC, stage="found", last_seen=None):
    jid, _ = db.upsert_job(conn, {"source": "greenhouse", "company": company, "title": title,
                                  "location": "Remote, US", "remote": 1,
                                  "url": f"http://x/{company}/{title}", "description": desc})
    if last_seen is not None:
        conn.execute("UPDATE jobs SET last_seen = ? WHERE id = ?", (last_seen, jid))
    pipeline.transition(conn, jid, stage, None)
    return jid


@pytest.fixture
def _search(monkeypatch):
    monkeypatch.setattr(config, "search", lambda: {
        "fit": {}, "include_title_keywords": [], "exclude_title_keywords": ["senior", "intern"]})
    monkeypatch.setattr(rank, "load_terms", lambda: rank.master_terms(MASTER))


def test_prefilter_orders_by_rank_not_similarity(conn, monkeypatch, _search):
    infra = _add(conn, "ML Infrastructure Engineer", "InfraCo", BAD_DESC)
    evals = _add(conn, "Research Engineer, Evals", "EvalCo")
    conn.commit()
    monkeypatch.setattr(fit, "ollama_up", lambda: True)
    monkeypatch.setattr(fit, "extract_fields", lambda row: {})

    def embed(texts):   # the infra posting is MORE similar to the CV by embedding
        return [[1.0, 0.0] if "Infrastructure" in t or not t.startswith("search_query")
                else [0.8, 0.6] for t in texts]
    monkeypatch.setattr(fit, "_embed", embed)
    res = fit.prefilter(conn, fit.found_rows(conn), master=MASTER)
    assert res.scores[infra] > res.scores[evals]
    assert [r["job_id"] for r in res.kept] == [evals, infra]


# ---- per-company trim keeps the best-ranked jobs ----
def test_trim_keeps_best_ranked_not_most_recent(conn, _search):
    now = time.time()
    old_good = _add(conn, "Research Engineer, LLM Evaluation", "BusyCo", last_seen=now - 3600)
    old_good2 = _add(conn, "Applied AI Engineer, Agents", "BusyCo", last_seen=now - 7200)
    new_bad = _add(conn, "GPU Kernel Engineer", "BusyCo", BAD_DESC, last_seen=now)
    new_bad2 = _add(conn, "Robotics Perception Engineer", "BusyCo", BAD_DESC, last_seen=now)
    conn.commit()
    assert pipeline.trim_per_company(conn)["skipped"] == 2
    stages = {j: pipeline.get(conn, j)["stage"] for j in (old_good, old_good2, new_bad, new_bad2)}
    assert stages == {old_good: "found", old_good2: "found",
                      new_bad: "skipped", new_bad2: "skipped"}


def test_trim_never_keeps_a_title_rule_failure_over_a_live_job(conn, _search):
    senior = _add(conn, "Senior Research Engineer, LLM Evaluation", "RuleCo")
    a = _add(conn, "Machine Learning Engineer", "RuleCo")
    b = _add(conn, "Data Scientist", "RuleCo")
    conn.commit()
    pipeline.trim_per_company(conn)
    assert pipeline.get(conn, senior)["stage"] == "skipped"
    assert {pipeline.get(conn, a)["stage"], pipeline.get(conn, b)["stage"]} == {"found"}


def test_readmit_swaps_in_better_trimmed_jobs(conn, _search):
    now = time.time()
    kept = _add(conn, "GPU Kernel Engineer", "SwapCo", BAD_DESC)
    trimmed = _add(conn, "Research Engineer, LLM Evaluation", "SwapCo", stage="skipped")
    stale = _add(conn, "Research Engineer, Benchmarks", "SwapCo", stage="skipped",
                 last_seen=now - 60 * 86400)
    dead = _add(conn, "Senior Research Engineer, Evals", "SwapCo", stage="skipped")
    other = _add(conn, "Research Engineer, Agents", "SwapCo", stage="skipped")
    scored = _add(conn, "Research Engineer, Safety Evals", "SwapCo", stage="skipped")
    for j in (trimmed, stale, dead, other):
        pipeline.transition(conn, j, "skipped", "company limit: 0 applied, 2 slot(s) left, x")
    pipeline.transition(conn, scored, "skipped", "company limit: 0 applied, 2 slot(s) left, x",
                        fit_score=40)
    conn.commit()
    # A plain trim never touches skipped jobs.
    assert pipeline.trim_per_company(conn) == {"companies": 1, "skipped": 0}
    assert pipeline.get(conn, trimmed)["stage"] == "skipped"
    out = pipeline.trim_per_company(conn, readmit=True)
    assert out["readmitted"] == 2 and out["skipped"] == 1
    st = {j: pipeline.get(conn, j)["stage"] for j in (kept, trimmed, stale, dead, other, scored)}
    assert st == {kept: "skipped", trimmed: "found", other: "found",
                  stale: "skipped", dead: "skipped", scored: "skipped"}


def test_readmit_respects_applications_already_sent(conn, _search, monkeypatch):
    monkeypatch.setattr(pipeline, "applied_company_jobs", lambda c, cn, **k: ["a", "b"])
    j = _add(conn, "Research Engineer, LLM Evaluation", "FullCo", stage="skipped")
    pipeline.transition(conn, j, "skipped", "company limit: 2 applied, 0 slot(s) left, x")
    conn.commit()
    assert pipeline.trim_per_company(conn, readmit=True)["readmitted"] == 0
    assert pipeline.get(conn, j)["stage"] == "skipped"


# ---- scored / order ----
def test_scored_pairs_match_order_and_rank_score():
    rows = [_row("GPU Kernel Engineer, Pre-training", BAD_DESC, job_id=1),
            _row("Research Engineer, LLM Evaluation", job_id=2),
            _row("Machine Learning Engineer", job_id=3)]
    pairs = rank.scored(rows, MASTER, {1: 0.8, 2: 0.8, 3: 0.8})
    assert [r["job_id"] for r, _ in pairs] == [r["job_id"] for r in rank.order(rows, MASTER, {1: 0.8, 2: 0.8, 3: 0.8})]
    assert pairs[0][0]["job_id"] == 2 and pairs[-1][0]["job_id"] == 1
    t = rank.master_terms(MASTER)
    for r, rk in pairs:
        assert rk.score == rank.rank_score(r, t, 0.8).score and "similarity" in rk.parts


def test_scored_is_stable_on_ties():
    rows = [_row("Machine Learning Engineer", job_id=i) for i in (5, 4, 6)]
    assert [r["job_id"] for r, _ in rank.scored(rows, MASTER)] == [5, 4, 6]
