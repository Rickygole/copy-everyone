"""Offline eval: does the free local ranking pick jobs that clear the Claude fit bar?

Labels are the Claude fit scores already in the DB (pipeline.fit_score). Run on a
COPY of the database -- this script never writes to it:

    cp data/career.db /tmp/ranking-eval.db
    uv run python scripts/eval_ranking.py /tmp/ranking-eval.db [--embed-full]

Compares the old order (prefilter similarity, then small companies first) with
the new one (rank.rank_score, then small companies first) on:
  * Spearman correlation of the ranking score with the fit score
  * mean fit / hits (fit >= 85, >= 80) among the top picks of the whole set
  * simulated cycles: random pools of POOL found jobs, pick PICKS per cycle
--retrim simulates `pipeline-sync --readmit-trimmed` on a temporary copy.
--embed-full additionally re-embeds title + the first 6000 chars of each posting
with the local Ollama model, to test a longer-text similarity.
"""
from __future__ import annotations

import argparse
import random
import sqlite3
import statistics
import sys
from pathlib import Path


def spearman(xs: list[float], ys: list[float]) -> float:
    def ranks(v: list[float]) -> list[float]:
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = ranks(xs), ranks(ys)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else 0.0


def retrim_report(src: Path) -> None:
    """Re-run the per-company trim with readmit=True on a throwaway copy and
    compare the found pool before/after (no labels exist for skipped jobs, so
    this reports the local rank score and title-rule pass rate only)."""
    import shutil
    import tempfile

    from careerops import config, db, match, paths, pipeline, rank
    tmp = Path(tempfile.mkdtemp()) / "retrim.db"
    shutil.copy(src, tmp)
    paths.DB_PATH = tmp
    terms, search = rank.load_terms(), config.search()
    q = ("SELECT p.job_id, j.title, j.description, j.company, j.location, j.remote "
         "FROM pipeline p JOIN jobs j ON j.id = p.job_id WHERE p.stage = 'found'")
    with db.connect() as conn:
        before = conn.execute(q).fetchall()
        out = pipeline.trim_per_company(conn, readmit=True)
        after = conn.execute(q).fetchall()
    print(f"\nre-trim with readmit (on a copy): {out}")
    for name, pool in (("found pool now", before), ("after readmit", after)):
        live = [r for r in pool if match.hard_filter(dict(r), search).passed]
        ranks = [rank.rank_score(r, terms, use_similarity=False).score for r in live]
        print(f"  {name:15} {len(pool):4d} jobs, {len(live):4d} pass title rules, "
              f"mean rank {statistics.fmean(ranks) if ranks else 0:5.1f}, "
              f"rank>=15: {sum(x >= 15 for x in ranks)}")
    shutil.rmtree(tmp.parent, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("db")
    ap.add_argument("--pool", type=int, default=20)
    ap.add_argument("--picks", type=int, default=8)
    ap.add_argument("--trials", type=int, default=5000)
    ap.add_argument("--embed-full", action="store_true")
    ap.add_argument("--retrim", action="store_true",
                    help="also simulate `pipeline-sync --readmit-trimmed` on a temp copy")
    a = ap.parse_args()

    src = Path(a.db).resolve()
    if src.name == "career.db" and src.parent.name == "data":
        sys.exit("refusing to run on the live DB; copy it first")
    from careerops import company_size, fit, rank
    conn = sqlite3.connect(f"file:{src}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT p.job_id, p.fit_score, p.prefilter_score, p.fit_json, j.company, j.title, "
        "j.description, j.source FROM pipeline p JOIN jobs j ON j.id = p.job_id "
        "WHERE p.fit_score IS NOT NULL ORDER BY p.job_id").fetchall()
    rows = [dict(r) for r in rows]
    master = fit.load_master()
    terms = rank.master_terms(master)
    big = {r["company"]: company_size.is_big(conn, r["company"]) for r in rows}

    variants: dict[str, dict[int, float]] = {
        "old: prefilter similarity": {r["job_id"]: r["prefilter_score"] or 0 for r in rows},
        "new: rank_score": {r["job_id"]: rank.rank_score(r, terms).score for r in rows},
        "new without similarity": {r["job_id"]: rank.rank_score(r, terms, use_similarity=False).score
                                   for r in rows},
    }
    if a.embed_full:
        chunks = [c["text"] for c in fit.cv_entries(master)]
        cv = fit._embed(["search_document: " + c for c in chunks])
        full = {}
        for r in rows:
            v = fit._embed(["search_query: " + f"{r['title']}\n{(r['description'] or '')[:6000]}"])[0]
            full[r["job_id"]] = fit.similarity(v, cv)
        variants["full-text similarity only"] = full
        variants["new with full-text similarity"] = {
            r["job_id"]: rank.rank_score(r, terms, similarity=full[r["job_id"]]).score for r in rows}

    fits = {r["job_id"]: r["fit_score"] for r in rows}
    print(f"labeled jobs: {len(rows)}; fit>=85: {sum(f >= 85 for f in fits.values())}; "
          f"fit>=80: {sum(f >= 80 for f in fits.values())}; mean fit {statistics.fmean(fits.values()):.1f}")
    print(f"simulated cycles: pool {a.pool} found jobs, {a.picks} picks, {a.trials} trials\n")

    def pick(pool: list[dict], sc: dict[int, float], k: int) -> list[dict]:
        ordered = sorted(pool, key=lambda r: -sc[r["job_id"]])
        ordered = sorted(ordered, key=lambda r: big[r["company"]])   # small_first (stable)
        return ordered[:k]

    hdr = f"{'ranking':32} {'spearman':>8} {'top8 mean':>9} {'top8 >=85':>9} {'top8 >=80':>9} " \
          f"{'cyc mean':>8} {'cyc >=85/cyc':>12} {'cyc >=80/cyc':>12} {'P(>=1 hit85)':>12}"
    print(hdr)
    for name, sc in variants.items():
        ids = [r["job_id"] for r in rows]
        rho = spearman([sc[i] for i in ids], [fits[i] for i in ids])
        top = pick(rows, sc, a.picks)
        rng = random.Random(7)
        means, h85, h80, any85 = [], [], [], 0
        for _ in range(a.trials):
            pool = rng.sample(rows, min(a.pool, len(rows)))
            got = [fits[r["job_id"]] for r in pick(pool, sc, a.picks)]
            means.append(statistics.fmean(got))
            h85.append(sum(f >= 85 for f in got))
            h80.append(sum(f >= 80 for f in got))
            any85 += any(f >= 85 for f in got)
        print(f"{name:32} {rho:8.3f} {statistics.fmean(fits[r['job_id']] for r in top):9.1f} "
              f"{sum(fits[r['job_id']] >= 85 for r in top):9d} {sum(fits[r['job_id']] >= 80 for r in top):9d} "
              f"{statistics.fmean(means):8.1f} {statistics.fmean(h85):12.2f} {statistics.fmean(h80):12.2f} "
              f"{any85 / a.trials:12.2f}")

    # random baseline for the simulated cycles
    rng = random.Random(7)
    means = [statistics.fmean(fits[r["job_id"]] for r in rng.sample(rows, a.picks))
             for _ in range(a.trials)]
    print(f"{'random picks':32} {'':8} {'':9} {'':9} {'':9} {statistics.fmean(means):8.1f}")

    print("\nfit by rank band (new rank_score):")
    sc = variants["new: rank_score"]
    for lo, hi in ((15, 99), (5, 15), (-5, 5), (-99, -5)):
        band = [fits[r["job_id"]] for r in rows if lo <= sc[r["job_id"]] < hi]
        if band:
            print(f"  rank [{lo:>3},{hi:>3}): n={len(band):2d}  mean fit {statistics.fmean(band):5.1f}  "
                  f"max {max(band):5.1f}  >=80: {sum(f >= 80 for f in band)}  >=85: {sum(f >= 85 for f in band)}")

    if a.retrim:
        retrim_report(src)

    print("\nnew order over all labeled jobs (rank score, fit, title):")
    for r in sorted(rows, key=lambda r: -sc[r["job_id"]]):
        print(f"  {sc[r['job_id']]:7.1f}  fit {fits[r['job_id']]:5.1f}  {'BIG ' if big[r['company']] else '    '}"
              f"{r['company'][:22]:22}  {r['title'][:60]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
