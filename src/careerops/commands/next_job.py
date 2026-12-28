"""``careerops next-job``: one job at a time, start to finish.

the applicant's rule: take ONE job and carry it as far as it can go (fit score ->
tailor -> submit) before touching the next. The scheduled cycle calls this
repeatedly; each call finishes (or parks) its job before returning.

Where a job can stop:
  * fit below the bar           -> low_fit / flagged (done; next call takes another)
  * awaiting_approval            -> waits for the applicant on the website (first 20)
  * ready, route chrome/manual  -> waits for the Chrome applier / "needs you"
  * ready, greenhouse, live off  -> waits until live submit is turned on
"""
from __future__ import annotations

import fcntl
import json
import os

import click

from .. import db, paths, pipeline


def _live_allowed() -> bool:
    # Read through config.env so the .env file counts (the launchd cycle does
    # not export it); a bare os.environ read left every scheduled Greenhouse
    # job parked at 'ready' with "live submit is off".
    from .. import config
    return (config.env("CAREEROPS_ALLOW_LIVE_SUBMIT", "") or "").strip().lower() == "true"


def _pick(conn, live: bool) -> tuple[str, int | None, str]:
    """(step, job_id, why). Finish what is already in flight before starting new.
    At night only jobs passing the top-candidate rules are carried forward."""
    from .. import fit
    if live:
        for r in conn.execute(
                "SELECT job_id, fit_json, years_asked FROM pipeline WHERE stage='ready' "
                "AND route='greenhouse_python' AND resume_pdf IS NOT NULL "
                "ORDER BY COALESCE(fit_score,0) DESC").fetchall():
            if fit.allowed_now(r["fit_json"], r["years_asked"]):
                return "submit", r["job_id"], "ready greenhouse job waiting to be submitted"
    from .. import company_size
    cands = conn.execute(
        "SELECT p.job_id, j.company, p.fit_json, p.years_asked FROM pipeline p "
        "JOIN jobs j ON j.id = p.job_id WHERE p.stage='fit_scored' "
        "ORDER BY COALESCE(json_extract(p.fit_json,'$.priority'), p.fit_score, 0) DESC, "
        "p.fit_score DESC").fetchall()
    cands = [r for r in cands if fit.allowed_now(r["fit_json"], r["years_asked"])]
    for r in company_size.small_first(conn, cands):
        return "tailor", r["job_id"], "fit-scored job waiting to be tailored"
    return "score", None, "start a new job"


def _closed(job_id: int) -> str | None:
    """Reason if the posting is stale/closed (the job is moved to 'skipped')."""
    from .. import liveness
    with db.connect() as conn:
        row = db.get_job(conn, job_id)
        ok, why = liveness.posting_open(row) if row else (False, "job missing")
        if not ok:
            pipeline.transition(conn, job_id, "skipped", why)
            return why
    return None


def run_one(live: bool, force: bool = False) -> dict:
    """Carry one job as far as it can go. Returns a summary dict."""
    from .. import claude_cli, fit, orchestrate, tailor_external

    out: dict = {"job_id": None, "steps": [], "final_stage": None, "note": ""}
    db.init_db()
    with db.connect() as conn:
        pipeline.trim_per_company(conn)
        readmitted = fit.readmit_for_day(conn)
        if readmitted:
            out["steps"].append(f"day mode: {readmitted} scored job(s) re-admitted")
        from .. import prescreen
        lifted = prescreen.readmit(conn, prescreen.calibrate(conn))
        if lifted:
            out["steps"].append(f"prescreen: {lifted} skipped job(s) re-admitted")
        conn.commit()
        from .. import now as now_mod
        now_mod.set_step("pick")
        step, job_id, why = _pick(conn, live)
        if step == "score":
            from .. import liveness
            rows = []
            for r in fit.found_rows(conn):
                if liveness.is_recent(r):
                    rows.append(r)
                else:
                    pipeline.transition(conn, r["job_id"], "skipped",
                                        f"posting not seen in the last {liveness.max_age_days()} days")
            conn.commit()
            if not rows:
                out["note"] = "no new jobs to score"
                return out
            from .. import company_size
            if not company_size.can_start_big(conn):
                # Drop big companies BEFORE the prefilter's top-N cut, or the
                # cut can fill entirely with big companies and starve every
                # small-company posting ("only big companies left").
                small = [r for r in rows if not company_size.is_big(conn, r["company"])]
                if small:
                    rows = small
            res = fit.prefilter(conn, rows)
            if res.skipped:
                out["note"] = f"prefilter skipped: {res.skipped}"
                return out
            fit.apply_prefilter(conn, res)
            conn.commit()
            if not res.kept:
                out["note"] = "prefilter kept nothing"
                return out
            from .. import company_size
            ordered = company_size.small_first(conn, list(res.kept))
            if not company_size.can_start_big(conn):
                ordered = [r for r in ordered if not company_size.is_big(conn, r["company"])]
            if not ordered:
                out["note"] = (f"only big companies left and {company_size.max_big_per_day()} "
                               "already started today; waiting for tomorrow")
                return out
            row = ordered[0]
            job_id = row["job_id"]
            out["job_id"] = job_id
            conn.commit()
            why_closed = _closed(job_id)
            if why_closed:
                out["final_stage"], out["note"] = "skipped", why_closed
                return out
            # Score against the WHOLE posting: a snippet from an aggregator or a
            # list gets replaced with the full page text first.
            from .. import jd_full
            if jd_full.ensure(conn, job_id, row):
                new = conn.execute("SELECT description FROM jobs WHERE id = ?",
                                   (job_id,)).fetchone()
                row = {**dict(row), "description": new["description"]}
            now_mod.set_step("score", row)
            conn.commit()   # never hold the write lock across the Claude call
            try:
                result = fit.score_job(row, fit.load_master())
            except claude_cli.BudgetExceeded as e:
                out["note"] = f"budget: {e}"
                return out
            stage, reason, _ = fit.record_fit(conn, row, result)
            conn.commit()
            out["steps"].append(f"fit {result['fit_score']:.0f} -> {stage}")
            if stage != "fit_scored":
                out["final_stage"], out["note"] = stage, reason
                return out
            step = "tailor"
        out["job_id"] = job_id

    from .. import now as now_mod
    with db.connect() as conn:
        _j = db.get_job(conn, job_id) if job_id else None
    if step == "tailor":
        if _j is not None:
            now_mod.set_step("tailor", _j)
        why_closed = _closed(job_id)
        if why_closed:
            out["final_stage"], out["note"] = "skipped", why_closed
            return out
        # A job can reach 'fit_scored' without its full page (day-mode readmit, the
        # `fit` command): fetch it now, or tailoring fails on a snippet.
        from .. import jd_full
        with db.connect() as conn:
            _row = db.get_job(conn, job_id)
            if _row is not None:
                jd_full.ensure(conn, job_id, _row)
        try:
            res = tailor_external.tailor_job(job_id, force=force)
        except claude_cli.BudgetExceeded as e:
            out["note"] = f"budget: {e}"
            return out
        out["steps"].append(f"tailor -> {res.stage}")
        if res.stage != "ready":
            out["final_stage"] = res.stage
            out["note"] = {"awaiting_approval": "waiting for your approval on the website"}.get(
                res.stage, res.reason or "")
            return out
        step = "submit"

    with db.connect() as conn:
        p = pipeline.get(conn, job_id)
    route = p["route"] if p else None
    if route != "greenhouse_python":
        out["final_stage"] = "ready"
        out["note"] = ("waiting for the Chrome applier" if route == "chrome"
                       else "ready for a 2-minute manual submit (needs you)")
        return out
    if not live:
        out["final_stage"] = "ready"
        out["note"] = "ready; live submit is off"
        return out
    why_closed = _closed(job_id)
    if why_closed:
        out["final_stage"], out["note"] = "skipped", why_closed
        return out
    if _j is not None:
        now_mod.set_step("submit", _j)
    summary = orchestrate.run_ready_greenhouse(dry_run=False, cap_override=1, only_job_id=job_id)
    with db.connect() as conn:
        p = pipeline.get(conn, job_id)
    out["steps"].append(f"submit -> {p['stage'] if p else '?'}")
    out["final_stage"] = p["stage"] if p else None
    out["note"] = "; ".join(summary.get("skip_reasons") or [])[:300]
    return out


def register(main: click.Group) -> None:
    @main.command("next-job")
    @click.option("--live/--dry-run", default=False,
                  help="Submit for real (also needs CAREEROPS_ALLOW_LIVE_SUBMIT=true).")
    @click.option("--force", is_flag=True,
                  help="Ignore the per-job cap of 2 tailor attempts.")
    def next_job_cmd(live: bool, force: bool) -> None:
        """Take ONE job start to finish: fit score -> tailor -> submit."""
        lock_path = paths.DATA_DIR / "next-job.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with open(lock_path, "w") as fh:
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                click.echo(json.dumps({"note": "another next-job is running"}))
                raise SystemExit(4)
            from .. import now as now_mod
            try:
                res = run_one(live and _live_allowed(), force=force)
            finally:
                now_mod.clear()
        click.echo(json.dumps(res))
        if res["job_id"] is None:
            raise SystemExit(3)  # nothing to do: tells the cycle to stop looping
