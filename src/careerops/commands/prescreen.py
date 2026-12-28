"""`careerops prescreen-calibrate` / `prescreen-readmit`: the local prescreen's threshold and undo."""
from __future__ import annotations

import click


def register(main) -> None:
    @main.command("prescreen-calibrate")
    @click.option("--write", is_flag=True,
                  help="Also write data/prescreen_calibration.json.")
    def prescreen_calibrate_cmd(write: bool) -> None:
        """Calibrate the local prescreen on every Claude-scored job and report what it would do."""
        from .. import db, fit, paths, prescreen, rank

        db.init_db()
        c = prescreen.cfg()
        with db.connect() as conn:
            cal = prescreen.calibrate(conn, c)
            audited, misses = prescreen.audit_misses(conn, cal, c)
            cal.audit_misses = misses
            found = fit.found_rows(conn)
            terms = rank.load_terms()
            would = abstain = 0
            for r in found:
                rk = rank.rank_score(r, terms)
                v = prescreen.verdict(r, rk, cal)
                would += v == "skip"
                abstain += v == "abstain"
        thr = f"{cal.threshold:.2f}" if cal.threshold != float("-inf") else "none (no positives)"
        share = would / len(found) if found else 0.0
        click.echo(f"mode            {c['mode']}  (explore every {c['explore_every']} fit calls)")
        click.echo(f"labeled (n)     {cal.n}   positives (fit >= {c['positive_fit']}): {cal.n_pos}")
        click.echo(f"threshold       {thr}   (margin {c['margin']})")
        click.echo(f"recall          {cal.recall:.3f}   (target {c['min_recall']})")
        click.echo(f"labeled skip    {cal.labeled_skip_rate:.1%} of scored jobs fall below the threshold")
        click.echo(f"found pool      {would}/{len(found)} ({share:.1%}) would skip, "
                   f"{abstain} abstain (snippet / no similarity)")
        click.echo(f"audit misses    {misses} of {audited} audited exploration pick(s) were positives below the threshold")
        click.echo(f"eligible        {cal.eligible}   ({cal.why})")
        click.echo(f"active          {prescreen.active(cal, c)}   (needs mode=auto and eligible)")
        if share > 0.5:
            click.secho(f"WARNING: {share:.0%} of the found pool would be skipped -- "
                        "check the threshold before enabling auto mode", fg="yellow")
        if write:
            path = paths.DATA_DIR / "prescreen_calibration.json"
            prescreen.write_calibration(path, cal, {
                "found": len(found), "found_would_skip": would, "found_abstain": abstain,
                "audited": audited})
            click.echo(f"wrote {path}")

    @main.command("prescreen-readmit")
    @click.option("--all", "everything", is_flag=True,
                  help="Re-admit every prescreen skip, whatever its score.")
    @click.option("--job", "job_id", type=int, default=None, help="Re-admit one job id.")
    def prescreen_readmit_cmd(everything: bool, job_id: int | None) -> None:
        """Move local-prescreen skips back to 'found' (default: those at/above the current threshold)."""
        from .. import db, prescreen

        db.init_db()
        with db.connect() as conn:
            cal = prescreen.calibrate(conn)
            n = prescreen.readmit(conn, cal, job_id=job_id, everything=everything)
            conn.commit()
        click.echo(f"re-admitted {n} job(s) to 'found'")
