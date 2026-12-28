"""`careerops fit`: prefilter found jobs for free, Claude-score the best."""
from __future__ import annotations

import click


def register(main) -> None:
    @main.command("fit")
    @click.option("--limit", default=20, show_default=True,
                  help="Max jobs to send to Claude this run.")
    @click.option("--prefilter-top", default=None, type=int,
                  help="Keep this many after the free prefilter (default fit.prefilter_top_n, 40).")
    @click.option("--rescore-backlog", is_flag=True,
                  help="Also seed legacy filled/needs_human jobs (companies not yet applied to).")
    def fit_cmd(limit: int, prefilter_top: int | None, rescore_backlog: bool) -> None:
        """Prefilter 'found' jobs locally, then Claude-score the top N."""
        from .. import claude_cli, db, fit

        db.init_db()
        with db.connect() as conn:
            if rescore_backlog:
                seeded, skipped = fit.seed_backlog(conn)
                click.echo(f"backlog: seeded {seeded}, skipped {skipped} (company already applied)")
            rows = fit.found_rows(conn)
            click.echo(f"{len(rows)} job(s) in 'found'")
            if not rows:
                return
            res = fit.prefilter(conn, rows, top_n=prefilter_top)
            if res.skipped:
                click.secho(res.skipped, fg="yellow")
                return
            fit.apply_prefilter(conn, res)
            conn.commit()  # release the write lock before claude_cli.run opens its own connection
            click.echo(f"prefilter: kept {len(res.kept)}, dropped {len(res.dropped)}, "
                       f"flagged {len(res.flagged)}")
            master = fit.load_master()
            todo = res.kept[:limit]
            table = []
            for row in todo:
                try:
                    result = fit.score_job(row, master)
                except claude_cli.BudgetExceeded as e:
                    click.secho(f"stopped: {e}", fg="yellow")
                    break
                except claude_cli.ClaudeError as e:
                    click.secho(f"job {row['job_id']}: claude failed ({e}); left in found", fg="red")
                    continue
                stage, reason, prio = fit.record_fit(conn, row, result)
                conn.commit()
                table.append((row["job_id"], row["company"], row["title"],
                              result["fit_score"], prio, stage, reason))
        click.echo(f"{'id':>6}  {'fit':>4}  {'prio':>5}  {'stage':<10}  company / title")
        for jid, co, title, f, p, stage, reason in sorted(table, key=lambda t: -t[4]):
            click.echo(f"{jid:>6}  {f:>4.0f}  {p:>5.0f}  {stage:<10}  {co[:22]} / {title[:40]}  [{reason}]")
