"""`careerops outreach*`: `outreach` (legacy public-source drafts, never sends) and the
recruiter email queue: outreach-prepare / outreach-send / outreach-hold / outreach-cancel /
outreach-prune / outreach-pattern. Approving and editing happen on the website (/outreach)."""
from __future__ import annotations

from pathlib import Path

import click

_DB = click.option("--db", "db_path", default=None,
                   type=click.Path(exists=True, dir_okay=False, path_type=Path),
                   help="Use this SQLite file (e.g. a copy) instead of data/career.db.")


def _use_db(db_path) -> None:
    """Point every module (incl. claude_cli's call log) at a copy for dry runs."""
    if db_path is not None:
        from .. import paths
        paths.DB_PATH = Path(db_path).resolve()


def _scan_replies(conn) -> None:
    """Read-only Gmail check for replies/bounces to what was just sent."""
    from .. import outcomes, verify_email
    M, err = verify_email.connect()
    if M is None:
        raise RuntimeError(err or "IMAP unavailable")
    outcomes.scan_outreach_replies(conn, M)          # errors propagate: send_due fails closed


def _scan_rejections(conn) -> None:
    """Right before sending: classify the last ~24h of inbox mail (ATS senders included) so a
    rejection that arrived overnight blocks the email. Raises on failure (the send fails closed)."""
    from datetime import date, timedelta
    from .. import config, outcomes, verify_email
    M, err = verify_email.connect()
    if M is None:
        raise RuntimeError(err or "IMAP unavailable")
    own = [verify_email._creds()[0]]
    try:
        own.append((config.profile().get("identity") or {}).get("email"))
    except Exception:  # noqa: BLE001
        pass
    res = outcomes.run(conn, M, since=date.today() - timedelta(days=1), max_claude=5, folders=("INBOX",),
                       write=True, own_addresses=own)
    if res.pending:        # matched mail we could not classify: it might be a rejection -> fail closed
        raise RuntimeError(f"{res.pending} unclassified message(s) from our applications")


def _dry_run_isolation() -> None:
    """A dry run reads everything but writes nothing under data/ or config/: caches go to a
    temp dir and the style file is never created."""
    import tempfile
    from .. import outreach_find, outreach_queue
    outreach_find.CACHE_DIR = Path(tempfile.mkdtemp(prefix="outreach-dry-"))
    outreach_queue.READ_ONLY = True


def register(main) -> None:
    @main.command("outreach")
    @click.argument("job_id", type=int, required=False)
    @click.option("--auto", "auto", is_flag=True,
                  help="All fit>=85 jobs (ready/applying/submitted) with no outreach yet.")
    @click.option("--limit", default=None, type=int, help="Max jobs in --auto mode.")
    def outreach_cmd(job_id: int | None, auto: bool, limit: int | None) -> None:
        """Find 1-3 public contacts and draft a message (Gmail draft or website copy)."""
        from .. import claude_cli, db, outreach

        if (job_id is None) == (not auto):
            raise click.UsageError("give a JOB_ID or --auto")
        db.init_db()
        with db.connect() as conn:
            ids = [job_id] if job_id is not None else outreach.auto_job_ids(conn, limit)
            click.echo(f"{len(ids)} job(s)")
            for jid in ids:
                try:
                    res = outreach.outreach_job(conn, jid)
                except claude_cli.BudgetExceeded as e:
                    click.secho(f"stopped: {e}", fg="yellow")
                    break
                except claude_cli.ClaudeError as e:
                    click.secho(f"job {jid}: claude failed ({e})", fg="red")
                    continue
                click.echo(f"job {jid}: {len(res.created)} message(s) saved"
                           + (f" [{res.note}]" if res.note else ""))
                if "daily cap" in res.note:
                    break

    @main.command("outreach-prepare")
    @click.option("--dry-run", is_flag=True, help="Find/compose/review and print; queue nothing.")
    @click.option("--limit", default=None, type=int, help="Max new emails this run.")
    @click.option("--any-time", is_flag=True, help="Run outside the 23:50-09:00 ET prepare window.")
    @_DB
    def outreach_prepare(dry_run, limit, any_time, db_path):
        """Find the recruiter for each submitted job, write + review the email, queue it."""
        _use_db(db_path)
        from .. import db, outreach_queue as oq
        if dry_run:
            _dry_run_isolation()
        if not dry_run and not any_time and not oq.in_prepare_window():
            click.echo(f"outside the prepare window ({oq.cfg()['prepare_window']} ET); "
                       "use --any-time to override")
            return
        from .. import guardrails, paths
        db.init_db()
        try:
            with guardrails.run_lock(paths.DATA_DIR / ".outreach-prepare.lock"), db.connect() as conn:
                res = oq.prepare(conn, dry_run=dry_run, limit=limit)
        except guardrails.RunLocked as e:
            raise click.ClickException(str(e))
        for r in res:
            click.echo(f"[{r.status or '?'}] job {r.job_id} {r.company} | {r.title}"
                       + (f" | {r.person} ({r.person_title}) <{r.email}> via {r.email_source}" if r.email else "")
                       + (f" | {r.note}" if r.note else ""))
            if dry_run and r.body:
                click.echo(f"    evidence: {r.evidence}\n    subject: {r.subject}")
                click.echo("    " + r.body.replace("\n", "\n    "))
        click.echo(f"{sum(1 for r in res if r.status in ('queued', 'awaiting_approval', 'queued:followup') or r.status.startswith('dry_run'))} email(s) "
                   f"{'would be ' if dry_run else ''}prepared")

    @main.command("outreach-send")
    @click.option("--dry-run", is_flag=True, help="Show what would be sent; send and write nothing.")
    @_DB
    def outreach_send_cmd(dry_run, db_path):
        """Send due queued emails (08:00-10:00 ET, weekdays; STOP respected). Refused while
        outreach.mode is 'drafts' (the temporary rule): use `outreach-draft`."""
        from .. import outreach_queue as _oq
        if _oq.drafts_mode():
            raise click.ClickException(
                "outreach.mode is 'drafts': the system never sends recruiter email. Run "
                "`careerops outreach-draft` and send the drafts yourself from Gmail.")
        if db_path is not None and not dry_run:
            raise click.UsageError("--db is only allowed with --dry-run (real sends use data/career.db)")
        _use_db(db_path)
        from .. import db, guardrails, outreach_send
        db.init_db()
        try:
            with db.connect() as conn:
                rep = outreach_send.send_due(conn, dry_run=dry_run,
                                             scan=None if dry_run else _scan_replies,
                                             prescan=None if dry_run else _scan_rejections)
                if not dry_run and rep.sent:
                    try:
                        _scan_replies(conn)
                    except Exception as e:  # noqa: BLE001
                        click.echo(f"post-send reply scan skipped: {type(e).__name__}")
        except guardrails.RunLocked as e:
            raise click.ClickException(str(e))
        for rid in rep.sent:
            click.echo(f"{'would send' if dry_run else 'sent'} #{rid}")
        for rid, why in rep.skipped:
            click.echo(f"skipped #{rid}: {why}")
        click.echo(rep.note or f"{len(rep.sent)} sent, {len(rep.skipped)} skipped")

    @main.command("outreach-draft")
    @click.option("--dry-run", is_flag=True, help="Show what would be drafted; write nothing.")
    @_DB
    def outreach_draft_cmd(dry_run, db_path):
        """Put every queued email into Gmail Drafts (IMAP APPEND, \\Draft flag). Never sends."""
        if db_path is not None and not dry_run:
            raise click.UsageError("--db is only allowed with --dry-run")
        _use_db(db_path)
        from .. import db, guardrails, outreach_send
        db.init_db()
        try:
            with db.connect() as conn:
                rep = outreach_send.draft_due(conn, dry_run=dry_run,
                                              scan=None if dry_run else _scan_replies,
                                              prescan=None if dry_run else _scan_rejections)
        except guardrails.RunLocked as e:
            raise click.ClickException(str(e))
        for rid in rep.sent:
            click.echo(f"{'would draft' if dry_run else 'drafted'} #{rid}")
        for rid, why in rep.skipped:
            click.echo(f"skipped #{rid}: {why}")
        click.echo(rep.note or f"{len(rep.sent)} drafted, {len(rep.skipped)} skipped")

    @main.command("outreach-stats")
    def outreach_stats():
        """Sent, replies and reply rate of the recruiter emails (3-week effectiveness check)."""
        from .. import db, outreach_queue as oq
        db.init_db()
        with db.connect() as conn:
            st = oq.stats(conn)
        click.echo(f"sent {st['sent']}  replies {st['replies']}  bounced {st['bounced']}  "
                   f"reply rate {st['reply_rate'] * 100:.1f}%  (first send {st['days']} days ago)")
        if st["auto_disabled"]:
            click.echo("OUTREACH IS SWITCHED OFF: reply rate stayed under "
                       f"{oq.cfg()['effectiveness_min_rate'] * 100:.0f}% (re-enable on /outreach)")

    @main.command("outreach-hold")
    @click.argument("row_id", type=int)
    def outreach_hold(row_id):
        """Hold a waiting or queued email (the website can resume it)."""
        from .. import db, outreach_queue as oq
        db.init_db()
        with db.connect() as conn:
            try:
                oq.hold(conn, row_id)
            except oq.ActionError as e:
                raise click.ClickException(str(e))
        click.echo(f"#{row_id} held")

    @main.command("outreach-cancel")
    @click.argument("row_id", type=int)
    def outreach_cancel(row_id):
        """Cancel a waiting, queued or held email."""
        from .. import db, outreach_queue as oq
        db.init_db()
        with db.connect() as conn:
            try:
                oq.cancel(conn, row_id)
            except oq.ActionError as e:
                raise click.ClickException(str(e))
        click.echo(f"#{row_id} cancelled")

    @main.command("outreach-prune")
    @click.option("--months", default=12, show_default=True, type=int)
    def outreach_prune(months):
        """Delete outreach rows older than N months (the suppression list is kept)."""
        from .. import db, outreach_queue as oq
        db.init_db()
        with db.connect() as conn:
            n = oq.prune(conn, months)
        click.echo(f"deleted {n} row(s)")

    @main.command("outreach-pattern")
    @click.argument("state", type=click.Choice(["on", "off", "status"]))
    def outreach_pattern(state):
        """Re-enable (on) or disable (off) inferred-address sends after the bounce kill switch."""
        from .. import db, outreach_queue as oq
        db.init_db()
        with db.connect() as conn:
            if state != "status":
                oq.set_pattern_enabled(conn, state == "on")
            click.echo("pattern sends " + ("DISABLED" if oq.pattern_disabled(conn) else "enabled"))
