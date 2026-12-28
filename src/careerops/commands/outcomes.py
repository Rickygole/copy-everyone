"""`careerops outcomes` -- read-only Gmail scan -> reply/rejection/interview stats."""
from __future__ import annotations

from datetime import date

import click


def render(s: dict) -> str:
    lines = [
        "Outcomes",
        f"  submitted       {s['submitted']}",
        f"  replies         {s['replies']}",
        f"    rejections    {s['rejections']}",
        f"    interviews    {s['interviews']}",
        f"    assessments   {s['assessments']}",
        f"    other         {s['other']}",
        f"  no reply        {s['no_reply']}   (confirmation only: {s['confirmations']})",
        f"  callback rate   {s['callback_rate'] * 100:.1f}%  (interview + assessment / submitted)",
        "",
        f"  {'company':<34}{'apps':>5}  status",
    ]
    for c in s["by_company"]:
        lines.append(f"  {c['company'][:33]:<34}{c['submitted']:>5}  {c['status'] or 'no reply'}")
    return "\n".join(lines)


def register(main) -> None:
    @main.command("outcomes")
    @click.option("--since", "since_s", default=None, metavar="YYYY-MM-DD",
                  help="Scan mail since this date (default: earliest applied_date, else 120 days).")
    @click.option("--dry-run", is_flag=True, help="Classify and print; write nothing to outcomes.")
    @click.option("--max-claude", default=20, show_default=True, type=int,
                  help="Cap on Claude fallback calls (only when qwen confidence < 0.7).")
    @click.option("--all-mail", is_flag=True, help="Also scan [Gmail]/All Mail (read-only).")
    @click.option("--reclassify-status", is_flag=True,
                  help="Re-check stored qwen 'other' rows whose subject reads like a status update "
                       "(e.g. 'Update on your ... application'); rules, then Claude.")
    def outcomes_cmd(since_s, dry_run, max_claude, all_mail, reclassify_status):
        """Read-only Gmail scan: classify replies to submitted applications."""
        from .. import db, outcomes, verify_email

        since = None
        if since_s:
            try:
                since = date.fromisoformat(since_s)
            except ValueError:
                raise click.BadParameter("expected YYYY-MM-DD", param_hint="--since")

        M, err = verify_email.connect()
        if M is None:
            raise click.ClickException(err or "IMAP unavailable")
        own = [verify_email._creds()[0]]
        try:
            from .. import config
            own.append((config.profile().get("identity") or {}).get("email"))
        except Exception:  # noqa: BLE001 - profile.yaml may be absent
            pass
        if not dry_run:
            db.init_db()
        try:
            with db.connect() as conn:
                folders = ("INBOX", outcomes.ALL_MAIL) if all_mail else ("INBOX",)
                if reclassify_status:
                    res = outcomes.reclassify_status(conn, M, max_claude=max_claude,
                                                     folders=folders, write=not dry_run)
                    for r in res.new:
                        click.echo(f"  re-classified: {r['subject'][:60]!r} -> {r['label']} "
                                   f"({r['method']}, {r['confidence']:.2f})")
                    click.echo(f"reclassify-status: {len(res.new)} judged, {res.pending} still pending, "
                               f"claude calls {res.claude_used}/{max_claude}"
                               f"{' (dry-run, nothing written)' if dry_run else ''}")
                    return
                res = outcomes.run(conn, M, since=since, max_claude=max_claude,
                                   folders=folders, write=not dry_run, own_addresses=own)
                try:
                    orep = outcomes.scan_outreach_replies(conn, M, write=not dry_run)
                    if orep["replied"] or orep["bounced"]:
                        click.echo(f"recruiter outreach: {len(orep['replied'])} replied, "
                                   f"{len(orep['bounced'])} bounced")
                except Exception as e:  # noqa: BLE001 - never break the application scan
                    click.echo(f"recruiter outreach scan skipped: {type(e).__name__}")
                apps = outcomes.load_apps(conn, since)
                rows = outcomes.stored_outcomes(conn) + (
                    [{"job_id": r["job_id"], "label": r["label"]} for r in res.new]
                    if dry_run else [])
        finally:
            try:
                M.logout()
            except Exception:  # noqa: BLE001
                pass
        click.echo(render(outcomes.summarize(apps, rows)))
        click.echo(f"\nscanned {res.scanned} candidate messages, classified {len(res.new)} new"
                   f"{' (dry-run, nothing written)' if dry_run else ''}; "
                   f"claude calls {res.claude_used}/{max_claude}; unclassified (retry next run) {res.pending}")
