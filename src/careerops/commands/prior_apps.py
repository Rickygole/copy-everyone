"""`careerops prior-apps` -- read-only Gmail index of applications made outside the system."""
from __future__ import annotations

import json
from datetime import date

import click


def register(main) -> None:
    @main.command("prior-apps")
    @click.option("--since", "since_s", default="2026-01-01", show_default=True,
                  metavar="YYYY-MM-DD", help="Scan mail since this date.")
    @click.option("--dry-run", is_flag=True, help="Print what would be indexed; write nothing.")
    @click.option("--inbox-only", is_flag=True, help="Skip [Gmail]/All Mail.")
    def prior_apps_cmd(since_s, dry_run, inbox_only):
        """Index Gmail application-confirmation mail so the duplicate guard sees it."""
        from .. import db, outcomes, prior_apps, verify_email

        try:
            since = date.fromisoformat(since_s)
        except ValueError:
            raise click.BadParameter("expected YYYY-MM-DD", param_hint="--since")
        M, err = verify_email.connect()
        if M is None:
            raise click.ClickException(err or "IMAP unavailable")
        own = [verify_email._creds()[0]]
        if not dry_run:
            db.init_db()
        folders = ("INBOX",) if inbox_only else ("INBOX", outcomes.ALL_MAIL)
        try:
            with db.connect() as conn:
                res = prior_apps.scan(conn, M, since=since, write=not dry_run,
                                      folders=folders, own_addresses=own)
        finally:
            try:
                M.logout()
            except Exception:  # noqa: BLE001
                pass
        out = {k: v for k, v in res.items() if k != "rows"}
        out["dry_run"] = dry_run
        if dry_run:
            out["list"] = [{"company": r["company"], "company_norm": r["company_norm"],
                            "subject": r["subject"], "date": (r["received_at"] or "")[:10]}
                           for r in res["rows"]]
        click.echo(json.dumps(out, indent=2))
