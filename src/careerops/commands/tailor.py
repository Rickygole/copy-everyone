"""`careerops tailor-batch` and `careerops approve` (docs/V2_CONTRACT.md: tailor)."""
from __future__ import annotations

import datetime as _dt
import os
from pathlib import Path

import click

from .. import claude_cli, db, tailor_external as te



def rules_file() -> Path:
    return te.tailor_repo() / ".claude" / "skills" / te.SKILL_NAME / "rules-from-reviews.md"


_RULES_HEADER = (
    "# Rules learned from rejected resumes\n\n"
    "Appended by `careerops approve --reject --note ...` while the first 20 resumes "
    "are in calibration. Read these before tailoring; each is a correction from "
    "the candidate himself. They never override the hard rules in SKILL.md "
    "(no invented facts, no hidden text).\n\n"
)


def _claim_next(limit: int) -> list[dict]:
    """Atomically claim up to `limit` fit_scored jobs, best priority first."""
    with db.connect() as conn:
        rows = conn.execute(
            """SELECT p.job_id, j.company, j.title,
                      COALESCE(json_extract(CASE WHEN json_valid(p.fit_json) THEN p.fit_json END,
                                            '$.priority'), p.fit_score, 0) AS prio
               FROM pipeline p JOIN jobs j ON j.id = p.job_id
               WHERE p.stage = 'fit_scored'
               ORDER BY prio DESC, p.fit_score DESC, p.job_id
               LIMIT ?""", (max(limit, 0) * 3 or 1000,)).fetchall()
        claimed: list[dict] = []
        for r in rows:
            if len(claimed) >= limit:
                break
            cur = conn.execute(
                "UPDATE pipeline SET stage='tailoring', claimed_by=?, "
                "claimed_at=datetime('now'), updated_at=datetime('now') "
                "WHERE job_id=? AND stage='fit_scored'", (f"tailor-batch:{os.getpid()}", r["job_id"]))
            if cur.rowcount == 1:
                conn.execute("INSERT INTO events(job_id, kind, detail) VALUES (?,?,?)",
                             (r["job_id"], "tailoring", "claimed by tailor-batch"))
                claimed.append({"job_id": r["job_id"], "company": r["company"],
                                "title": r["title"], "prio": r["prio"]})
        return claimed


def append_review_rule(job_id: int, company: str, title: str, note: str) -> Path:
    path = rules_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", encoding="utf-8") as fh:
        if new:
            fh.write(_RULES_HEADER)
        stamp = _dt.date.today().isoformat()
        fh.write(f"- ({stamp}, {title} at {company}, job {job_id}) "
                 f"{' '.join(note.split()) or '(rejected, no note)'}\n")
    return path


def register(main: click.Group) -> None:
    @main.command("pdf-text")
    @click.argument("pdf", type=click.Path(exists=True, dir_okay=False))
    def pdf_text(pdf: str) -> None:
        """Print a built PDF's page count, page-2 fill and extracted text
        (pypdf; no poppler needed). Read-only; used by the tailor agent."""
        from pypdf import PdfReader

        from ..resume_gate import _layout_pages
        reader = PdfReader(pdf)
        ext = []
        for _page, cs in _layout_pages(Path(pdf)):
            ext.append((max(c.y1 for c in cs) - min(c.y0 for c in cs)) if cs else 0.0)
        fill = round(ext[1] / ext[0], 2) if len(ext) > 1 and ext[0] else None
        click.echo(f"PAGES: {len(reader.pages)}  PAGE2_FILL_VS_PAGE1: {fill}")
        for i, page in enumerate(reader.pages, 1):
            click.echo(f"\n===== PAGE {i} =====")
            click.echo(page.extract_text() or "")

    @main.command("tailor-batch")
    @click.option("--limit", default=5, show_default=True, type=int,
                  help="Max jobs to tailor this run.")
    @click.option("--force", is_flag=True,
                  help="Ignore the per-job cap of 2 tailor attempts (spends more Claude calls).")
    def tailor_batch(limit: int, force: bool) -> None:
        """Tailor fit_scored jobs (best fit/priority first) through the tailor-job skill."""
        db.init_db()
        jobs = _claim_next(limit)
        if not jobs:
            click.echo("Nothing in fit_scored to tailor.")
            return
        for j in jobs:
            click.secho(f"[{j['job_id']}] {j['company']} | {j['title']}", bold=True)
            try:
                res = te.tailor_job(j["job_id"], force=force)
            except claude_cli.BudgetExceeded as exc:
                click.secho(f"  budget reached: {exc}", fg="yellow")
                te._transition(j["job_id"], "fit_scored", "budget reached before tailoring")
                break
            except Exception as exc:  # noqa: BLE001 - one job must not kill the batch
                te._transition(j["job_id"], "tailor_failed",
                               f"unexpected error: {type(exc).__name__}: {str(exc)[:300]}")
                click.secho(f"  error: {type(exc).__name__}: {exc}", fg="red")
                continue
            color = {"awaiting_approval": "green", "ready": "green",
                     "flagged": "yellow"}.get(res.stage, "red")
            click.secho(f"  -> {res.stage}" + (f" ({res.reason})" if res.reason else ""),
                        fg=color)
            if res.pdf:
                click.echo(f"     pdf: {res.pdf}")
                click.echo(f"     recruiter: {res.recruiter_score}/100  "
                           f"screener (info only): {res.screen_score}")
                missing = res.report.get("keywords_missing_supported") or []
                unsup = res.report.get("keywords_unsupported") or []
                if missing:
                    click.echo(f"     supported keywords not on the page: {', '.join(missing)}")
                if unsup:
                    click.echo(f"     not in the master (not claimed): {', '.join(unsup)}")

    @main.command("approve")
    @click.argument("job_id", type=int)
    @click.option("--reject", is_flag=True, help="Reject this resume instead of approving.")
    @click.option("--note", default="", help="Why (appended to the skill's rules-from-reviews.md).")
    def approve(job_id: int, reject: bool, note: str) -> None:
        """Approve (or reject) a resume waiting in awaiting_approval."""
        db.init_db()
        with db.connect() as conn:
            row = conn.execute(
                "SELECT p.stage, j.company, j.title FROM pipeline p "
                "JOIN jobs j ON j.id=p.job_id WHERE p.job_id=?", (job_id,)).fetchone()
        if row is None:
            raise click.ClickException(f"job {job_id} is not in the pipeline")
        if row["stage"] != "awaiting_approval":
            raise click.ClickException(
                f"job {job_id} is in stage {row['stage']!r}, not awaiting_approval")
        if reject:
            te._transition(job_id, "tailor_failed",
                           f"rejected in review: {note or 'no note'}"[:500],
                           approval="rejected", approval_note=note or None)
            if note.strip():
                path = append_review_rule(job_id, row["company"], row["title"], note)
                click.echo(f"Rejected. Note added to {path}")
            else:
                click.echo("Rejected (no note, nothing added to the rules file).")
            return
        te._transition(job_id, "ready", "approved by reviewer",
                       approval="approved", approval_note=note or None)
        click.echo(f"Approved job {job_id}: {row['company']} | {row['title']} -> ready "
                   f"({te.approvals_so_far()}/{te.CALIBRATION_APPROVALS} calibration approvals)")
