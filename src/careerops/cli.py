"""careerops command-line entrypoint.

Usage:
    careerops --help
    careerops doctor            # environment / dependency check
    careerops discover          # seed/refresh companies.yaml (web-search assisted)
    careerops source            # pull open roles from ATS boards into the DB
    careerops match             # score + filter sourced jobs
    careerops run [--dry-run]   # full pipeline (dry-run by default)
    careerops report            # status dashboard
    careerops verify            # match confirmation emails -> mark LIVE apps verified
    careerops digest            # email the day's applied list
    careerops reconcile         # clean up orphan/test-artifact application rows
    careerops abstain-label JOB_ID good|bad   # manual ground-truth abstention label
    careerops calibrate-abstention            # fit the Phase-2 conformal abstention model
    careerops tailor-one        # paste/point at a JD -> tailored resume PDF
"""

from __future__ import annotations

from pathlib import Path

import click

from . import __version__


@click.group()
@click.version_option(__version__, prog_name="careerops")
def main() -> None:
    """Personal automated job-application system (lazy-apply)."""


@main.command()
def doctor() -> None:
    """Check the environment and report what is installed / missing."""
    from .doctor import run_doctor

    run_doctor()


@main.command()
@click.option("--limit", default=0, help="Max new roles to source per board (0 = all).")
@click.option("--discover/--no-discover", default=True,
              help="Run web-search company discovery first (if the websearch source "
                   "is enabled and SEARCH_API_KEY is set). Default on.")
def source(limit: int, discover: bool) -> None:
    """Pull open roles from every ENABLED source into the local DB.

    Multi-source & pluggable (NOT just Greenhouse): reliable ATS APIs, plus
    web-search discovery, aggregators, and LinkedIn/Indeed search when toggled
    on in config/search.yaml. Each source is isolated — one failure is reported
    and skipped, never aborting the run.
    """
    from . import config
    from . import sources as src

    enabled = config.sources_enabled()
    on = [k for k, v in enabled.items() if v]
    click.secho(f"Enabled sources: {', '.join(on) or '(none)'}", fg="cyan")

    summary = src.run_sources(limit=limit or None, discover=discover,
                              reporter=lambda m: click.echo("  " + m))

    if summary.get("discovered"):
        click.secho(f"Discovered + merged {summary['discovered']} new company board(s).",
                    fg="green")
    for name, s in sorted(summary["per_source"].items()):
        click.echo(f"  {name:24.24} {s['new']:4d} new / {s['total']:4d} total")
    tail = f", {summary['errors']} source error(s)" if summary["errors"] else ""
    click.secho(f"Sourced: {summary['new']} new, {summary['seen']} already seen{tail}",
                fg="green")


@main.command()
@click.option("--no-llm", is_flag=True, help="Rules + heuristic only (fast; Claude fit scoring runs later).")
def match(no_llm: bool) -> None:
    """Score sourced jobs against the profile and apply hard filters."""
    from .orchestrate import do_match

    do_match(use_llm=not no_llm)


@main.command()
@click.option("--dry-run/--live", default=True, help="Dry-run (default) fills forms but never submits.")
@click.option("--cap", default=None, type=int, help="Override daily application cap for this run.")
def run(dry_run: bool, cap: int | None) -> None:
    """Run the full pipeline. Defaults to dry-run (never submits)."""
    from .orchestrate import run_pipeline

    run_pipeline(dry_run=dry_run, cap_override=cap)


@main.command("apply-one")
@click.argument("job_id", type=int)
@click.option("--live", is_flag=True, default=False,
              help="Attempt a real submit (still gated by guardrails). Default is dry-run.")
@click.option("--code-timeout", default=180, type=int,
              help="Seconds to wait for an emailed verification code (attended mode).")
def apply_one(job_id: int, live: bool, code_timeout: int) -> None:
    """Apply to a SINGLE job by its DB id (attended, dry-run by default).

    Tailors + renders the resume/cover, runs the ATS flow honoring guardrails,
    and records the application. In attended mode, if the form asks for an
    emailed verification code, write the code into the verification file and the
    run will pick it up.
    """
    from .orchestrate import apply_one as _apply_one

    info = _apply_one(job_id, dry_run=not live, code_timeout=code_timeout)

    if not info["ok"]:
        click.secho(f"Not applied: {info['reason']}", fg="yellow")
        if info.get("job"):
            j = info["job"]
            click.echo(f"  job {j.get('id')}: {j.get('company')} :: {j.get('title')}")
        raise SystemExit(1)

    j = info.get("job") or {}
    click.echo(f"Job {j.get('id')}: {j.get('company')} :: {j.get('title')} "
               f"[{j.get('source')}]")
    color = {"submitted": "green", "failed": "red",
             "needs_human": "yellow"}.get(info["status"], "cyan")
    click.secho(f"Outcome: {info['status']}", fg=color)
    if info.get("note"):
        click.echo(f"Note   : {info['note']}")
    if info.get("screenshot"):
        click.echo(f"Screenshot: {info['screenshot']}")
    if info.get("needs_code"):
        click.secho(
            "\nACTION NEEDED: this form is waiting for an emailed verification "
            "code.", fg="yellow", bold=True)
        click.echo("Read the applicant's email, then write ONLY the code into:")
        click.secho(f"    {info['code_file']}", fg="cyan")
        click.echo("Then re-run: "
                   f"careerops apply-one {j.get('id')}"
                   f"{' --live' if live else ''} --code-timeout {code_timeout}")


@main.command()
@click.option("--purge-company", default=None, metavar="NAME",
              help="Also purge orphan submit_clicked marker rows for this company "
                   "(case-insensitive), regardless of age -- for a known incident "
                   "(e.g. --purge-company Anthropic).")
@click.option("--stale-days", default=1, type=int, show_default=True,
              help="Age (days) beyond which an unresolved submit_clicked marker "
                   "is considered orphaned and safe to remove.")
@click.option("--dry-run/--apply", default=True,
              help="Preview what would be removed without deleting anything "
                   "(DEFAULT). Pass --apply to actually delete -- an explicit, "
                   "affirmative choice, never the default.")
def reconcile(purge_company: str | None, stale_days: int, dry_run: bool) -> None:
    """Clean up orphan/test-artifact application rows.

    DRY-RUN BY DEFAULT: with no flags, this only PRINTS the rows it would
    remove and deletes nothing. Pass --apply to actually delete.

    This matters because a stuck `submit_clicked` marker is NOT proof the ATS
    rejected the submission -- it usually just means a prior run crashed or
    was killed between clicking submit and recording the outcome (see
    db.mark_submit_clicked), so the real submit may well have gone through.
    Deleting that row silently re-eligibles the job for `run_pipeline` /
    `apply_one` to click submit on it again -- a real double-application to
    an actual employer. There is no way to positively confirm from an OPEN
    marker alone whether the ATS accepted it (verification only runs against
    a RESOLVED `status='submitted'` row -- see `careerops verify` /
    db.applications_needing_verification), so --apply itself IS the required
    explicit confirmation that a human has reviewed the printed candidates
    (e.g. checked the ATS/inbox by hand) and decided it is safe to purge them.

    Deletes application rows stuck in status='submit_clicked' (an unresolved
    write-ahead marker written just before a live submit click -- see
    db.mark_submit_clicked) that are either older than --stale-days, or, with
    --purge-company, belong to a named company regardless of age. Never
    touches `jobs` rows or any row that has moved past the open marker state
    (submitted / failed / needs_human / dry-run rows are always left alone).

    Idempotent and safe to re-run: once nothing matches, it is a no-op.
    """
    from . import db

    db.init_db()
    with db.connect() as conn:
        if dry_run:
            rows = db.find_reconcilable_markers(conn, stale_days=stale_days,
                                                purge_company=purge_company)
            result = {"removed": 0, "rows": [dict(r) for r in rows]}
        else:
            result = db.reconcile(conn, stale_days=stale_days,
                                  purge_company=purge_company)

    rows = result["rows"]
    if not rows:
        click.secho("Nothing to reconcile.", fg="green")
        return

    verb = "Would remove" if dry_run else "Removed"
    click.secho(f"{verb} {len(rows)} orphan application row(s):", fg="yellow")
    for r in rows:
        click.echo(f"  id={r['id']} job_id={r['job_id']} {r.get('company', '?')} :: "
                   f"{r.get('title', '?')} (applied_date={r.get('applied_date')})")
    if dry_run:
        click.secho("Dry-run: nothing deleted. Re-run with --apply to remove these.",
                    fg="cyan")


@main.command("abstain-label")
@click.argument("job_id", type=int)
@click.argument("label", type=click.Choice(["good", "bad"]))
def abstain_label_cmd(job_id: int, label: str) -> None:
    """Manually set the ground-truth abstention label ('good'/'bad') on the
    most recent application for JOB_ID.

    A human's actual judgment of what was SUBMITTED (not just whether the ATS
    accepted it) -- 'good' -> abstain_label='accepted', 'bad' ->
    abstain_label='bad_fill'. This OVERWRITES whatever proxy label was
    auto-derived at finalize/verify time (see db.derive_abstain_label /
    db.mark_verified): a matched confirmation email only proves the ATS
    accepted the submit, not that the answers were actually right, so this is
    the way to record the real Y once someone has actually looked. Tiny by
    design -- this does not build (or replace) the conformal calibrator
    itself, just makes a ground-truth label collectable for it later.
    """
    from . import db

    db.init_db()
    with db.connect() as conn:
        app = db.latest_application_for_job(conn, job_id)
        if app is None:
            click.secho(f"No application found for job_id={job_id}", fg="yellow")
            raise SystemExit(1)
        value = "accepted" if label == "good" else "bad_fill"
        db.set_abstain_label(conn, app["id"], value)
    click.secho(f"Set abstain_label={value} on application id={app['id']} "
                f"(job_id={job_id})", fg="green")


@main.command("calibrate-abstention")
@click.option("--epsilon", type=float, default=None,
             help="Target false-submit rate for the conformal calibration "
                  "(default: config.abstention_epsilon(), i.e. search.yaml's "
                  "abstention.epsilon: key, itself defaulting to 0.02).")
@click.option("--out", type=click.Path(dir_okay=False), default=None,
             help="Where to write the calibrated model JSON "
                  "(default: paths.MODEL_PATH, i.e. data/abstention_model.json).")
@click.option("--dry-run", is_flag=True, default=False,
             help="Print the per-stratum calibration report without writing the model file.")
def calibrate_abstention_cmd(epsilon: float | None, out: str | None, dry_run: bool) -> None:
    """Fit the Phase-2 per-ATS (Mondrian) split-conformal abstention model
    from every labeled apply row currently in the DB
    (``db.abstain_calibration_rows``).

    Honest by construction (see ``apply/conformal.py``'s module docstring --
    Option A, locked in by the architect): a stratum with fewer than
    ``conformal.N_min(epsilon)`` ``bad_fill`` examples is reported
    UNCERTIFIED and its ``tau`` stays ``None`` -- it is never silently
    relaxed/faked into looking calibrated. ``apply/abstention.py``'s
    ``evaluate()`` falls back to the old uncalibrated score for any
    uncertified stratum, and that fallback's ``would_block`` is
    observational only -- it can never drive an enforce-mode submit ->
    ``needs_human`` on a score that was never actually calibrated. No
    network, no browser -- this is a pure offline fit over rows already in
    the local DB.
    """
    import time
    from pathlib import Path

    from . import config, db, paths as _paths
    from .apply import conformal

    db.init_db()
    eps = epsilon if epsilon is not None else config.abstention_epsilon()
    out_path = Path(out) if out else _paths.MODEL_PATH

    with db.connect() as conn:
        rows = db.abstain_calibration_rows(conn)

    model = conformal.calibrate(rows, epsilon=eps, created_at=time.time())

    click.secho(
        f"Calibrated from {len(rows)} labeled row(s): "
        f"{model.counts.get('n_gate_eligible', 0)} gate-eligible after dropping "
        f"{model.counts.get('n_dropped_hard_gate', 0)} the deterministic hard gate "
        f"would already have caught. epsilon={eps:.4f}  N_min={conformal.N_min(eps)}  "
        f"scorer={model.scorer}",
        fg="cyan",
    )

    any_uncertified = False
    for key in sorted(model.strata):
        st = model.strata[key]
        tau_s = f"{st.tau:.4f}" if st.tau is not None else "None"
        line = (f"  [{'CERTIFIED' if st.certified else 'UNCERTIFIED'}] {key}: "
                f"n_bad={st.n_bad} (need >= {conformal.N_min(eps)})  tau={tau_s}")
        if st.certified:
            click.secho(line, fg="green")
        else:
            any_uncertified = True
            click.secho(line, fg="yellow")

    if any_uncertified:
        click.secho(
            "WARNING: one or more strata are UNCERTIFIED (too few bad_fill "
            "examples at this epsilon). evaluate() will use the uncalibrated "
            "score_features()+threshold fallback for those strata, and that "
            "fallback's would_block is OBSERVATIONAL ONLY -- it will NEVER "
            "drive an enforce-mode block for an uncertified stratum. This is "
            "the honest, correct outcome -- collect more `careerops "
            "abstain-label` ground truth rather than lowering the bar.",
            fg="red", bold=True,
        )

    if dry_run:
        click.secho("Dry-run: model NOT written.", fg="cyan")
        return

    _paths.ensure_dirs()
    out_path.write_text(model.to_json(), encoding="utf-8")
    conformal.load_model.cache_clear()
    click.secho(f"Wrote calibrated model to {out_path}", fg="green")


@main.command()
def report() -> None:
    """Print a status dashboard of sourced / scored / applied jobs."""
    from .dashboard import print_report

    print_report()


@main.command()
@click.option("--html", is_flag=True, help="Write an HTML report to data/logs/report.html.")
def dashboard(html: bool) -> None:
    """Render the dashboard (CLI, or HTML with --html)."""
    from .dashboard import print_report, write_html_report

    if html:
        path = write_html_report()
        click.echo(f"Wrote {path}")
    else:
        print_report()


@main.command()
@click.option("--since-days", default=14, type=int,
              help="Verify LIVE applications applied within the last N days.")
@click.option("--wait", default=0, type=int,
              help="Per-application seconds to poll IMAP for a late confirmation (0 = single sweep).")
def verify(since_days: int, wait: int) -> None:
    """Check the inbox for confirmation emails and mark LIVE applications verified.

    Searches the personal Gmail (IMAP) for each recent LIVE submission's
    employer/ATS confirmation. Safe to run repeatedly; never touches dry-run rows.
    """
    from .orchestrate import verify_submissions

    verify_submissions(since_days=since_days, wait=wait)


@main.command()
@click.option("--send/--preview", default=False, help="Actually send (default preview only).")
@click.option("--verify", "run_verify", is_flag=True, default=False,
              help="Run a confirmation-email verify pass first, so states are fresh.")
def digest(send: bool, run_verify: bool) -> None:
    """Email today's applied list to the digest address.

    For the 8AM run, verify confirmations first: `careerops verify` then
    `careerops digest --send` (or `careerops digest --send --verify`).
    """
    from .digest import run_digest

    run_digest(send=send, verify=run_verify)


@main.command("tailor-one")
@click.option("--file", "-f", "jd_file", type=click.Path(exists=True, dir_okay=False),
              default=None, help="Read the job description from a file.")
@click.option("--url", "-u", default=None,
              help="Fetch the job description from a posting URL (text is stripped from HTML).")
@click.option("--title", "-t", default=None, help="Job title (inferred from the JD if omitted).")
@click.option("--company", "-c", default=None,
              help="Company name (inferred from the JD if omitted).")
@click.option("--out", "-o", type=click.Path(dir_okay=False), default=None,
              help="Also copy the finished PDF to this path.")
@click.option("--cover/--no-cover", default=False, help="Also render a tailored cover letter.")
@click.option("--open", "open_after", is_flag=True, default=False,
              help="Open the finished PDF when done (macOS `open`).")
def tailor_one(jd_file: str | None, url: str | None, title: str | None,
               company: str | None, out: str | None, cover: bool, open_after: bool) -> None:
    """Tailor the master resume to ONE pasted job description and render a PDF.

    The job description comes from --file, --url, or stdin:

        careerops tailor-one -f jd.txt -c Anthropic -t "Research Engineer"
        pbpaste | careerops tailor-one -c Anthropic -t "Research Engineer"

    This touches neither the DB nor any ATS. It only reads the master resume,
    selects and rephrases REAL bullets against the JD, and writes a PDF (HTML if
    no PDF engine is installed) under data/resumes/.
    """
    import shutil
    import subprocess
    import sys

    from . import jd as jd_mod
    from . import paths, render, tailor

    if jd_file and url:
        raise click.UsageError("Pass --file or --url, not both.")

    if jd_file:
        text = Path(jd_file).read_text(encoding="utf-8", errors="replace")
    elif url:
        text = jd_mod.fetch(url)
    elif not sys.stdin.isatty():
        text = sys.stdin.read()
    else:
        text = click.edit(
            "\n# Paste the job description above, save, and close this editor.\n") or ""
        text = "\n".join(ln for ln in text.splitlines() if not ln.startswith("#"))

    text = (text or "").strip()
    if len(text) < 40:
        raise click.UsageError(
            "No job description given (need at least a few lines). "
            "Use --file, --url, or pipe it on stdin.")

    guess_title, guess_company = jd_mod.infer_title_company(text)
    job = {
        "title": (title or guess_title or "").strip(),
        "company": (company or guess_company or "").strip(),
        "description": text,
    }
    if not title and job["title"]:
        click.echo(f"Inferred title  : {job['title']}")
    if not company and job["company"]:
        click.echo(f"Inferred company: {job['company']}")

    job_key = jd_mod.job_key(job["company"], job["title"])
    tailored = tailor.tailor_resume(job, job_id=job_key)
    pdf = render.render_resume(tailored, out_dir=paths.RESUMES_DIR)

    click.secho(f"Resume: {pdf}", fg="green")
    click.echo(f"Matched keywords: {', '.join(tailored.matched_keywords[:12])}")

    if cover:
        body = tailor.cover_letter(job)
        cover_path = render.render_cover_letter(
            body, job["company"], job["title"], job_id=job_key,
            out_dir=paths.RESUMES_DIR / job_key)
        click.secho(f"Cover : {cover_path}", fg="green")

    if out:
        dest = Path(out).expanduser()
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(pdf, dest)
        click.secho(f"Copied to: {dest}", fg="cyan")
        pdf = dest

    if pdf.suffix != ".pdf":
        click.secho(
            "No PDF engine available, wrote HTML instead. Install one with:\n"
            "  uv run playwright install chromium", fg="yellow")

    if open_after:
        subprocess.run(["open", str(pdf)], check=False)


from .commands import register_all as _register_v2  # noqa: E402

_register_v2(main)


if __name__ == "__main__":
    main()
