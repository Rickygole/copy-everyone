"""v2 applier-facing commands (used by the Claude-in-Chrome applier and cron).

  answer / apply-queue / claim / mark-submit-clicked / record-result /
  get-code / pipeline-sync / circuit-reset

Safety model (docs/V2_CONTRACT.md invariants 1 + 2):
  * claim, mark-submit-clicked and pipeline-sync hold ``guardrails.run_lock``
    (an flock, so it is exclusive across processes); claim and
    mark-submit-clicked also refuse when the circuit breaker is open / the
    kill switch exists / live submit is not enabled.
  * record-result ALWAYS records (it only reports what already happened), so
    it is exempt from the circuit/kill checks but still takes the lock.
  * a ``submit_clicked`` event + the legacy write-ahead marker are written by
    mark-submit-clicked BEFORE the click; record-result refuses 'submitted'
    without one.
"""
from __future__ import annotations

import html
import re

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import click

from .. import db, guardrails, pipeline

LOCK_WAIT_S = 60.0
RESULT_LOCK_WAIT_S = 180.0

_RESULT_STATUSES = ("submitted", "needs_review", "failed")
# pipeline stage -> legacy applications.status / outcome
_LEGACY_STATUS = {"submitted": "submitted", "needs_review": "needs_human",
                  "failed": "failed"}

# ATS source -> sender domains an emailed code may legitimately come from.
_CODE_SENDER_DOMAINS = {
    "greenhouse": ("greenhouse-mail.io", "greenhouse.io"),
    "lever": ("lever.co",),
    "ashby": ("ashbyhq.com",),
    "workable": ("workable.com", "workablemail.com"),
    "smartrecruiters": ("smartrecruiters.com",),
    "recruitee": ("recruitee.com",),
}


def _emit(obj) -> None:
    click.echo(json.dumps(obj, default=str))


def _fail(msg: str, code: int = 1) -> None:
    click.echo(msg, err=True)
    sys.exit(code)


def _locked(wait: float):
    """The cross-process run lock, as a context manager that exits cleanly
    (code 75) instead of a traceback when another run holds it too long."""
    import contextlib

    @contextlib.contextmanager
    def cm():
        try:
            with guardrails.run_lock(wait=wait):
                yield
        except guardrails.RunLocked as e:
            _fail(f"locked: {e}", 75)

    return cm()


def _refuse_if_unsafe(conn) -> None:
    if pipeline.circuit_open(conn):
        _fail("refused: circuit breaker open (STOP file, or the last "
              f"{pipeline.CIRCUIT_WINDOW} submit attempts all failed). "
              "Investigate, then `careerops circuit-reset`.", 3)
    ok, why = guardrails.submit_allowed(dry_run=False)
    if not ok:
        _fail(f"refused: {why}", 3)


def _job_payload(conn, job_id: int) -> dict:
    j = db.get_job(conn, job_id)
    p = pipeline.get(conn, job_id)
    if j is None or p is None:
        _fail(f"job {job_id} is not in the pipeline (run `careerops pipeline-sync`)", 2)
    return {
        "job_id": job_id, "company": j["company"], "title": j["title"],
        "url": _apply_link(j), "source": j["source"],
        "resume_pdf": p["resume_pdf"], "cover_pdf": p["cover_pdf"],
        "route": p["route"], "stage": p["stage"], "fit_score": p["fit_score"],
    }


def register(main) -> None:
    @main.command("answer")
    @click.option("--job", "job_id", type=int, default=None, help="Job id (context).")
    @click.option("--label", required=True, help="The form field's label / question.")
    @click.option("--options", "options_json", default="[]",
                  help="JSON list of the field's options (empty for free text).")
    @click.option("--feedback", default=None,
                  help="review-form's objection: rewrite this free-text answer to fix it.")
    @click.option("--type", "field_type", type=click.Choice(["text", "date"]), default="text",
                  help="date = the field is a date picker (start-date questions get a date).")
    def answer_cmd(job_id, label, options_json, feedback, field_type):
        """Answer ONE form field via the honesty-guarded answer logic. Prints
        JSON {answer, source, confident}; unknown -> {"answer": null, "reason"}."""
        try:
            options = json.loads(options_json)
            if not isinstance(options, list):
                raise ValueError("not a list")
            options = [str(o) for o in options]
        except ValueError as e:
            _fail(f"--options must be a JSON list of strings ({e})", 2)
        from ..apply import base

        job = None
        if job_id is not None:
            with db.connect() as conn:
                row = db.get_job(conn, job_id)
            job = dict(row) if row else None
        try:
            from .. import essay
            if feedback and job and not options:
                ans = essay.write(job, label, force=True, feedback=feedback)
            elif feedback and job and essay.is_tiered_question(label, options):
                ans = essay.pick_tier(job, label, options, feedback=feedback)
            elif feedback and job and options and not (
                    {o.strip().lower() for o in options} <= {"yes", "no"}):
                # Statement options ("Which best describes your ... in production?"):
                # the writer re-picks one, verbatim, with the reviewer's feedback.
                q = (label + "\n\nReply with exactly one of these options, copied verbatim, "
                     "choosing the most accurate one the CV supports (never overclaim, "
                     "never underclaim):\n" + "\n".join(f"- {o}" for o in options))
                ans = base._snap_to_option(essay.write(job, q, force=True, feedback=feedback) or "",
                                           options)
            elif field_type == "date":
                ans = base.start_date_for_picker(label)
            else:
                ans = base.answer_for_field(label, options or None, job=job,
                                            keywords=base.derive_keywords(job))
        except Exception as e:  # noqa: BLE001 - unknown beats a crash
            _emit({"answer": None, "reason": f"answer logic error: {type(e).__name__}"})
            return
        ans = (ans or "").strip()
        if not ans:
            if job_id is not None:
                # Recorded so review-form knows this field WAS checked: an
                # optional field may then stay blank; a required one still fails.
                with db.connect() as conn:
                    pipeline.log_event(conn, job_id, "answer_null",
                                       json.dumps({"label": label}))
            _emit({"answer": None, "reason": "no truthful answer in profile; needs a human"})
            return
        in_options = (not options) or ans in options
        deterministic = bool(base.map_label_to_value(label))
        if job_id is not None:
            # Logged so verify-fill can check the real form against what was
            # handed out (the browser agent's word is never the check).
            with db.connect() as conn:
                pipeline.log_event(conn, job_id, "answer",
                                   json.dumps({"label": label, "answer": ans}))
        _emit({"answer": ans,
               "source": "profile" if deterministic else "answer_logic",
               "confident": bool(in_options and deterministic)})

    @main.command("verify-fill")
    @click.argument("job_id", type=int)
    @click.option("--values", "values_json", required=True,
                  help='JSON list of {"label": ..., "value": ...} read from the filled form.')
    def verify_fill_cmd(job_id, values_json):
        """Deterministic pre-submit check: every form field whose label was
        answered via `careerops answer` must hold exactly that answer, and no
        answered field may be empty. Exit 0 = OK to submit; exit 3 = mismatch
        (prints the mismatches; do NOT submit)."""
        try:
            values = json.loads(values_json)
            got = {_norm_label(v["label"]): str(v.get("value") or "").strip() for v in values}
        except (ValueError, KeyError, TypeError) as e:
            _fail(f"--values must be a JSON list of {{label, value}} ({e})", 2)
        with db.connect() as conn:
            rows = conn.execute(
                "SELECT kind, detail FROM events WHERE job_id = ? AND kind IN ('answer', 'answer_null') "
                "ORDER BY id", (job_id,)).fetchall()
        expected: dict[str, str] = {}
        for r in rows:
            d = json.loads(r["detail"])
            if r["kind"] == "answer_null":
                # A later blank answer (e.g. "referrer name -- leave blank") replaces
                # an earlier one: the field must now stay empty.
                if d.get("label"):
                    expected.pop(_norm_label(d["label"]), None)
                continue
            expected[_norm_label(d["label"])] = d["answer"].strip()
        problems = []
        # Every applicant email field must hold the one profile address
        # (reference / referrer contact fields are someone else's email).
        from .. import config
        own = str((config.profile().get("identity") or {}).get("email") or "").strip().lower()
        for label, value in got.items():
            if "email" in label and not any(w in label for w in ("reference", "referr", "recommend")):
                # Only values that are email addresses: "Email notifications? Yes"
                # (Hatch IT 2026-12-19) is a yes/no question, not an address.
                if value and "@" in value and value.strip().lower() != own:
                    problems.append({"label": label, "expected": own, "found": value,
                                     "problem": "applicant email must be the profile email"})
        for label, ans in expected.items():
            if _norm_value(ans) in _PLACEHOLDERS and not got.get(label):
                continue  # placeholder answer for an optional field: blank is fine
            if label not in got:
                problems.append({"label": label, "problem": "answered field not found in form"})
            elif not _values_match(label, got[label], ans):
                problems.append({"label": label, "expected": ans, "found": got[label]})
        with db.connect() as conn:
            pipeline.log_event(conn, job_id, "verify_fill",
                               json.dumps({"ok": not problems, "problems": problems})[:2000])
        _emit({"ok": not problems, "checked": len(expected), "problems": problems})
        if problems:
            raise SystemExit(3)

    @main.command("review-form")
    @click.argument("job_id", type=int)
    @click.option("--fields", "fields_json", required=True,
                  help="JSON list of EVERY visible form control: "
                       "[{label, name, type, required, value, options}]")
    @click.option("--no-claude", is_flag=True, help="Code checks only (tests/offline).")
    def review_form_cmd(job_id, fields_json, no_claude):
        """Pre-submit reviewer. Exit 0 = pass, 3 = problems (fix and re-run)."""
        from .. import config, form_review
        from ..apply import base
        try:
            fields = json.loads(fields_json)
            assert isinstance(fields, list)
        except (ValueError, AssertionError) as e:
            _fail(f"--fields must be a JSON list ({e})", 2)
        with db.connect() as conn:
            rows = conn.execute("SELECT kind, detail FROM events WHERE job_id = ? "
                                "AND kind IN ('answer', 'answer_null') ORDER BY id",
                                (job_id,)).fetchall()
            row = db.get_job(conn, job_id)
        job = dict(row) if row else {"id": job_id}
        answers = {}
        for r in rows:
            if r["kind"] == "answer_null":
                d = json.loads(r["detail"])
                # The latest answer wins: a later blank replaces an earlier value.
                answers[form_review.norm(d["label"])] = ""
                continue
            d = json.loads(r["detail"])
            answers[form_review.norm(d["label"])] = str(d.get("answer") or "")
        issues = form_review.code_check(fields, answers)
        reviewer = None
        if not issues and not no_claude:
            p = config.profile()
            ident = p.get("identity") or {}
            facts = (f"Name {ident.get('full_name')}; email {ident.get('email')}; "
                     f"eligibility (from the master CV): {_master_eligibility()}; "
                     f"{base.field_values()}")
            try:
                reviewer = form_review.claude_review(job, fields, facts[:3000])
                issues = reviewer["issues"]
            except Exception as e:  # noqa: BLE001 - reviewer unavailable = not passed
                issues = [{"label": "-", "severity": "blocker",
                           "problem": f"reviewer unavailable: {e}"[:300]}]
        ok = not any(i.get("severity") == "blocker" for i in issues)
        with db.connect() as conn:
            pipeline.log_event(conn, job_id, "review_form",
                               json.dumps({"ok": ok, "claude": reviewer is not None,
                                           "issues": issues})[:4000])
        _emit({"ok": ok, "issues": issues})
        if not ok:
            raise SystemExit(3)

    @main.command("apply-queue")
    @click.option("--route", default=None, help="Only this route (chrome|greenhouse_python|manual).")
    @click.option("--limit", type=int, default=0, help="Max jobs (0 = up to today's cap room).")
    @click.option("--min-fit", type=float, default=None,
                  help="Override the minimum fit for the chrome route (search.yaml fit.chrome_min_fit).")
    def apply_queue_cmd(route, limit, min_fit):
        """JSON list of ready-to-apply jobs (read-only; claim separately)."""

        out = []
        with db.connect() as conn:
            if pipeline.circuit_open(conn):
                click.echo("circuit breaker open: queue withheld", err=True)
                _emit([])
                return
            room = guardrails.daily_room(conn, dry_run=False)
            cap = min(limit, room) if limit else room
            from .. import fit as fit_mod
            chrome_min = (min_fit if min_fit is not None
                          else float(fit_mod.fit_cfg().get("chrome_min_fit", 80)))
            q = "SELECT job_id FROM pipeline WHERE stage = 'ready' AND resume_pdf IS NOT NULL"
            args: list = []
            if route:
                q += " AND route = ?"
                args.append(route)
            q += " ORDER BY COALESCE(fit_score, 0) DESC, job_id"
            seen_companies: set[str] = set()
            for r in conn.execute(q, args).fetchall():
                if len(out) >= cap:
                    break
                p = pipeline.get(conn, r["job_id"])
                j = db.get_job(conn, r["job_id"])
                if j is None or guardrails.is_blocklisted(j["company"]):
                    continue
                cn = p["company_norm"] or pipeline.company_norm(j["company"], j["company_token"])
                if cn in seen_companies or pipeline.already_applied_company(
                        conn, cn, exclude_job_id=r["job_id"]) or \
                        pipeline.job_has_submit_click(conn, r["job_id"]):
                    continue
                if p["route"] == "chrome" and (p["fit_score"] or 0) < chrome_min:
                    continue
                if min_fit is None and not fit_mod.allowed_now(p["fit_json"], p["years_asked"]):
                    continue  # night: only top candidates go out
                if not Path(p["resume_pdf"]).exists():
                    continue
                seen_companies.add(cn)
                out.append({"job_id": r["job_id"], "url": _apply_link(j),
                            "resume_pdf": p["resume_pdf"], "company": j["company"],
                            "title": j["title"], "route": p["route"],
                            "fit_score": p["fit_score"]})
        _emit(out)

    @main.command("claim")
    @click.argument("job_id", type=int)
    @click.option("--worker", required=True, help="chrome | greenhouse_python | ...")
    def claim_cmd(job_id, worker):
        """Atomically claim a ready job for ``worker`` (ready -> applying)."""
        with _locked(LOCK_WAIT_S):
            db.init_db()
            with db.connect() as conn:
                _refuse_if_unsafe(conn)
                pipeline.release_stale(conn)
                conn.commit()
                j = db.get_job(conn, job_id)
                if j is not None and guardrails.is_blocklisted(j["company"]):
                    _fail(f"refused: company blocklisted ({j['company']})", 3)
                if guardrails.daily_room(conn, dry_run=False) <= 0:
                    _fail("refused: daily cap reached", 3)
                from .. import company_size, liveness
                if j is not None and company_size.is_big(conn, j["company"]) \
                        and not company_size.can_submit_big(conn):
                    _fail(f"refused: already {company_size.max_big_per_day()} big companies "
                          "today; this one waits for tomorrow", 3)
                if j is not None:
                    cn = pipeline.company_norm(j["company"], j["company_token"])
                    dup = (pipeline.already_applied_company(conn, cn, exclude_job_id=job_id)
                           or pipeline.gmail_title_applied(conn, cn, j["title"]))
                    if dup:
                        pipeline.transition(conn, job_id, "flagged", f"already applied: {dup}")
                        conn.commit()
                        _fail(f"refused: already applied ({dup})", 3)
                    ok, why = liveness.posting_open(j)
                    if not ok:
                        pipeline.transition(conn, job_id, "skipped", why)
                        conn.commit()
                        _fail(f"refused: {why}", 3)
                won = pipeline.claim(conn, job_id, "ready", worker)
                if not won:
                    p = pipeline.get(conn, job_id)
                    _emit({"claimed": False, "stage": p["stage"] if p else None,
                           "reason": p["reason"] if p else "not in pipeline"})
                    sys.exit(1)
                _emit({"claimed": True, **_job_payload(conn, job_id)})

    @main.command("mark-submit-clicked")
    @click.argument("job_id", type=int)
    def mark_click_cmd(job_id):
        """Write the submit_clicked event + legacy write-ahead marker. Run this
        BEFORE clicking the real submit button (never after)."""
        with _locked(LOCK_WAIT_S):
            db.init_db()
            with db.connect() as conn:
                _refuse_if_unsafe(conn)
                p = pipeline.get(conn, job_id)
                if p is None or p["stage"] != "applying":
                    _fail(f"refused: job {job_id} is not claimed (stage="
                          f"{p['stage'] if p else None})", 2)
                prior = pipeline.job_has_submit_click(conn, job_id)
                if prior:
                    _fail(f"refused: a submit was already clicked for this job ({prior}); "
                          "never click twice", 3)
                if p["claimed_by"] == "chrome":
                    last = conn.execute(
                        "SELECT kind, detail FROM events WHERE job_id = ? AND kind IN "
                        "('answer','verify_fill') ORDER BY id DESC LIMIT 1", (job_id,)).fetchone()
                    if not last or last["kind"] != "verify_fill" or \
                            not json.loads(last["detail"]).get("ok"):
                        _fail("refused: run `careerops verify-fill` on the filled form first "
                              "(it must pass after the last answer)", 3)
                    rev = conn.execute(
                        "SELECT kind, detail FROM events WHERE job_id = ? AND kind IN "
                        "('answer','review_form') ORDER BY id DESC LIMIT 1",
                        (job_id,)).fetchone()
                    if not rev or rev["kind"] != "review_form" or \
                            not json.loads(rev["detail"]).get("ok") or \
                            not json.loads(rev["detail"]).get("claude"):
                        _fail("refused: run `careerops review-form` on the whole form first "
                              "(it must pass after the last answer)", 3)
                marker = db.mark_submit_clicked(conn, job_id)
                pipeline.log_event(conn, job_id, "submit_clicked",
                                   f"worker={p['claimed_by']} marker={marker}")
            _emit({"job_id": job_id, "marker_id": marker})

    @main.command("record-result")
    @click.argument("job_id", type=int)
    @click.argument("status", type=click.Choice(_RESULT_STATUSES))
    @click.option("--note", default=None)
    @click.option("--screenshot", default=None)
    def record_result_cmd(job_id, status, note, screenshot):
        """Record how an apply attempt ended (applying -> submitted /
        needs_review / failed) and write the legacy applications row."""
        with _locked(RESULT_LOCK_WAIT_S):
            db.init_db()
            with db.connect() as conn:
                p = pipeline.get(conn, job_id)
                if p is None or p["stage"] != "applying":
                    _fail(f"refused: job {job_id} is not in 'applying' "
                          f"(stage={p['stage'] if p else None})", 2)
                clicked = pipeline.job_has_submit_click(conn, job_id)
                final = status
                if status == "submitted" and not clicked:
                    _fail("refused: 'submitted' with no submit_clicked marker "
                          "(call mark-submit-clicked before the click)", 3)
                if status == "failed" and clicked:
                    # A click happened: we cannot prove nothing went out.
                    final = "needs_review"
                    note = f"{note or ''} [submit was clicked; needs a human to confirm]".strip()
                today = guardrails.today()
                app_fields = {
                    "status": _LEGACY_STATUS[final], "outcome": _LEGACY_STATUS[final],
                    "note": note or f"recorded via careerops record-result ({status})",
                    "screenshot": screenshot, "resume_path": p["resume_pdf"],
                    "cover_path": p["cover_pdf"], "applied_date": today,
                }
                marker = db.submit_clicked_marker_id(conn, job_id)
                if marker:
                    db.finalize_application(conn, marker, app_fields)
                    app_id = marker
                else:
                    app_id = db.record_application(conn, {"job_id": job_id, "dry_run": False,
                                                          **app_fields})
                if final == "submitted":
                    db.set_status(conn, job_id, "applied")
                reason = None if final == "submitted" else (note or status)
                pipeline.transition(conn, job_id, final, reason)
            _emit({"job_id": job_id, "stage": final, "application_id": app_id})

    @main.command("get-code")
    @click.argument("job_id", type=int)
    @click.option("--minutes", type=int, default=10, help="Only codes newer than this.")
    def get_code_cmd(job_id, minutes):
        """Print the emailed security code for this job (IMAP, sender-domain +
        company bound, last N minutes). Prints ONLY the code."""
        from .. import verify_email

        with db.connect() as conn:
            j = db.get_job(conn, job_id)
        if j is None:
            _fail(f"no job {job_id}", 2)
        domains = _CODE_SENDER_DOMAINS.get((j["source"] or "").lower())
        if not domains:
            _fail(f"no known code-sender domains for source {j['source']!r}", 2)
        since = datetime.now(timezone.utc) - timedelta(minutes=minutes)
        M, err = verify_email.connect()
        if M is None:
            _fail(f"IMAP unavailable: {err}", 4)
        try:
            # Alias: a custom careers host names the employer ("reflexivity.
            # firststage.co" for DB "Toggleai").
            comp = j["company"]
            from urllib.parse import urlparse
            host = (urlparse(j["url"] or "").hostname or "").split(".")
            if len(host) >= 3 and host[0] not in ("www", "jobs", "boards", "job-boards", "apply", "careers"):
                comp = f"{comp}||{host[0]}"
            code = _sweep_for_code(M, since, comp, domains)
        finally:
            try:
                M.logout()
            except Exception:
                pass
        if not code:
            _fail("no matching code email in the window", 1)
        click.echo(code)

    @main.command("pipeline-sync")
    @click.option("--readmit-trimmed", is_flag=True,
                  help="Also reconsider recent, never-scored jobs an earlier per-company "
                       "trim skipped, and keep the best-ranked ones instead.")
    def pipeline_sync_cmd(readmit_trimmed):
        """Add eligible/sourced jobs to the pipeline (flagging applied companies)."""
        with _locked(LOCK_WAIT_S):
            db.init_db()
            with db.connect() as conn:
                counts = pipeline.sync_from_jobs(conn)
                t = pipeline.trim_per_company(conn, readmit=readmit_trimmed)
                counts["trimmed"] = t["skipped"]
                if readmit_trimmed:
                    counts["readmitted"] = t["readmitted"]
        _emit(counts)

    @main.command("run-ready")
    @click.option("--live/--dry-run", default=False, help="Default dry-run.")
    @click.option("--cap", type=int, default=None)
    def run_ready_cmd(live, cap):
        """Apply to pipeline jobs ready on the greenhouse_python route."""
        from .. import orchestrate

        _emit(orchestrate.run_ready_greenhouse(dry_run=not live, cap_override=cap))

    @main.command("circuit-reset")
    @click.option("--note", default="manual reset")
    def circuit_reset_cmd(note):
        """Re-arm submits after the circuit breaker tripped (human decision)."""
        with _locked(LOCK_WAIT_S):
            db.init_db()
            with db.connect() as conn:
                pipeline.reset_circuit(conn, note)
        _emit({"circuit": "reset"})


def _sweep_for_code(M, since_dt, company: str, domains: tuple[str, ...]):
    """Like verify_code._imap_sweep but only accepts mail whose From domain is
    one of ``domains`` (the job's ATS), on top of the company binding."""
    import email

    from .. import verify_code, verify_email

    for mailbox in verify_code._IMAP_MAILBOXES:
        typ, _ = M.select(mailbox)
        if typ != "OK":
            continue
        for mid in reversed(verify_code._collect_candidate_ids(M, since_dt)):
            try:
                typ, data = M.fetch(mid, "(RFC822)")
            except Exception:
                continue
            if typ != "OK" or not data or not data[0]:
                continue
            raw = data[0][1]
            if not isinstance(raw, (bytes, bytearray)):
                continue
            try:
                msg = email.message_from_bytes(bytes(raw))
            except Exception:
                continue
            sender = verify_email._decode(msg.get("From", "")).lower()
            host = sender.rsplit("@", 1)[-1].strip("> ")
            if not any(host == d or host.endswith("." + d) for d in domains):
                continue
            code = verify_code._evaluate_code_message(bytes(raw), since_dt, company)
            if code:
                verify_code._consume(M, mid)
                return code
    return None


def _norm_label(s: str) -> str:
    return " ".join(str(s).replace("*", " ").replace("✱", " ").lower().split())


def _norm_value(s: str) -> str:
    return " ".join(html.unescape(str(s)).lower().split())


_PLACEHOLDERS = {"", "n/a", "na", "none", "-"}
def _apply_link(j) -> str:
    """Never hand the applier a LinkedIn link when the job has another one."""
    a, u = j["apply_url"] or "", j["url"] or ""
    if a and "linkedin.com" in a and u and "linkedin.com" not in u:
        return u
    return a or u


_COUNTRY_SUFFIXES = (", usa", ", us", ", united states", ", united states of america")
_US_STATES = {'al': 'alabama', 'ak': 'alaska', 'az': 'arizona', 'ar': 'arkansas', 'ca': 'california', 'co': 'colorado', 'ct': 'connecticut', 'de': 'delaware', 'dc': 'district of columbia', 'fl': 'florida', 'ga': 'georgia', 'hi': 'hawaii', 'id': 'idaho', 'il': 'illinois', 'in': 'indiana', 'ia': 'iowa', 'ks': 'kansas', 'ky': 'kentucky', 'la': 'louisiana', 'me': 'maine', 'md': 'maryland', 'ma': 'massachusetts', 'mi': 'michigan', 'mn': 'minnesota', 'ms': 'mississippi', 'mo': 'missouri', 'mt': 'montana', 'ne': 'nebraska', 'nv': 'nevada', 'nh': 'new hampshire', 'nj': 'new jersey', 'nm': 'new mexico', 'ny': 'new york', 'nc': 'north carolina', 'nd': 'north dakota', 'oh': 'ohio', 'ok': 'oklahoma', 'or': 'oregon', 'pa': 'pennsylvania', 'ri': 'rhode island', 'sc': 'south carolina', 'sd': 'south dakota', 'tn': 'tennessee', 'tx': 'texas', 'ut': 'utah', 'vt': 'vermont', 'va': 'virginia', 'wa': 'washington', 'wv': 'west virginia', 'wi': 'wisconsin', 'wy': 'wyoming'}


def _master_eligibility() -> dict:
    """The master CV's eligibility block (citizenship, clearance, degree...), so
    the form reviewer can check answers like clearance eligibility."""
    try:
        from .. import fit as fit_mod
        return dict(fit_mod.load_master().get("eligibility") or {})
    except Exception:  # noqa: BLE001 - facts are best-effort context
        return {}


def _values_match(label: str, found: str, expected: str) -> bool:
    f, e = _norm_value(found), _norm_value(expected)
    if f == e:
        return True
    # Phone boxes of type=number take digits only: "5550100100" == "(555) 010-0100".
    if "phone" in label or "mobile" in label:
        fd, ed = re.sub(r"\D", "", f), re.sub(r"\D", "", e)
        if fd and (fd == ed or fd == "1" + ed or "1" + fd == ed):
            return True
    # Location autocompletes append the country ("Anytown, MD" -> "..., USA").
    if "location" in label or "city" in label or re.search(r"\b(?:located|based|reside|live)\b", label):
        if any(f == e + s for s in _COUNTRY_SUFFIXES):
            return True
        # Autocompletes also spell the state out ("Anytown, MD" ->
        # "Anytown, Maryland, United States").
        m = re.match(r"^(.+),\s*([a-z]{2})$", e)
        if m and m.group(2) in _US_STATES:
            full = f"{m.group(1)}, {_US_STATES[m.group(2)]}"
            if f == full or any(f == full + s for s in _COUNTRY_SUFFIXES):
                return True
        # City-only answer ("Anytown") picked from an autocomplete that adds
        # the state and country ("Anytown, Maryland, United States"). The
        # ", " boundary keeps "Anytown Estates, ..." from matching.
        if "," not in e and len(e) >= 3 and f.startswith(e + ", "):
            return True
        # Country-only location pickers (Ashby "Start typing..." lists countries):
        # "United States" is the right pick for a US "City, ST" address.
        return f in ("united states", "usa", "united states of america") and bool(
            re.search(r",\s*[a-z]{2}$", e))
    # An "Address" box whose help text asks for city/region/country holds the
    # full address; it must still start with the profile's street line.
    if "address" in label and "email" not in label and len(e) >= 5:
        return f.startswith(e + ",") or f.startswith(e + " ")
    # A date picker can't hold "Immediately": a date within the next 30 days
    # is the same answer (relocation lead time included).
    if e in ("immediately", "asap", "as soon as possible"):
        return _soon_date(found)
    return False


def _soon_date(text: str) -> bool:
    import datetime as _dt
    t = (text or "").strip()
    for fmt in ("%m/%d/%Y", "%Y-%m-%d", "%d/%m/%Y", "%b %d, %Y", "%B %d, %Y"):
        try:
            d = _dt.datetime.strptime(t, fmt).date()
        except ValueError:
            continue
        today = _dt.date.today()
        return today - _dt.timedelta(days=1) <= d <= today + _dt.timedelta(days=30)
    return False
