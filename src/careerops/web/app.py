"""lazy-apply local tracking website. ``careerops web`` serves this on
127.0.0.1 only. Server-rendered Jinja2; htmx (vendored) boosts links and
forms so pages swap without a full reload, and everything works without JS.
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from jinja2 import Environment, FileSystemLoader
from starlette.exceptions import HTTPException as StarletteHTTPException

from .. import chrome_status, config, db, guardrails, now, outreach_queue, paths, pipeline
from . import actions, data
from .security import CSRF_FIELD, HOST, LocalOnly, checked_form, csrf_token, set_csrf_cookie

HERE = Path(__file__).resolve().parent
DEFAULT_PORT = 8787
_MEDIA = {".pdf": "application/pdf", ".png": "image/png", ".jpg": "image/jpeg",
          ".jpeg": "image/jpeg", ".webp": "image/webp"}
_CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; "
        "frame-src 'self'; connect-src 'self'; form-action 'self'; base-uri 'none'; "
        "frame-ancestors 'self'")
_DONE = {"approved": "Approved. The resume is ready to apply.",
         "rejected": "Rejected. Your note goes back to the tailoring rules.",
         "answered": "Saved to your profile. The job is back in the queue.",
         "stopped": "STOP is on. No more submits until it's cleared from the CLI.",
         "already_stopped": "STOP was already on.",
         "outreach_approve": "Approved. It sends at the next 8 AM ET (weekday).",
         "outreach_hold": "Held. Nothing will be sent until you approve it.",
         "outreach_cancel": "Cancelled.", "outreach_edit": "Saved. Your edit was added to the style guide.",
         "outreach_confirm": "Marked as a confirmed address.",
         "outreach_pattern": "Inferred-address sending updated.",
         "outreach_enable": "Outreach switched back on."}


def _env() -> Environment:
    env = Environment(loader=FileSystemLoader(HERE / "templates"), autoescape=True,
                      trim_blocks=True, lstrip_blocks=True)
    env.globals.update(label=data.label, tone=data.tone, safe_url=data.safe_url,
                       file_url=data.file_url, ago=data.ago, when=data.when,
                       BOARD_STAGES=data.BOARD_STAGES, OUTCOME_LANES=data.OUTCOME_LANES,
                       CSRF_FIELD=CSRF_FIELD)
    env.filters["pretty"] = lambda v: json.dumps(v, indent=2, ensure_ascii=False, default=str)
    env.filters["rawpretty"] = _raw_pretty
    return env


def _raw_pretty(raw: Any) -> str:
    v = data.load_json(raw)
    return json.dumps(v, indent=2, ensure_ascii=False) if v is not None else str(raw or "")


def create_app(port: int = DEFAULT_PORT, db_path: Path | str | None = None) -> LocalOnly:
    """The ASGI app, wrapped in the Host/Origin gate (``.app`` is the FastAPI app)."""
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, redirect_slashes=False)
    templates = Jinja2Templates(env=_env())
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    db.init_db(db_path)

    @contextmanager
    def conn():
        with db.connect(db_path) as c:
            yield c

    def render(request: Request, name: str, ctx: dict[str, Any], status: int = 200) -> Response:
        with conn() as c:
            counts = data.nav_counts(c)
            stop_on = guardrails.kill_switch_active()
            circuit = (not stop_on) and pipeline.circuit_open(c)
            today = now.submitted_today(c)
        done = request.query_params.get("done", "")
        base = {"request": request, "csrf": csrf_token(request), "nav": counts,
                "chrome": chrome_status.read(),
                "now": now.read(), "today": today,
                "next_cycle": now.next_run("cycle"), "next_chrome": now.next_run("chrome"),
                "stop_on": stop_on, "circuit_open": circuit, "stop_path": str(paths.KILL_SWITCH),
                "flash": _DONE.get(done, ""), "page": name.split(".")[0]}
        resp = templates.TemplateResponse(request, name, {**base, **ctx}, status_code=status)
        set_csrf_cookie(request, resp)
        return resp

    @app.middleware("http")
    async def headers(request: Request, call_next):
        resp = await call_next(request)
        resp.headers.setdefault("Content-Security-Policy", _CSP)
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["Referrer-Policy"] = "no-referrer"
        resp.headers["Cross-Origin-Opener-Policy"] = "same-origin"
        resp.headers.setdefault("Cache-Control", "no-store")
        return resp

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException):
        return render(request, "error.html", {"status": exc.status_code, "message": exc.detail},
                      status=exc.status_code)

    # ---------------------------------------------------------------- pages
    @app.get("/")
    def board(request: Request, company: str = "", source: str = "", since: str = ""):
        company, source, since = company.strip()[:100], source.strip()[:50], since.strip()[:10]
        with conn() as c:
            b = data.board(c, company, source, since)
            srcs = data.sources(c)
        return render(request, "board.html", {
            "b": b, "sources": srcs, "limit": data.COLUMN_LIMIT,
            "f": {"company": company, "source": source,
                  "since": since if data.parse_since(since) else ""},
            "filtered": bool(company or source or since)})

    @app.get("/jobs/{job_id}")
    def job(request: Request, job_id: int):
        with conn() as c:
            d = data.job_detail(c, job_id)
        if d is None:
            raise HTTPException(404, "No job with that id.")
        from ..sources.base import html_to_text
        posting = html_to_text(d["job"]["description"] or "")
        return render(request, "job.html", {
            "d": d, "posting": posting, "reqs": data.fit_requirements(d["fit"]),
            "posting_url": data.safe_url(d["job"]["apply_url"]) or data.safe_url(d["job"]["url"])})

    @app.get("/approvals")
    def approvals(request: Request):
        with conn() as c:
            a = data.approvals(c)
        return render(request, "approvals.html", {"a": a, "error": "", "error_job": None})

    @app.post("/approvals/{job_id}")
    async def decide(request: Request, job_id: int):
        form = await checked_form(request)
        try:
            with conn() as c:
                done = actions.decide(c, job_id, str(form.get("decision") or ""), form.get("note"))
        except actions.ActionError as e:
            with conn() as c:
                a = data.approvals(c)
            return render(request, "approvals.html",
                          {"a": a, "error": str(e), "error_job": job_id,
                           "note": form.get("note") or ""}, status=409)
        return RedirectResponse(f"/approvals?done={'approved' if done == 'approve' else 'rejected'}",
                                status_code=303)

    @app.get("/needs-you")
    def needs(request: Request):
        with conn() as c:
            rows = data.needs_you(c)
        return render(request, "needs.html", {"rows": rows, "error": "", "error_job": None})

    @app.get("/apply-myself")
    def apply_myself(request: Request):
        with conn() as c:
            rows = data.apply_myself(c)
        return render(request, "apply_myself.html", {"rows": rows})

    @app.post("/needs-you/{job_id}/answer")
    async def answer(request: Request, job_id: int):
        form = await checked_form(request)
        try:
            with conn() as c:
                actions.answer_and_requeue(c, job_id, form.get("answer"))
        except actions.ActionError as e:
            with conn() as c:
                rows = data.needs_you(c)
            return render(request, "needs.html", {"rows": rows, "error": str(e), "error_job": job_id,
                                                  "answer": form.get("answer") or ""}, status=422)
        return RedirectResponse("/needs-you?done=answered", status_code=303)

    @app.get("/outreach")
    def outreach_page(request: Request):
        with conn() as c:
            rows = outreach_queue.list_rows(c)
            calib = outreach_queue.calibrating(c)
            approved = outreach_queue.approved_count(c)
            pat_off = outreach_queue.pattern_disabled(c)
            ostats = outreach_queue.stats(c)
        groups: dict[str, list] = {}
        for r in rows:
            groups.setdefault(r["status"], []).append(r)
        order = [s for s in ("awaiting_approval", "queued", "held", "drafted", "sending", "sent", "replied",
                             "bounced", "failed", "cancelled") if s in groups]
        return render(request, "outreach.html", {
            "groups": groups, "order": order, "calibrating": calib, "approved": approved,
            "need": outreach_queue.cfg()["calibration_count"], "pattern_off": pat_off,
            "ostats": ostats, "error": "", "error_id": None, "file_url": data.file_url})

    @app.post("/outreach/{row_id}/{action}")
    async def outreach_action(request: Request, row_id: int, action: str):
        form = await checked_form(request)
        try:
            with conn() as c:
                if action == "approve":
                    outreach_queue.approve(c, row_id)
                elif action == "hold":
                    outreach_queue.hold(c, row_id)
                elif action == "cancel":
                    outreach_queue.cancel(c, row_id)
                elif action == "confirm":
                    outreach_queue.confirm_address(c, row_id)
                elif action == "edit":
                    outreach_queue.edit(c, row_id, str(form.get("subject") or ""),
                                        str(form.get("body") or ""), str(form.get("note") or "")[:1000])
                elif action == "enable":
                    outreach_queue.set_enabled(c)
                elif action == "pattern":
                    outreach_queue.set_pattern_enabled(c, str(form.get("on")) == "1")
                else:
                    raise HTTPException(404, "Unknown action.")
        except outreach_queue.ActionError as e:
            with conn() as c:
                rows = outreach_queue.list_rows(c)
                calib = outreach_queue.calibrating(c)
                approved = outreach_queue.approved_count(c)
                pat_off = outreach_queue.pattern_disabled(c)
                ostats = outreach_queue.stats(c)
            groups: dict[str, list] = {}
            for r in rows:
                groups.setdefault(r["status"], []).append(r)
            order = [s for s in groups]
            return render(request, "outreach.html", {
                "groups": groups, "order": order, "calibrating": calib, "approved": approved,
                "need": outreach_queue.cfg()["calibration_count"], "pattern_off": pat_off,
                "ostats": ostats, "error": str(e), "error_id": row_id, "file_url": data.file_url}, status=409)
        return RedirectResponse(f"/outreach?done=outreach_{action}", status_code=303)

    @app.get("/outcomes")
    def outcomes(request: Request):
        with conn() as c:
            s = data.stats(c)
        return render(request, "stats.html", {"s": s})

    @app.get("/controls")
    def controls(request: Request):
        with conn() as c:
            applied_today = db.count_applied_on(c, guardrails.today(), dry_run=False)
            s = data.stats(c)
        try:
            caps = guardrails.caps()
            srcs = config.sources_enabled()
        except Exception as e:  # show config problems instead of a 500
            caps, srcs = {}, {"error reading config/search.yaml": str(e)}
        return render(request, "controls.html", {
            "caps": caps, "sources_on": srcs, "applied_today": applied_today,
            "live": guardrails.live_submit_enabled(), "s": s})

    @app.post("/controls/stop")
    async def stop(request: Request):
        await checked_form(request)
        created = actions.stop()
        if created:
            with conn() as c:
                pipeline.log_event(c, None, "stop", "STOP set on web")
        return RedirectResponse(f"/controls?done={'stopped' if created else 'already_stopped'}",
                                status_code=303)

    # ---------------------------------------------------------------- files
    @app.get("/files/{area}/{rel:path}")
    def files(area: str, rel: str):
        base = data.file_areas().get(area)
        if base is None or not rel or "\x00" in rel:
            raise HTTPException(404, "Not found.")
        root = base.resolve()
        try:
            target = (root / rel).resolve(strict=True)
        except (OSError, RuntimeError):
            raise HTTPException(404, "Not found.")
        if not target.is_relative_to(root) or not target.is_file():
            raise HTTPException(404, "Not found.")
        media = _MEDIA.get(target.suffix.lower())
        if media is None:
            raise HTTPException(404, "Not found.")
        return FileResponse(target, media_type=media, content_disposition_type="inline",
                            filename=target.name,
                            headers={"Content-Security-Policy": "frame-ancestors 'self'",
                                     "Cache-Control": "private, no-cache"})

    return LocalOnly(app, port)


__all__ = ["create_app", "HOST", "DEFAULT_PORT"]
