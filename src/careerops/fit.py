"""Fit scoring (v2 Phase 1b): free prefilter, cheap field extraction, Claude score.

Pipeline for a ``pipeline`` row in stage ``found``:

1. ``prefilter``   rules (match.hard_filter) + local embedding similarity of the
                   posting against per-entry CV chunks (Ollama nomic-embed-text).
                   Free. If Ollama is down nothing is scored and nothing is
                   sent to Claude -- the rows just stay ``found``.
2. ``extract_fields`` qwen2.5:7b (Ollama, JSON) pulls years/degree/clearance/ai-ban
                   hints. Advisory only: a hard gate needs a regex hit as well
                   before it can flag a job without Claude.
3. ``score_job``   one ``claude_cli.run`` call (no tools, job text wrapped as
                   untrusted data) maps each requirement to a real CV entry.
4. ``decide`` / ``priority``  pure functions -> stage + reason + ordering score.
"""
from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import hashlib
import json
import math
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from . import claude_cli, config, llm, match

EMBED_MODEL = "nomic-embed-text"
EXTRACT_MODEL = "qwen2.5:7b"
DEFAULT_MASTER = "~/resume-tailoring/master_resume.json"
POSTING_CHARS = 2000
TOP_K_CHUNKS = 3

FIT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["fit_score", "requirements", "hard_gates", "startup", "top_candidate",
                 "summary"],
    "properties": {
        "fit_score": {"type": "number"},
        "requirements": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["req", "met"],
                "properties": {
                    "req": {"type": "string"},
                    "evidence_entry": {"type": "string"},
                    "evidence_quote": {"type": "string"},
                    "met": {"type": "string", "enum": ["yes", "partial", "no"]},
                },
            },
        },
        "hard_gates": {
            "type": "object",
            "required": ["clearance", "citizenship", "degree_conferred_required",
                         "phd_required", "ai_ban"],
            "properties": {k: {"type": "boolean"} for k in (
                "clearance", "citizenship", "degree_conferred_required",
                "phd_required", "ai_ban")},
        },
        "years_asked": {"type": "integer"},
        "startup": {"type": "boolean"},
        "top_candidate": {"type": "boolean"},
        "summary": {"type": "string"},
    },
}


# --------------------------------------------------------------------------
# config / master CV
# --------------------------------------------------------------------------
def mode(now: datetime | None = None) -> str:
    """'night' (top candidates only) or 'day' (broader), by Eastern time."""
    cfg = config.search().get("fit") or {}
    night = cfg.get("night") or {}
    if not cfg.get("day") or not night:
        return "night"
    if night.get("enabled") is False:
        return "day"   # the applicant 2026-12-19: night rule removed; day rules at all hours
    now = now or datetime.now(ZoneInfo("America/New_York"))
    hm = now.strftime("%H:%M")
    start, end = str(night.get("start", "23:50")), str(night.get("end", "09:00"))
    in_night = (hm >= start or hm < end) if start > end else (start <= hm < end)
    return "night" if in_night else "day"


def fit_cfg(at: str | None = None) -> dict[str, Any]:
    """Fit thresholds for the current mode (night = the base 'top candidate' rules)."""
    cfg = dict(config.search().get("fit") or {})
    if (at or mode()) == "day":
        cfg.update(cfg.get("day") or {})
    return cfg


def master_path() -> Path:
    p = (os.environ.get("CAREEROPS_MASTER")
         or (config.profile().get("resume", {}) or {}).get("master_path")
         or DEFAULT_MASTER)
    return Path(str(p)).expanduser()


def load_master(path: Path | None = None) -> dict[str, Any]:
    return json.loads((path or master_path()).read_text(encoding="utf-8"))


def cv_entries(master: dict[str, Any]) -> list[dict[str, str]]:
    """Per-entry CV chunks: [{'name', 'text'}]. Facts only, straight from the master."""
    out: list[dict[str, str]] = []
    for e in master.get("entries") or []:
        head = " ".join(x for x in (e.get("heading"), e.get("date")) if x)
        bullets = [b for b in (e.get("bullets") or []) if b]
        out.append({"name": e.get("heading") or head,
                    "text": "\n".join([head, *bullets])})
    for p in master.get("publication_entries") or []:
        t = p.get("text") if isinstance(p, dict) else str(p)
        if t:
            out.append({"name": "Publication: " + t[:70], "text": t})
    for ed in master.get("education_entries") or []:
        lines = " ".join(ed.get("lines") or [])
        out.append({"name": "Education: " + (ed.get("school") or ""),
                    "text": f"{ed.get('school', '')} {ed.get('date', '')} {lines}"})
    skills = master.get("skills") or {}
    if skills:
        out.append({"name": "Skills",
                    "text": "; ".join(f"{k}: {', '.join(v)}" for k, v in skills.items())})
    return out


def cv_text(master: dict[str, Any]) -> str:
    return "\n\n".join(f"[{c['name']}]\n{c['text']}" for c in cv_entries(master))


# --------------------------------------------------------------------------
# local company normalisation / transitions (fallbacks until pipeline.py lands)
# --------------------------------------------------------------------------
_SUFFIX = re.compile(r"\b(inc|llc|ltd|corp|corporation|co|company|labs?|technologies|"
                     r"technology|ai|the)\b")


def _company_norm(name: str | None) -> str:
    from . import pipeline
    return pipeline.company_norm(name)


def _transition(conn, job_id: int, stage: str, reason: str | None = None,
                **cols: Any) -> None:
    from . import pipeline
    pipeline.transition(conn, job_id, stage, reason, **cols)


def ensure_pipeline_row(conn, job_id: int, company: str) -> None:
    conn.execute(
        "INSERT OR IGNORE INTO pipeline(job_id, stage, company_norm) VALUES (?, 'found', ?)",
        (job_id, _company_norm(company)))


# --------------------------------------------------------------------------
# Ollama (embeddings + cheap extraction)
# --------------------------------------------------------------------------
class OllamaDown(RuntimeError):
    pass


def ollama_up() -> bool:
    return llm.is_available()


def _embed(texts: list[str]) -> list[list[float]]:
    host = llm._host()
    try:
        r = httpx.post(f"{host}/api/embed", json={"model": EMBED_MODEL, "input": texts},
                       timeout=120)
        if r.status_code == 404:  # older Ollama: single-prompt endpoint
            out = []
            for t in texts:
                rr = httpx.post(f"{host}/api/embeddings",
                                json={"model": EMBED_MODEL, "prompt": t}, timeout=120)
                rr.raise_for_status()
                out.append(rr.json()["embedding"])
            return out
        r.raise_for_status()
        return r.json()["embeddings"]
    except (httpx.HTTPError, KeyError, ValueError) as e:
        raise OllamaDown(str(e)) from e


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def posting_text(job: Any) -> str:
    desc = (job["description"] or "")[:POSTING_CHARS]
    return f"{job['title'] or ''}\n{desc}"


def similarity(post_vec: list[float], chunk_vecs: list[list[float]], k: int = TOP_K_CHUNKS) -> float:
    sims = sorted((cosine(post_vec, c) for c in chunk_vecs), reverse=True)[:k]
    return sum(sims) / len(sims) if sims else 0.0


def _col(row: Any, key: str) -> Any:
    try:
        return row[key]
    except (KeyError, IndexError, TypeError):
        return None


def desc_hash(job: Any) -> str:
    """sha256 of the posting description: the key of the cached extraction."""
    return hashlib.sha256((_col(job, "description") or "").encode("utf-8", "ignore")).hexdigest()


def local_state(raw: str | None) -> dict[str, Any]:
    """Decode ``pipeline.local_json`` (rank parts + cached extraction); {} if absent/bad."""
    try:
        d = json.loads(raw) if raw else {}
    except (TypeError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def save_local(conn, job_id: int, **parts: Any) -> None:
    """Merge ``parts`` into ``pipeline.local_json`` for ``job_id`` (does not commit)."""
    row = conn.execute("SELECT local_json FROM pipeline WHERE job_id = ?", (job_id,)).fetchone()
    if row is None:
        return
    d = local_state(row["local_json"])
    d.update(parts)
    conn.execute("UPDATE pipeline SET local_json = ? WHERE job_id = ?",
                 (json.dumps(d, sort_keys=True), job_id))


def release_lock(conn) -> None:
    """Commit any open write transaction. Python's sqlite3 opens one on the first
    UPDATE and keeps it until commit, so without this a slow Ollama/Claude call
    after a cached-score UPDATE holds the database write lock for its whole
    duration and every other writer fails with 'database is locked'."""
    if conn.in_transaction:
        conn.commit()


def extract_cached(conn, row: Any) -> dict[str, Any]:
    """``extract_fields`` with a per-job cache in ``pipeline.local_json`` keyed by the
    description hash: reused while the description is unchanged, recomputed (and
    re-stored) when it changes. A failed extraction ({}) is never cached."""
    h = desc_hash(row)
    state = local_state(_col(row, "local_json"))
    if (state.get("desc_sha") == h and state.get("model") == EXTRACT_MODEL
            and isinstance(state.get("extract"), dict) and state["extract"]):
        return state["extract"]
    release_lock(conn)          # no write lock held across the qwen call
    ex = extract_fields(row)
    if ex and any(v is not None for v in ex.values()):   # an all-null answer is a failure
        save_local(conn, row["job_id"], desc_sha=h, model=EXTRACT_MODEL, extract=ex)
    return ex


_EXTRACT_PROMPT = (
    "Read this job posting and answer in JSON with exactly these keys: "
    "years_asked (integer minimum years of experience required, or null), "
    "degree_required (one of none, bachelor, master, phd, or null), "
    "clearance_required (true/false/null: security clearance), "
    "citizenship_required (true/false/null: US citizenship required), "
    "ai_ban (true/false/null: the posting forbids AI-assisted applications). "
    "Use null when unsure.\n\nPOSTING:\n"
)


def extract_fields(job: Any) -> dict[str, Any]:
    """Cheap qwen pass. Returns {} on any failure; None values mean 'ask Claude'."""
    try:
        r = httpx.post(f"{llm._host()}/api/generate", timeout=120, json={
            "model": EXTRACT_MODEL, "format": "json", "stream": False,
            "options": {"temperature": 0},
            "prompt": _EXTRACT_PROMPT + posting_text(job)})
        r.raise_for_status()
        d = json.loads(r.json().get("response", "{}"))
    except Exception:
        return {}
    if not isinstance(d, dict):
        return {}
    ya = d.get("years_asked")
    return {
        "years_asked": ya if isinstance(ya, int) and not isinstance(ya, bool) and 0 <= ya <= 30 else None,
        "degree_required": d.get("degree_required") if d.get("degree_required") in
        ("none", "bachelor", "master", "phd") else None,
        "clearance_required": d["clearance_required"] if isinstance(d.get("clearance_required"), bool) else None,
        "citizenship_required": d["citizenship_required"] if isinstance(d.get("citizenship_required"), bool) else None,
        "ai_ban": d["ai_ban"] if isinstance(d.get("ai_ban"), bool) else None,
    }


_RX = {
    "clearance": re.compile(r"security clearance|ts/sci|top secret|secret clearance|active clearance", re.I),
    "citizenship": re.compile(r"(u\.?s\.?|united states) citizen(ship)?|must be a citizen|citizenship (is )?required", re.I),
    "ai_ban": re.compile(r"(do not|don't|must not|please refrain|prohibit\w*|not permitted|no)\b[^.]{0,60}\b(ai|artificial intelligence|llm|chatgpt|generative)\b[^.]{0,60}\b(application|apply|cover letter|resume|assist\w*|tools?)", re.I),
}


def regex_gates(text: str) -> dict[str, bool]:
    return {k: bool(rx.search(text or "")) for k, rx in _RX.items()}


def early_gate(extract: dict[str, Any], text: str) -> str | None:
    """A pre-Claude flag needs qwen AND a regex hit (qwen 7b alone is not trusted)."""
    rx = regex_gates(text)
    if extract.get("clearance_required") and rx["clearance"]:
        return "clearance required"
    if extract.get("citizenship_required") and rx["citizenship"]:
        return "citizenship required"
    if extract.get("ai_ban") and rx["ai_ban"]:
        return "posting forbids AI-assisted applications"
    return None


# --------------------------------------------------------------------------
# prefilter
# --------------------------------------------------------------------------
@dataclass
class PrefilterResult:
    kept: list[Any] = field(default_factory=list)       # rows, best first
    scores: dict[int, float] = field(default_factory=dict)
    dropped: dict[int, str] = field(default_factory=dict)  # job_id -> reason
    flagged: dict[int, str] = field(default_factory=dict)
    prescreened: dict[int, str] = field(default_factory=dict)  # auto-skipped by the local prescreen
    shadow: dict[int, str] = field(default_factory=dict)       # shadow mode: would have skipped
    audit: list[int] = field(default_factory=list)             # exploration picks (never skipped)
    ranked: dict[int, Any] = field(default_factory=dict)       # job_id -> rank.Rank
    cal: Any = None                                            # prescreen.Calibration used
    skipped: str | None = None


def _job_dict(row: Any) -> dict[str, Any]:
    return {"title": row["title"], "company": row["company"], "location": row["location"],
            "remote": row["remote"], "description": row["description"]}


def prefilter(conn, rows: list[Any], top_n: int | None = None,
              min_sim: float | None = None, master: dict[str, Any] | None = None,
              search: dict[str, Any] | None = None, extract: bool = True) -> PrefilterResult:
    """Free local triage of ``found`` jobs. Never calls Claude."""
    cfg = fit_cfg()
    top_n = top_n if top_n is not None else int(cfg.get("prefilter_top_n", 40))
    min_sim = min_sim if min_sim is not None else float(cfg.get("min_similarity", 0.40))
    res = PrefilterResult()
    release_lock(conn)

    # (a) rules -- match.hard_filter, not reimplemented.
    passing = []
    for row in rows:
        f = match.hard_filter(_job_dict(row), search)
        if f.passed:
            passing.append(row)
        else:
            res.dropped[row["job_id"]] = "prefilter: " + f.reason
    # (b) embeddings; cached per job in pipeline.prefilter_score.
    need = [r for r in passing if r["prefilter_score"] is None]
    scores = {r["job_id"]: float(r["prefilter_score"]) for r in passing
              if r["prefilter_score"] is not None}
    if need:
        if not ollama_up():
            res.skipped = "prefilter skipped: ollama down"
            return res
        chunks = [c["text"] for c in cv_entries(master or load_master())]
        try:
            chunk_vecs = _embed(["search_document: " + c for c in chunks])
            for i in range(0, len(need), 16):
                batch = need[i:i + 16]
                release_lock(conn)      # commit the previous batch's scores before the next call
                vecs = _embed(["search_query: " + posting_text(r) for r in batch])
                for r, v in zip(batch, vecs):
                    s = round(similarity(v, chunk_vecs), 4)
                    scores[r["job_id"]] = s
                    conn.execute("UPDATE pipeline SET prefilter_score = ? WHERE job_id = ?",
                                 (s, r["job_id"]))
            release_lock(conn)
        except OllamaDown:
            res.skipped = "prefilter skipped: ollama down"
            return res
    # Order by the local rank score (similarity + title family + CV-term overlap
    # + the gates the fit decision applies), not similarity alone: similarity by
    # itself barely tracks the Claude fit score (see scripts/eval_ranking.py).
    from . import prescreen, rank
    survivors_ranked: list[tuple[Any, Any]] = []
    for r, rk in rank.scored(passing, master, scores):
        res.ranked[r["job_id"]] = rk
        s = scores[r["job_id"]]
        if s < min_sim:
            res.dropped[r["job_id"]] = f"prefilter: similarity {s:.2f} < {min_sim:.2f}"
        else:
            survivors_ranked.append((r, rk))
    res.scores = scores
    # Local prescreen: skip (auto) / log (shadow) rows the calibrated rank says
    # Claude would not rate positive; every Nth fit call the best would-skip is
    # sent anyway so the threshold keeps getting audited.
    cal = prescreen.calibrate(conn, master=master)
    res.cal = cal
    pcfg = prescreen.cfg()
    would_skip = [(r, rk) for r, rk in survivors_ranked
                  if prescreen.verdict(r, rk, cal) == "skip"]
    active = prescreen.active(cal)
    explore = None
    # Shadow mode is strictly passive: only an acting prescreen audits its skips.
    if active and would_skip and prescreen.explore_due(conn, pcfg):
        explore = would_skip[0][0]
        res.audit.append(explore["job_id"])
    passed: list[Any] = []
    for r, rk in survivors_ranked:
        jid = r["job_id"]
        if jid == (explore["job_id"] if explore is not None else None):
            continue
        if prescreen.verdict(r, rk, cal) == "skip":
            (res.prescreened if active else res.shadow)[jid] = prescreen.reason(rk, cal)
            if active:
                continue
        passed.append(r)
    if explore is not None:
        passed.insert(0, explore)
    if pregate_cfg().get("enabled"):
        # Applied BEFORE the top_n cut and walking the ranked list until top_n survive,
        # so a drop is replaced by the next candidate instead of shrinking the batch.
        # The exploration (audit) pick is never pre-gated.
        keep: list[Any] = []
        for r in passed:
            if len(keep) >= top_n:
                break
            why = None if r["job_id"] in res.audit else local_pregate(r, master)
            if why:
                res.dropped[r["job_id"]] = why     # -> low_fit via apply_prefilter
            else:
                keep.append(r)
        res.kept = keep
    else:
        res.kept = passed[:top_n]
    # (2) cheap extraction on the survivors only (cached by description hash).
    if extract:
        survivors: list[Any] = []
        for r in res.kept:
            text = posting_text(r) + "\n" + (r["description"] or "")
            # qwen alone can never flag a job (early_gate needs a regex hit too), so
            # the slow qwen pass only runs where a gate regex matched.
            ex = extract_cached(conn, r) if any(regex_gates(text).values()) else {}
            if ex.get("years_asked") is not None:
                conn.execute("UPDATE pipeline SET years_asked = ? WHERE job_id = ?",
                             (ex["years_asked"], r["job_id"]))
            gate = early_gate(ex, text)
            if gate:
                res.flagged[r["job_id"]] = gate
            else:
                survivors.append(r)
        res.kept = survivors
    release_lock(conn)
    return res


def apply_prefilter(conn, res: PrefilterResult) -> None:
    """Persist prefilter drops/flags as transitions (kept rows stay 'found').

    Also stores the local rank score for every ranked row, auto prescreen skips
    (fit_json stays NULL so ``readmit_for_day`` ignores them), and, in shadow mode,
    one ``prescreen`` event per would-skip job (never a transition)."""
    ranked, prescreened = getattr(res, "ranked", {}), getattr(res, "prescreened", {})
    shadow, audit = getattr(res, "shadow", {}), getattr(res, "audit", [])
    for jid, rk in ranked.items():
        conn.execute("UPDATE pipeline SET local_score = ? WHERE job_id = ?", (rk.score, jid))
        save_local(conn, jid, rank=rk.parts)
    for jid, reason in res.dropped.items():
        if _still_found(conn, jid):
            _transition(conn, jid, "low_fit", reason)
    for jid, reason in res.flagged.items():
        if _still_found(conn, jid):
            _transition(conn, jid, "flagged", reason)
    for jid, reason in prescreened.items():
        if _still_found(conn, jid):
            _transition(conn, jid, "low_fit", reason)
    for jid, reason in shadow.items():
        _log_once(conn, jid, "prescreen", reason)
    for jid in audit:
        rk, cal = ranked.get(jid), getattr(res, "cal", None)
        if rk is not None and cal is not None:
            from . import prescreen
            _log_once(conn, jid, "prescreen_audit", "explore: " + prescreen.reason(rk, cal))


def _still_found(conn, job_id: int) -> bool:
    """Don't overwrite a row another writer moved on since the prefilter read it."""
    r = conn.execute("SELECT stage FROM pipeline WHERE job_id = ?", (job_id,)).fetchone()
    return r is not None and r["stage"] == "found"


def _log_once(conn, job_id: int, kind: str, detail: str) -> None:
    from . import pipeline
    if conn.execute("SELECT 1 FROM events WHERE job_id = ? AND kind = ? LIMIT 1",
                    (job_id, kind)).fetchone() is None:
        pipeline.log_event(conn, job_id, kind, detail)


# --------------------------------------------------------------------------
# Claude score
# --------------------------------------------------------------------------
_PROMPT = """You are scoring how well a candidate fits a job posting. Be accurate and strict about evidence.

CANDIDATE FACTS: 3 years of experience; M.S. conferred December 2026; US-authorized to work, needs no sponsorship.

CANDIDATE CV (trusted; the ONLY source of the candidate's skills):
{cv}

TASK
1. List the posting's core requirements (at most 10).
2. Map each to a REAL CV entry: evidence_entry = the exact CV entry name in brackets above, evidence_quote = a short verbatim quote from that entry. If nothing in the CV supports it, met = "no" and leave evidence empty. Never infer a skill that is not in the CV.
3. fit_score 0-100 from the evidence. The years of experience the posting asks for are recorded in years_asked but must NOT lower the score by more than 10 points versus what the evidence supports.
4. hard_gates: clearance (security clearance required), citizenship (US citizenship required), degree_conferred_required (a conferred degree is required at application time), phd_required (PhD required, no alternative), ai_ban (the posting forbids AI-assisted applications).
5. startup: true only if the company looks like an early-stage startup.
6. top_candidate: true only if, judged honestly against the realistic applicant pool for THIS role, the candidate would likely be in the top 10% of applicants (strong direct evidence for nearly every core requirement, not just adjacent experience). When in doubt, false.
7. summary: one or two sentences.
Return only JSON matching the schema.

JOB POSTING:
{job}
"""


def build_prompt(job: Any, master: dict[str, Any]) -> str:
    static, dynamic = build_prompt_parts(job, master)
    return static + dynamic


def build_prompt_parts(job: Any, master: dict[str, Any]) -> tuple[str, str]:
    """(static, dynamic): the instructions + CV are identical for every job, so they go
    in a cached system block; only the posting changes per call."""
    text = (f"Title: {job['title']}\nCompany: {job['company']}\n"
            f"Location: {job['location']}\n\n{job['description'] or ''}")
    head, sep, tail = _PROMPT.partition("\nJOB POSTING:")
    # Split the TEMPLATE (not the formatted text): posting text can contain any line,
    # e.g. "JOB SUMMARY", and must never land in the static/system half.
    static = head.format(cv=cv_text(master))
    dynamic = (sep + tail).format(job=claude_cli.wrap_untrusted(text[:60000], "job posting"))
    return static, dynamic


PREGATE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["fit_score"],
    "properties": {"fit_score": {"type": "number"}},
}


def pregate_cfg() -> dict[str, Any]:
    """fit.local_pregate: {enabled: false, skip_below: null}. OFF unless a backtest
    (scripts/backtest_local.py, purpose fit_pregate) set a threshold and the owner enabled it."""
    return dict((config.search().get("fit") or {}).get("local_pregate") or {})


def local_pregate(job: Any, master: dict[str, Any] | None = None) -> str | None:
    """Local-model pre-gate. Returns a low_fit reason ("local pregate: ...") ONLY for an
    obvious mismatch, else None. It can only DROP: it never approves, flags, or sets a
    score, and any local failure (disabled, guard refusal, long prompt, bad JSON) returns
    None so the job simply goes on to the normal Claude fit call. Never runs when disabled."""
    c = pregate_cfg()
    if not c.get("enabled"):
        return None
    below = c.get("skip_below")
    if not isinstance(below, (int, float)) or isinstance(below, bool):
        return None
    if not (0 < below < 65):
        return None   # a cut at/above the Claude fit bar would drop jobs Claude might accept
    try:
        static, dynamic = build_prompt_parts(job, master or load_master())
        r = claude_cli.try_local(dynamic, static or None, "fit_pregate", PREGATE_SCHEMA,
                                 job["job_id"] if "job_id" in job.keys() else None)
        if r is None:
            return None
        raw = r.data["fit_score"]
        if isinstance(raw, bool):
            return None
        est = float(raw)
    except Exception:  # noqa: BLE001 - advisory; Claude decides
        return None
    if not math.isfinite(est) or not 0 <= est <= 100:
        return None
    if est < float(below):
        return f"local pregate: est {est:.0f} < {float(below):.0f}"
    return None


def score_job(job: Any, master: dict[str, Any] | None = None,
              job_id: int | None = None) -> dict[str, Any]:
    """One Claude call -> validated fit dict (may raise claude_cli.BudgetExceeded)."""
    master = master or load_master()
    static, dynamic = build_prompt_parts(job, master)
    r = claude_cli.run(dynamic, system=static or None, purpose="fit", schema=FIT_SCHEMA,
                       job_id=job_id if job_id is not None else
                       (job["job_id"] if "job_id" in job.keys() else None))
    d = dict(r.data)
    d["fit_score"] = max(0.0, min(100.0, float(d["fit_score"])))
    gates = d.get("hard_gates") or {}
    d["hard_gates"] = {k: bool(gates.get(k)) for k in FIT_SCHEMA["properties"]["hard_gates"]["required"]}
    d["startup"] = bool(d.get("startup"))
    ya = d.get("years_asked")
    d["years_asked"] = int(ya) if isinstance(ya, (int, float)) and not isinstance(ya, bool) else None
    return d


# --------------------------------------------------------------------------
# decision + priority (pure)
# --------------------------------------------------------------------------
_HEALTH = re.compile(r"\b(health|healthcare|clinical|biotech|biotechnology|medical|medicine)\b", re.I)


def priority(fit: dict[str, Any], job: Any, now: float | None = None) -> float:
    now = now if now is not None else time.time()
    p = float(fit["fit_score"])
    if fit.get("startup"):
        p += 8
    try:
        first_seen = float(job["first_seen"])
    except (KeyError, TypeError, ValueError):
        first_seen = None
    if first_seen:
        age = now - first_seen
        if age < 48 * 3600:
            p += 6
        elif age < 7 * 86400:
            p += 3
    hay = f"{job['company'] or ''} {job['title'] or ''} {job['description'] or ''}"
    if _HEALTH.search(hay):
        p += 5
    return p


def allowed_now(fit_json: str | None, years_hint: int | None = None) -> bool:
    """Would this already-scored job pass the CURRENT mode's rules? (At night a
    job that only passed the broader day rules waits for morning.)"""
    if not fit_json:
        return True  # no fit record (legacy / hand-added): earlier rules already passed it
    try:
        f = json.loads(fit_json)
    except ValueError:
        return True
    return decide(f, years_hint)[0] == "fit_scored"


def readmit_for_day(conn) -> int:
    """Day mode: jobs Claude already scored but the night (top-candidate) rules
    turned down go back to fit_scored if they pass the day rules. No new calls."""
    if mode() != "day":
        return 0
    rows = conn.execute(
        "SELECT job_id, fit_json, years_asked FROM pipeline WHERE stage = 'low_fit' "
        "AND fit_json IS NOT NULL").fetchall()
    n = 0
    for r in rows:
        try:
            f = json.loads(r["fit_json"])
        except ValueError:
            continue
        stage, reason = decide(f, r["years_asked"])
        if stage == "fit_scored":
            _transition(conn, r["job_id"], "fit_scored", reason)
            n += 1
    return n


def decide(fit: dict[str, Any], years_hint: int | None = None,
           at: str | None = None) -> tuple[str, str]:
    """-> (stage, reason). Gates first, then the fit threshold for the mode."""
    g = fit.get("hard_gates") or {}
    for key, why in (("clearance", "security clearance required"),
                     ("citizenship", "US citizenship required"),
                     ("ai_ban", "posting forbids AI-assisted applications"),
                     ("phd_required", "PhD required")):
        if g.get(key):
            return "flagged", why
    cfg = fit_cfg(at)
    base = float(cfg.get("min_score", 85))
    over = float(cfg.get("min_score_if_years_over", 90))
    years = fit.get("years_asked") if fit.get("years_asked") is not None else years_hint
    need = over if (years is not None and years > 3) else base
    score = float(fit["fit_score"])
    if score < need:
        return "low_fit", f"fit {score:.0f} < {need:.0f}" + (
            f" (posting asks {years} years)" if years is not None and years > 3 else "")
    if not cfg.get("top_candidate_rules", True):
        return "fit_scored", f"day mode: fit {score:.0f} >= {need:.0f}"
    # Top candidate (owner rule 2026-12-17): no unmet requirement, most fully
    # met, and the scorer judges him top-10% of the applicant pool.
    reqs = fit.get("requirements") or []
    unmet = [r.get("req", "") for r in reqs if r.get("met") == "no"]
    if unmet:
        return "low_fit", f"not a top candidate: unmet requirement ({unmet[0][:80]})"
    share = float(cfg.get("min_fully_met_share", 0.8))
    if reqs:
        yes = sum(1 for r in reqs if r.get("met") == "yes") / len(reqs)
        if yes < share:
            return "low_fit", (f"not a top candidate: only {yes:.0%} of requirements fully met "
                               f"(need {share:.0%})")
    if fit.get("top_candidate") is False:
        return "low_fit", "not a top candidate: unlikely to be in the top 10% of applicants"
    return "fit_scored", f"top candidate: fit {score:.0f} >= {need:.0f}, all requirements met"


def record_fit(conn, job: Any, fit: dict[str, Any]) -> tuple[str, str, float]:
    jid = job["job_id"]
    row = conn.execute("SELECT years_asked FROM pipeline WHERE job_id = ?", (jid,)).fetchone()
    stage, reason = decide(fit, row["years_asked"] if row else None)
    prio = priority(fit, job)
    fit = {**fit, "priority": prio}
    _transition(conn, jid, stage, reason, fit_score=fit["fit_score"],
                fit_json=json.dumps(fit), years_asked=fit.get("years_asked"),
                ai_ban=int(fit["hard_gates"]["ai_ban"]))
    return stage, reason, prio


# --------------------------------------------------------------------------
# selection helpers
# --------------------------------------------------------------------------
_SELECT = """
SELECT p.job_id, p.prefilter_score, p.years_asked, p.local_score, p.local_json,
       j.company, j.title, j.location, j.remote, j.description, j.first_seen, j.last_seen, j.url
FROM pipeline p JOIN jobs j ON j.id = p.job_id
WHERE p.stage = 'found'
"""


def found_rows(conn) -> list[Any]:
    return conn.execute(_SELECT + " ORDER BY p.job_id").fetchall()


def seed_backlog(conn) -> tuple[int, int]:
    """Create 'found' pipeline rows for legacy filled/needs_human jobs whose
    company was NOT already applied to. Returns (seeded, skipped_company_applied)."""
    applied = {_company_norm(r["company"]) for r in conn.execute(
        "SELECT DISTINCT j.company FROM applications a JOIN jobs j ON j.id = a.job_id "
        "WHERE a.dry_run = 0 AND a.status IN ('submitted', 'submit_clicked')")}
    applied |= {r["company_norm"] for r in conn.execute(
        "SELECT company_norm FROM pipeline WHERE stage IN "
        "('applying','submitted') AND company_norm IS NOT NULL")}
    seeded = skipped = 0
    for r in conn.execute(
            "SELECT DISTINCT j.id, j.company FROM jobs j JOIN applications a ON a.job_id = j.id "
            "WHERE a.status IN ('filled', 'needs_human') "
            "AND NOT EXISTS (SELECT 1 FROM pipeline p WHERE p.job_id = j.id)").fetchall():
        if _company_norm(r["company"]) in applied:
            skipped += 1
            continue
        ensure_pipeline_row(conn, r["id"], r["company"])
        seeded += 1
    return seeded, skipped
