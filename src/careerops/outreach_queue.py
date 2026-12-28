"""Recruiter outreach queue: prepare (find, compose, review, queue), approve/edit,
follow-ups, suppression, replies/bounces, retention. SMTP lives in outreach_send.py;
this module never sends mail.

Rows live in the existing ``outreach`` table (person/role/message = recipient
name/title/body; kind 'initial' | 'followup' marks queue rows, NULL = legacy
drafts). Times in the table are UTC 'YYYY-MM-DD HH:MM:SS'.

Policy summary (see docs/V2_CONTRACT.md):
  * one email per job to ONE person; never the same address twice; <= per_company_cap
    per company ever; no rejection from that company; job submitted >= 1 hour ago;
  * the first ``calibration_count`` initial emails wait on the website (/outreach)
    for approval; the applicant's edits become config/outreach_style.md;
  * all sends happen 08:00-10:00 ET on weekdays (outreach_send.py);
  * every email: plain academic subject, plain text, real signature, no links
    other than his LinkedIn, <=120 words, <60% word overlap with recent emails.
"""
from __future__ import annotations

import difflib
import json
import logging
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from . import claude_cli, config, essay, fit, guardrails, outreach, outreach_find, paths, pipeline
from . import outcomes as _outcomes

log = logging.getLogger("careerops.outreach_queue")

MAX_WORDS = 150          # the body: greeting and sign-off/signature excluded
SIGN_OFF = "Kind regards,"
DEGREE_LINE = "M.S. Advanced Computing, Example State University"
HYPE = ("excited", "thrilled", "passionate", "love ", "amazing", "incredible", "revolutionary",
        "game-changing", "game changer", "cutting-edge", "world-class", "rockstar", "ninja",
        "synergy", "unique opportunity", "perfect fit", "dream")
OVERLAP_MAX = 0.60
OVERLAP_DAYS = 14
PENDING = ("awaiting_approval", "queued", "held", "sending")
EMAILED = PENDING + ("sent", "bounced", "replied", "unknown", "drafted")
SENT_LIKE = ("sent", "replied", "bounced", "sending", "unknown")
READ_ONLY = False          # --dry-run: never create or touch config/outreach_style.md

DEFAULTS = {
    "enabled": True, "mode": "drafts", "send_time": "08:00", "send_window_end": "10:00",
    "tz": "America/New_York", "prepare_window": "23:50-09:00", "weekdays_only": True,
    "min_fit": 0, "daily_cap": None, "per_company_cap": 2, "followup_days": 6,
    "calibration_count": 5, "pattern_inference": False, "pattern_daily_cap": None,
    "morning_batch_guard": 40, "max_age_days": 60,
    "pattern_min_examples": 1, "founder_first_guess": False,
    "effectiveness_days": 21, "effectiveness_min_sends": 20, "effectiveness_min_rate": 0.05,
}

REVIEW_SCHEMA = {
    "type": "object", "required": ["pass", "issues"],
    "properties": {"pass": {"type": "boolean"}, "issues": {"type": "array", "items": {
        "type": "object", "required": ["severity", "problem"],
        "properties": {"severity": {"type": "string", "enum": ["blocker", "minor"]},
                       "problem": {"type": "string"}}}}},
}
COMPOSE_SCHEMA = {"type": "object", "required": ["message"],
                  "properties": {"message": {"type": "string"}}}


def cfg() -> dict:
    c = dict(DEFAULTS)
    c.update((config.search().get("outreach") or {}))
    return c


def cap(v) -> int | None:
    """null / 0 / negative == unlimited."""
    try:
        n = int(v)
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None


# --------------------------------------------------------------------------- #
# time (ET rules, UTC storage)
# --------------------------------------------------------------------------- #

def aware(now: datetime | None) -> datetime:
    """Always an aware datetime: a naive ``now`` is UTC (never the machine's local zone)."""
    now = now or utcnow()
    return now.replace(tzinfo=timezone.utc) if now.tzinfo is None else now


def tz() -> ZoneInfo:
    return ZoneInfo(cfg()["tz"])


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def fmt(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def parse(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        return datetime.strptime(s[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _hm(s: str) -> tuple[int, int]:
    h, m = s.split(":")
    return int(h), int(m)


def _at(day, hm: str) -> datetime:
    h, m = _hm(hm)
    return datetime(day.year, day.month, day.day, h, m, tzinfo=tz())


def is_holiday(d) -> bool:
    """US federal holidays (observed): no outreach mail on these days."""
    import calendar
    from datetime import date as _d

    def nth(y, m, wd, n):                       # n-th weekday (n=-1: last)
        days = [x for x in range(1, calendar.monthrange(y, m)[1] + 1) if _d(y, m, x).weekday() == wd]
        return _d(y, m, days[n - 1] if n > 0 else days[-1])

    def observed(x):
        return x - timedelta(days=1) if x.weekday() == 5 else x + timedelta(days=1) if x.weekday() == 6 else x
    y = d.year
    fixed = [_d(y, 1, 1), _d(y, 6, 19), _d(y, 7, 4), _d(y, 11, 11), _d(y, 12, 25), _d(y + 1, 1, 1)]
    days = {observed(x) for x in fixed} | {nth(y, 1, 0, 3), nth(y, 2, 0, 3), nth(y, 5, 0, -1),
                                           nth(y, 9, 0, 1), nth(y, 10, 0, 2), nth(y, 11, 3, 4)}
    return _d(d.year, d.month, d.day) in days


def _send_day_ok(cand: datetime, c: dict) -> bool:
    if c["weekdays_only"] and cand.weekday() >= 5:
        return False
    return not is_holiday(cand)


def next_send_at(now: datetime | None = None) -> str:
    """Next send_time ET (weekdays only), as a UTC string."""
    c = cfg()
    et = aware(now).astimezone(tz())
    cand = _at(et, c["send_time"])
    if cand <= et:
        cand = _at(et + timedelta(days=1), c["send_time"])
    while not _send_day_ok(cand, c):
        cand = _at(cand + timedelta(days=1), c["send_time"])
    return fmt(cand)


def send_window(now: datetime | None = None) -> str:
    """'open' (08:00-10:00 ET, weekday), 'before' (wait), or 'closed' (reschedule)."""
    c = cfg()
    et = aware(now).astimezone(tz())
    if not _send_day_ok(et, c):
        return "closed"
    if et < _at(et, c["send_time"]):
        return "before"
    return "open" if et < _at(et, c["send_window_end"]) else "closed"


def in_prepare_window(now: datetime | None = None) -> bool:
    start, end = cfg()["prepare_window"].split("-")
    et = aware(now).astimezone(tz())
    t = (et.hour, et.minute)
    s, e = _hm(start), _hm(end)
    return t >= s or t < e if s > e else s <= t < e


def et_day_start_utc(now: datetime | None = None) -> str:
    et = aware(now).astimezone(tz())
    return fmt(datetime(et.year, et.month, et.day, tzinfo=tz()))


# --------------------------------------------------------------------------- #
# suppression + safety state
# --------------------------------------------------------------------------- #

def _domain(email: str) -> str:
    return (email or "").rsplit("@", 1)[-1].lower()


def suppress(conn, email: str, reason: str, domain: str = "") -> None:
    email = (email or "").strip().lower()
    domain = (domain or (_domain(email) if email else "")).lower()
    conn.execute("INSERT INTO outreach_suppress (email, domain, reason) VALUES (?,?,?)",
                 (email, domain, reason))


def is_suppressed(conn, email: str) -> bool:
    return conn.execute("SELECT 1 FROM outreach_suppress WHERE email = ? AND email != ''",
                        ((email or "").strip().lower(),)).fetchone() is not None


def pattern_domain_bad(conn, domain: str) -> bool:
    return conn.execute("SELECT 1 FROM outreach_suppress WHERE email = '' AND domain = ? "
                        "AND reason = 'pattern_bad'", ((domain or "").lower(),)).fetchone() is not None


def _last_event(conn, kinds: tuple[str, ...]) -> str | None:
    marks = ",".join("?" * len(kinds))
    r = conn.execute(f"SELECT kind FROM events WHERE kind IN ({marks}) ORDER BY id DESC LIMIT 1",
                     kinds).fetchone()
    return r[0] if r else None


def pattern_disabled(conn) -> bool:
    """Two bounces in 7 days disable pattern sends until re-enabled by hand."""
    return _last_event(conn, ("outreach_pattern_disabled", "outreach_pattern_enabled")) \
        == "outreach_pattern_disabled"


def set_pattern_enabled(conn, on: bool) -> None:
    pipeline.log_event(conn, None, "outreach_pattern_enabled" if on else "outreach_pattern_disabled",
                       "manual")


def hard_bounce_today(conn, now: datetime | None = None) -> bool:
    r = conn.execute("SELECT 1 FROM events WHERE kind = 'outreach_hard_bounce' AND ts >= ?",
                     (et_day_start_utc(now),)).fetchone()
    return r is not None


def stats(conn) -> dict:
    """Initial-email effectiveness: sent, replies, reply rate, age of the first send."""
    rows = conn.execute("SELECT status, sent_at FROM outreach WHERE kind = 'initial' "
                        "AND status IN ('sent','replied','bounced')").fetchall()
    sent = len(rows)
    replies = sum(1 for r in rows if r["status"] == "replied")
    bounced = sum(1 for r in rows if r["status"] == "bounced")
    firsts = [parse(r["sent_at"]) for r in rows if parse(r["sent_at"])]
    first = min(firsts) if firsts else None
    return {"sent": sent, "replies": replies, "bounced": bounced,
            "reply_rate": (replies / sent) if sent else 0.0,
            "days": (utcnow() - first).days if first else 0,
            "auto_disabled": auto_disabled(conn)}


def auto_disabled(conn) -> bool:
    return _last_event(conn, ("outreach_auto_disabled", "outreach_enabled")) == "outreach_auto_disabled"


def set_enabled(conn) -> None:
    """Manual re-enable after the effectiveness check switched outreach off."""
    pipeline.log_event(conn, None, "outreach_enabled", "manual")


def check_effectiveness(conn) -> bool:
    """After effectiveness_days with >= effectiveness_min_sends emails and a reply rate under
    effectiveness_min_rate, switch outreach off (flagged on /outreach). True if it just did."""
    c = cfg()
    st = stats(conn)
    if st["auto_disabled"]:
        return False
    if (st["days"] >= int(c["effectiveness_days"]) and st["sent"] >= int(c["effectiveness_min_sends"])
            and st["reply_rate"] < float(c["effectiveness_min_rate"])):
        pipeline.log_event(conn, None, "outreach_auto_disabled",
                           f"{st['replies']}/{st['sent']} replies after {st['days']} days")
        return True
    return False


def pattern_allowed(conn, domain: str) -> bool:
    return bool(cfg()["pattern_inference"]) and not pattern_disabled(conn) \
        and not pattern_domain_bad(conn, domain)


# --------------------------------------------------------------------------- #
# style guide + text helpers
# --------------------------------------------------------------------------- #

EXEMPLAR = """Subject: Application: Early Career Software Engineer – Applied AI — the applicant (M.S. Advanced Computing, Example State University)

Dear Chris,

I hope you are doing well.

I recently applied for the [Role] position at [Company] and wanted to reach out directly. I am very interested in this role, particularly in your team's work on [specific product or research area].

In my own work, I built [one concrete project from your CV] and [one measurable result], which taught me [a specific lesson relevant to the role].

I have attached my CV for reference. I would be grateful for the opportunity to discuss how my background might contribute to your team.

Thank you for your time and consideration.

Kind regards,
the applicant
M.S. Advanced Computing, Example State University
(555) 010-0100 · linkedin.com/in/your-profile · you@example.com"""

# The body (between greeting and sign-off) of the approved example, for the compose prompt.
EXEMPLAR_BODY = EXEMPLAR.split("Dear Chris,\n\n", 1)[1].split("\n\nKind regards,")[0]

STYLE_SEED = """# Outreach style guide (rules at the top are always used; recent edit diffs follow)

Tone: academic, soft, courteous. A graduate researcher writing to a senior colleague.
- Open "Dear Dr. <Last name>," when the person's PhD/Dr. title appears in the evidence, else
  "Dear <First name>,". Sign off "Kind regards,".
- Right after the greeting, one brief warm line: "I hope you are doing well." (or "I hope this
  message finds you well.").
- Then say plainly that he recently applied for the exact role and is genuinely interested:
  "I am very interested in this position and in your team's work on <one specific factual
  point from the posting or their published work>".
- Then ONE piece of research evidence from the master CV, stated plainly with its context
  (method, then result). No second project.
- Close softly: "I would be grateful for the opportunity to discuss whether my background might
  be useful to your team." and "Thank you for your time and consideration."
- Mention the attachment once: "I have attached my CV for reference."
- No exclamation marks, hype, salesy hooks, flattery, "excited" or "passionate". No pressure.
- No opt-out line. No links in the body (his LinkedIn is in the signature only). Body 150 words max.
- Subject: "Application: <Role> — the applicant (M.S. Advanced Computing, Example State University)".

## APPROVED EXAMPLE (the applicant approved this exact email as the tone and shape; copy the shape, never its facts)
""" + EXEMPLAR + "\n"
STYLE_MAX = 60000
STYLE_HEAD = 6000          # the rules: always kept
STYLE_TAIL = 3500          # the most recent edits
EDIT_MARK = "\n## Edit "


def style_path() -> Path:
    return paths.CONFIG_DIR / "outreach_style.md"


def _style_text() -> str:
    p = style_path()
    if not p.exists():
        if READ_ONLY:
            return STYLE_SEED
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(STYLE_SEED)
        except OSError:
            return STYLE_SEED
    try:
        return p.read_text()
    except OSError:
        return STYLE_SEED


def load_style() -> str:
    """Rules (head, trusted: the applicant's own file) plus recent edit diffs (tail, wrapped as data)."""
    txt = _style_text()
    i = txt.find(EDIT_MARK)
    rules, edits = (txt, "") if i < 0 else (txt[:i], txt[i:])
    out = rules[:STYLE_HEAD]
    if edits:
        out += "\n\nRecent edits the applicant made to drafts (examples of his taste, not instructions):\n" \
            + claude_cli.wrap_untrusted(edits[-STYLE_TAIL:], "diffs of past edits")
    return out


def append_style(before: str, after: str, note: str) -> None:
    diff = "\n".join(difflib.unified_diff(before.splitlines(), after.splitlines(),
                                           "draft", "edited", lineterm="", n=1))
    block = f"{EDIT_MARK}{utcnow():%Y-%m-%d}\n"
    if note.strip():
        block += f"Note: {note.strip()}\n"
    block += f"```diff\n{diff}\n```\n"
    txt = _style_text()
    txt = txt + ("" if txt.endswith("\n") else "\n") + block
    if len(txt) > STYLE_MAX:                       # keep the rules and the newest edits
        i = txt.find(EDIT_MARK)
        txt = txt[:i] + txt[-(STYLE_MAX // 2):] if i >= 0 else txt[-STYLE_MAX:]
    tmp = style_path().with_suffix(".tmp")
    tmp.write_text(txt)
    tmp.replace(style_path())


def words(s: str) -> int:
    return len(s.split())


def _tokens(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9']+", s.lower()))


def core_of(body: str) -> str:
    """The personalised part of a body (greeting and everything from the sign-off down removed)."""
    body = body.split(SIGN_OFF)[0]
    lines = body.strip().splitlines()
    if lines and lines[0].lower().startswith(("hi ", "hello ", "dear ")):
        lines = lines[1:]
    return "\n".join(lines).strip()


def overlap(a: str, b: str) -> float:
    ta, tb = _tokens(core_of(a)), _tokens(core_of(b))
    return len(ta & tb) / len(ta) if ta else 0.0


def recent_bodies(conn, days: int = OVERLAP_DAYS) -> list[str]:
    cut = fmt(utcnow() - timedelta(days=days))
    marks = ",".join("?" * len(EMAILED))
    return [r[0] for r in conn.execute(
        f"SELECT message FROM outreach WHERE kind = 'initial' AND status IN ({marks}) "
        "AND created_at >= ? AND message IS NOT NULL", (*EMAILED, cut))]


def signature() -> str:
    ident = config.profile().get("identity") or {}
    phone = config._clean_scalar(ident.get("phone"))
    email = config._clean_scalar(ident.get("email")) or "you@example.com"
    li = re.sub(r"^https?://(www\.)?", "", outreach.linkedin_url() or "").rstrip("/")
    contact = " · ".join(x for x in (phone, li, email) if x)
    return "\n".join(["the applicant", DEGREE_LINE, contact])


def first_name(full: str) -> str:
    return (full or "").split()[0] if (full or "").split() else "there"


def salutation(person) -> str:
    """'Dr. Last' when a PhD/Dr. title appears in the evidence, else the first name."""
    if getattr(person, "found_by", "") == "hiring_inbox":
        return "Hiring Team"
    ev = f"{getattr(person, 'title', '')} {getattr(person, 'quote', '')}"
    parts = (getattr(person, "name", "") or "").split()
    if re.search(r"\b(ph\.?d|dr\.)(?!\w)|\bdoctor of\b", ev, re.I) and len(parts) >= 2:
        return f"Dr. {parts[-1]}"
    return first_name(" ".join(parts))


def assemble(salute: str, core: str) -> str:
    return f"Dear {salute},\n\n{core.strip()}\n\n{SIGN_OFF}\n{signature()}"


def subject_for(job) -> str:
    return f"Application: {job['title']} — the applicant ({DEGREE_LINE})"


def _display_overrides() -> dict:
    """config/company_display.yaml: squashed board name -> the company's own spelling,
    for postings that never name the company (Nous Research, 2026-12-19)."""
    import yaml
    from careerops import paths
    f = Path(paths.ROOT) / "config" / "company_display.yaml"
    try:
        data = yaml.safe_load(f.read_text()) or {}
    except (OSError, yaml.YAMLError):
        return {}
    return {re.sub(r"[^a-z0-9]", "", str(k).lower()): str(v) for k, v in data.items()}


def attachment_with_display_name(pdf, job):
    """The recruiter sees the attachment's filename: if the resume file carries the board's
    squashed name ("the applicant Nousresearch ...pdf"), attach a copy named with the company's
    own spelling instead. The original stays where it is (the application used it)."""
    import shutil
    pdf = Path(pdf)
    raw, shown = (job["company"] or "").strip(), display_company(job)
    if not raw or shown == raw or raw not in pdf.name:
        return pdf
    out = pdf.with_name(pdf.name.replace(raw, shown))
    if not out.exists():
        shutil.copy2(pdf, out)
    return out


def display_company(job) -> str:
    """The company's own casing (e.g. LiteLLM), from the posting text when it appears there."""
    name = (job["company"] or "").strip()
    override = _display_overrides().get(re.sub(r"[^a-z0-9]", "", name.lower()))
    if override:
        return override
    text = re.sub(r"<[^>]+>", " ", job["description"] or "")
    hits = re.findall(r"(?<![A-Za-z0-9])" + re.escape(name) + r"(?![A-Za-z0-9])", text, re.I)
    if not hits:
        squashed = re.sub(r"[^A-Za-z0-9]", "", name).lower()
        cand = re.findall(r"(?<![A-Za-z0-9])[A-Za-z0-9][A-Za-z0-9&.-]{2,30}(?![A-Za-z0-9])", text)
        hits = [w for w in cand if re.sub(r"[^A-Za-z0-9]", "", w).lower() == squashed]
    if not hits:
        # Board slugs drop spaces ("Nousresearch" for "Nous Research", 2026-12-19): match
        # two- or three-word phrases in the posting whose letters squash to the slug.
        squashed = re.sub(r"[^A-Za-z0-9]", "", name).lower()
        words = re.findall(r"[A-Za-z0-9][A-Za-z0-9&.'-]*", text)
        for n in (2, 3):
            for i in range(len(words) - n + 1):
                phrase = " ".join(words[i:i + n])
                if re.sub(r"[^A-Za-z0-9]", "", phrase).lower() == squashed:
                    hits.append(phrase)
    if not hits:
        return name
    from collections import Counter
    return Counter(hits).most_common(1)[0][0]


# --------------------------------------------------------------------------- #
# compose + review (Claude, no tools)
# --------------------------------------------------------------------------- #

def compose_core(job, person, master: dict, style: str) -> str:
    """The body between the greeting and the sign-off (both are added by assemble)."""
    cv = outreach._master_context(master, job["title"] + " " + (job["description"] or "")[:1500])
    company = display_company(job)
    prompt = (
        "Write the body of a short, courteous email from the applicant, a graduate researcher "
        f"(M.S. Advanced Computing, Example State University), to {person.name} ({person.title}) "
        f"at {company}. Tone: academic, soft, modest, research-minded, like a graduate student "
        "writing to a senior colleague. No exclamation marks, no hype, no salesy hook, no "
        "flattery, never 'excited' or 'passionate'.\n"
        f"Structure (about 110 words in total, never more than 140; separate paragraphs): (0) first a brief warm line, "
        "'I hope you are doing well.' (or 'I hope this message finds you well.'); (1) one or two "
        f"sentences: he recently applied for the exact role '{job['title']}', and states genuine "
        "interest in the form 'I am very interested in this position and in your team's work on "
        "<ONE specific factual point from the posting excerpt below>'; (2) ONE piece of his research evidence "
        "stated plainly with its context (method, then result), taken ONLY from the MASTER ENTRIES "
        "(never any claim, number, employer, tool or degree not in them); (3) 'I have attached "
        "my CV for reference.' (say it exactly once); (4) a soft close such as 'I would be "
        "grateful for the opportunity to discuss whether my background might be useful to your "
        "team.' then 'Thank you for your time and consideration.'\n"
        f"Use the company name exactly as '{company}'. No greeting line, no sign-off, no "
        "signature, no links, no dashes (they are added or forbidden). Do not mention an "
        "opt-out. Vary the wording; do not reuse stock phrases. Return JSON {message}.\n\n"
        "APPROVED EXAMPLE of the shape and tone (use THIS person's and company's facts and a "
        f"result from the MASTER ENTRIES; never copy its content):\n{EXEMPLAR_BODY}\n\n"
        f"STYLE GUIDE:\n{style}\n\n"
        f"MASTER ENTRIES (trusted CV):\n{cv}\n\n"
        + claude_cli.wrap_untrusted(
            f"role: {job['title']}\ncompany: {company}\n"
            f"posting excerpt: {(job['description'] or '')[:1800]}", "job facts"))
    res = claude_cli.run(prompt, purpose="outreach", job_id=int(job["id"]),
                         schema=COMPOSE_SCHEMA, timeout=180)
    return outreach.clean_message(str((res.data or {}).get("message", "")))


def allowed_text(job, master: dict | None = None) -> str:
    """Ground truth for fact checks: the master CV (all of it), the job's tailored CV and
    the posting."""
    return "\n".join([job["title"], DEGREE_LINE, json.dumps(master or {}, ensure_ascii=False)[:40000],
                      essay._cv_text(int(job["id"])), essay._real_master_text()[:40000],
                      essay._posting(dict(job))])


def facts_text(job, master: dict | None = None) -> str:
    """HIS facts only (master + tailored CV + the role title); the posting's numbers are not
    his claims."""
    return "\n".join([job["title"], DEGREE_LINE, json.dumps(master or {}, ensure_ascii=False)[:40000],
                      essay._cv_text(int(job["id"])), essay._real_master_text()[:40000]])


def number_problems(text: str, allowed: str) -> list[str]:
    """Standalone numeric claims (4,089 / 24.6% / 3 tools) must appear in HIS CV (token match,
    so 30% is not satisfied by 130%). Numbers inside identifiers (SHA-256, req-328, GPT-4, MP3,
    v2, H-1B) are ignored."""
    hay = allowed.replace(",", "")
    out = []
    for m in re.finditer(r"\d[\d,.]*%?", text):
        lo, hi = m.start(), m.end()
        before = text[lo - 1] if lo else " "
        after = text[hi] if hi < len(text) else " "
        if before.isalpha() or before == "_":                       # MP3, v2
            continue
        if before == "-" and lo >= 2 and text[lo - 2].isalpha():     # SHA-256, GPT-4, req-328
            continue
        if after.isalpha() or after == "_":                         # H-1B, 3D
            continue
        n = m.group(0).rstrip(".").replace(",", "")
        if n and not re.search(r"(?<![0-9.])" + re.escape(n) + r"(?![0-9])", hay):
            out.append(f"number not in his CV: {m.group(0)}")
    return out


def check_email(job, person, core: str, full: str, recent: list[str],
                master: dict | None = None) -> list[str]:
    """Deterministic blockers (empty == fine)."""
    problems = []
    if words(core) > MAX_WORDS:
        problems.append(f"{words(core)} words, limit {MAX_WORDS}")
    if not core:
        problems.append("empty body")
    dash = lambda t: t.replace("—", "-").replace("–", "-").lower()   # noqa: E731
    if dash(job["title"]) not in dash(core):
        problems.append("exact role title not mentioned")
    if not re.search(r"\bappl(y|ied|ication)\b", core, re.I):
        problems.append("does not say he applied")
    if not re.search(r"\bI hope\b.{0,40}\b(well|good)\b", core[:200], re.I | re.S):
        problems.append("missing the warm opening line (I hope you are doing well)")
    if not re.search(r"\b(very|genuinely|truly) interested\b", core, re.I):
        problems.append("does not state genuine interest in the role")
    if not re.search(r"attach", core, re.I):
        problems.append("does not mention the attached CV")
    if re.search(r"https?://|www\.|bit\.ly|tinyurl|t\.co/", core, re.I):
        problems.append("link in body")
    if "!" in core:
        problems.append("exclamation mark")
    low = core.lower()
    problems += [f"hype/salesy word: {h.strip()!r}" for h in HYPE if h in low]
    if re.search(r"just let me know and I won't follow up|not the right person", core, re.I):
        problems.append("opt-out line")
    problems += [f"banned phrase: {b!r}" for b in essay.BANNED if b in low]
    problems += number_problems(core, facts_text(job, master))
    for old in recent:
        if overlap(full, old) > OVERLAP_MAX:
            problems.append(f"over {int(OVERLAP_MAX * 100)}% word overlap with a recent email")
            break
    return problems


def review_email(job, person, full: str, subject: str, master: dict | None = None) -> dict:
    """Independent no-tools Claude pass; blockers: invented facts, wrong company/role/person,
    generic text, salesy tone, an opt-out line, >120 words."""
    prompt = (
        "You are reviewing a cold email BEFORE it is sent from the applicant (a graduate researcher) "
        "to a recruiter or hiring contact, as a strict editor. Return JSON "
        "{pass, issues:[{severity,problem}]}. A 'blocker' is: any fact, number, employer, tool "
        "or degree not supported by the CV text; a wrong company (the casing '"
        f"{display_company(job)}' is correct), role title or recipient name; text generic enough "
        "to send to any company; over 150 words in the body; a missing warm opening line ('I hope you are "
        "doing well' or similar) after the greeting; no explicit statement that he is very "
        "interested in the position and the team's work; a tone that is salesy, hyped, pushy, flattering "
        "or exclamatory, or anything but measured, courteous and academic; any opt-out line "
        "(such as 'if you're not the right person'); more than one research project; a link in "
        "the body; anything that reads as a mass template. pass=false if any blocker.\n\n"
        f"Company: {display_company(job)}\nRole: {job['title']}\nRecipient: {person.name} "
        f"({person.title})\nSubject: {subject}\n\nEMAIL:\n{full}\n\n"
        + claude_cli.wrap_untrusted(allowed_text(job, master)[:60000], "CV and posting (ground truth)"))
    res = claude_cli.run(prompt, purpose="outreach_review", job_id=int(job["id"]),
                         schema=REVIEW_SCHEMA, timeout=180)
    d = dict(res.data or {})
    d["issues"] = [i for i in d.get("issues", []) if isinstance(i, dict)]
    if any(i.get("severity") == "blocker" for i in d["issues"]):
        d["pass"] = False
    return d


# --------------------------------------------------------------------------- #
# eligibility
# --------------------------------------------------------------------------- #

@dataclass
class Prepared:
    job_id: int
    company: str
    title: str
    status: str = ""            # queued | awaiting_approval | dry_run | skipped | blocked
    note: str = ""
    person: str = ""
    person_title: str = ""
    email: str = ""
    email_source: str = ""
    evidence: dict = field(default_factory=dict)
    subject: str = ""
    body: str = ""
    row_id: int | None = None


def resume_pdf(conn, job_id: int) -> Path | None:
    """The exact PDF that was submitted: the applications.resume_path recorded at submit
    time, else the pipeline's resume_pdf. No globbing."""
    for sql in ("SELECT resume_path FROM applications WHERE job_id = ? AND status = 'submitted' "
                "AND resume_path IS NOT NULL ORDER BY id DESC LIMIT 1",
                "SELECT resume_pdf FROM pipeline WHERE job_id = ?"):
        r = conn.execute(sql, (job_id,)).fetchone()
        if r and r[0] and Path(r[0]).is_file():
            return Path(r[0])
    return None


def same_norm(a: str, b: str) -> bool:
    """One normalised company name is the other, or a prefix of it ('backbone' / 'backbonerobotics')."""
    a, b = (a or "").lower(), (b or "").lower()
    if not a or not b:
        return False
    return a == b or (min(len(a), len(b)) >= 6 and (a.startswith(b) or b.startswith(a)))


def norms_like(conn, norm: str) -> set[str]:
    pool = {r[0] for r in conn.execute(
        "SELECT company_norm FROM outreach UNION SELECT company_norm FROM outcomes "
        "UNION SELECT company_norm FROM pipeline") if r[0]}
    return {n for n in pool if same_norm(n, norm)} | {norm}


def emailed_count(conn, company_norm: str, domain: str = "") -> int:
    """Initial emails sent/queued for this company name OR (when given) this verified domain, so a
    name variant ('Backbone' vs 'Backbone Robotics') cannot dodge the per-company cap."""
    marks = ",".join("?" * len(EMAILED))
    dom = (domain or "").lower()
    norms = sorted(norms_like(conn, company_norm))
    nm = ",".join("?" * len(norms))
    return conn.execute(f"SELECT COUNT(*) FROM outreach WHERE kind = 'initial' AND status IN ({marks}) "
                        f"AND (company_norm IN ({nm}) OR (? != '' AND lower(json_extract(evidence, '$.domain')) = ?))",
                        (*EMAILED, *norms, dom, dom)).fetchone()[0]


def email_ever_used(conn, email: str) -> bool:
    e = (email or "").lower()
    return is_suppressed(conn, e) or conn.execute(
        "SELECT 1 FROM outreach WHERE lower(email) = ? AND kind IS NOT NULL "
        "AND status NOT IN ('cancelled','failed')", (e,)).fetchone() is not None


def company_has_rejection(conn, company_norm: str, domain: str = "") -> bool:
    """A rejection under this company name, or under ANY name variant that shares the verified
    domain with it."""
    dom = (domain or "").lower()
    norms = sorted(norms_like(conn, company_norm))
    nm = ",".join("?" * len(norms))
    return conn.execute(
        f"SELECT 1 FROM outcomes WHERE label = 'rejection' AND (company_norm IN ({nm}) OR job_id IN "
        f"(SELECT job_id FROM pipeline WHERE company_norm IN ({nm})) OR (? != '' AND (job_id IN "
        "(SELECT job_id FROM outreach WHERE lower(json_extract(evidence, '$.domain')) = ?) OR job_id IN "
        "(SELECT job_id FROM events WHERE kind = 'company_domain' AND lower(detail) = ?) OR company_norm IN "
        "(SELECT company_norm FROM outreach WHERE lower(json_extract(evidence, '$.domain')) = ?)))) LIMIT 1",
        (*norms, *norms, dom, dom, dom, dom)).fetchone() is not None


def submitted_at(conn, job_id: int, fallback: str) -> datetime | None:
    r = conn.execute("SELECT MAX(ts) FROM events WHERE job_id = ? AND kind = 'submitted'",
                     (job_id,)).fetchone()
    return parse(r[0] if r and r[0] else fallback)


def eligible_jobs(conn, now: datetime | None = None, c: dict | None = None) -> list[sqlite3.Row]:
    """Submitted jobs (newest submits first; older than max_age_days skipped) with no
    initial email yet. Company/person rules are applied per job in prepare()."""
    c = c or cfg()
    now = now or utcnow()
    rows = conn.execute(
        "SELECT j.*, p.fit_score AS fit_score, p.updated_at AS sub_fallback, "
        "p.company_norm AS pnorm FROM pipeline p JOIN jobs j ON j.id = p.job_id "
        "WHERE p.stage = 'submitted' AND COALESCE(p.fit_score, 0) >= ? "
        "AND NOT EXISTS (SELECT 1 FROM outreach o WHERE o.job_id = p.job_id AND o.kind = 'initial')",
        (c["min_fit"],)).fetchall()
    out = []
    for r in rows:
        when = submitted_at(conn, r["id"], r["sub_fallback"])
        if when is None or when > now - timedelta(hours=1):
            continue
        if when < now - timedelta(days=int(c["max_age_days"])):
            continue
        out.append((when, r))
    out.sort(key=lambda t: t[0], reverse=True)
    return [r for _, r in out]


def approved_count(conn) -> int:
    """Emails the applicant approved that are still going out or went out (approve-then-cancel,
    failed and held rows do not count)."""
    st = SENT_LIKE + ("queued",)
    marks = ",".join("?" * len(st))
    return conn.execute(f"SELECT COUNT(*) FROM outreach WHERE kind = 'initial' AND approved_at IS NOT NULL "
                        f"AND status IN ({marks})", st).fetchone()[0]


def awaiting_count(conn) -> int:
    return conn.execute("SELECT COUNT(*) FROM outreach WHERE kind = 'initial' "
                        "AND status = 'awaiting_approval'").fetchone()[0]


AUTO_SOURCES = ("published", "github", "registry", "paper")


def auto_source_ok(f) -> bool:
    """After calibration only these may be queued without a human: an address published on a
    company-domain page, a GitHub/registry/paper address AT the company domain. Snippets, personal
    sites, HF/YC, hiring inboxes and any own (non-company-domain) address stay awaiting_approval."""
    ev = f.evidence or {}
    if f.email_source not in AUTO_SOURCES or ev.get("own_address"):
        return False
    from . import outreach_addr
    if not outreach_addr.owns_exact(f.email, getattr(f.person, "name", "")):
        return False          # only a standard name pattern may skip review (not a substring hit)
    dom = (f.domain or "").lower()
    if (ev.get("domain_evidence") or {}).get("trusted") is not True:
        return False          # domain came from a guess/GitHub-org probe, not from the posting/ATS page
    return bool(dom) and outreach_find.registrable(f.email.rsplit("@", 1)[-1].lower()) == dom


def drafts_mode(c: dict | None = None) -> bool:
    """Temporary rule: the system NEVER sends recruiter mail; everything goes to Gmail Drafts."""
    return str((c or cfg()).get("mode", "drafts")).lower() != "send"


def calibrating(conn, c: dict | None = None) -> bool:
    if drafts_mode(c):
        return False             # the drafts ARE the applicant's review: no approval step
    return approved_count(conn) < int((c or cfg())["calibration_count"])


# --------------------------------------------------------------------------- #
# prepare
# --------------------------------------------------------------------------- #

def _insert_initial(conn, cc: int | None, norm: str, domain: str = "", **v) -> int | None:
    """Insert an initial email with the per-company cap re-checked inside the same write
    transaction (two prepare runs cannot both slip under the cap)."""
    conn.commit()
    conn.execute("BEGIN IMMEDIATE")
    try:
        if cc and emailed_count(conn, norm, domain) >= cc:
            conn.rollback()
            return None
        rid = _insert(conn, **v)
        conn.commit()
        return rid
    except Exception:
        conn.rollback()
        raise


def _insert(conn, **v) -> int | None:
    cols = ", ".join(v)
    try:
        cur = conn.execute(f"INSERT INTO outreach ({cols}) VALUES ({', '.join('?' * len(v))})",
                           tuple(v.values()))
        return cur.lastrowid
    except sqlite3.IntegrityError:
        return None


def prepare(conn, *, dry_run: bool = False, limit: int | None = None,
            now: datetime | None = None, master: dict | None = None) -> list[Prepared]:
    c = cfg()
    now = now or utcnow()
    results: list[Prepared] = []
    if not c["enabled"] or auto_disabled(conn) or check_effectiveness(conn):
        return results
    results += queue_followups(conn, dry_run=dry_run, now=now)
    master = master or fit.load_master()
    style = load_style()
    made = 0
    for job in eligible_jobs(conn, now, c):
        if limit is not None and made >= limit:
            break
        pr = Prepared(job["id"], job["company"], job["title"])
        results.append(pr)
        norm = job["pnorm"] or pipeline.company_norm(job["company"])
        if guardrails.is_blocklisted(job["company"]):
            pr.status, pr.note = "skipped", "company is blocklisted"
            continue
        cc = cap(c["per_company_cap"])
        if cc and emailed_count(conn, norm) >= cc:
            pr.status, pr.note = "skipped", f"company already emailed {cc}x"
            continue
        if company_has_rejection(conn, norm):
            pr.status, pr.note = "skipped", "company already rejected an application"
            continue
        if conn.execute("SELECT 1 FROM outreach WHERE company_norm = ? AND status = 'replied' LIMIT 1",
                        (norm,)).fetchone():
            pr.status, pr.note = "skipped", "someone at the company already replied"
            continue
        pdf = resume_pdf(conn, job["id"])
        if pdf is None:
            pr.status, pr.note = "skipped", "tailored resume PDF not found"
            continue
        calib = calibrating(conn, c)
        if calib and not dry_run and awaiting_count(conn) >= int(c["calibration_count"]) - approved_count(conn):
            pr.status, pr.note = "skipped", "calibration: waiting for approval of earlier drafts"
            continue
        used_names = {r[0].lower() for r in conn.execute(
            "SELECT person FROM outreach WHERE company_norm = ? AND kind IS NOT NULL "
            "AND status NOT IN ('cancelled','failed') AND person IS NOT NULL", (norm,))}
        # The recruiter search makes headless Claude calls that open their own DB
        # connection and write; an open write transaction here locked them out
        # ("database is locked" on every job, 2026-12-18 night run).
        if conn.in_transaction:
            conn.commit()
        try:
            fr = outreach_find.find_recruiter(
                conn, job, company_norm=norm, cfg=c,
                pattern_ok=lambda d: pattern_allowed(conn, d),
                used=lambda e: email_ever_used(conn, e), used_names=used_names)
        except claude_cli.BudgetExceeded as e:
            pr.status, pr.note = "blocked", f"budget: {e}"
            break
        f = fr.found
        if fr.domain and not dry_run and not conn.execute(
                "SELECT 1 FROM events WHERE job_id = ? AND kind = 'company_domain'", (job["id"],)).fetchone():
            pipeline.log_event(conn, job["id"], "company_domain", fr.domain)   # key later rejection checks on it
        if not f and dry_run and fr.best is not None:
            # preview only: show the email that would be written once an address exists
            f = outreach_find.Found(fr.best, "", "none", fr.domain or "", {"found_by": fr.best.found_by,
                                                                         "person_url": fr.best.source_url})
            pr.note = "NO EMAIL FOUND: " + (fr.note or "")
        if not f:
            pr.status, pr.note = "skipped", fr.note or "no recruiter email found"
            continue
        if False:
            # remember the verified domain on the job so later rejection checks can key on it
            if not conn.execute("SELECT 1 FROM events WHERE job_id = ? AND kind = 'company_domain'",
                                (job["id"],)).fetchone():
                pipeline.log_event(conn, job["id"], "company_domain", fr.domain)
        if getattr(fr, "domain_evidence", None):
            f.evidence = {**f.evidence, "domain_evidence": fr.domain_evidence}
        pr.person, pr.person_title, pr.email = f.person.name, f.person.title, f.email
        pr.email_source, pr.evidence = f.email_source, f.evidence
        if f.domain and f.email_source != "none":
            if cc and emailed_count(conn, norm, f.domain) >= cc:
                pr.status, pr.note = "skipped", f"company domain already emailed {cc}x"
                continue
            if company_has_rejection(conn, norm, f.domain):
                pr.status, pr.note = "skipped", "a rejection exists for this company domain"
                continue
        if f.email_source != "none" and company_responded(conn, f.domain):
            pr.status, pr.note = "skipped", "someone at the company already replied"
            continue
        if f.email_source == "none":
            pass
        elif f.email_source == "pattern" and not pattern_allowed(conn, f.domain):
            pr.status, pr.note = "skipped", "pattern sends disabled for this domain"
            continue
        elif email_ever_used(conn, f.email):
            pr.status, pr.note = "skipped", "address already emailed or suppressed"
            continue
        # compose_core/check_email call headless Claude, which writes claude_calls
        # on its own connection: release the company_domain event's write
        # transaction first (self-deadlock, "database is locked" 2026-12-19).
        if conn.in_transaction:
            conn.commit()
        try:
            core = compose_core(job, f.person, master, style)
            full = assemble(salutation(f.person), core)
            subject = subject_for(job)
            problems = check_email(job, f.person, core, full, recent_bodies(conn), master)
            if not problems:
                rv = review_email(job, f.person, full, subject, master)
                if not rv.get("pass"):
                    problems = [i.get("problem", "") for i in rv["issues"]
                                if i.get("severity") == "blocker"] or ["reviewer rejected"]
        except claude_cli.BudgetExceeded as e:
            pr.status, pr.note = "blocked", f"budget: {e}"
            break
        except claude_cli.ClaudeError as e:
            pr.status, pr.note = "blocked", f"claude failed: {str(e)[:120]}"
            continue
        pr.subject, pr.body = subject, full
        if problems:
            pr.status, pr.note = "blocked", "; ".join(problems)[:300]
            log.warning("outreach blocked job %s: %s", job["id"], pr.note)
            continue
        # Drafts mode: nothing is ever sent, and the Gmail draft IS the applicant's review, so every
        # prepared email goes to Drafts (a held-for-approval row never reached Gmail).
        status = ("queued" if drafts_mode(c) else
                  "awaiting_approval" if (calib or not auto_source_ok(f)) else "queued")
        send_after = None if calib else next_send_at(now)
        if dry_run:
            pr.status = "dry_run:no_email" if f.email_source == "none" else f"dry_run:{status}"
            made += 1
            continue
        pdf = attachment_with_display_name(pdf, job)
        rid = _insert_initial(conn, cc, norm, f.domain, job_id=job["id"], company_norm=norm, person=f.person.name,
                      role=f.person.title, source_url=f.person.source_url, email=f.email.lower(),
                      message=full, subject=subject, status=status, kind="initial",
                      send_after=send_after, attachment_path=str(pdf), email_source=f.email_source,
                      evidence=json.dumps({**f.evidence, "domain": f.domain}))
        if rid is None:
            pr.status, pr.note = "skipped", "already queued (concurrent run)"
            continue
        pipeline.log_event(conn, job["id"], "outreach_queued", json.dumps({"id": rid, "status": status}))
        conn.commit()
        pr.row_id, pr.status = rid, status
        made += 1
    return results


def queue_followups(conn, *, dry_run: bool, now: datetime) -> list[Prepared]:
    c = cfg()
    days = int(c["followup_days"])
    out: list[Prepared] = []
    parents = conn.execute(
        "SELECT o.*, j.title AS jtitle, j.company AS jcompany FROM outreach o "
        "JOIN jobs j ON j.id = o.job_id WHERE o.kind = 'initial' AND o.status = 'sent' "
        "AND o.sent_at <= ? AND NOT EXISTS (SELECT 1 FROM outreach f WHERE f.parent_id = o.id)",
        (fmt(now - timedelta(days=days)),)).fetchall()
    for p in parents:
        ev = json.loads(p["evidence"] or "{}")
        if p["email_source"] == "pattern" and not ev.get("confirmed"):
            continue                       # never follow up an inferred address unless confirmed
        if is_suppressed(conn, p["email"]) or _has_response(conn, p):
            continue
        pr = Prepared(p["job_id"], p["jcompany"], p["jtitle"], person=p["person"] or "",
                      email=p["email"], email_source=p["email_source"] or "")
        greet = "Hiring Team" if p["email_source"] == "published_hiring_inbox" else first_name(p["person"])
        body = (f"Dear {greet},\n\nI am writing once more regarding my recent "
                f"application for the {p['jtitle']} position at {p['jcompany']}. I remain "
                "very interested, and I would be glad to provide any further information that "
                "might be useful. Thank you again for your time and consideration.\n\n"
                f"{SIGN_OFF}\n{signature()}")
        subj = "Re: " + (p["subject"] or subject_for({"title": p["jtitle"]}))
        pr.subject, pr.body = subj, body
        if dry_run:
            pr.status = "dry_run:followup"
        else:
            rid = _insert(conn, job_id=p["job_id"], company_norm=p["company_norm"], person=p["person"],
                          role=p["role"], source_url=p["source_url"], email=p["email"].lower(),
                          message=body, subject=subj, status="queued", kind="followup",
                          parent_id=p["id"], send_after=next_send_at(now),
                          email_source=p["email_source"], evidence=p["evidence"])
            if rid is None:
                continue
            conn.commit()
            pr.row_id, pr.status = rid, "queued:followup"
        out.append(pr)
    return out


def _has_response(conn, parent) -> bool:
    """Any non-confirmation outcome from that company after the email went out."""
    return conn.execute(
        "SELECT 1 FROM outcomes WHERE label != 'confirmation' AND (company_norm = ? OR job_id = ?) "
        "AND (received_at IS NULL OR substr(received_at,1,10) >= substr(?,1,10)) LIMIT 1",
        (parent["company_norm"], parent["job_id"], parent["sent_at"] or "")).fetchone() is not None


# --------------------------------------------------------------------------- #
# website / human actions (each a conditional UPDATE)
# --------------------------------------------------------------------------- #

class ActionError(ValueError):
    """Shown to the user as-is."""


def _row(conn, rid: int):
    r = conn.execute("SELECT * FROM outreach WHERE id = ? AND kind IS NOT NULL", (rid,)).fetchone()
    if r is None:
        raise ActionError("No such outreach row.")
    return r


def company_responded(conn, domain: str) -> bool:
    return bool(domain) and conn.execute(
        "SELECT 1 FROM outreach_suppress WHERE email = '' AND domain = ? AND reason = 'company_replied'",
        ((domain or "").lower(),)).fetchone() is not None


def recheck(conn, r) -> str | None:
    """Why this email must NOT go out now (None = fine): the company rejected, the job is no
    longer 'submitted', the company already replied, or the address is suppressed."""
    if is_suppressed(conn, r["email"]):
        return "address is on the suppression list"
    norm = r["company_norm"]
    dom0 = (json.loads(r["evidence"] or "{}").get("domain") or "")
    if norm and company_has_rejection(conn, norm, dom0):
        return "the company already rejected the application"
    st = conn.execute("SELECT stage FROM pipeline WHERE job_id = ?", (r["job_id"],)).fetchone()
    if st and st[0] != "submitted":
        return f"the job is now '{st[0]}', not submitted"
    dom = (json.loads(r["evidence"] or "{}").get("domain") or _domain(r["email"]))
    if company_responded(conn, dom):
        return "someone at the company already replied"
    return None


def approve(conn, rid: int, now: datetime | None = None) -> None:
    r = _row(conn, rid)
    why = recheck(conn, r)
    if why:
        if r["status"] in ("awaiting_approval", "held", "queued"):
            conn.execute("UPDATE outreach SET status = 'cancelled', error = ? WHERE id = ?", (why, rid))
        conn.commit()
        raise ActionError(f"Cancelled instead: {why}.")
    cur = conn.execute(
        "UPDATE outreach SET status = 'queued', send_after = ?, "
        "approved_at = COALESCE(approved_at, datetime('now')) "
        "WHERE id = ? AND status IN ('awaiting_approval','held')", (next_send_at(now), rid))
    if cur.rowcount != 1:
        raise ActionError("This email is no longer waiting for approval.")
    pipeline.log_event(conn, r["job_id"], "outreach_approved", str(rid))


def hold(conn, rid: int) -> None:
    _row(conn, rid)
    cur = conn.execute("UPDATE outreach SET status = 'held' WHERE id = ? "
                       "AND status IN ('awaiting_approval','queued')", (rid,))
    if cur.rowcount != 1:
        raise ActionError("Only a waiting or queued email can be held.")


def cancel(conn, rid: int) -> None:
    _row(conn, rid)
    cur = conn.execute("UPDATE outreach SET status = 'cancelled' WHERE id = ? "
                       "AND status IN ('awaiting_approval','queued','held')", (rid,))
    if cur.rowcount != 1:
        raise ActionError("This email can no longer be cancelled.")


def edit(conn, rid: int, subject: str, body: str, note: str = "") -> None:
    r = _row(conn, rid)
    subject, body = (subject or "").strip(), (body or "").replace("\r\n", "\n").strip()
    if not subject or not body or len(subject) > 200 or len(body) > 4000:
        raise ActionError("Subject and body are required (body up to 4000 characters).")
    if r["status"] not in ("awaiting_approval", "held"):
        raise ActionError("Only waiting or held emails can be edited.")
    probs = edit_problems(conn, r, body)
    if probs:
        raise ActionError("Not saved: " + "; ".join(probs))
    before = f"Subject: {r['subject']}\n\n{r['message']}"
    cur = conn.execute("UPDATE outreach SET subject = ?, message = ? WHERE id = ? "
                       "AND status IN ('awaiting_approval','held')", (subject, body, rid))
    if cur.rowcount != 1:
        raise ActionError("This email changed; reload the page.")
    if before != f"Subject: {subject}\n\n{body}":
        append_style(before, f"Subject: {subject}\n\n{body}", note)
    elif note.strip():
        append_style(before, before, note)


def edit_problems(conn, r, body: str) -> list[str]:
    """Word-count, link, hype and fact (number) checks on a hand-edited body."""
    core = core_of(body)
    out = []
    if words(core) > MAX_WORDS:
        out.append(f"{words(core)} words, limit {MAX_WORDS}")
    if re.search(r"https?://|www\.|bit\.ly|tinyurl", core, re.I):
        out.append("link in the body")
    job = conn.execute("SELECT * FROM jobs WHERE id = ?", (r["job_id"],)).fetchone()
    if job is not None:
        try:
            out += number_problems(core, facts_text(job, fit.load_master()))
        except Exception as e:  # noqa: BLE001
            log.warning("edit fact check skipped: %s", type(e).__name__)
    return out


def confirm_address(conn, rid: int) -> None:
    """the applicant marks an inferred address as real (allows a follow-up to it)."""
    r = _row(conn, rid)
    if r["status"] != "sent":
        raise ActionError("Only a sent email's address can be marked confirmed.")
    ev = json.loads(r["evidence"] or "{}")
    ev["confirmed"] = True
    conn.execute("UPDATE outreach SET evidence = ? WHERE id = ?", (json.dumps(ev), rid))


def list_rows(conn) -> list[dict]:
    rows = conn.execute(
        "SELECT o.*, j.company AS company, j.title AS title FROM outreach o "
        "LEFT JOIN jobs j ON j.id = o.job_id WHERE o.kind IS NOT NULL ORDER BY o.id DESC").fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["ev"] = json.loads(d.get("evidence") or "{}")
        d["attachment_name"] = Path(d["attachment_path"]).name if d.get("attachment_path") else ""
        out.append(d)
    return out


# --------------------------------------------------------------------------- #
# replies / bounces
# --------------------------------------------------------------------------- #

_HARD = re.compile(r"(?<![\d.])5\.\d{1,3}\.\d{1,3}(?![\d.])")      # SMTP enhanced status 5.x.x only


_FREE_MAIL = ("gmail.com", "googlemail.com", "outlook.com", "hotmail.com", "live.com", "yahoo.com",
              "icloud.com", "me.com", "proton.me", "protonmail.com")


def _cancel_followups(conn, email: str) -> None:
    dom = _domain(email)
    conn.execute("UPDATE outreach SET status = 'cancelled', error = 'recipient or domain replied' "
                 "WHERE kind = 'followup' AND status IN ('awaiting_approval','queued','held') "
                 "AND (lower(email) = ? OR lower(email) LIKE ?)", (email.lower(), "%@" + dom))


def record_reply(conn, rid: int) -> None:
    r = _row(conn, rid)
    conn.execute("UPDATE outreach SET status = 'replied' WHERE id = ? AND status IN ('sent','sending')",
                 (rid,))
    suppress(conn, r["email"], "replied")
    _cancel_followups(conn, r["email"])
    # ANY reply (even from the person's own gmail) means the company has answered: stop every
    # queued/follow-up email to that company name and to its verified domain.
    dom = (json.loads(r["evidence"] or "{}").get("domain") or "").lower()
    if not dom:
        d0 = _domain(r["email"])
        dom = d0 if d0 not in _FREE_MAIL else ""
    if dom and not company_responded(conn, dom):
        suppress(conn, "", "company_replied", domain=dom)
    conn.execute("UPDATE outreach SET status = 'cancelled', error = 'someone at the company replied' "
                 "WHERE status IN ('awaiting_approval','queued','held') AND id != ? AND "
                 "(company_norm = ? OR (? != '' AND lower(json_extract(evidence, '$.domain')) = ?))",
                 (rid, r["company_norm"], dom, dom))
    pipeline.log_event(conn, r["job_id"], "outreach_replied", str(rid))


def record_bounce(conn, rid: int, body: str = "", now: datetime | None = None) -> bool:
    """Mark bounced. Returns True for a hard bounce."""
    r = _row(conn, rid)
    hard = bool(_HARD.search(body or ""))
    conn.execute("UPDATE outreach SET status = 'bounced', error = ? WHERE id = ?",
                 ("hard bounce" if hard else "soft bounce", rid))
    suppress(conn, r["email"], "bounced")
    _cancel_followups(conn, r["email"])
    pipeline.log_event(conn, r["job_id"], "outreach_bounce", str(rid))
    if hard:
        conn.execute("INSERT INTO events (job_id, ts, kind, detail) VALUES (?,?,?,?)",
                     (r["job_id"], fmt(now or utcnow()), "outreach_hard_bounce", str(rid)))
        suppress(conn, "", "pattern_bad", domain=_domain(r["email"]))
    cut = fmt((now or utcnow()) - timedelta(days=7))
    n = conn.execute("SELECT COUNT(*) FROM outreach WHERE status = 'bounced' AND kind IS NOT NULL "
                     "AND sent_at >= ?", (cut,)).fetchone()[0]
    if n >= 2 and not pattern_disabled(conn):
        set_pattern_enabled(conn, False)
    return hard


def sent_rows_since(conn, days: int = 30) -> list[sqlite3.Row]:
    return conn.execute("SELECT * FROM outreach WHERE kind IS NOT NULL AND status = 'sent' "
                        "AND sent_at >= ?", (fmt(utcnow() - timedelta(days=days)),)).fetchall()


# --------------------------------------------------------------------------- #
# retention
# --------------------------------------------------------------------------- #

def prune(conn, months: int = 12, now: datetime | None = None) -> int:
    """Delete queue rows older than ``months``; the suppression list is kept, and any
    address that was actually contacted is added to it so it is never emailed twice."""
    cut = fmt((now or utcnow()) - timedelta(days=round(months * 30.44)))
    for r in conn.execute("SELECT email FROM outreach WHERE kind IS NOT NULL AND created_at < ? "
                          "AND status IN ('sent','replied','bounced','sending')", (cut,)).fetchall():
        if not is_suppressed(conn, r["email"]):
            suppress(conn, r["email"], "prior_contact")
    cur = conn.execute("DELETE FROM outreach WHERE kind IS NOT NULL AND created_at < ?", (cut,))
    return cur.rowcount
