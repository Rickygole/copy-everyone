"""Outreach for top-fit jobs: find 1-3 people from PUBLIC sources, write a short
specific message, and either save a Gmail DRAFT (public email found) or keep the
text for the website (LinkedIn copy/paste).

Hard rules (see docs/V2_CONTRACT.md):
  * Never sends anything. There is no SMTP path in this module; the only mail
    operation is an IMAP APPEND of a draft into the Drafts mailbox. Sending
    recruiter emails is outreach_send.py's job (queue rows, kind != NULL).
  * Never fetches linkedin.com and never logs in anywhere. LinkedIn is used only
    through a search API's result title/snippet/url.
  * An email is recorded only if it appears verbatim in public page text right
    next to that person's name. Emails are never guessed or derived.
  * Every fetched page / snippet reaches Claude only inside wrap_untrusted, and
    Claude is called with no tools.
"""
from __future__ import annotations

import contextlib
import html as _html
import imaplib
import ipaddress
import socket
import json
import logging
import re
import time
from dataclasses import dataclass, field
from email.message import EmailMessage
from urllib import robotparser
from urllib.parse import urljoin, urlparse

import httpx

from . import claude_cli, config, fit, pipeline, verify_email
from .sources import websearch
from .sources.base import BROWSER_UA, post_json

log = logging.getLogger("careerops.outreach")

DRAFTS_BOX = "[Gmail]/Drafts"
MAX_FETCHES_PER_JOB = 10
MAX_PEOPLE = 3
MAX_WORDS = 120
FETCH_TIMEOUT = 10.0
AUTO_MIN_FIT = 85
AUTO_STAGES = ("submitted",)
SCHOOL = "Example State University"

SCHEMA = {
    "type": "object",
    "required": ["person", "role", "why_them", "message", "subject"],
    "properties": {k: {"type": "string"} for k in
                   ("person", "role", "why_them", "message", "subject")},
}

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
_ROLE_WORDS = re.compile(
    r"\b(engineer|scientist|researcher|research|manager|director|head|lead|cto|ceo|"
    r"founder|co-founder|principal|staff|professor|architect|officer|recruiter|talent|"
    r"acquisition|sourcer|partner)\b", re.I)
_NAME_LINE = re.compile(r"^[A-Z][a-zA-Z'.-]+(?: [A-Z][a-zA-Z'.-]+){1,2}$")
_SKIP_HOSTS = ("linkedin.com", "greenhouse.io", "lever.co", "ashbyhq.com",
               "indeed.com", "glassdoor.com", "google.com", "facebook.com",
               "twitter.com", "x.com", "instagram.com")
_EMAIL_NAME_WINDOW = 120


@dataclass
class Candidate:
    person: str
    role: str = ""
    source_url: str = ""
    email: str = ""
    evidence: str = ""          # snippet / page excerpt (untrusted)


@dataclass
class Result:
    job_id: int
    created: list[int] = field(default_factory=list)
    note: str = ""


# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #

def daily_cap() -> int:
    """Cap for the legacy draft-only flow (the send queue has its own rules in
    outreach_queue.py). A null/0 outreach.daily_cap means "unlimited" there, 5 here."""
    try:
        n = int((config.search().get("outreach") or {}).get("daily_cap") or 0)
    except (TypeError, ValueError):
        n = 0
    return n if n > 0 else 5


def sent_today(conn) -> int:
    """Legacy drafts created today (America/New_York day, not UTC)."""
    from zoneinfo import ZoneInfo
    from datetime import datetime, timezone
    et = datetime.now(ZoneInfo("America/New_York"))
    start = datetime(et.year, et.month, et.day, tzinfo=ZoneInfo("America/New_York"))
    return conn.execute(
        "SELECT COUNT(*) FROM outreach WHERE kind IS NULL AND created_at >= ?",
        (start.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),)).fetchone()[0]


def linkedin_url() -> str:
    links = config.profile().get("links") or {}
    url = config._clean_scalar(links.get("linkedin"))
    if url:
        return url
    try:
        return str((fit.load_master().get("links") or {}).get("linkedin") or "")
    except Exception:  # noqa: BLE001
        return ""


# --------------------------------------------------------------------------- #
# public search (title / snippet / url only)
# --------------------------------------------------------------------------- #

def _search(query: str, num: int = 8) -> list[dict]:
    """Search-API results as [{title, snippet, link}]. Empty without SEARCH_API_KEY."""
    prov = websearch.get_provider()
    if not isinstance(prov, websearch.HttpSearchProvider):
        return []
    try:
        data = post_json(prov.endpoint, {"q": query, "num": num},
                         headers={"X-API-KEY": prov.api_key, "User-Agent": BROWSER_UA})
    except Exception as e:  # noqa: BLE001
        log.warning("outreach search failed: %s", type(e).__name__)
        return []
    items = (data or {}).get(prov.result_path) if isinstance(data, dict) else None
    out = []
    for it in items or []:
        if isinstance(it, dict) and str(it.get(prov.link_key, "")).startswith("http"):
            out.append({"title": str(it.get("title") or ""),
                        "snippet": str(it.get("snippet") or ""),
                        "link": it[prov.link_key]})
    return out


def parse_search_person(item: dict, company: str) -> Candidate | None:
    """'Jane Doe - Research Scientist - Acme | LinkedIn' -> Candidate."""
    host = (urlparse(item["link"]).hostname or "").lower()
    if not (host == "linkedin.com" or host.endswith(".linkedin.com")) \
            or "/in/" not in item["link"]:
        return None
    title = re.sub(r"\s*[|]\s*LinkedIn\s*$", "", item["title"])
    parts = [p.strip() for p in re.split(r"\s[-–—]\s", title) if p.strip()]
    if not parts or not _NAME_LINE.match(parts[0]):
        return None
    role = parts[1] if len(parts) > 1 else ""
    return Candidate(person=parts[0], role=role, source_url=item["link"],
                     evidence=f"{item['title']}\n{item['snippet']}")


# --------------------------------------------------------------------------- #
# polite public fetch (never linkedin, robots.txt, 10s, capped per job)
# --------------------------------------------------------------------------- #

def _blocked_host(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host == "linkedin.com" or host.endswith(".linkedin.com") or not host


def _unsafe_host(host: str) -> bool:
    """SSRF guard: True if ``host`` is an IP literal or resolves to a private, loopback,
    link-local, reserved or multicast address. Unresolvable hosts pass (the fetch fails)."""
    host = (host or "").strip("[]").lower()
    if not host or host == "localhost" or host.endswith((".local", ".internal", ".localhost")):
        return True
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError:
        return False
    for info in infos:
        try:
            ip = ipaddress.ip_address(info[4][0].split("%")[0])
        except ValueError:
            return True
        if not ip.is_global:
            return True
    return False


MAX_REDIRECTS = 5
MAX_BODY = 4 * 1024 * 1024


@dataclass
class Resp:
    status_code: int
    headers: dict
    content: bytes
    url: str

    @property
    def text(self) -> str:
        return self.content.decode(self.headers.get("_charset") or "utf-8", "replace")


def _embedded_v4_unsafe(ip) -> bool:
    """NAT64 (64:ff9b::/96) and IPv4-compatible (::a.b.c.d) addresses can reach private IPv4 space."""
    if ip.version != 6:
        return False
    if ip in ipaddress.ip_network("64:ff9b::/96") or ip in ipaddress.ip_network("64:ff9b:1::/48"):
        return True
    return int(ip) >> 32 == 0            # ::a.b.c.d and ::


def _resolve_global(host: str) -> list[str] | None:
    """Resolve ``host`` once; None unless EVERY address is public (private, loopback, link-local,
    metadata and reserved ranges are refused)."""
    host = (host or "").strip("[]").lower()
    if not host or host == "localhost" or host.endswith((".local", ".internal", ".localhost")):
        return None
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError:
        return None
    out = []
    for info in infos:
        try:
            ip = ipaddress.ip_address(info[4][0].split("%")[0])
        except ValueError:
            return None
        if not ip.is_global or _embedded_v4_unsafe(ip):
            return None
        out.append(str(ip))
    return out or None


@contextlib.contextmanager
def _stream(method: str, url: str, **kw):
    """httpx streaming request (a Client is needed to pass the SNI extension)."""
    with httpx.Client() as c:
        with c.stream(method, url, **kw) as r:
            yield r


TOTAL_DEADLINE = 5.0        # wall-clock seconds for the whole fetch, redirects included


def safe_get(url: str, *, hop_ok=None, max_bytes: int = MAX_BODY, timeout: float | None = None,
             headers: dict | None = None, deadline: float = TOTAL_DEADLINE) -> Resp | None:
    """GET with redirects walked MANUALLY (max 5): every hop is checked for linkedin, an
    unsafe/private address (resolved once and the connection is made to that exact IP, so a DNS
    rebind cannot swap it) and, if given, ``hop_ok(url)`` (robots). The body is streamed and
    the fetch is abandoned beyond ``max_bytes``."""
    hdrs = {"User-Agent": BROWSER_UA, "Accept-Encoding": "identity", **(headers or {})}
    end = time.monotonic() + deadline
    for _hop in range(MAX_REDIRECTS + 1):
        u = urlparse(url)
        if u.scheme not in ("http", "https") or _blocked_host(url) or u.username or u.password:
            return None
        if _hop and hop_ok is not None and not hop_ok(url):
            return None
        ips = _resolve_global(u.hostname or "")
        if not ips:
            return None
        ip = ips[0]
        netloc_ip = f"[{ip}]" if ":" in ip else ip
        host_hdr = f"[{u.hostname}]" if ":" in (u.hostname or "") else (u.hostname or "")
        if u.port:
            netloc_ip += f":{u.port}"
            host_hdr += f":{u.port}"
        target = u._replace(netloc=netloc_ip).geturl()
        try:
            with _stream("GET", target, headers={**hdrs, "Host": host_hdr}, timeout=timeout or FETCH_TIMEOUT,
                              follow_redirects=False,
                              extensions={"sni_hostname": u.hostname}) as r:
                if r.status_code in (301, 302, 303, 307, 308) and r.headers.get("location"):
                    url = urljoin(url, r.headers["location"])
                    continue
                if str(r.headers.get("content-encoding", "identity")).lower() not in ("", "identity"):
                    return None             # compressed bodies are refused (no decompression bombs)
                body = bytearray()
                for chunk in getattr(r, "iter_raw", r.iter_bytes)():
                    body += chunk
                    if len(body) > max_bytes or time.monotonic() > end:
                        return None         # size cap and TOTAL wall-clock deadline (slow drip)
                return Resp(r.status_code, {k.lower(): v for k, v in r.headers.items()}, bytes(body), url)
        except Exception as e:  # noqa: BLE001
            log.warning("fetch failed (%s): %s", u.hostname, type(e).__name__)
            return None
    return None


class Fetcher:
    def __init__(self, limit: int = MAX_FETCHES_PER_JOB):
        self.limit = limit
        self.used = 0
        self._robots: dict[str, robotparser.RobotFileParser | None] = {}

    def _get(self, url: str, robots: bool = False) -> Resp | None:
        if self.used >= self.limit or _blocked_host(url):
            return None
        self.used += 1
        return safe_get(url, hop_ok=(self._allowed if robots else None), max_bytes=3 * 1024 * 1024)

    def _allowed(self, url: str) -> bool:
        p = urlparse(url)
        base = f"{p.scheme}://{p.netloc}"
        if base not in self._robots:
            rp = robotparser.RobotFileParser()
            r = self._get(base + "/robots.txt")
            if r is None or r.status_code in (401, 403):
                self._robots[base] = None  # unreachable or forbidden: do not fetch
            else:
                rp.parse(r.text.splitlines() if r.status_code == 200 else [])
                self._robots[base] = rp
        rp = self._robots[base]
        return rp is not None and rp.can_fetch("*", url)

    def get_page(self, url: str) -> tuple[str, str]:
        """(final URL after redirects, page text), honouring robots/SSRF/linkedin rules."""
        if _blocked_host(url) or not self._allowed(url):
            return "", ""
        r = self._get(url, robots=True)
        if r is None or r.status_code != 200 or "html" not in r.headers.get("content-type", "html"):
            return "", ""
        return str(r.url), html_to_text(r.text)

    def raw_html(self, url: str) -> str:
        """Same robots/SSRF/linkedin rules as page_text, but returns the HTML (for hrefs)."""
        if _blocked_host(url) or not self._allowed(url):
            return ""
        r = self._get(url, robots=True)
        if r is None or r.status_code != 200 or "html" not in r.headers.get("content-type", "html"):
            return ""
        return r.text

    def page_text(self, url: str) -> str:
        if _blocked_host(url) or not self._allowed(url):
            return ""
        r = self._get(url, robots=True)
        if r is None or r.status_code != 200 or "html" not in r.headers.get("content-type", "html"):
            return ""
        return html_to_text(r.text)


def html_to_text(raw: str) -> str:
    raw = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", raw)
    # keep mailto targets visible as text next to the link label
    raw = re.sub(r'(?is)<a\s[^>]*href="mailto:([^"?]+)[^"]*"[^>]*>(.*?)</a>',
                 r" \2 \1 ", raw)
    raw = re.sub(r"(?i)</?(p|div|li|br|h\d|tr|section|article|ul)[^>]*>", "\n", raw)
    raw = re.sub(r"<[^>]+>", " ", raw)
    lines = [re.sub(r"[ \t\r\f\v]+", " ", _html.unescape(ln)).strip() for ln in raw.split("\n")]
    return "\n".join(ln for ln in lines if ln)


def email_near_name(text: str, name: str) -> str:
    """An address published verbatim next to ``name``: on the name's own line, or in the few
    lines right after it (stopping at the next person's name), AND belonging to that person
    (local part is first / last / first.last / flast ...; role mailboxes such as jobs@,
    careers@, accommodations@ never count). Never guesses."""
    from . import outreach_addr as oa
    low = name.lower()
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if low not in line.lower():
            continue
        block = [line]
        for nxt in lines[i + 1:i + 4]:
            if _NAME_LINE.match(nxt.strip()) and not _ROLE_WORDS.search(nxt) and low not in nxt.lower():
                break
            block.append(nxt)
        for found in _EMAIL_RE.findall(" ".join(block)):
            addr = found.rstrip(".")
            if oa.owns(addr, name):
                return addr
    return ""


def people_from_page(text: str, url: str, company: str) -> list[Candidate]:
    """Name line followed (or preceded) by a role line, on a team/about page."""
    lines = text.split("\n")
    out, seen = [], set()
    for i, line in enumerate(lines):
        if not _NAME_LINE.match(line) or _ROLE_WORDS.search(line):
            continue
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if not (_ROLE_WORDS.search(nxt) and len(nxt) < 90):
            continue
        if line in seen:
            continue
        seen.add(line)
        ctx = "\n".join(lines[max(0, i - 2): i + 4])
        out.append(Candidate(person=line, role=nxt, source_url=url,
                             email=email_near_name(text, line), evidence=ctx))
    return out


# --------------------------------------------------------------------------- #
# discovery
# --------------------------------------------------------------------------- #

_TEAM_PATHS = ("/team", "/about", "/about-us", "/company", "/people")


def guess_team_pages(company: str, token: str | None, description: str | None) -> list[str]:
    """Free fallback when there is no search key: the company's own team/about
    pages, from site links in the posting or the ATS board token."""
    hosts: list[str] = []
    for url in re.findall(r"https?://[^\s)\"'<>]+", description or ""):
        host = (urlparse(url).hostname or "").lower()
        if host and not any(h in host for h in _SKIP_HOSTS) and host not in hosts:
            hosts.append(host)
    for name in (token, re.sub(r"[^a-z0-9]", "", (company or "").lower())):
        if name:
            for host in (f"www.{name}.com", f"{name}.ai", f"www.{name}.io"):
                if host not in hosts:
                    hosts.append(host)
    return [f"https://{h}{p}" for h in hosts[:4] for p in _TEAM_PATHS]


def find_candidates(company: str, fetcher: Fetcher | None = None,
                    extra_pages: list[str] | None = None) -> list[Candidate]:
    fetcher = fetcher or Fetcher()
    queries = [f'"{company}" "{SCHOOL}" site:linkedin.com/in',
               f'"{company}" (machine learning OR research) team']
    cands: list[Candidate] = []
    page_urls: list[str] = []
    for q in queries:
        for item in _search(q):
            c = parse_search_person(item, company)
            if c:
                cands.append(c)
            elif not any(h in (urlparse(item["link"]).hostname or "") for h in _SKIP_HOSTS):
                page_urls.append(item["link"])
    page_urls.extend(extra_pages or [])
    for url in dict.fromkeys(page_urls):
        if fetcher.used >= fetcher.limit:
            break
        text = fetcher.page_text(url)
        if text and company.split()[0].lower() in text.lower():
            cands.extend(people_from_page(text, url, company))
    uniq: dict[str, Candidate] = {}
    for c in cands:
        prev = uniq.get(c.person.lower())
        if prev is None or (c.email and not prev.email):
            uniq[c.person.lower()] = c
    ranked = sorted(uniq.values(), key=lambda c: (not c.email, SCHOOL.lower() not in
                                                   c.evidence.lower()))
    return ranked[:MAX_PEOPLE]


# --------------------------------------------------------------------------- #
# message
# --------------------------------------------------------------------------- #

def _master_context(master: dict, job_text: str) -> str:
    words = {w for w in re.findall(r"[a-z]{4,}", job_text.lower())}
    scored = []
    for e in fit.cv_entries(master):
        t = e["text"].lower()
        scored.append((sum(1 for w in words if w in t), e))
    scored.sort(key=lambda s: -s[0])
    return "\n\n".join(e["text"] for _, e in scored[:5])


def clean_message(text: str) -> str:
    text = (text or "").replace("—", ",").replace("–", "-")
    return text.strip()


def finalize_message(body: str) -> str:
    body = clean_message(body)
    sig = "the applicant"
    url = linkedin_url()
    body = re.sub(r"\n*(best|thanks|regards|sincerely)?[,]?\s*\n*the applicant( Doe)?\s*$", "",
                  body, flags=re.I).rstrip()
    return f"{body}\n\n{sig}" + (f"\n{url}" if url else "")


def word_count(text: str) -> int:
    return len(text.split())


def compose(job, cand: Candidate, master: dict, *, job_id: int) -> dict | None:
    """One no-tools Claude call. Returns the schema dict with a finalized message,
    or None if it breaks the rules (>120 words)."""
    prompt = (
        "Write a short cold outreach message from the applicant to the person below, "
        f"about the open role '{job['title']}' at {job['company']}.\n"
        "Rules: at most 100 words before the signature; mention the exact role title; "
        "use 1-2 pieces of REAL evidence taken ONLY from the MASTER ENTRIES below, "
        "never claim anything not there; end with one clear ask (a referral or a "
        "15-minute chat); no flattery, no templates like 'I hope this finds you well'; "
        "no em dashes or en dashes; do not write a signature or links (added later). "
        "'why_them' is one sentence on why this person, from the data only. "
        "Return JSON {person, role, why_them, message, subject}.\n\n"
        f"MASTER ENTRIES (trusted, the applicant's own CV):\n{_master_context(master, job['title'] + ' ' + (job['description'] or '')[:1500])}\n\n"
        f"PERSON: {cand.person} | {cand.role}\n"
        + claude_cli.wrap_untrusted(cand.evidence[:1500], "public snippet or page excerpt about the person")
    )
    res = claude_cli.run(prompt, purpose="outreach", job_id=job_id, schema=SCHEMA, timeout=180)
    data = dict(res.data)
    data["message"] = finalize_message(data["message"])
    data["subject"] = clean_message(data["subject"])
    if word_count(data["message"]) > MAX_WORDS:
        return None
    return data


# --------------------------------------------------------------------------- #
# Gmail draft (IMAP APPEND only; nothing is ever sent)
# --------------------------------------------------------------------------- #

def save_draft(to: str, subject: str, body: str, *, connect=None) -> tuple[str | None, str]:
    """Append a draft to [Gmail]/Drafts. Returns (draft_id or '', error)."""
    M, err = (connect or verify_email.connect)()
    if M is None:
        return None, err or "imap unavailable"
    user = verify_email._creds()[0] or ""
    msg = EmailMessage()
    msg["To"], msg["Subject"] = to, subject
    if user:
        msg["From"] = user
    msg.set_content(body)
    try:
        typ, data = M.append(DRAFTS_BOX, "\\Draft", imaplib.Time2Internaldate(time.time()),
                             msg.as_bytes())
        if typ != "OK":
            return None, f"append refused: {typ}"
        blob = b" ".join(d for d in (data or []) if isinstance(d, bytes)).decode("ascii", "ignore")
        m = re.search(r"APPENDUID\s+\d+\s+(\d+)", blob)
        return (m.group(1) if m else "saved"), ""
    except Exception as e:  # noqa: BLE001 - never log credentials
        return None, f"append failed: {type(e).__name__}"
    finally:
        try:
            M.logout()
        except Exception:  # noqa: BLE001
            pass


# --------------------------------------------------------------------------- #
# orchestration
# --------------------------------------------------------------------------- #

def auto_job_ids(conn, limit: int | None = None) -> list[int]:
    marks = ",".join("?" * len(AUTO_STAGES))
    rows = conn.execute(
        f"SELECT p.job_id FROM pipeline p WHERE p.fit_score >= ? AND p.stage IN ({marks}) "
        "AND NOT EXISTS (SELECT 1 FROM outreach o WHERE o.job_id = p.job_id) "
        "ORDER BY p.fit_score DESC", (AUTO_MIN_FIT, *AUTO_STAGES)).fetchall()
    ids = [r[0] for r in rows]
    return ids[:limit] if limit else ids


def outreach_job(conn, job_id: int, *, master: dict | None = None,
                 fetcher: Fetcher | None = None, connect=None) -> Result:
    res = Result(job_id)
    job = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    if job is None:
        res.note = "no such job"
        return res
    if conn.execute("SELECT 1 FROM outreach WHERE job_id = ?", (job_id,)).fetchone():
        res.note = "already has outreach"
        return res
    cap = daily_cap()
    if sent_today(conn) >= cap:
        res.note = f"daily cap {cap} reached"
        return res
    conn.commit()
    cands = find_candidates(job["company"], fetcher, extra_pages=guess_team_pages(
        job["company"], job["company_token"], job["description"]))
    if not cands:
        res.note = "no public people found (no search key; team pages had no names)"
        return res
    master = master or fit.load_master()
    for cand in cands:
        if sent_today(conn) >= cap:
            res.note = f"daily cap {cap} reached"
            break
        data = compose(job, cand, master, job_id=job_id)
        if data is None:
            res.note = "message over 120 words, skipped"
            continue
        status, draft_id = "linkedin_copy", None
        if cand.email:
            draft_id, err = save_draft(cand.email, data["subject"], data["message"],
                                       connect=connect)
            status = "drafted" if draft_id else "draft_failed"
            if err:
                res.note = err
        cur = conn.execute(
            "INSERT INTO outreach (job_id, person, role, source_url, email, message, "
            "draft_id, status) VALUES (?,?,?,?,?,?,?,?)",
            (job_id, cand.person, cand.role or data["role"], cand.source_url,
             cand.email or None, data["message"], draft_id, status))
        pipeline.log_event(conn, job_id, "outreach_drafted",
                           json.dumps({"outreach_id": cur.lastrowid, "status": status}))
        conn.commit()
        res.created.append(cur.lastrowid)
    return res
