"""Thorough, polite crawl of the company's own website for named people and the addresses
published next to them. Free, no keys, robots.txt-respecting (outreach.Fetcher), never
LinkedIn, ~40 pages per company at 1 request/second, cached.

Pages: sitemap.xml (and sitemap indexes) filtered to people/contact/careers/press/blog/
research/legal pages, plus well-known seed paths. Decoded: mailto links, HTML entities,
Cloudflare email protection (data-cfemail / /cdn-cgi/l/email-protection#hex), and text
obfuscation ("name [at] domain [dot] com"). PDFs linked from the site (one-pagers, papers) are
read too. Nothing is guessed: an address counts only when it sits next to the person's name
and belongs to them, or the page explicitly names that person as the hiring contact.
"""
from __future__ import annotations

import html as _html
import io
import json
import logging
import re
import time
from urllib.parse import urljoin, urlparse

import httpx

from . import outreach, paths
from . import outreach_find as of

log = logging.getLogger("careerops.outreach_site")

MAX_PAGES = 40
MAX_PDFS = 3
CACHE_DAYS = 14
SEED_PATHS = ("/team", "/about", "/about-us", "/company", "/people", "/leadership", "/contact",
              "/contact-us", "/careers", "/jobs", "/news", "/blog", "/research",
              "/publications", "/events")
_KEYWORDS = re.compile(r"team|about|people|leader|contact|career|jobs?|news|blog|author|"
                       r"research|publication|paper|event|docs|company", re.I)
_CFEMAIL = re.compile(r'data-cfemail="([0-9a-fA-F]+)"|/cdn-cgi/l/email-protection#([0-9a-fA-F]+)')
_AT = re.compile(r"\s*[\[\(\{<]\s*(?:at|AT|@)\s*[\]\)\}>]\s*|\s+at\s+(?=[a-z0-9-]+\s*(?:[\[\(]?dot[\]\)]?|\.)\s*[a-z]{2,})")
_DOT = re.compile(r"\s*[\[\(\{<]\s*(?:dot|DOT)\s*[\]\)\}>]\s*|\s+dot\s+(?=[a-z]{2,}\b)")
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
_BYLINE = re.compile(r"(?:^|\n)\s*(?:by|author|written by|posted by)[:\s]+([A-Z][a-zA-Z'.-]+(?: [A-Z][a-zA-Z'.-]+){1,2})\b")
_ASSIGN = re.compile(
    r"(?i:recruit\w*|talent|hiring|careers?|apply\w*|applications?|"
    r"questions\s+about\s+(?:this|the)\s+(?:role|position|job|opening))\s*[:\-–]\s*"
    r"([A-Z][a-zA-Z'.-]+(?: [A-Z][a-zA-Z'.-]+){1,2})[,\s(<\-–:]{1,6}"
    r"([A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)")


_NOT_PEOPLE = re.compile(r"privacy|legal|terms|security|press|cookie|policy|licen[cs]e|compliance|dpa|gdpr", re.I)


def decode_cfemail(hexstr: str) -> str:
    try:
        raw = bytes.fromhex(hexstr)
        key = raw[0]
        return bytes(b ^ key for b in raw[1:]).decode()
    except (ValueError, IndexError, UnicodeDecodeError):
        return ""


def deobfuscate(raw_html: str) -> str:
    """HTML with protected/obfuscated addresses replaced by the plain address."""
    def cf(m):
        h = _CFEMAIL.search(m.group(0))
        addr = decode_cfemail((h.group(1) or h.group(2) or "") if h else "")
        return f" {addr} " if addr else m.group(0)
    txt = re.sub(r"<a\b[^>]*(?:data-cfemail|email-protection#)[^>]*>.*?</a>", cf, raw_html, flags=re.S | re.I)
    txt = re.sub(r'<span[^>]*data-cfemail="([0-9a-fA-F]+)"[^>]*>.*?</span>',
                 lambda m: f" {decode_cfemail(m.group(1))} ", txt, flags=re.S | re.I)
    txt = _html.unescape(txt)
    txt = re.sub(r"&#(\d+);", lambda m: chr(int(m.group(1))), txt)
    return txt


_AT_BRACKETED = re.compile(r"\s*[\[\(\{<]\s*(?:at|AT|@)\s*[\]\)\}>]\s*")
_DOT_BRACKETED = re.compile(r"\s*[\[\(\{<]\s*(?:dot|DOT)\s*[\]\)\}>]\s*")


def text_of(raw_html: str, strict: bool = False) -> str:
    """Page text with protected/obfuscated addresses decoded. ``strict`` drops the bare
    word forms ("name at domain dot com"), which can merge ordinary prose into an address."""
    t = outreach.html_to_text(deobfuscate(raw_html))
    if strict:
        return _DOT_BRACKETED.sub(".", _AT_BRACKETED.sub("@", t))
    return _DOT.sub(".", _AT.sub("@", t))


def _same_site(url: str, domain: str) -> bool:
    return of.registrable(urlparse(url).hostname or "") == domain


def _sitemap_urls(fetcher, domain: str) -> list[str]:
    out: list[str] = []
    todo = [f"https://{domain}/sitemap.xml", f"https://www.{domain}/sitemap.xml"]
    seen = set()
    while todo and len(seen) < 4:
        u = todo.pop(0)
        if u in seen:
            continue
        seen.add(u)
        body = fetcher.raw_html(u)
        for loc in re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", body or ""):
            loc = _html.unescape(loc)
            if not _same_site(loc, domain):
                continue
            if loc.endswith(".xml"):
                todo.append(loc)
            elif _KEYWORDS.search(urlparse(loc).path):
                out.append(loc)
        if out:
            break
    return out


def _pdf_text(url: str, domain: str = "") -> str:
    try:
        r = outreach.safe_get(url, max_bytes=4 * 1024 * 1024, timeout=20.0, deadline=20.0,
                              hop_ok=(lambda u: _same_site(u, domain)) if domain else None)
        if r is None or r.status_code != 200:
            return ""
        from pypdf import PdfReader
        pages = PdfReader(io.BytesIO(r.content)).pages[:2]
        return "\n".join((p.extract_text() or "") for p in pages)
    except Exception as e:  # noqa: BLE001
        log.warning("site pdf failed: %s", type(e).__name__)
        return ""


def _cache_path():
    return of._cache_dir() / "outreach_site.json"


_OTHER_ORG = re.compile(r"\b(?:former|formerly|ex-|advis\w+|invest\w+|board member|angel|venture|capital|"
                        r"ventures|fund|partner at|alumni|alum)\b", re.I)
_HEADER = re.compile(r"^(advisors?|advisory board|investors?|board( of directors)?|backers|alumni|"
                     r"former (team|employees)|customers?|testimonials?)\s*$", re.I)


def _not_this_company(c, text: str, company: str) -> bool:
    """A listed person whose role belongs to someone else: former/advisor/investor, a role at
    another organisation ("CTO at Globex", "Talent Partner, Sequoia"), or someone under an
    Advisors / Investors / Customers heading."""
    role_line = f"{c.role}"
    if _OTHER_ORG.search(role_line) or _OTHER_ORG.search(c.evidence.split("\n")[0] if c.evidence else ""):
        return True
    tok = of._alnum(company)
    m = re.search(r"(?:,\s*|\s+at\s+)([A-Z][\w&.' -]{2,40})$", role_line.strip())
    if m and tok not in of._alnum(m.group(1)) and m.group(1).strip().lower() not in ("the company", "company"):
        return True
    lines = text.split("\n")
    for i, ln in enumerate(lines):
        if c.person in ln:
            for back in lines[max(0, i - 6):i]:
                if _HEADER.match(back.strip()):
                    return True
            break
    return False


def _persons_from_text(text: str, url: str, company: str) -> list:
    from . import outreach_addr as oa
    out = []
    for c in outreach.people_from_page(text, url, company):
        if _not_this_company(c, text, company):
            continue
        rank = of.classify_role(c.role)
        out.append(of.Person(c.person, c.role, url, c.email, c.evidence, "team_page",
                             rank if rank is not None else 9))
    for m in _BYLINE.finditer(text):
        nm = m.group(1)
        out.append(of.Person(nm, "", url, outreach.email_near_name(text, nm), nm, "byline", 9))
    for m in _ASSIGN.finditer(text):              # "questions about this role: Jane Doe, jane@acme.com"
        nm, em = m.group(1), m.group(2).rstrip(".")
        if of._EMAIL_RE.match(em) and not of.is_role_local(em.split("@")[0]):
            out.append(of.Person(nm, "Recruiting contact", url, em, m.group(0), "team_page", 1))
    # an address the page itself prints right beside a name
    return [p for p in out if p.email == "" or oa.owns(p.email, p.name) or p.title == "Recruiting contact"]


def scan(job, domain: str, fetcher, *, delay: float = 1.0, sleep=None, use_cache: bool = True) -> list:
    sleep = sleep or time.sleep
    """People (and any published address next to them) from the company's own site."""
    company = job["company"]
    key = f"{company.lower()}|{domain}"
    cache = {}
    if use_cache:
        try:
            cache = json.loads(_cache_path().read_text())
        except (OSError, ValueError):
            cache = {}
        hit = cache.get(key)
        if hit and time.time() - hit.get("at", 0) < CACHE_DAYS * 86400:
            return [of.Person(**p) for p in hit.get("people", [])]
    urls = [u for u in _sitemap_urls(fetcher, domain) if not _NOT_PEOPLE.search(urlparse(u).path)]
    for host in (domain, f"www.{domain}"):
        urls += [f"https://{host}{p}" for p in SEED_PATHS]
    urls = list(dict.fromkeys(urls))
    first = company.split()[0].lower()
    people: list = []
    pdfs: list[str] = []
    pages = 0
    for url in urls:
        if pages >= MAX_PAGES or fetcher.used >= fetcher.limit - 2:
            break
        raw = fetcher.raw_html(url)
        pages += 1
        if delay:
            sleep(delay)
        if not raw:
            continue
        text = text_of(raw)
        if first not in text.lower() and not _same_site(url, domain):
            continue
        people += _persons_from_text(text, url, company)
        for href in re.findall(r'href="([^"#]+\.pdf)"', raw, re.I):
            full = urljoin(url, _html.unescape(href))
            if _same_site(full, domain) and full not in pdfs:
                pdfs.append(full)
    for pdf in pdfs[:MAX_PDFS]:
        text = _pdf_text(pdf, domain)
        if text:
            people += _persons_from_text(_AT.sub("@", text), pdf, company)
        if delay:
            sleep(delay)
    seen, uniq = set(), []
    for p in people:
        k = (p.name.lower(), p.email.lower())
        if k not in seen:
            seen.add(k)
            uniq.append(p)
    if use_cache:
        cache[key] = {"at": time.time(), "people": [p.__dict__ for p in uniq]}
        of._atomic_write(_cache_path(), json.dumps(cache))
    return uniq


# --------------------------------------------------------------------------- #
# Company hiring inbox (fallback when no named person's address is published)
# --------------------------------------------------------------------------- #
HIRING_LOCALS = ("careers", "jobs", "recruiting", "recruitment", "talent", "hiring", "recruiter", "recruit",
                 "apply", "applications")
_HIRING_PATH = re.compile(r"career|job|contact|join|work-with|openings|hiring|opportunit|about", re.I)
_SEND_TO = re.compile(r"(?:send|submit|email|e-mail|forward)\s+(?:your\s+|an?\s+)?(?:applications?|resumes?|résumés?|cvs?)"
                      r"[^.\n]{0,60}?\bto\b|apply\s+(?:by|via)\s+e-?mail|applications?\s+(?:to|at)\b", re.I)
_HIRING_CTX = re.compile(r"\b(hiring|recruit\w*|applications?|apply|resumes?|cvs?|job openings?|open roles?|"
                         r"join (?:us|our team)|careers?)\b", re.I)
_NEVER = ("support", "sales", "press", "media", "billing", "legal", "privacy", "security", "abuse",
          "noreply", "no-reply", "donotreply", "marketing", "pr", "partners", "partnerships")


def hiring_inbox(job, domain: str, fetcher, *, delay: float = 1.0, sleep=None) -> list[dict]:
    """Company-domain hiring mailboxes the company's OWN careers/jobs/contact pages publish
    in a hiring context: careers@ jobs@ recruiting@ talent@ hiring@, or any other address (but
    never support/sales/press...) that the page explicitly says to send applications/resumes
    to. Best first. [{email, url, quote}]"""
    sleep = sleep or time.sleep
    urls = [u for u in _sitemap_urls(fetcher, domain) if _HIRING_PATH.search(urlparse(u).path)]
    for host in (domain, f"www.{domain}"):
        urls += [f"https://{host}{p}" for p in ("/careers", "/jobs", "/contact", "/contact-us", "/join",
                                              "/join-us", "/work-with-us", "/about", "/company/careers")]
    urls = list(dict.fromkeys(urls))[:16]
    found: dict[str, dict] = {}
    for url in urls:
        if fetcher.used >= fetcher.limit - 2:
            break
        raw = fetcher.raw_html(url)
        if delay:
            sleep(delay)
        if not raw:
            continue
        text = text_of(raw, strict=True)
        for m in _EMAIL.finditer(text):
            em = m.group(0).rstrip(".").lower()
            local, dom = em.split("@", 1)
            if of.registrable(dom) != domain or local in _NEVER:
                continue
            ctx = text[max(0, m.start() - 160):m.end() + 60]
            if re.search(r"accommodat|disabilit|special need|reasonable adjust", ctx, re.I):
                continue    # an accessibility/accommodation contact, not a place to pitch a candidacy
            before = re.split(r"\S+@\S+", text[max(0, m.start() - 100):m.start()])[-1]
            explicit = bool(_SEND_TO.search(before + " to"))   # the instruction must directly precede THIS address
            path = urlparse(url).path or "/"
            careers_page = bool(re.search(r"career|job|join|work-with|openings|hiring|opportunit", path, re.I))
            context = bool(_HIRING_CTX.search(text[max(0, m.start() - 120):m.end() + 60]))
            # a careers/jobs page is context enough; /about and /contact need a hiring phrase NEAR it
            if local in HIRING_LOCALS and (explicit or careers_page or context):
                found.setdefault(em, {"email": em, "url": url, "quote": " ".join(ctx.split())[:300],
                                      "explicit": explicit})
    order = {k: i for i, k in enumerate(HIRING_LOCALS)}
    return sorted(found.values(), key=lambda d: (d["email"].split("@")[0] not in order,
                                                 order.get(d["email"].split("@")[0], 99)))
