"""Score jobs against the profile and apply hard filters.

Design: the hard-filter and heuristic-scoring logic are PURE functions of the
job dict + search config, so they are unit-tested without a DB or a network.
The LLM score (llm.score) is blended in when Ollama is available; otherwise the
heuristic score stands alone.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from . import config, llm, resume


@dataclass
class Filtered:
    passed: bool
    reason: str


def _kw_in(text: str, keywords: list[str]) -> str | None:
    """Return the first keyword found in text (case-insensitive), else None."""
    low = f" {text.lower()} "
    for kw in keywords:
        k = kw.lower()
        # Keywords already containing spaces are matched as substrings; bare
        # words are matched with word-ish boundaries to avoid false hits.
        if " " in k or "-" in k:
            if k in low:
                return kw
        elif re.search(rf"(?<![a-z0-9]){re.escape(k)}(?![a-z0-9])", low):
            return kw
    return None


_GIG_RE = re.compile(
    r"\b(?:prolific participant|join (?:our|the) (?:expert )?(?:network|platform) as an?|paid tasks?\b|"
    r"pay up to \$\d+ per hour|\$\d+(?:\.\d+)?\s*(?:-|to)\s*\$?\d+(?:\.\d+)?\s*(?:/|per)\s*(?:hr|hour)\b.{0,40}\b(?:freelance|contract|flexible)|"
    r"freelance (?:opportunity|role|position|project)|independent contractor (?:role|position|opportunity)|"
    r"we are running a paid project|commitment of \d+ (?:or more )?hours per week|"
    r"(?:five|six|5|6)(?:-and-a-half|\.5)?[- ]month (?:immersive )?(?:co-?op|rotation)|whether you're in a co-?op or internship)")


def hard_filter(job: dict[str, Any], search: dict[str, Any] | None = None) -> Filtered:
    """Apply title include/exclude and location rules. Pure function."""
    search = search or config.search()
    title = job.get("title", "") or ""

    # Title rules (documented in config/search.yaml):
    #  1. exclude_title_keywords are HARD drops (seniority, sales, intern,
    #     postdoc/phd, communications ...): nothing overrides them.
    #  2. soft_exclude_title_keywords are generic-engineering drops ("software
    #     engineer", "backend", "devops" ...). They are skipped when the title
    #     ALSO matches an ai_override_title_keywords entry (AI/ML/LLM/agent),
    #     so "Software Engineer, Machine Learning" or "Backend Engineer, LLM
    #     Agents" survive, while a plain "Software Engineer" is still dropped.
    #  3. the title must match some include_title_keywords entry.
    #  Years of experience asked is NOT a title (or any) filter.
    excl = search.get("exclude_title_keywords", [])
    hit = _kw_in(title, excl)
    if hit:
        return Filtered(False, f"excluded title keyword: {hit!r}")

    # Not a job: pay-per-task panels, freelance AI-training gigs, part-time
    # projects and co-ops (Prolific "AI Training", Terac "paid project",
    # SharkNinja co-op). the applicant wants full-time roles only.
    gig = _GIG_RE.search(" ".join(((job.get("description") or "") + " " + title).lower().split()))
    if gig:
        return Filtered(False, f"not a full-time job: {gig.group(0)!r}")
    # The ATS's own employment type (Ashby employmentType, Lever commitment,
    # Workable employment_type): Contract / PartTime / Temporary / Intern are not
    # full-time (Anyone AI "Research Scientist" was a Contract role, 2026-12-18).
    raw = job.get("raw_json")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            raw = None
    if isinstance(raw, dict):
        et = str(raw.get("employmentType") or (raw.get("categories") or {}).get("commitment")
                 or raw.get("employment_type") or "")
        if re.search(r"contract|part[\s-]?time|temporary|intern|freelance|seasonal", et, re.IGNORECASE):
            return Filtered(False, f"not a full-time job: employment type {et!r}")

    soft = search.get("soft_exclude_title_keywords", [])
    hit = _kw_in(title, soft)
    if hit and not _kw_in(title, search.get("ai_override_title_keywords", [])):
        return Filtered(False, f"excluded title keyword: {hit!r}")

    incl = search.get("include_title_keywords", [])
    if incl:
        hit = _kw_in(title, incl)
        if not hit:
            return Filtered(False, "title matches no target role family")

    loc_cfg = search.get("location", {})
    location = (job.get("location") or "")
    # ALWAYS drop a role whose location is CLEARLY a foreign country or major
    # foreign city -- the applicant is US-work-authorized with NO sponsorship, so
    # "willing to relocate" means within the US, not internationally. This fires
    # even for a REMOTE role: a "Canada - Remote" / "Remote - UK" posting is
    # geo-restricted to a country he can't work in (real incidents: an onsite
    # "Tokyo" role AND an Instacart "Canada - Remote (ON, AB, BC, or NS Only)"
    # role -- the latter's ", ON" even looked like a US state). Independent of
    # `drop_non_us`, which stays permissive for blank/ambiguous ATS locations.
    if location and _looks_foreign(location):
        return Filtered(False, f"non-US (foreign) location: {location!r}")
    if loc_cfg.get("drop_non_us"):
        allowed = [a.lower() for a in loc_cfg.get("countries_allowed", [])]
        if not job.get("remote") and location:
            if not any(a in location.lower() for a in allowed) and "united states" not in location.lower():
                if _looks_foreign(location):
                    return Filtered(False, f"non-US location: {location!r}")

    return Filtered(True, "passed hard filters")


# A named foreign COUNTRY is unambiguous -- always foreign, even if the posting
# also says "Remote" ("Canada - Remote", "Remote - UK"). Checked FIRST.
_FOREIGN_COUNTRY_RE = re.compile(
    r"\b("
    r"japan|china|india|united kingdom|\buk\b|england|scotland|wales|ireland|"
    r"germany|france|spain|italy|portugal|netherlands|belgium|switzerland|"
    r"austria|sweden|norway|denmark|finland|poland|romania|czech|hungary|greece|"
    r"turkey|israel|uae|united arab emirates|qatar|saudi|egypt|south africa|"
    r"nigeria|kenya|canada|mexico|brazil|argentina|chile|colombia|peru|australia|"
    r"new zealand|singapore|malaysia|indonesia|thailand|vietnam|philippines|"
    r"south korea|korea|taiwan|hong kong|russia|ukraine|emea|apac|latam|"
    r"nepal|pakistan|bangladesh|sri lanka|bhutan|lithuania|latvia|estonia|serbia|croatia|"
    r"bulgaria|slovakia|slovenia|luxembourg|iceland|cyprus|malta|morocco|tunisia|ghana|"
    r"ethiopia|uganda|rwanda|tanzania|jordan|lebanon|bahrain|kuwait|oman|kazakhstan|"
    r"armenia|georgia \(country\)|uruguay|paraguay|bolivia|ecuador|venezuela|"
    r"costa rica|panama|guatemala|dominican republic|jamaica|cambodia|"
    r"myanmar|mongolia|kathmandu|lalitpur|karachi|lahore|islamabad|dhaka|colombo"
    r")\b",
    re.IGNORECASE,
)
# A foreign CITY could coincide with a US city name ("Paris, TX"), so it is
# foreign ONLY when there is no US-state suffix / explicit-US marker.
_FOREIGN_CITY_RE = re.compile(
    r"\b("
    r"tokyo|osaka|london|manchester|dublin|paris|berlin|munich|hamburg|frankfurt|"
    r"vilnius|riga|tallinn|krakow|kraków|wroclaw|wrocław|gdansk|bucharest|cluj|sofia|"
    r"belgrade|zagreb|kyiv|kiev|lviv|porto|valencia|brussels|antwerp|luxembourg|"
    r"edinburgh|glasgow|belfast|cork|galway|gothenburg|aarhus|tampere|bratislava|"
    r"mexico city|guadalajara|monterrey|lima|medellin|montevideo|singapore|"
    r"amsterdam|rotterdam|madrid|barcelona|lisbon|rome|milan|zurich|geneva|"
    r"vienna|stockholm|oslo|copenhagen|helsinki|warsaw|prague|budapest|athens|"
    r"istanbul|tel aviv|dubai|abu dhabi|riyadh|cairo|nairobi|lagos|johannesburg|"
    r"toronto|vancouver|montreal|ottawa|calgary|sao paulo|buenos aires|santiago|"
    r"bogota|sydney|melbourne|brisbane|auckland|kuala lumpur|jakarta|bangkok|"
    r"manila|hanoi|seoul|taipei|shanghai|beijing|shenzhen|guangzhou|hyderabad|"
    r"bangalore|bengaluru|mumbai|pune|new delhi|chennai|gurgaon|gurugram|noida|moscow"
    r")\b",
    re.IGNORECASE,
)
# REAL US state / DC codes only (deliberately EXCLUDES Canadian province codes
# like ON/AB/BC/NS/QC, so "Canada - Remote (ON, AB, ...)" is NOT read as US).
_US_STATE_SUFFIX_RE = re.compile(
    r",\s*(?:AL|AK|AZ|AR|CA|CO|CT|DE|FL|GA|HI|ID|IL|IN|IA|KS|KY|LA|ME|MD|MA|MI|"
    r"MN|MS|MO|MT|NE|NV|NH|NJ|NM|NY|NC|ND|OH|OK|OR|PA|RI|SC|SD|TN|TX|UT|VT|VA|"
    r"WA|WV|WI|WY|DC)\b")
_US_EXPLICIT_RE = re.compile(
    r"\b(usa|u\.s\.a?\.?|united states|remote\s*[-–—(]?\s*us(?:a)?\b|"
    r"us[-\s]remote|americas)\b", re.IGNORECASE)
# Full US state NAMES (not just 2-letter codes) so "Mountain View, California" /
# "Austin, Texas" are recognized as US, not caught by the foreign comma-tail.
_US_STATE_NAME_RE = re.compile(
    r"\b(alabama|alaska|arizona|arkansas|california|colorado|connecticut|"
    r"delaware|florida|georgia|hawaii|idaho|illinois|indiana|iowa|kansas|"
    r"kentucky|louisiana|maine|maryland|massachusetts|michigan|minnesota|"
    r"mississippi|missouri|montana|nebraska|nevada|new hampshire|new jersey|"
    r"new mexico|new york|north carolina|north dakota|ohio|oklahoma|oregon|"
    r"pennsylvania|rhode island|south carolina|south dakota|tennessee|texas|"
    r"utah|vermont|virginia|washington|west virginia|wisconsin|wyoming|"
    r"district of columbia)\b", re.IGNORECASE)


def _looks_foreign(location: str) -> bool:
    loc = location or ""
    # A real US marker anywhere -- a US state (2-letter code OR full name) or an
    # explicit US/Remote-US token -- means a US option EXISTS, so NOT foreign.
    # Checked FIRST so a multi-location posting that lists both foreign and US
    # options ("London, UK; ...; United States; San Francisco, CA") is kept.
    if _US_STATE_SUFFIX_RE.search(loc) or _US_STATE_NAME_RE.search(loc) or \
            _US_EXPLICIT_RE.search(loc):
        return False
    # No US option -> a named foreign COUNTRY (even if "Remote") or major foreign
    # CITY makes it foreign.
    if _FOREIGN_COUNTRY_RE.search(loc) or _FOREIGN_CITY_RE.search(loc):
        return True
    # A comma tail we don't recognize as a US state (e.g. "X, Ontario").
    return bool(re.search(r",\s*[A-Za-z]{3,}$", loc))


def heuristic_score(job: dict[str, Any], search: dict[str, Any] | None = None) -> tuple[float, str]:
    """0..100 relevance score from title/body keyword signals. Pure function."""
    search = search or config.search()
    title = (job.get("title") or "").lower()
    body = (job.get("description") or "").lower()
    reasons: list[str] = []
    score = 40.0  # neutral baseline for a role that already passed hard filters

    # Title matching a strong include boosts.
    strong = ["research scientist", "research engineer", "applied scientist",
              "ml engineer", "machine learning", "llm", "ai safety", "alignment",
              "model evaluation", "data scientist", "applied research"]
    t_hits = [k for k in strong if k in title]
    if t_hits:
        score += 20
        reasons.append(f"title:{t_hits[0]}")

    # Body boost keywords.
    boosts = [k.lower() for k in search.get("boost_keywords", [])]
    b_hits = [k for k in boosts if k in body]
    score += min(len(b_hits) * 3.0, 30.0)
    if b_hits:
        reasons.append(f"jd:{'/'.join(b_hits[:4])}")

    # Remote is preferred.
    if job.get("remote") and search.get("location", {}).get("remote_preferred"):
        score += 5
        reasons.append("remote")

    # Seniority sanity: brand-new-grad friendly, drop staff/principal a touch.
    if re.search(r"\b(principal|staff|director|vp|head of)\b", title):
        score -= 8
        reasons.append("senior-role")

    score = max(0.0, min(100.0, score))
    return score, "heuristic: " + ", ".join(reasons) if reasons else "heuristic: baseline"


def score_job(job: dict[str, Any], search: dict[str, Any] | None = None,
              use_llm: bool = True) -> dict[str, Any]:
    """Full scoring: hard filter -> heuristic (+ optional LLM blend).

    Returns {'passed', 'score', 'reason', 'status'} where status is one of
    'filtered_out' | 'eligible'.
    """
    search = search or config.search()
    f = hard_filter(job, search)
    if not f.passed:
        return {"passed": False, "score": 0.0, "reason": f.reason, "status": "filtered_out"}

    h_score, h_reason = heuristic_score(job, search)
    reason = h_reason
    final = h_score

    if use_llm and llm.is_available():
        try:
            summary = resume.profile_summary()
        except Exception:
            summary = "ML researcher, first-author publications in LLM eval, RL, NLP."
        job_text = f"{job.get('title','')}\n{job.get('company','')}\n{job.get('description','')}"
        res = llm.score(job_text, summary, search.get("role_families", []))
        if res.ok and res.data and isinstance(res.data.get("score"), (int, float)):
            l_score = float(res.data["score"])
            l_reason = str(res.data.get("reason", ""))[:200]
            w = search.get("scoring", {})
            lw = float(w.get("llm_weight", 0.6))
            hw = float(w.get("heuristic_weight", 0.4))
            total = lw + hw or 1.0
            final = (l_score * lw + h_score * hw) / total
            reason = f"llm({l_score:.0f}): {l_reason} | {h_reason}"

    min_score = float(search.get("scoring", {}).get("min_score", 60))
    status = "eligible" if final >= min_score else "filtered_out"
    return {"passed": final >= min_score, "score": round(final, 1),
            "reason": reason, "status": status}
