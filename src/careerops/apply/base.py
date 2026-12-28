"""Shared apply logic: profile->field mapping, screener answers, ApplyResult.

The field-mapping and answer-selection functions are PURE (no browser), so they
are unit-tested directly. The browser driving lives in the per-ATS modules and
imports Playwright lazily.
"""

from __future__ import annotations

import inspect
import json
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any

from .. import config, llm, postprocess, tailor


@dataclass
class ApplyResult:
    status: str                       # prepared | filled | submitted | failed | needs_human
    note: str = ""
    answers: dict[str, str] = field(default_factory=dict)
    filled_fields: dict[str, str] = field(default_factory=dict)
    screenshot: str | None = None
    # Optional structured diagnostics (added; older callers ignore these).
    missing_fields: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    url: str | None = None
    # Set (LIVE path only) when the driver wrote a write-ahead "submit_clicked"
    # DB marker before clicking the real submit button. The caller (apply_one /
    # run_pipeline) must UPDATE this row with the final outcome instead of
    # inserting a new application row, so a crash between the click and the
    # final record is remembered as an open, unresolved submit rather than lost.
    marker_id: int | None = None
    # Set by classify.classify_hard_block() (via _driver.drive_form) when the
    # LIVE page is a CAPTCHA/bot-challenge ("captcha") or a login/account-
    # required wall ("login_wall") that drive_form NEVER attempts to solve or
    # click through. status is still "needs_human" for back-compat, but this
    # flag lets the caller (orchestrate) skip the retry loop -- retrying a
    # CAPTCHA just serves another challenge + more bot signal -- and lets the
    # digest route the row into its dedicated "needs you" section instead of
    # the generic needs_human bucket. None for every ordinary outcome.
    hard_block: str | None = None
    # Pre-submit abstention gate (Phase 1: shadow mode -- see apply/abstention.py
    # and apply/_driver.py's drive_form). Set on every LIVE post-gate outcome so
    # the risk score/features/decision are persisted alongside the eventual
    # outcome for later per-ATS conformal calibration. `abstain_score` is None
    # whenever the gate itself failed (best-effort: it never blocks or raises).
    abstain_score: float | None = None
    abstain_features_json: str | None = None
    abstain_would_block: int | None = None
    abstain_mode: str | None = None
    abstain_ats: str | None = None


# Gender self-ID -> pronoun derivation, used ONLY as the last-resort fallback
# in field_values() below (screener.pronouns, then the legacy screener_
# defaults.pronouns, both win first) -- never a guess for a value with no
# unambiguous mapping (Non-binary / Decline / custom text -> "").
_GENDER_TO_PRONOUNS = {"male": "He/Him", "man": "He/Him",
                       "female": "She/Her", "woman": "She/Her"}


def _derive_pronouns_from_gender(gender: str) -> str:
    return _GENDER_TO_PRONOUNS.get((gender or "").strip().lower(), "")


def field_values() -> dict[str, str]:
    """Flat map of standard application fields from the profile."""
    p = config.profile()
    ident = p.get("identity", {})
    addr = p.get("address", {})
    links = p.get("links", {})
    auth = p.get("work_authorization", {})
    eeo = p.get("eeo", {})
    comp = p.get("compensation", {})
    sd = p.get("screener_defaults", {})
    scr = config.screener_prefs()

    def clean_link(v: str) -> str:
        return "" if (not v or str(v).startswith("TODO")) else v

    salary = comp.get("salary_target_usd")
    # screener.desired_salary (new, explicit screener-preference config) wins
    # over the older compensation.salary_target_usd/salary_statement -- both
    # are truthful sources, this just lets one config block be the single
    # place to tune it. Falls back to the legacy fields unchanged if unset.
    salary_expectation = (scr.get("desired_salary")
                          or (str(salary) if salary else comp.get("salary_statement", "")))
    # pronouns: explicit screener.pronouns wins, then the legacy screener_
    # defaults.pronouns, then a derivation from eeo.gender (Male -> "He/Him")
    # -- never a fabricated guess for an ambiguous/unset gender.
    pronouns = (scr.get("pronouns") or sd.get("pronouns", "")
               or _derive_pronouns_from_gender(eeo.get("gender", "")))
    return {
        "first_name": ident.get("first_name", ""),
        "last_name": ident.get("last_name", ""),
        "full_name": ident.get("full_name", ""),
        "email": ident.get("email", ""),
        "phone": ident.get("phone", ""),
        "address_line1": addr.get("line1", ""),
        "address_full": ", ".join(x for x in (
            addr.get("line1", ""), addr.get("city", ""),
            " ".join(y for y in (addr.get("state", ""), addr.get("postal_code", "")) if y),
            addr.get("country", "")) if x),
        "city": addr.get("city", ""),
        "state": addr.get("state", ""),
        "postal_code": addr.get("postal_code", ""),
        "country": addr.get("country", ""),
        "location": f"{addr.get('city','')}, {addr.get('state','')}",
        "linkedin": clean_link(links.get("linkedin", "")),
        "github": clean_link(links.get("github", "")),
        "google_scholar": clean_link(links.get("google_scholar", "")),
        "website": clean_link(links.get("website", "")),
        "portfolio": clean_link(links.get("website", "")),
        "authorized_us": "Yes" if auth.get("authorized_us") else "No",
        "requires_sponsorship": "No" if not auth.get("requires_sponsorship") else "Yes",
        # "Authorized to work WITHOUT sponsorship?" -- Yes only when both hold.
        "authorized_no_sponsorship": ("Yes" if auth.get("authorized_us")
                                      and not auth.get("requires_sponsorship") else "No"),
        "gender": eeo.get("gender", ""),
        "race": eeo.get("race_ethnicity", ""),
        "race_detailed": eeo.get("race_detailed", ""),
        "hispanic_latino": "No" if not eeo.get("hispanic_latino") else "Yes",
        "veteran_status": eeo.get("veteran_status", ""),
        "disability_status": eeo.get("disability_status", ""),
        "salary_expectation": salary_expectation,
        "pronouns": pronouns,
        "current_employer": sd.get("current_employer", ""),
        "current_title": sd.get("current_title", ""),
        # Non-compete / restrictive-covenant answer. the applicant is NOT bound -> "No".
        "restriction": sd.get("bound_by_restrictive_agreement", "No"),
    }


# Regex hints mapping a form label/name to a field_values key.
#
# Ordering is significant. The SPECIFIC screener hints (sponsorship / visa /
# restrictive-covenant / employer / title / authorization) come FIRST, because a
# full-sentence screener question can accidentally contain a generic substring
# (e.g. "United States" -> "state", "your work" -> "name") that a later hint
# would otherwise grab. Within this block the negatively-framed questions
# (sponsor/visa/restriction -> No) precede the affirmative authorization rule so
# a "...sponsorship to retain or extend your work authorization" question resolves
# to "No" instead of the "work authorization" -> Yes match.
# LIVE BUG (CATHEXIS, 2026-12-18): "Are you currently authorized to work in the
# United States and will you continue to be authorized WITHOUT requiring employer
# sponsorship?" contains "sponsor", so the sponsorship rule answered "No" -- a
# self-disqualifying false answer. A question that asks whether he is
# authorized/eligible to work WITHOUT sponsorship is an AUTHORIZATION question
# (Yes iff authorized_us and no sponsorship needed); it must be checked before
# the bare "sponsor" -> No rule.
AUTH_WITHOUT_SPONSORSHIP_RE = re.compile(
    r"(?:authori[sz]ed|eligible|legally\s+(?:able|permitted)|permitted)\b"
    r"[^?]{0,160}?\b(?:without|not\s+(?:require|need)\w*|no\s+need\s+(?:for|of))"
    r"\s+(?:\w+\s+){0,4}?(?:visa\s+|employer\s+|immigration\s+)?sponsor",
    re.IGNORECASE)


def is_auth_without_sponsorship_question(q: str) -> bool:
    return bool(AUTH_WITHOUT_SPONSORSHIP_RE.search(q or ""))


LABEL_HINTS: list[tuple[str, str]] = [
    (AUTH_WITHOUT_SPONSORSHIP_RE.pattern, "authorized_no_sponsorship"),
    # "Are you open to (sponsored) relocation to SF?" (Prime Intellect 2026-12-19) is a
    # relocation question -- the company sponsors the MOVE -- not a visa question.
    (r"^(?!.*\bsponsored\)?\s+relocat).*?(?:sponsor|require.*visa|visa\s*sponsor)", "requires_sponsorship"),
    # LIVE BUG (Flatiron Health "Does your current employer have any
    # restrictions on your ability to work as a part time or full time
    # employee at Flatiron Health?"): the OLD pattern only matched "restrict"/
    # "restricts"/"restricting" immediately followed by "your ability"
    # ("restrict your ability"), so the NOUN form "restrictions ON your
    # ability" (with "on" in between) never matched -- this fell through to
    # the "current employer" hint further below (the sentence also contains
    # "your current employer"), which returned "Example State University" for
    # a Yes/No control, snapped to blank, and surfaced as needs_human even
    # though the truthful answer ("No" -- not bound by any restrictive
    # agreement, screener_defaults.bound_by_restrictive_agreement) was right
    # there. `restrict\w*` now also matches the noun form "restriction(s)",
    # with an optional "on/to/in" filler word before "your ability".
    (r"bound by (?:any )?agreement|restrict\w*\s*(?:on|to|in)?\s*your ability|"
     r"non-?compete|"
     r"restrictive covenant|prevent you from working|"
     r"agreements?.*(?:restrict|prevent)", "restriction"),
    (r"current\s*(?:or\s*most\s*recent\s*)?employer|current\s*company|"
     r"most\s*recent\s*employer|present\s*employer", "current_employer"),
    (r"current\s*(?:or\s*most\s*recent\s*)?(?:job\s*)?title|"
     r"current\s*(?:role|position)|most\s*recent\s*(?:job\s*)?title", "current_title"),
    # `\b`-bounded so "UNauthorized" (as in "prohibits the use of unauthorized
    # outside assistance ... AI tools", Waymo's AI-policy acknowledgment) never
    # matches the work-authorization -> Yes mapping and hijacks an unrelated
    # policy question into a spurious "Yes".
    (r"\bauthorized\b|legally\s*(?:authorized|able)\s*to\s*work|work\s*authorization", "authorized_us"),
    # "First & Last Name" / "First and last name" is the FULL name (Raindrop 2026-12-19 got "Doe").
    (r"first\s*(?:&|and|/|\+)\s*last\s*name", "full_name"),
    (r"first\s*name", "first_name"),
    (r"last\s*name|surname|family\s*name", "last_name"),
    (r"full\s*name|^name$|your\s*name", "full_name"),
    (r"e-?mail", "email"),
    (r"phone|mobile|telephone", "phone"),
    # "Address: include your city, region, and country" (Workable) wants the
    # whole address, not just the street line.
    (r"address.{0,40}\b(?:include|with)\b.{0,30}\bcity\b", "address_full"),
    (r"\b(?:home|mailing|residential|full|current)\s+address\b(?!.{0,20}\b(?:line|street|email)\b)", "address_full"),
    (r"address|street", "address_line1"),
    # `\b`-bounded (RED TEAM FINDING, real captured Gusto form): a bare
    # `r"city"` substring search matches INSIDE unrelated words -- "ethnicity"
    # contains "...ethni-CITY" -- so Gusto's REQUIRED "I identify my
    # race/ethnicity as (mark all that apply)" question was silently hijacked
    # into the ADDRESS city field ("Anytown") instead of the truthful race
    # answer ("Asian"). `\bcity\b` only matches the WHOLE word (e.g. the
    # literal "Location (City)" address field) and never matches inside
    # "ethnicity" (no word boundary sits between its "ethni-" and "-city").
    # "City, State" / "(City, State)" asks for both -> the "City, ST" location.
    (r"\bcity\s*(?:,|/|and|&)\s*state\b", "location"),
    (r"\bcity\b", "city"),
    (r"\bstate\b|province", "state"),
    (r"zip|postal", "postal_code"),
    (r"country", "country"),
    # `\b`-bounded for the identical reason (RED TEAM FINDING, real captured
    # Twitch form): a bare `r"location"` substring matches INSIDE "relocation"
    # -- Twitch's REQUIRED "Are you open to relocation?" willingness Yes/No
    # question was silently hijacked into the profile's "city, state" address
    # string ("Anytown, MD") instead of "Yes" (the applicant IS willing to
    # relocate -- see the willingness rule in answer_custom_question, which
    # now correctly gets a chance to answer it once this no longer intercepts
    # it first).
    # "location"/"current location", and "where do you (currently) reside/live/
    # located/based" -> the applicant's REAL "City, State" (never the LLM's
    # nearby-city approximation). The `where ...` alternative is anchored so it
    # matches the free-text location question but NOT a yes/no "do you reside
    # WITHIN the continental US?" (which starts with "do you", handled by
    # is_continental_us_residence_question -> Yes/No downstream).
    (r"\bcurrent\s*location\b|\blocation\b|"
     r"where\s+(?:do|are)\s+you\s+(?:currently\s+)?"
     r"(?:reside|residing|live|living|located|based)|"
     r"\bcurrent\s+(?:city|residence)\b", "location"),
    # Repeated multi-link boxes ("Personal Site / LinkedIn / Github / X", then the same
    # label + " (2)", " (3)"): give each box a different link, not LinkedIn three times.
    (r"(?:linkedin|github|personal\s*site|website).{0,60}\(2\)\s*\*?\s*$", "github"),
    (r"(?:linkedin|github|personal\s*site|website).{0,60}\(3\)\s*\*?\s*$", "website"),
    (r"linkedin", "linkedin"),
    (r"github", "github"),
    (r"google\s*scholar|\bscholar\b", "google_scholar"),
    (r"website|portfolio|personal\s*site", "website"),
    # A bare "Other" box in the links block (Ashby: LinkedIn / Other) is a URL.
    (r"^\s*other\s*(?:link|url|website|profile)?\s*\*?\s*$", "website"),
    (r"gender", "gender"),
    # NOTE: race/ethnicity is deliberately NOT a LABEL_HINT -> it is answered by
    # answer_custom_question's `_race_answer(options)`, which picks the SPECIFIC
    # sub-group option on a granular dropdown ("South Asian") instead of a bare
    # "Asian" that would substring-mis-hit "Central Asian". A hint here would
    # return "Asian" and short-circuit that.
    (r"hispanic|latino", "hispanic_latino"),
    (r"veteran|\bmilitary\b|have you served|military\s*status|"
     r"served in the (?:u\.?s\.?\s*)?(?:armed forces|military)", "veteran_status"),
    (r"disab", "disability_status"),
    (r"salary|compensation\s*expectation|expected\s*(?:pay|comp)|desired\s*salary", "salary_expectation"),
    (r"pronoun", "pronouns"),
]


# RED TEAM FINDING (real captured Gusto form): the plain ADDRESS/CONTACT hints
# below (city/state/country/address/location) are meant for a bare FIELD label
# like "Location (City)" or "Country" -- but Gusto's REQUIRED hybrid-schedule
# screener question ("This is a hybrid role based in San Francisco. ...
# Please confirm your current long-term LOCATION and ability to work in this
# hybrid schedule (yes/no)*") is a full-sentence Yes/No WILLINGNESS question
# that merely mentions the word "location" in passing. Because that word
# survives even the `\b`-bounded fix above, map_label_to_value used to
# intercept the whole question and return the profile's raw "Anytown, MD"
# address string -- which is not a Yes/No answer at all, so _snap_to_option
# then fell all the way through to its options[0] fallback, silently
# fabricating whichever answer happened to be listed FIRST (proven: reversing
# a plain ["Yes","No"] to ["No","Yes"] flips the "answer" with no underlying
# reasoning). Guarded here: a label that reads like a full-sentence QUESTION
# (mentions an interrogative/confirmation phrase AND is long) skips the
# address-only hints entirely and falls through to answer_custom_question,
# which actually parses the question's real intent (the based-in / willingness
# rules there already handle it correctly).
_ADDRESS_ONLY_KEYS = {"city", "state", "country", "address_line1", "address_full", "location", "postal_code"}
_QUESTION_LIKE_RE = re.compile(
    r"\bare you\b|\bdo you\b|\bdoes\b|\bwill you\b|\bcan you\b|\bhave you\b|"
    r"\bwould you\b|\bplease confirm\b|\bconfirm your\b|"
    r"please (?:select|answer|choose|indicate)\b",
    re.IGNORECASE)


def _looks_like_screener_question(label: str) -> bool:
    """True for a long, full-sentence screener QUESTION (as opposed to a bare
    field label like "Location (City)") -- see map_label_to_value's comment."""
    return len(label) > 60 and bool(_QUESTION_LIKE_RE.search(label))


def map_label_to_value(label: str, values: dict[str, str] | None = None) -> str | None:
    """Given a form field's label/name, return the value to enter (or None)."""
    values = values or field_values()
    low = (label or "").lower()
    question_like = _looks_like_screener_question(low)
    for pattern, key in LABEL_HINTS:
        if question_like and key in _ADDRESS_ONLY_KEYS:
            continue
        if re.search(pattern, low):
            v = values.get(key, "")
            return v if v != "" else None
    return None


def _answer_via_llm(question: str, facts: str, job: dict[str, Any] | None,
                    keywords: list[str] | None):
    """Call llm.answer_question, forwarding job/keywords only if it accepts them.

    Backward/forward compatible: works whether or not llm.answer_question has been
    upgraded to the ``answer_question(question, facts, *, job=None, keywords=None)``
    signature. Never raises on an argument mismatch.
    """
    kw: dict[str, Any] = {}
    try:
        sig = inspect.signature(llm.answer_question)
        params = sig.parameters
        has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
        if job is not None and ("job" in params or has_var_kw):
            kw["job"] = job
        if keywords is not None and ("keywords" in params or has_var_kw):
            kw["keywords"] = keywords
    except (ValueError, TypeError):
        kw = {}
    try:
        return llm.answer_question(question, facts, **kw)
    except TypeError:
        # Signature rejected the extras; retry with the minimal contract.
        return llm.answer_question(question, facts)


# --------------------------------------------------------------------------- #
# References / reference letters -- NEVER fabricate a name or contact.
#
# A truthful applicant does not invent referee names/emails/phone numbers on
# the spot. Free-text reference questions get the honest, non-fabricating
# "Available upon request." answer. A file-upload reference-letter field is
# simply left unfilled by the driver (there is no upload step for it) -- if it
# is required, that surfaces honestly as needs_human rather than us inventing
# a document or a person.
# --------------------------------------------------------------------------- #
_REFERENCE_RE = re.compile(
    r"\breferences?\b|reference\s*letters?|letters?\s*of\s*recommendation|"
    r"recommendation\s*letters?|provide\s*(?:\d+\s*)?references?|"
    r"name\s*(?:and|&)\s*contact\s*(?:information\s*)?(?:of|for)\s*(?:your\s*)?"
    r"references?|professional\s*references?|reference\s*contact",
    re.IGNORECASE)


def is_reference_question(question: str) -> bool:
    """True if `question` asks for references / reference letters / recommendations.

    Never fabricated: free-text answers to these are always "Available upon
    request."; a file-upload reference field is left unfilled by the driver.
    """
    return bool(_REFERENCE_RE.search(question or ""))


# --------------------------------------------------------------------------- #
# Numbered reference CONTACT fields ("Reference 1 Name", "Reference #2
# Email", "Third Reference Phone Number") -- distinct from the free-text
# "please provide references" question above (which every one of these bare
# labels would ALSO match, via `_REFERENCE_RE`'s `\breferences?\b`, since none
# require the plural "s"). Checked FIRST, in ``answer_for_field`` (before both
# ``map_label_to_value`` -- which would otherwise wrongly fill "Reference 1
# Phone" with the APPLICANT'S OWN phone number via the generic `phone` hint --
# and ``answer_custom_question``'s free-text branch), so a per-slot contact
# field is filled TRUTHFULLY from config.references() (see config.py) instead.
# Never fabricated: an unconfigured slot, or a field the applicant hasn't
# supplied for a configured referee, resolves to "" (-> honest needs_human).
# --------------------------------------------------------------------------- #
_REFERENCE_NUM_WORDS: dict[str, int] = {
    "1": 1, "1st": 1, "first": 1, "one": 1,
    "2": 2, "2nd": 2, "second": 2, "two": 2,
    "3": 3, "3rd": 3, "third": 3, "three": 3,
}
_REFERENCE_NUM_ALT = r"1st|first|2nd|second|3rd|third|one|two|three|1|2|3"
_REFERENCE_NUM_RE = re.compile(
    rf"reference\s*#?\s*(?P<num1>{_REFERENCE_NUM_ALT})\b|"
    rf"\b(?P<num2>{_REFERENCE_NUM_ALT})(?:st|nd|rd)?\s*reference\b",
    re.IGNORECASE,
)
_REFERENCE_FIELD_PATTERNS: list[tuple[str, "re.Pattern[str]"]] = [
    ("email", re.compile(r"\be-?mail\b", re.IGNORECASE)),
    ("phone", re.compile(r"\bphone\b|\btelephone\b|\bmobile\b", re.IGNORECASE)),
    ("relationship", re.compile(r"\brelationship\b", re.IGNORECASE)),
    ("title", re.compile(r"\btitle\b|\bposition\b|\brole\b", re.IGNORECASE)),
    ("company", re.compile(r"\bcompany\b|\bemployer\b|\borgani[sz]ation\b",
                           re.IGNORECASE)),
    # "name" checked LAST -- it's the most generic token and must not shadow
    # a more specific field (e.g. "Reference 1 Company Name" is a company
    # field, not a name field).
    ("name", re.compile(r"\bname\b", re.IGNORECASE)),
]


def reference_slot_and_field(label: str) -> tuple[int, str] | None:
    """``(1-based slot index, field key)`` if `label` asks for a specific
    referee CONTACT DETAIL (name/email/phone/relationship/title/company) for
    a numbered reference slot -- else ``None`` (e.g. a general "please
    provide references" question, which ``is_reference_question`` handles
    separately)."""
    low = (label or "").lower()
    if "reference" not in low:
        return None
    m = _REFERENCE_NUM_RE.search(low)
    if not m:
        return None
    num_text = (m.group("num1") or m.group("num2") or "").lower()
    num = _REFERENCE_NUM_WORDS.get(num_text)
    if num is None:
        return None
    for field_key, pat in _REFERENCE_FIELD_PATTERNS:
        if pat.search(low):
            return (num, field_key)
    return None


def _reference_slot_value(num: int, field: str) -> str:
    """The configured referee's REAL `field` value for 1-based slot `num`, or
    "" (never fabricated) if that slot isn't configured or the applicant
    hasn't supplied that particular detail for it (see config.references())."""
    refs = config.references()
    if num < 1 or num > len(refs):
        return ""
    return str(refs[num - 1].get(field, "") or "")


# --------------------------------------------------------------------------- #
# Writing sample -- generated from the applicant's REAL published work.
#
# Detected here so answer_custom_question routes it to tailor.writing_sample(),
# which is grounded strictly in data/master_resume.json (real publications +
# research bullets), never invents a paper/result/number, and is run through
# postprocess.clean (dash-free, fewer AI tells) before it is returned.
# --------------------------------------------------------------------------- #
_WRITING_SAMPLE_RE = re.compile(
    r"writing\s*sample|sample\s*of\s*your\s*writing|"
    r"share\s*a\s*(?:piece|sample)\s*of\s*(?:your\s*)?writing|"
    r"technical\s*writing\s*(?:example|sample)|research\s*statement",
    re.IGNORECASE)


def is_writing_sample_label(label: str) -> bool:
    """True if `label` asks for a writing sample / technical writing example /
    research statement (as opposed to a generic essay question)."""
    return bool(_WRITING_SAMPLE_RE.search(label or ""))


# --------------------------------------------------------------------------- #
# E-signature text fields -- Greenhouse's "type your name to sign" pattern.
#
# Proven live (GRVTY job-boards.greenhouse.io/grvty/jobs/4118288009): a plain
# `<input type="text">` bare-labeled just "Affirmation" or "Authorization and
# Acknowledgement" (via aria-label, no essay-style question in the label
# itself) paired with a SEPARATE description div rendered right below it:
#   "I understand that GRVTY is an 'at-will' employer ... By signing above, I
#   certify that all the information on this application is accurate to the
#   best of my knowledge ..."
#   "By typing my name above, I give my consent and authorization for GRVTY
#   ... to collect and use the information I submit ..."
# This is a legal E-SIGNATURE: the applicant types their OWN real name to
# affirm/consent, exactly like a paper form's signature line. Without this
# detection, `answer_for_field` fell through to the generic free-text/essay
# branch and typed the "why interested" bio there instead -- nonsensical
# content for a signature line, and also NOT what the field is asking for.
# Typing the candidate's own real, true full name here is the text-field
# analogue of the already-established consent-checkbox philosophy elsewhere
# in this codebase (`_driver.py`'s `_CONSENT_RE`-matched checkboxes are
# auto-checked because they affirm something genuinely true about the
# applicant) -- never a fabricated name, never anyone else's name, and it
# changes no fact about the application.
_E_SIGNATURE_LABEL_RE = re.compile(
    r"^\s*(?:e-?)?signature\s*$|"
    r"^\s*affirmation\s*$|"
    r"^\s*authorization\s*(?:and|&)\s*acknowledge?ment\s*$|"
    r"^\s*acknowledge?ment\s*(?:and|&)\s*authorization\s*$",
    re.IGNORECASE)


def is_e_signature_label(label: str) -> bool:
    """True if `label` is a bare Greenhouse-style e-signature field ("Affirmation",
    "Authorization and Acknowledgement", "Signature", ...) -- never a longer,
    full-sentence consent QUESTION (those are answered on their own merits by
    the normal consent/affirmative-answer paths), only the short, name-only
    signature-line label itself."""
    return bool(_E_SIGNATURE_LABEL_RE.match((label or "").strip()))


# --------------------------------------------------------------------------- #
# Education start/end YEAR fields -- proven live (Appier job-boards.greenhouse
# .io/appier/jobs/8076142): Greenhouse's education block renders "Start date
# year" / "End date year" as plain `<input type="number">` controls (NOT a
# <select>, despite how the field reads), aria-labeled exactly that. These
# used to fall through to the generic free-text/essay branch, which produced
# a whole paragraph of prose -- a `type="number"` input silently REJECTS a
# non-numeric string at every fill strategy (`.fill()`, real keystrokes, and
# even the native-setter JS bypass, since the browser's own numeric-input
# validity rules apply regardless of how `.value` is assigned), so the field
# was left genuinely, permanently empty (root cause of "required fields
# empty after fill: Start date year, End date year"). Filled instead from the
# REAL start/end year of the candidate's most recent/primary degree, parsed
# from data/master_resume.json's EDUCATION section -- never fabricated, and
# left blank (never a guessed year) if no real date range can be found.
# --------------------------------------------------------------------------- #
_EDU_START_YEAR_LABEL_RE = re.compile(r"start\s*(?:date\s*)?year", re.IGNORECASE)
# LIVE BUG (Flatiron Health, required field blanked to needs_human): "Please
# provide the year in which your most recent university degree was conferred.
# If you are currently enrolled in an academic program, please select your
# anticipated year of graduation." names the SAME real education end-year fact
# ("Dec 2026" -> "2026") as the plain "Graduation year" label already handled
# below, but phrases it as "degree ... conferred" and "year of graduation"
# (word order reversed from "graduation year"), so neither alternative matched
# and the question fell through to the generic essay/LLM branch instead of the
# real, grounded degree year.
#
# LIVE BUG (Verkada "What year did you graduate from your most recent degree
# program?*"): names the same real degree END year as "Graduation year" but
# phrases it as a VERB ("did you graduate"/"you graduated") rather than the
# noun "graduation", so neither existing alternative matched and the question
# fell through to the generic essay/LLM branch. Added the verb form (and
# "graduate(d) from ... degree program" / "year of your ... degree"), still
# resolving to the SAME real _real_education_years()[1] fact -- never a guess.
#
# LIVE BUG (real captured form, 9x in the backlog): "Please provide the year
# in which your most recent university degree was or will be awarded" names
# the SAME real degree END year yet again, but with BOTH a new leading clause
# ("year IN WHICH your ... degree", not "year OF your ... degree") AND a new
# verb ("was OR WILL BE AWARDED", not "conferred") -- neither existing
# alternative matched, so this fell all the way through to the generic essay/
# LLM branch and returned a full sentence ("My most recent university degree
# ... December 2026.") into what is really a short/year `type="number"`-style
# field -> needs_human. Added a "year in which your ... degree
# (was/is/will be)" leading-clause alternative and a general "degree ...
# awarded" alternative (covers "awarded"/"was awarded"/"was or will be
# awarded" regardless of the exact auxiliary wording in between) -- still
# resolving to the SAME real _real_education_years()[1] fact.
_EDU_END_YEAR_LABEL_RE = re.compile(
    r"end\s*(?:date\s*)?year|graduation\s*year|year\s*of\s*graduation|"
    r"anticipated\s+(?:year\s+of\s+)?graduation|degree\s+(?:was\s+|is\s+)?conferred|"
    r"what\s+year\s+did\s+you\s+graduate|year\s+(?:did\s+you\s+|you\s+)graduated?|"
    r"graduat\w*\s+from\s+(?:your\s+)?.{0,30}degree\s+program|"
    r"year\s+of\s+your\s+(?:most\s+recent\s+)?degree|"
    r"year\s+in\s+which\s+your\s+(?:most\s+recent\s+)?(?:university\s+)?degree\s+"
    r"(?:was|is|will\s+be)\b|"
    r"degree\s+.{0,25}\bawarded\b|"
    # "What year will you COMPLETE/FINISH/EARN your degree?" (gavin final pass):
    # a year-shaped field asking for the degree COMPLETION year -- same real end
    # year (2026), routed here so it fills the bare year instead of an LLM
    # sentence the numeric field would reject.
    r"year\b[^?]{0,30}\b(?:complete|finish|earn|receive|obtain)\b[^?]{0,20}\bdegree|"
    r"\b(?:complete|finish|earn|receive|obtain)\b[^?]{0,20}\bdegree\b[^?]{0,20}\byear",
    re.IGNORECASE)

_MONTH_RE = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\w*\.?"
_EDU_DATE_RANGE_RE = re.compile(
    rf"\b{_MONTH_RE}\s+(\d{{4}})\s*[-–—]\s*"
    rf"(?:present|current|{_MONTH_RE}\s+(\d{{4}}))\b",
    re.IGNORECASE,
)


def _real_education_years() -> tuple[str, str]:
    """(start_year, end_year) of the candidate's MOST RECENT/primary degree
    ("Jan 2025 - Dec 2026" -> ("2025", "2026")), parsed from data/master_resume
    .json's EDUCATION section (the same source _driver.py's education
    react-select fill grounds itself in). Returns ("", "") for either year
    that cannot be determined (e.g. an in-progress "... - Present" degree has
    no real end year yet) -- NEVER a guessed/fabricated year; the caller then
    leaves that (required) control blank rather than invent one.
    """
    try:
        import json as _json

        from .. import paths  # local import to avoid a module-load-order cycle

        raw = paths.MASTER_RESUME_JSON.read_text(encoding="utf-8")
        edu = str((_json.loads(raw).get("sections", {}) or {}).get("EDUCATION", "") or "")
        m = _EDU_DATE_RANGE_RE.search(edu)
        if not m:
            return "", ""
        return m.group(1) or "", m.group(2) or ""
    except Exception:
        return "", ""


def is_edu_start_year_label(label: str) -> bool:
    """True if `label` asks for an education entry's START year."""
    return bool(_EDU_START_YEAR_LABEL_RE.search(label or ""))


def is_edu_end_year_label(label: str) -> bool:
    """True if `label` asks for an education entry's END/graduation year."""
    return bool(_EDU_END_YEAR_LABEL_RE.search(label or ""))


# --------------------------------------------------------------------------- #
# "Are you based in / located in <city/region>?" screener questions -- proven
# live (Truveta "Are you located in the greater Seattle area? *", Gusto "Are
# you currently based in San Francisco?*"). Answered TRUTHFULLY and
# DETERMINISTICALLY (no LLM involved, so this never depends on Ollama being up
# or a model's phrasing) by comparing the place NAMED IN THE QUESTION against
# the applicant's REAL address (config/profile.yaml's city/state) -- never a
# guess: the named place either matches where the applicant actually lives or it does
# not. Anchored to the WHOLE question (not just a clause within a longer
# sentence) so a compound question that merely MENTIONS a place in passing
# (e.g. Gusto's longer hybrid-schedule confirmation paragraph, which is a
# distinct willingness question, not a bare based-in Yes/No) is left alone for
# the willingness rule further down to answer instead.
# --------------------------------------------------------------------------- #
_US_STATE_NAMES: dict[str, str] = {
    "AL": "alabama", "AK": "alaska", "AZ": "arizona", "AR": "arkansas",
    "CA": "california", "CO": "colorado", "CT": "connecticut", "DE": "delaware",
    "FL": "florida", "GA": "georgia", "HI": "hawaii", "ID": "idaho",
    "IL": "illinois", "IN": "indiana", "IA": "iowa", "KS": "kansas",
    "KY": "kentucky", "LA": "louisiana", "ME": "maine", "MD": "maryland",
    "MA": "massachusetts", "MI": "michigan", "MN": "minnesota", "MS": "mississippi",
    "MO": "missouri", "MT": "montana", "NE": "nebraska", "NV": "nevada",
    "NH": "new hampshire", "NJ": "new jersey", "NM": "new mexico", "NY": "new york",
    "NC": "north carolina", "ND": "north dakota", "OH": "ohio", "OK": "oklahoma",
    "OR": "oregon", "PA": "pennsylvania", "RI": "rhode island", "SC": "south carolina",
    "SD": "south dakota", "TN": "tennessee", "TX": "texas", "UT": "utah",
    "VT": "vermont", "VA": "virginia", "WA": "washington", "WV": "west virginia",
    "WI": "wisconsin", "WY": "wyoming", "DC": "district of columbia",
}

_BASED_IN_QUESTION_RE = re.compile(
    r"^(?:are|do|will|is)\s+you\s+(?:currently\s+|now\s+|presently\s+)?"
    r"(?:based|located|residing|living)\s+in\s+(?:the\s+)?(?:greater\s+)?"
    r"(?P<place>[a-z][a-z .,'/-]*?)(?:\s+area)?[\s?!.*]*$",
    re.IGNORECASE,
)

# LIVE BUG (real captured form, honesty bug): "Are you currently based in US
# or willing to relocate to US?" used to WRONGLY answer "No" -- FALSE, the applicant
# is genuinely US-based (Anytown, MD) AND willing to relocate
# (preferences.willing_to_relocate). ROOT CAUSE: `_BASED_IN_QUESTION_RE`'s
# `place` group is a permissive `[a-z .,'/-]*?` run -- with no digits or other
# punctuation to stop it, it happily swallowed the ENTIRE trailing clause "US
# or willing to relocate to US" (pure letters/spaces) as one bogus "place",
# which then compared false against the applicant's real city/state and
# returned "No". This is a COMPOUND question, not a pure residence question
# -- the control offers no way to answer "based in" and "willing to relocate"
# separately, so a truthful "Yes" is warranted whenever EITHER half holds:
# the applicant really IS based in PLACE, OR he is willing to relocate at all.
# Matched (and answered) BEFORE the plain `is_based_in_question` below, whose
# greedy place-capture would otherwise misfire on it first. A PURE residence
# question with no "willing to relocate" clause ("Are you currently based in
# Germany?") is untouched -- it still goes through `is_based_in_question` and
# stays a true "No" when the named place isn't where he actually lives.
_BASED_IN_OR_RELOCATE_RE = re.compile(
    r"^(?:are|do|will|is)\s+you\s+(?:currently\s+|now\s+|presently\s+)?"
    r"(?:based|located|residing|living)\s+in\s+(?:the\s+)?(?:greater\s+)?"
    r"(?P<place>[a-z][a-z .,'/-]*?)"
    r"\s+or\s+willing\s+to\s+relocat\w*\s+to\s+(?:the\s+)?[a-z][a-z .,'/-]*?"
    r"[\s?!.*]*$",
    re.IGNORECASE,
)


def is_based_in_or_relocate_question(question: str) -> "re.Match[str] | None":
    """Match object if `question` is the COMPOUND "are you currently based in
    <PLACE> or willing to relocate to <PLACE>?" screener question (else
    None) -- see `_BASED_IN_OR_RELOCATE_RE`'s module comment. Distinct from
    the PURE residence question `is_based_in_question` handles: a "Yes" here
    is truthful whenever EITHER half is true (he's really based in PLACE, or
    he's willing to relocate at all), since the control can't record the two
    halves separately."""
    return _BASED_IN_OR_RELOCATE_RE.match((question or "").strip())


_NON_US_RELOC_OPT_RE = re.compile(
    r"\b(?:london|uk|united kingdom|india|poland|canada|toronto|europe|germany|berlin|"
    r"amsterdam|paris|dublin|singapore|tokyo|israel|tel aviv|australia|sydney)\b", re.I)


def _willing_to_relocate() -> bool:
    """the applicant's real, configured relocation preference
    (`preferences.willing_to_relocate` in profile.yaml) -- defaults True (his
    actual confirmed preference) if the profile is missing the key."""
    return bool(config.profile().get("preferences", {}).get("willing_to_relocate", True))


def _profile_location_phrases() -> set[str]:
    """Lowercased city/state phrases identifying the applicant's REAL address."""
    addr = config.profile().get("address", {})
    city = str(addr.get("city", "") or "").strip().lower()
    state = str(addr.get("state", "") or "").strip().lower()
    phrases: set[str] = set()
    if city:
        phrases.add(city)
    if state:
        phrases.add(state)
        full = _US_STATE_NAMES.get(state.upper())
        if full:
            phrases.add(full)
    return phrases


def is_based_in_question(question: str) -> "re.Match[str] | None":
    """Match object if `question` is a bare 'are/do you based/located in
    <PLACE>?' screener question (else None). The `place` group is what to
    compare against the applicant's real address."""
    return _BASED_IN_QUESTION_RE.match((question or "").strip())


# US country synonyms, matched EXACTLY (never as a substring): the bare token
# "us" is a literal substring of "Australia"/"Russia", so a country compare
# MUST be whole-string equality on the letters-only normalization, not the
# loose substring match used for the (longer, safer) city/state phrases.
_US_COUNTRY_SYNONYMS = frozenset({
    "us", "usa", "unitedstates", "unitedstatesofamerica", "america",
    "theunitedstates", "usofa", "theus",
})


def _letters_only(s: str) -> str:
    return re.sub(r"[^a-z]", "", (s or "").lower())


def _profile_country_synonyms() -> set[str]:
    """Whole-string (letters-only) synonyms for the applicant's REAL country,
    for an EXACT country compare. Only expands the US synonym set when the
    configured country actually IS the US."""
    country = _letters_only(str(config.profile().get("address", {}).get("country", "")))
    syns: set[str] = set()
    if country:
        syns.add(country)
    if country in {"us", "usa", "unitedstates", "unitedstatesofamerica", "america"}:
        syns |= _US_COUNTRY_SYNONYMS
    return syns


def _place_matches_profile(place: str) -> bool:
    """True iff `place` (a city/region/country named in a based-in question) is
    the applicant's REAL location -- a plain factual compare, never a guess.
    Country is matched by EXACT letters-only equality (so "US" == his country
    but never matches "Australia"); city/state keep the looser substring compare
    (those phrases are long enough to be safe)."""
    place = (place or "").strip().lower()
    if not place:
        return False
    if _letters_only(place) in _profile_country_synonyms():
        return True
    return any(p == place or p in place or place in p
               for p in _profile_location_phrases())


# LIVE BUG (real captured Greenhouse form, "In what cities are you available
# to work?" -- a required MULTI-select city react-select): this question used
# to fall all the way through to the WILLINGNESS rule further below and
# resolve to a bare "Yes", which then either fabricated whichever city
# happened to be listed first (_snap_to_option's y/n-snap branch treats "Yes"
# as starting with "y" and grabs options[0]) or blanked outright -- either
# way a hint-hijack, never a real location answer. ROOT CAUSE: the
# willingness regex's `able to (?:work|commute|start|be present)` alternative
# was NOT word-bounded on its left edge, and "available" LITERALLY CONTAINS
# "able to" as a trailing substring ("avail-ABLE TO work") -- a plain,
# unanchored `re.search` happily matched inside it. That regex is now
# `\bable to ...` (see its definition below) so "available" can no longer
# satisfy it, but this dedicated branch is ALSO checked earlier and first so a
# cities/location-availability question is routed to a real location answer
# on its own terms, not merely by starving out one coincidental regex hit.
# the applicant is remote-preferred (preferences.remote_preferred) -> "Remote" is the
# truthful pick whenever it's a real listed option; else his actual
# configured city (address.city, "Anytown") if that EXACT city is listed;
# NEVER an arbitrary/nearby city guess -- unmatched, this abstains blank
# (-> honest needs_human).
# Requires a WORK/availability context near "cit(y|ies)" -- "available",
# "work(ing)", "open to", "willing", "located", "based", "prefer", "relocate" --
# so a work-location-availability question routes to a real location answer, but
# a plain "What is your current city?" (a location FIELD, wanting his actual
# city, not "Remote") is NOT hijacked.
_CITIES_AVAILABLE_RE = re.compile(
    r"\bcit(?:y|ies)\b[^?]{0,45}\b(?:available|work|working|open|willing|located|based|prefer|relocat|office)\b"
    r"|\b(?:available|work|working|open|willing|located|based|prefer|relocat)\b[^?]{0,45}\bcit(?:y|ies)\b",
    re.IGNORECASE,
)


def is_cities_available_question(question: str) -> bool:
    """True for "In what cities are you available to work?" and similar
    location-availability phrasings -- answered "Remote"/the applicant's real
    city via `_cities_available_answer`, NEVER a bare Yes/No (see the module
    comment above `_CITIES_AVAILABLE_RE` for the live hint-hijack this
    fixes)."""
    return bool(_CITIES_AVAILABLE_RE.search(question or ""))


def _cities_available_answer(options: list[str] | None) -> str:
    """Truthful answer for `is_cities_available_question`: "Remote" when it is
    a real listed option (the applicant is remote-preferred), else his actual
    configured city (address.city) if THAT EXACT city is listed, else ""
    (never an arbitrary/nearby city guess -> honest needs_human)."""
    p = config.profile()
    remote_preferred = bool(p.get("preferences", {}).get("remote_preferred"))
    city = str(p.get("address", {}).get("city", "") or "").strip()
    if not options:
        return "Remote" if remote_preferred else city
    if remote_preferred:
        for opt in options:
            if _norm_snap_key(opt) == _norm_snap_key("Remote"):
                return opt
    if city:
        for opt in options:
            if _norm_snap_key(opt) == _norm_snap_key(city):
                return opt
    return ""


# --------------------------------------------------------------------------- #
# "Are you currently a/an <Company> employee?" / "do you work at <Company>?" /
# "have you previously applied to / been employed by <Company>?" -- proven
# live (Twitch "Are you currently a Twitch employee?*", "Are you a current
# employee with Amazon or any Amazon subsidiary (outside of Twitch)?*",
# "Have you previously applied to Amazon or any Amazon subsidiary?*", "Have
# you previously been employed by Amazon or any Amazon subsidiary? *").
# the applicant's ONLY real employer on file (config/profile.yaml's
# screener_defaults.current_employer) is Example State University -- never the
# hiring company itself or any of its named affiliates -- so the truthful,
# grounded default for every one of these first-time-applicant questions is
# "No". Deterministic (no LLM), so this never depends on Ollama being up.
# --------------------------------------------------------------------------- #
_COMPANY_RELATIONSHIP_QUESTION_RE = re.compile(
    r"are you (?:currently\s+|presently\s+|now\s+)?(?:a\s+|an\s+)"
    r"(?:current\s+|former\s+)?[a-z0-9&.,'/() -]*?\bemployee\b|"
    r"have you (?:previously\s+|ever\s+)?been\s+employed\s+by|"
    r"have you (?:previously\s+|ever\s+)?applied\s+to|"
    r"do you (?:currently\s+|presently\s+)?work\s+(?:at|for)\b|"
    # "Are you currently or have you ever WORKED for/at <company>?" (proven live
    # on Airbnb). "worked at/for" names an EMPLOYER -- deliberately NOT "worked
    # with", which is a tool/skill question ("have you worked with PyTorch?").
    r"have you (?:currently\s+|ever\s+|previously\s+)*work(?:ed|ing)?\s+(?:at|for)\b|"
    r"are you (?:currently\s+)?(?:or\s+have\s+you\s+ever\s+)?work(?:ed|ing)?\s+(?:at|for)\b|"
    # "Do you confirm that you've been in your current role at Anduril for 9
    # Months?" (proven live, Anduril -- an INTERNAL-TRANSFER tenure question).
    # the applicant is EXTERNAL: he has never held a role AT the hiring company, so
    # this is exactly the same company-relationship fact as the others above,
    # just phrased as a TENURE confirmation rather than a plain employee/
    # worked-for question. Deliberately requires "current role/position AT
    # <company> ... for" -- distinct from a bare "current role"/"current
    # position" (that's the current-title hint further below) -- so only the
    # AT-THE-HIRING-COMPANY phrasing is caught here.
    r"confirm(?:ed)?\s+(?:that\s+)?you(?:'ve|\s+have)\s+been\s+in\s+(?:your\s+)?"
    r"current\s+(?:role|position)\s+at\s+[a-z0-9&.,'/() -]+?\s+for\b|"
    r"verify\s+(?:that\s+)?you(?:'ve|\s+have)\s+been\s+in\s+(?:your\s+)?"
    r"current\s+(?:role|position)\s+at\b",
    re.IGNORECASE,
)


def is_company_relationship_question(question: str) -> bool:
    """True if `question` asks whether the applicant is/was an employee of
    (or has previously applied to, or has been in a role at) the hiring
    company or a named affiliate -- including a tenure-confirmation phrasing
    ("confirm you've been in your current role at <Company> for N months")."""
    return bool(_COMPANY_RELATIONSHIP_QUESTION_RE.search(question or ""))


# --------------------------------------------------------------------------- #
# "CONFLICT OF INTEREST*" (proven live, Anduril, react-select Yes/No) --
# the applicant is not aware of any conflict of interest with any hiring company on
# file; a genuine conflict is the applicant's own to disclose, and none
# exists on file, so "No" is a truthful, grounded default (not a guess). A
# free-text variant ("Please describe any conflicts of interest") gets a
# plain, non-fabricating "None." -- never the why_interested bio dump.
# --------------------------------------------------------------------------- #
_CONFLICT_OF_INTEREST_RE = re.compile(r"conflicts?\s+of\s+interest", re.IGNORECASE)


def is_conflict_of_interest_question(question: str) -> bool:
    """True if `question` asks about a conflict of interest (see
    _CONFLICT_OF_INTEREST_RE's module comment for the truthful "No"/"None."
    default)."""
    return bool(_CONFLICT_OF_INTEREST_RE.search(question or ""))


def _conflict_of_interest_answer(options: list[str] | None) -> str:
    """Truthful conflict-of-interest answer: "No" (or the form's own negative/
    declining option) when options are offered, else the plain free-text
    "None." -- never the why_interested essay."""
    if not options:
        return "None."
    for o in options:
        if _is_negative(o):
            return o
    return ""


# --------------------------------------------------------------------------- #
# Visa-status POSSESSION sub-questions -- e.g. Truveta "Are you on a CPT/OPT/
# F1 Visa?*" -- distinct from the general sponsorship yes/no question above
# (this asks whether the applicant CURRENTLY HOLDS a specific dependent-visa
# status, not whether they need sponsorship). Grounded in the SAME profile
# fact used for the sponsorship answer: the applicant's work_authorization.
# requires_sponsorship is false, meaning he is not on (and has no need to be
# on) a visa status like these -- so "No" here is truthful, not a guess. If
# the profile ever flips requires_sponsorship to true, WHICH specific visa the
# applicant holds is not knowable from the profile, so this returns blank
# (needs_human) rather than fabricate a particular visa category.
# --------------------------------------------------------------------------- #
_VISA_POSSESSION_QUESTION_RE = re.compile(
    r"are you (?:currently\s+|now\s+)?(?:on|holding|in)\s+(?:an?\s+)?"
    r"(?:cpt|opt|f-?1|h-?1b|h-?4|tn|j-?1|l-?1)[a-z0-9/\s-]*\bvisa\b|"
    r"have you (?:previously\s+|ever\s+)?held\s+h-?1b\s+status|"
    r"had\s+an?\s+h-?1b\s+petition\s+approved",
    re.IGNORECASE,
)


def is_visa_possession_question(question: str) -> bool:
    """True if `question` asks whether the applicant currently HOLDS a
    specific dependent-visa status (F1/CPT/OPT/H1B/...), as opposed to the
    general "do you need sponsorship" question answered above."""
    return bool(_VISA_POSSESSION_QUESTION_RE.search(question or ""))


# --------------------------------------------------------------------------- #
# Genuinely UNANSWERABLE factual questions -- e.g. Twitch "How many years have
# you been active on the platform? *". The applicant has no real usage history
# on a third-party platform/site/app/service he does not use, and there is NO
# profile fact to ground an answer in. NEVER fabricate a number here (a made-up
# "3 years" would be a lie) -- return blank so the (required) control is left
# unfilled and surfaces honestly as needs_human, exactly like the no-truthful-
# answer demographic questions above.
# --------------------------------------------------------------------------- #
_UNANSWERABLE_ACTIVITY_DURATION_RE = re.compile(
    r"how\s+(?:many\s+years?|long)\b[^?]{0,80}\b"
    r"(?:active|used|been\s+(?:a\s+)?(?:user|member|viewer|subscriber|fan|follower))\b"
    r"[^?]{0,40}\b(?:platform|site|app|service|community|channel|network)\b",
    re.IGNORECASE,
)


def is_unanswerable_activity_duration_question(question: str) -> bool:
    """True if `question` asks how long/how many years the applicant has been
    active/used/a member of a third-party platform -- no truthful profile
    basis exists, so this must NEVER be answered with a fabricated number."""
    return bool(_UNANSWERABLE_ACTIVITY_DURATION_RE.search(question or ""))


# --------------------------------------------------------------------------- #
# SCREENER PREFERENCES -- top recurring required-question CLASSES resolved to
# a truthful, CONFIGURED default (config.screener_prefs(), from profile.yaml's
# `screener:` block) BEFORE the generic LLM/snap fallback. Each class below is
# matched by keyword/phrasing (not exact string), so a differently-worded but
# same-intent question still resolves the same truthful way. An unset/blank
# preference always falls through to "" (-> honest needs_human upstream) --
# this module NEVER guesses a value config.screener_prefs() doesn't have.
# --------------------------------------------------------------------------- #

# "How did you hear about this opportunity/role/job?" / "How did you hear
# about <Company>?" / "Referral source". Proven live (Gusto
# job-boards.greenhouse.io real capture): answer_custom_question used to
# return a hardcoded, unconfigured guess ("Company job board") that matched
# NO real option on the form, which then fed straight into _snap_to_option's
# fabrication bug (see FIX 11 there). Now answered from the applicant's own
# configured, truthful screener.how_heard preference -- every job here really
# is sourced from the hiring company's own job board, so "Company website" is
# the actual, factual answer, not a guess.
# LIVE BUG (Flatiron Health "Are you willing to relocate to the preferred
# primary location of the position?"): the bare, unbounded "referr" substring
# search matched INSIDE "prefeRRed" (p-r-e-f-e-RREFERR-... no word boundary
# needed for a plain substring search), hijacking a genuine willingness/
# relocation question into the "how did you hear" branch and answering it with
# the how-heard preference instead of "Yes". `\breferr` requires a WORD
# BOUNDARY immediately before "referr" -- "preferred" has no such boundary
# (its preceding character, "p", is itself a word character), so it no longer
# matches, while "referred"/"referral"/"referrer" (each starting their own
# word) still do.
_HOW_HEARD_RE = re.compile(
    r"(?:how|where) (?:did )?you (?:first |originally )?(?:hear|heard|find|found|learn|learned|come across|came across)|"
    r"\bsource\b.{0,20}\b(?:of|for) (?:this )?(?:application|opportunity|referral)|\breferr", re.IGNORECASE)


def is_how_heard_question(question: str) -> bool:
    """True if `question` asks how the applicant heard about the role/company
    or its referral source -- answered from screener.how_heard, never guessed."""
    return bool(_HOW_HEARD_RE.search(question or ""))


# LIVE BUG (real captured Greenhouse forms -- Samsara, Coinbase, Datadog):
# `screener.how_heard` is a GENERIC configured preference string ("Company
# website"), but each employer's REAL react-select spells its own-site option
# differently ("Samsara Careers Site" / "Career Page" / "Datadog's Careers
# Page" -- never the literal words "Company Website"). The generic
# `_snap_to_option` token-overlap match (see `_SNAP_GENERIC_TOKENS`) correctly
# REFUSES to snap onto these -- "company"/"website"/"career"/"site"/"page" are
# all deliberately-excluded generic job-board vocabulary, on purpose, so that
# an unrelated option like "Company Alumni Job Board or LinkedIn Group" (which
# shares only the single generic token "company") is never fabricated. That
# same safety guard, though, meant a GENUINELY correct company-site option was
# ALSO refused, blanking three real, simple, truthfully-answerable questions
# to needs_human. This dedicated matcher is the deliberate, narrow exception:
# it recognizes the SHAPE of a "this option denotes the employer's own site"
# option directly (career(s)+site/page, or company+website/site, or the
# employer's own name plus one of those words) rather than relying on shared
# vocabulary with the configured preference string. It is honesty-guarded on
# BOTH ends: (a) only ever consulted when the CONFIGURED preference itself
# actually denotes the company's own site (`_is_company_site_preference` --
# an applicant who genuinely heard about a role via LinkedIn/Indeed/referral
# instead is untouched by this and keeps the plain generic snap), and (b) it
# is a POSITIVE allowlist match (career/site/page/company/website SHAPE), so a
# channel the applicant never used -- LinkedIn, Indeed, Glassdoor, Reddit,
# BuiltIn, "University / Campus Recruiting", "Company Alumni Job Board or
# LinkedIn Group", Referral, Family/Friend, ... -- can never satisfy it and is
# never picked. Falls back to a literal "Other" option (still truthfully
# applicable: none of the listed CHANNELS is the real one, the applicant found
# it on the company's own site), else abstains blank (-> honest needs_human),
# exactly mirroring `_snap_to_option`'s own anti-fabrication tail.
def _how_heard_option_tokens(opt: str) -> set[str]:
    return set(re.findall(r"[a-z]+", (opt or "").lower()))


# ALLOWLIST, not denylist: an option is the hiring company's OWN site ONLY when
# every one of its word-tokens is either generic careers-site vocabulary or a
# token of the hiring company's own name. Any option carrying an UNRECOGNIZED
# token -- a third-party brand (Built In, Randstad, LinkedIn, Glassdoor), a
# school/event word (University, Career Fair), a homoglyph brand (non-ASCII
# letters), or anything else -- is rejected. A denylist of bad brands can never
# be complete (proven: "Built In" tokenizes to built/in, never "builtin";
# fullwidth "Ｌｉｎｋｅｄｉｎ" evades an ASCII tokenizer); this closes the whole class.
_HOW_HEARD_GENERIC_TOKENS = frozenset({
    "career", "careers", "site", "page", "company", "companys", "website",
    "web", "our", "the", "a", "an", "of", "s", "jobs", "job", "official",
    "homepage", "home", "portal", "directly", "careersite", "careerpage",
    "companywebsite", "companysite", "careerspage", "careerssite",
})
# An option must actually denote a web LOCUS (a page/site), not just say
# "company careers", AND carry a career/company ANCHOR (not just "page").
_HOW_HEARD_LOCUS_TOKENS = frozenset({
    "site", "page", "website", "web", "homepage", "home", "portal",
    "careersite", "careerpage", "companywebsite", "companysite",
    "careerspage", "careerssite",
})
_HOW_HEARD_ANCHOR_TOKENS = frozenset({
    "career", "careers", "company", "companys", "careersite", "careerpage",
    "companywebsite", "companysite", "careerspage", "careerssite",
})
_NON_ASCII_LETTER_RE = re.compile(r"[^\x00-\x7f]")


def _is_company_own_site_how_heard_option(opt: str, company: str = "") -> bool:
    """True ONLY if `opt` truthfully denotes the hiring company's OWN website/
    careers page: every token is generic careers-site vocabulary or a token of
    the company's own name, it names a web locus (site/page/website), and it
    carries a career/company anchor. Rejects any option with a foreign/brand
    token or non-ASCII letters -- so "Built In Careers Page", "Randstad Careers
    Site", "University Careers Site", "LinkedIn Careers Page", and homoglyph
    brands can never be read as the employer's own site."""
    if not opt or _NON_ASCII_LETTER_RE.search(opt):
        return False
    toks = _how_heard_option_tokens(opt)
    if not toks:
        return False
    allowed = _HOW_HEARD_GENERIC_TOKENS | _how_heard_option_tokens(company)
    if not toks <= allowed:
        return False  # carries an unrecognized (foreign/brand) token
    return bool(toks & _HOW_HEARD_LOCUS_TOKENS) and bool(toks & _HOW_HEARD_ANCHOR_TOKENS)


_COMPANY_SITE_PREFERENCE_RE = re.compile(
    r"\bcompany\b.{0,15}\b(?:website|site)\b", re.IGNORECASE)


def _is_company_site_preference(pref: str) -> bool:
    """True if the CONFIGURED screener.how_heard preference itself denotes the
    hiring company's own website/site (e.g. "Company website" -- the
    documented, expected phrasing in profile.example.yaml). Gates the
    company-site OPTION MATCHER above: an applicant configured with a
    DIFFERENT, equally truthful preference (e.g. "LinkedIn", "Referral") is
    never redirected onto a company-site option -- only the generic exact/
    substring snap runs for those."""
    return bool(_COMPANY_SITE_PREFERENCE_RE.search(pref or ""))


def _match_how_heard_company_option(options: list[str], company: str = "") -> str:
    """Pick the real how-heard OPTION that truthfully denotes the hiring
    company's own website/careers page/careers site, in the priority order
    documented above `_how_heard_option_tokens`: (1) career(s)+site/page or
    company+website/site SHAPE, (2) the company's own name plus one of those
    words, (3) a literal "Other" option, else (4) "" (-> honest
    needs_human). NEVER a specific channel (LinkedIn/Indeed/Referral/Alumni/
    University/...) the applicant didn't actually use."""
    # (1) The company's own site option -- allowlist-verified (every token is
    # generic careers-site vocabulary or the hiring company's own name). A
    # foreign look-alike listed ahead of a genuine option is REJECTED, so the
    # genuine one still wins regardless of order.
    for opt in options:
        if _is_company_own_site_how_heard_option(opt, company):
            return opt
    # (2) A literal "Other" (truthful: none of the listed CHANNELS is the real
    # one; he found it on the company's own site), else abstain -> needs_human.
    for opt in options:
        if opt.strip().lower() == "other":
            return opt
    return ""


# "What is your availability?" / "What is your desired start date?" / "When
# can you start?" -- the applicant graduates December 2026 and is not available
# full-time before then, so screener.availability ("December 2026") is the
# truthful, configured answer for the whole class of free-text phrasings.
_AVAILABILITY_QUESTION_RE = re.compile(
    r"\bavailability\b|\bavailable\s+(?:start\s+)?date\b|"
    r"when\s+(?:can|could|would|will)\s+you\s+(?:be\s+able\s+to\s+)?start|"
    r"when\s+(?:can|could|would|will)\s+you\s+be\s+available|"
    r"when\s+(?:are|will)\s+you\s+(?:be\s+)?available\s+to\s+(?:work|start|begin|join)|"
    r"(?:desired|expected|anticipated|target|earliest|preferred)\s+start\s*date|"
    r"start\s*date\s*(?:availability|preference)|"
    r"(?:earliest\s+)?date\s+(?:you\s+)?(?:can|could|are\s+able\s+to)\s+start|"
    # "When is the earliest you would want to start working with us?" (Goaly)
    r"\bearliest\b.{0,30}\b(?:start|begin|join)\b|"
    r"how\s+soon\s+(?:can|could|would)\s+you\s+(?:start|begin|join)",
    re.IGNORECASE,
)


def is_availability_question(question: str) -> bool:
    """True if `question` asks for the applicant's availability / desired
    start date (as a free-text/sentence question) -- answered from
    screener.availability, never guessed."""
    return bool(_AVAILABILITY_QUESTION_RE.search(question or ""))


# Some forms split "desired start date" into separate Month/Year sub-fields.
# A QUALIFIED label ("Desired start date month", "Expected start date year",
# ...) unambiguously means job availability, not education, so both
# sub-fields resolve from screener.start_date_month/year. A bare, UNQUALIFIED
# "Start date year" is deliberately left to the EXISTING, proven-live
# education-date handling above (is_edu_start_year_label) -- the applicant's real
# education start year (2025) and his real availability year (2026) legitimately
# differ, and every fixture captured so far for that exact bare label is an
# EDUCATION entry field, so overriding it here would risk turning an already-
# correct, tested answer into a wrong one. A bare "Start date month" is NOT
# claimed by anything else (education tracks only start/end YEAR, never
# month), so it safely resolves here even unqualified.
_AVAIL_START_MONTH_RE = re.compile(
    r"(?:desired|expected|anticipated|target|earliest|preferred|available)\s*"
    r"start\s*(?:date\s*)?month\b|"
    # Bare label, allowing trailing punctuation/required-marker noise
    # ("Start date month", "Start date month *", "Start date month:").
    r"^\s*start\s*(?:date\s*)?month\s*[:\-]?\s*\*?\s*$",
    re.IGNORECASE,
)
_AVAIL_START_YEAR_RE = re.compile(
    r"(?:desired|expected|anticipated|target|earliest|preferred|available)\s*"
    r"start\s*(?:date\s*)?year\b",
    re.IGNORECASE,
)


def is_availability_start_month_label(label: str) -> bool:
    """True for a "start date month" sub-field that (unqualified, or
    explicitly qualified as desired/expected/...) asks for the applicant's
    AVAILABILITY start month -- answered from screener.start_date_month."""
    return bool(_AVAIL_START_MONTH_RE.search(label or ""))


def is_availability_start_year_label(label: str) -> bool:
    """True for an explicitly QUALIFIED "desired/expected/... start date
    year" sub-field -- answered from screener.start_date_year. Deliberately
    does NOT match a bare, unqualified "Start date year" (see module comment
    above -- that stays the existing education-date answer)."""
    return bool(_AVAIL_START_YEAR_RE.search(label or ""))


# "What is your desired salary?" / "Salary expectations?" is already answered
# via field_values()['salary_expectation'], which now prefers the explicit
# screener.desired_salary preference (see field_values()) -- no separate
# detector needed here; the existing `salary|compensation` branch below covers
# it.

# "What are your (preferred) pronouns?" is already answered via
# field_values()['pronouns'], which now prefers screener.pronouns (falling
# back to the legacy screener_defaults.pronouns, then a derivation from
# eeo.gender) -- see field_values(). No separate detector needed here either;
# the existing `pronoun` branch/LABEL_HINT below covers it.

# "How many years of professional experience do you have?" / "Years worked
# professionally" -- there is no single objectively-true number to derive
# from the resume (unlike the ML-specific years_experience_ml fact, which is
# only ever used as LLM grounding, never answered deterministically), so this
# is answered from the CONFIGURED screener.years_professional_experience
# preference -- left blank in profile.yaml until the applicant confirms a
# real number, which resolves to "" (-> honest needs_human) rather than a
# fabricated figure.
_YEARS_PROFESSIONAL_EXPERIENCE_RE = re.compile(
    r"years?\s+(?:of\s+)?(?:total\s+|overall\s+|relevant\s+|professional\s+|"
    r"work(?:ing)?\s+)?experience\b|"
    r"how\s+many\s+years?\s+(?:have\s+you\s+)?work(?:ed)?\s+professionally|"
    r"years?\s+(?:have\s+you\s+)?worked\s+professionally",
    re.IGNORECASE,
)


# A yes/no THRESHOLD experience question ("Do you have 5+ years of experience?",
# "at least 3 years", "5 or more years") -- NOT a "how many years?" NUMBER field.
# The number handler must NOT claim these: it returns the (deliberately blank)
# configured years count, which blanks a yes/no control -> needs_human. A
# threshold is answered truthfully by the LLM instead (grounded: a new grad
# answers "No" to "5+ years").
_YEARS_YESNO_THRESHOLD_RE = re.compile(
    r"\b(?:do you have|have you|do you possess|are you)\b.*?\byears?\b|"
    r"\b(?:\d+\s*\+|\d+\s*(?:or more|plus)|at least\s+\d+|minimum\s+(?:of\s+)?\d+)"
    r"\s*years?\b",
    re.IGNORECASE)


# KILL SHOT #2 (adversarial audit): the "years of experience" NUMBER handler
# above is domain-BLIND -- it matched "years of experience with Kubernetes" /
# "years of experience with Rust" / "years of experience in accounting"
# exactly the same as a genuine TOTAL/OVERALL professional-experience
# question, and answered all of them with the applicant's confirmed TOTAL number
# ("3"). That is a fabricated lie whenever the named skill/technology/domain
# is one the applicant has ZERO real experience in. This handler must ONLY fire for a
# question about TOTAL/GENERAL/OVERALL professional (or work, or "relevant")
# experience with NO specific named skill/technology/domain object -- a
# question that names one (a SPECIFIC noun, not one of the generic totality
# qualifiers already baked into `_YEARS_PROFESSIONAL_EXPERIENCE_RE`) is left
# to abstain (fall through to an honest blank -> needs_human), NEVER guessed.
#
# Two shapes are detected:
#   - "experience (with|in|using|working with|programming in/with|
#     administering|managing) <object>"        (object AFTER "experience")
#   - "years (of)? <object> experience"          (object BEFORE "experience")
# A short run of filler words ("do you have", "does the candidate have") is
# tolerated between "experience" and the following preposition so realistic
# phrasing ("How many years of experience do you have with Kubernetes?")
# still abstains. A GENERIC qualifier (total/overall/relevant/professional/
# work(ing)/general/hands-on/prior/related/similar/industry/full-time/
# comparable/applicable/direct/paid) in the object position is explicitly
# EXCLUDED -- it is not a named skill, so "years of professional experience"
# / "relevant work experience" still resolve to the configured total number.
_YEARS_GENERIC_QUALIFIER = (
    r"total|overall|relevant|professional|work(?:ing)?|general|hands[- ]?on|"
    r"prior|related|similar|industry|full[- ]?time|comparable|applicable|"
    r"direct|paid"
)
# Grammatical filler that must NOT itself be mistaken for the skill/domain
# "word" in the pre-modifier ("years (of)? <word> experience") shape below --
# without this, the OPTIONAL "(?:of\s+)?" could simply go unconsumed and let
# "of" itself satisfy `[a-z][\w.+#/-]*`, so "years of experience" (bare,
# generic) would wrongly self-match as "years" + word="of" + " experience".
_YEARS_NON_OBJECT_WORD = (
    _YEARS_GENERIC_QUALIFIER + r"|of|the|a|an|in|with|using|your|this|that|"
    r"any|such|our|its|their"
)
_YEARS_FILLER = r"(?:\s+(?:do|does|you|have|has|possess|the|candidate)\b){0,3}"
_YEARS_SKILL_OBJECT_RE = re.compile(
    r"experience\b" + _YEARS_FILLER + r"\s+(?:with|in|using|working\s+with|"
    r"programming\s+(?:in|with)|administering|managing)\s+"
    r"(?!(?:" + _YEARS_GENERIC_QUALIFIER + r")\b)[a-z][\w.+#/-]*|"
    r"\byears?\s+(?:of\s+)?(?!(?:" + _YEARS_NON_OBJECT_WORD + r")\b)"
    r"[a-z][\w.+#/-]*\s+experience\b",
    re.IGNORECASE)


# A genuine NUMBER-of-years ask literally says "year(s)". Used to gate the
# skill-scoped-years ABSTAIN so it only fires on "how many years ..." questions,
# never on a free-text "describe your experience with X" prose question (which
# `_YEARS_SKILL_OBJECT_RE`'s "experience with <skill>" alternative also matches
# but which should keep the LLM-grounded path).
_YEARS_WORD_RE = re.compile(r"\byears?\b", re.IGNORECASE)


def _is_skill_scoped_years_question(question: str) -> bool:
    """True if a years-of-experience question names a SPECIFIC skill/
    technology/domain object (Kubernetes, Rust, accounting, Python, ...)
    rather than asking for TOTAL/GENERAL/OVERALL professional experience --
    see the module comment above `_YEARS_SKILL_OBJECT_RE`."""
    return bool(_YEARS_SKILL_OBJECT_RE.search(question or ""))


_ML_DOMAIN_RE = re.compile(
    # "building AI systems" (Joyful Health 2026-12-19): an optional build verb and a
    # trailing systems/models/applications noun around the same ML domains.
    r"^(?:(?:building|developing|designing)\s+)?"
    r"(?:(?:applied\s+)?machine\s+learning|ml|data\s+science|(?:applied\s+|data\s+)?analytics|"
    r"deep\s+learning|(?:applied\s+)?ai|artificial\s+intelligence|nlp|"
    r"natural\s+language\s+processing|llms?|large\s+language\s+models?|"
    r"statistical\s+model(?:l)?ing|ai/ml|ml/ai|data\s+analysis)"
    r"(?:\s+(?:systems?|models?|applications?|products?|solutions?))?$")


def _ml_domain_years(question: str) -> str:
    """Years of ML experience when a NUMBER-of-years question names only ML /
    data-science domains (each listed domain must be one of them); "" else."""
    q = " ".join((question or "").lower().split())
    if not re.search(r"\bhow\s+many\s+years?\b|\byears?\s+of\b", q) or _YEARS_YESNO_THRESHOLD_RE.search(q):
        return ""
    m = re.search(r"experience\b.{0,40}?\b(?:in|with|doing)\s+(.+?)[?.]*$", q)
    if not m:
        return ""
    items = [x.strip(" ,") for x in re.split(r",|\bor\b|\band\b|/(?=\s)", m.group(1)) if x.strip(" ,")]
    if not items or not all(_ML_DOMAIN_RE.match(x) for x in items):
        return ""
    prof = config.profile() or {}
    sd = prof.get("screener_defaults") or {} if isinstance(prof, dict) else {}
    return str(config.screener_prefs().get("years_experience_ml", "")
               or sd.get("years_experience_ml", "") or "").strip()


def is_years_professional_experience_question(question: str) -> bool:
    """True if `question` asks for a NUMBER of years of (professional/total/
    relevant/working) experience -- answered from the configured screener.
    years_professional_experience preference, blank (never guessed) if unset.
    A yes/no THRESHOLD ("Do you have 5+ years ...?") is deliberately NOT matched
    here (see _YEARS_YESNO_THRESHOLD_RE) so it falls through to a truthful LLM
    Yes/No instead of being blanked by the unset number. A question SCOPED to a
    specific named skill/technology/domain ("years of experience with
    Kubernetes") is ALSO deliberately NOT matched (see
    `_is_skill_scoped_years_question`) -- the confirmed TOTAL number is never
    a truthful answer to a domain-specific ask, so it falls through to an
    honest blank instead of a fabricated figure."""
    q = question or ""
    if _YEARS_YESNO_THRESHOLD_RE.search(q):
        return False
    if not _YEARS_PROFESSIONAL_EXPERIENCE_RE.search(q):
        return False
    return not _is_skill_scoped_years_question(q)


# --------------------------------------------------------------------------- #
# STANDARD application consent / acknowledgement (auto-accepted ONLY because the
# user explicitly opted in). Job forms increasingly render these as a required
# react-select ("I acknowledge that I have read ...", "Yes"/"No") rather than a
# checkbox, so leaving them blank wedged otherwise-complete applications into
# needs_human. We auto-affirm ONLY well-recognised, routine application
# consents, and a hard SUBSTANTIVE exclusion (checked FIRST) guarantees an
# unusual or materially-committing attestation is NEVER auto-accepted -- it
# falls through to an honest blank (-> needs_human) for the human to decide.
#
# Substantive/NEVER-auto-accept (proven live: Waymo's "...prohibits the use of
# ... artificial intelligence (AI) tools ... you acknowledge and agree to
# adhere to these guidelines" -- an AI must not click "no AI assistance" on the
# applicant's behalf): AI-assistance / outside-help policies, non-compete,
# background/credit/criminal checks, drug tests, arbitration / jury-waiver,
# and any explicit interview-conduct guideline.
# SUBSTANTIVE / NEVER-auto-accept (secondary safety net, checked FIRST). A
# denylist can never be COMPLETE against free-form ATS label text, so this is
# ONLY a backstop -- the real safety is the DELIBERATELY NARROW allowlist below
# (`_STANDARD_CONSENT_RE`). gavin-redteam proved a broad allow-rule minus a small
# denylist is inverted for safety, so the allowlist matches ONLY genuine
# privacy/data-processing + own-truthfulness consents, and this catches anything
# materially-committing that nonetheless mentions "privacy"/"certify" in passing
# (e.g. "terms of service AND privacy policy", "...true AND never a felony").
_SUBSTANTIVE_CONSENT_RE = re.compile(
    r"artificial intelligence|\bA\.?\s?I\.?\b|generative|\bllms?\b|chat\s?gpt|"
    r"gen\s?ai|outside assistance|unauthorized|third[- ]party resource|"
    r"interview process|(?:during|in) the interview|"
    r"non[- ]?compete|non[- ]?solicit|restrictive covenant|"
    r"non[- ]?disclos|confidential|proprietary|"
    r"intellectual property|\bip\b|invention|assign(?:ment|ed|s)?\b|"
    r"background (?:check|investigation|screen)|consumer report|credit check|"
    r"criminal|convict|felony|misdemeanor|"
    r"\bdrug\b|alcohol|substance|"
    r"arbitrat|waive|jury|class action|litigation|"
    r"terms of (?:service|use)|terms (?:and|&) conditions|terms of the offer|"
    r"code of conduct|at.?will|"
    r"record(?:ing|ed)?|monitor|surveil|"
    r"\bsms\b|text messag|texting|marketing|promotional|"
    r"reloc|opt.?(?:in|out)|"
    r"e-?sign|electronic signature|"
    r"medical (?:exam|history)",
    re.IGNORECASE)

# Routine application consents we DO auto-affirm -- a DELIBERATELY NARROW
# allowlist of only two purely-routine subjects: (a) the EMPLOYER'S handling of
# the applicant's data (privacy policy / data processing), and (b) the applicant
# certifying their OWN submitted information is truthful. NOTHING else. Anything
# outside this (terms of service, code of conduct, at-will, IP assignment,
# recording, SMS, relocation, background/drug/criminal, e-signature
# authorization, ...) defaults to blank -> needs_human, however routine its
# "acknowledge/agree" wording sounds. Replaced an earlier broad
# `acknowledge .* terms/policy` rule that gavin-redteam showed auto-affirmed
# binding ToS / IP / at-will / recording / SMS attestations.
#
# LIVE BUG (Snorkel "GDPR Disclosure *", single option ["Acknowledge/Confirm"]):
# a GDPR notice IS, in substance, exactly the same routine EU-privacy /
# data-protection disclosure this allowlist already auto-affirms for
# "privacy policy"/"data processing" wording, but the acronym "GDPR" (and its
# expansion / EU-specific phrasing) didn't match any of that vocabulary, so
# this fell through to a later, broader hint and answered with a work-
# authorization sentence instead of acknowledging the notice. `gdpr` (and the
# same "data protection notice/disclosure" phrasing this allowlist already
# recognizes for "data processing") are added here -- (a), not a new class.
_STANDARD_CONSENT_RE = re.compile(
    # (a) privacy / data-processing acknowledgement
    r"privacy (?:policy|notice|statement|agreement)|candidate privacy|"
    r"data (?:processing|protection|privacy)\b|"
    r"processed in accordance with|"
    r"process(?:ing|ed)? of (?:my )?(?:personal )?(?:data|information)|"
    r"\bgdpr\b|general data protection regulation|eu data protection|"
    r"data protection (?:notice|disclosure)|"
    # (b) truthfulness certification of the applicant's OWN information
    r"certif(?:y|ication)\b.{0,60}\b(?:true|correct|accurate|complete)\b|"
    r"\b(?:information|statements?|answers?|responses?)\b.{0,40}\btrue\b"
    r".{0,25}\b(?:correct|complete|accurate)\b|"
    r"to the best of my knowledge",
    re.IGNORECASE)


# "Do you (currently) reside within the continental/contiguous US?" -- answered
# Yes ONLY when the applicant's REAL profile state is actually in the continental
# US (the contiguous 48 + DC); Alaska/Hawaii/territories or an unknown state fall
# through to an honest blank (never a guessed Yes). Proven live on Lila Sciences'
# Greenhouse form.
_CONTINENTAL_US_RESIDENCE_RE = re.compile(
    r"resid(?:e|es|ing|ence|ent)?\b.{0,40}\b(?:continental|contiguous|"
    r"lower\s*48|mainland)\s+(?:united\s+states|u\.?\s*s\.?a?\.?)|"
    r"\b(?:continental|contiguous|lower\s*48|mainland)\s+(?:united\s+states|"
    r"u\.?\s*s\.?a?\.?)\b.{0,40}resid",
    re.IGNORECASE)
_NON_CONTINENTAL_STATES = {"AK", "HI"}  # Alaska/Hawaii are NOT continental


def is_continental_us_residence_question(question: str) -> bool:
    """True if `question` asks whether the applicant resides in the continental /
    contiguous United States (see _CONTINENTAL_US_RESIDENCE_RE)."""
    return bool(_CONTINENTAL_US_RESIDENCE_RE.search(question or ""))


# A question SHAPED like a consent/agreement/authorization (as opposed to a
# factual or preference question). Used with _SUBSTANTIVE_CONSENT_RE to detect a
# SUBSTANTIVE consent that must be left blank and never answered by the LLM.
#
# LIVE BUG (Coinbase "Please confirm receipt of the above linked Global Data
# Privacy Notice and US Arbitration Agreement." -- a COMBINED privacy+
# arbitration attestation that must stay needs_human, never auto-affirmed):
# none of the shapes above matched this "confirm receipt of ..." phrasing, so
# `is_substantive_consent` never fired despite `_SUBSTANTIVE_CONSENT_RE`
# plainly matching "arbitrat" -- the question fell all the way through to the
# free-text LLM fallback instead, which then NONDETERMINISTICALLY (depending
# on the local LLM's phrasing that run) sometimes got snapped onto the sole
# option's affirmative text by `_snap_to_option`'s single-candidate rule, a
# flaky, unacceptable path to auto-affirming a binding legal commitment.
# `\bconfirm(?:ing)?\s+receipt\b` is narrow and specific to this real
# attestation shape (an ordinary "Please confirm your email address" field
# does NOT say "confirm receipt", so it is untouched).
_CONSENT_SHAPE_RE = re.compile(
    r"\bconsent(?:ing)? to\b|\bagree(?:ing)? (?:to|that)\b|\backnowledg|"
    r"\bauthoriz|\bi certify\b|\bdo you accept\b|\bpermission to\b|"
    r"\bdo you permit\b|\bby (?:submitting|signing|applying|checking)\b|"
    r"\bopt[- ]?(?:in|out)\b|\bwilling to (?:sign|agree|consent)\b|"
    r"\bconfirm(?:ing)?\s+receipt\b",
    re.IGNORECASE)


# Consent to RECEIVE text-message / SMS / messaging updates about the job
# application (a recruiting opt-in, NOT an SMS verification code). the applicant opted to
# accept these (-> Yes): "in these type of scenario just click yes" (2026-08-04),
# re Abridge's "Yes - I consent to receiving text messages" checkbox. Distinct
# from classify.detect_sms_verification (a texted CODE we cannot service).
_TEXT_MESSAGE_CONSENT_RE = re.compile(
    r"(?:consent(?:ing)?|agree(?:ing)?|agreement|opt[- ]?in|permission|"
    r"willing)\s+to\s+receiv\w*\s+(?:.{0,20}?)?"
    r"(?:text\s+message|text|sms|whatsapp|messag\w*|notification)|"
    r"receiv\w*\s+(?:text\s+message|sms|whatsapp|text)\s+"
    r"(?:updates?|messages?|alerts?|notifications?|communications?)|"
    r"agree\w*\s+to\s+receiving\s+text|consent\w*\s+to\s+receiving\s+text",
    re.IGNORECASE)


def is_text_message_consent(question: str) -> bool:
    """True if `question` asks the applicant to consent to RECEIVE text-message /
    SMS / WhatsApp / messaging updates about their application (a recruiting
    opt-in). the applicant opted to accept these -> answered Yes. NOT an SMS verification
    code (see classify.detect_sms_verification)."""
    return bool(_TEXT_MESSAGE_CONSENT_RE.search(question or ""))


# Genuinely BINDING legal/financial commitments -- never auto-signed on the
# applicant's behalf even under the user's broad "acknowledge all necessary
# things" instruction (they authorize interview-conduct/policy acknowledgments,
# NOT a background-check authorization or a non-compete). Surfaced to the human.
_HARD_LEGAL_COMMITMENT_RE = re.compile(
    r"non[- ]?compete|non[- ]?solicit|restrictive covenant|"
    r"background (?:check|investigation|screen)|consumer report|credit check|"
    r"criminal|convict|felony|misdemeanor|"
    r"\bdrug\b|alcohol|substance (?:test|screen)|"
    r"arbitrat|waive|jury|class action|"
    r"intellectual property|invention|\bip\b assign|assign\w*.{0,25}invention|"
    # KILL SHOT #4 (adversarial audit): confidentiality/NDA and at-will
    # employment are ALSO genuinely BINDING legal commitments -- omitted here
    # even though `_SUBSTANTIVE_CONSENT_RE` (the separate consent/LLM guard)
    # already excludes them, which let `is_policy_compliance_acknowledgement`
    # (checked BEFORE `is_substantive_consent` in the answer branch) auto-
    # affirm "I acknowledge I am an at-will employee ..." / "... adhere to the
    # company confidentiality guidelines" as a routine policy ack. Added here
    # so the two exclusion lists agree and neither is ever auto-signed on the
    # applicant's behalf.
    r"non[- ]?disclos|confidential|proprietary|at.?will",
    re.IGNORECASE)

# A POLICY/PROCEDURAL acknowledgment the user opted to accept (2026-08-04:
# "i acknowledge all the things necessary"): agreeing to COMPLY with / ADHERE to
# an AI-usage / interview-conduct / code-of-conduct policy or guideline, or
# acknowledging a stated working arrangement (hybrid / in-office / onsite role).
# The applicant (a human) is committing to their OWN conduct -- distinct from a
# binding legal/financial commitment (_HARD_LEGAL_COMMITMENT_RE), which is never
# auto-accepted.
_POLICY_ACK_RE = re.compile(
    # "acknowledge/agree ... (comply with|adhere to|... | the policy/guidelines/
    # code of conduct/AI policy/rules/expectations)"
    r"(?:acknowledge|agree|understand|confirm|commit|read and acknowledge)\b.{0,80}"
    r"(?:comply with|complying with|adhere to|adhering to|abide by|abiding by|"
    r"follow(?:ing)?|conform to|"
    r"(?:the |these |our |this )?(?:ai\s+policy|artificial intelligence policy|"
    r"code of conduct|polic(?:y|ies)|guidelines?|rules|expectations|standards|"
    r"principles|interview (?:policy|guidelines|process)))\b|"
    # "acknowledge this is a hybrid/in-office/onsite role ... office/days/week"
    r"acknowledge\b.{0,60}\b(?:hybrid|in[- ]?office|on[- ]?site|onsite|remote)\b"
    r".{0,60}(?:role|position|office|days?|week)|"
    r"\bai\s+policy\b|artificial intelligence policy",
    re.IGNORECASE)


# "What is your highest level of education?" -- a DEGREE-LEVEL question (High
# School / Bachelor's / Master's / Doctorate), distinct from the education
# START/END YEAR sub-fields. Answered from screener.highest_education_level
# ("Master's Degree" -- the applicant's M.S.).
_HIGHEST_EDUCATION_RE = re.compile(
    r"highest\s+(?:level\s+of\s+education|(?:completed\s+)?degree|"
    r"educational?\s+(?:level|attainment|qualification))|"
    r"(?:level|degree)\s+of\s+education\s+(?:completed|attained|achieved)|"
    r"what\s+is\s+your\s+(?:highest\s+)?(?:education|degree)\s+level|"
    r"education\s+level\b",
    re.IGNORECASE)


# The "specify your school" TEXT field revealed after selecting "Other" in a
# school/university dropdown -> the configured school (screener.school_when_other,
# "Caldwell University"). Distinct from the school react-select itself.
_SCHOOL_SPECIFY_RE = re.compile(
    r"(?:please\s+)?(?:specify|enter|type|provide|state|write)\b.{0,30}"
    r"(?:school|university|college|institution|alma\s*mater)|"
    r"(?:school|university|college|institution)\s+name\b|"
    r"name\s+of\s+(?:your\s+)?(?:school|university|college|institution)|"
    r"if\s+(?:other|not\s+listed|your\s+.{0,20}not\s+listed)\b.{0,40}"
    r"(?:school|university|college|institution)|"
    r"(?:school|institution)\s+not\s+listed",
    re.IGNORECASE)


def is_school_specify_question(question: str) -> bool:
    """True for the 'specify/enter your school' text field revealed after picking
    'Other' in a school dropdown -> screener.school_when_other."""
    return bool(_SCHOOL_SPECIFY_RE.search(question or ""))


def is_highest_education_level_question(question: str) -> bool:
    """True if `question` asks for the applicant's HIGHEST level of education /
    degree (High School / Bachelor's / Master's / Doctorate), answered from
    screener.highest_education_level. NOT an education start/end YEAR field."""
    return bool(_HIGHEST_EDUCATION_RE.search(question or ""))


# LIVE BUG (14x in the backlog, PROVEN blank -- real captured option lists,
# e.g. Stripe's ['B.A./ M.S.', 'M.A./ M.S.', 'Ph.D'] and another form's
# ['B.S.', 'M.S.', 'Ph.D', 'None']): the plain config string
# ("Master's Degree") shares NO exact/substring/overlapping TOKEN with an
# abbreviated option like "M.A./ M.S." (`_snap_to_option`'s token-overlap
# pass tokenizes on `[a-z]+`, so "master"/"degree" never overlaps "m"/"a"/
# "s"), so every match strategy failed and the field was left genuinely
# blank -> needs_human on a question we CAN truthfully answer.
#
# FIX: resolve the configured degree to a comparable LEVEL RANK (Doctorate >
# Master's > Bachelor's > Associate's > High School), do the same for each
# offered OPTION (recognizing standard abbreviations -- "M.S."/"M.A."/
# "M.A./ M.S."/"MSc"/"Master's"/"Master of ..."/"Graduate degree" all denote
# Master's; "B.S."/"B.A."/"B.A./ B.S."/"Bachelor's"/"Bachelor of ..."/
# "Undergraduate degree" all denote Bachelor's; "Ph.D"/"PhD"/"Doctorate"/
# "Doctoral" all denote Doctorate), and pick whichever option denotes the
# SAME level. NEVER OVERCLAIM: if no option is AT his actual level, pick the
# highest option STRICTLY BELOW it (a degree he genuinely also holds, e.g.
# Bachelor's when only High School/Bachelor's are offered and he's really a
# Master's) -- never a higher, unearned degree; abstain (blank) if the form
# offers nothing at or below his level either.
_DOCTORATE_LEVEL_RE = re.compile(r"\bphd\b|doctorate|doctoral", re.IGNORECASE)
_MASTERS_LEVEL_RE = re.compile(
    # `\bgraduate\s+degree\b` (word-bounded on the LEFT) so "Undergraduate
    # degree" is never mistaken for a Master's -- "undergraduate" contains
    # "graduate" as a trailing substring with NO word boundary between the
    # "r" and the "g", so an unbounded `graduate\s+degree` would wrongly
    # match inside it.
    r"\bms\b|\bma\b|\bmsc\b|master'?s?\b|master\s+of\b|\bgraduate\s+degree\b",
    re.IGNORECASE)
_BACHELORS_LEVEL_RE = re.compile(
    r"\bbs\b|\bba\b|bachelor'?s?\b|bachelor\s+of\b|undergraduate\s+degree",
    re.IGNORECASE)
_ASSOCIATE_LEVEL_RE = re.compile(r"associate'?s?\b", re.IGNORECASE)
_HIGH_SCHOOL_LEVEL_RE = re.compile(
    r"high\s*school|\bged\b|secondary\s+school", re.IGNORECASE)

# Checked doctorate-first (highest) so "Ph.D" is never mistaken for a
# Master's, and the rest in descending order so a combined option string
# ("B.A./ M.S.") -- not one of the real captured lists, but possible --
# resolves to its HIGHEST denoted level, same as a human reading it would.
_EDU_LEVEL_RANK_RULES: "tuple[tuple[re.Pattern[str], int], ...]" = (
    (_DOCTORATE_LEVEL_RE, 4),
    (_MASTERS_LEVEL_RE, 3),
    (_BACHELORS_LEVEL_RE, 2),
    (_ASSOCIATE_LEVEL_RE, 1),
    (_HIGH_SCHOOL_LEVEL_RE, 0),
)


def _degree_level_rank(text: str) -> int | None:
    """Map a degree-level string (the configured
    screener.highest_education_level OR a dropdown OPTION, including common
    abbreviations like "M.S."/"M.A./ M.S."/"B.S."/"Ph.D") to a comparable rank
    (Doctorate=4 > Master's=3 > Bachelor's=2 > Associate's=1 > High School=0),
    or None when the text names no recognizable degree level ("None",
    "Other", "Prefer not to say", ...).

    Periods are stripped before matching so an abbreviation like "M.S." or
    "Ph.D" becomes a single bounded word ("MS"/"PhD") that a `\\b...\\b`
    regex can match cleanly -- with the periods left in, `\\b` fails right
    after the trailing period (both neighboring characters are non-word), so
    the same regex would silently never match "M.S." at all.
    """
    cleaned = (text or "").replace(".", "")
    for pattern, rank in _EDU_LEVEL_RANK_RULES:
        if pattern.search(cleaned):
            return rank
    return None


def highest_education_answer(configured: str, options: list[str] | None) -> str:
    """Truthful highest-level-of-education answer for a High School/
    Associate's/Bachelor's/Master's/Doctorate-style question, given the
    applicant's configured level (`configured`, e.g. "Master's Degree") and
    the form's real OPTION list.

    Picks whichever option denotes the SAME level as `configured` (see
    `_degree_level_rank`'s module comment for the abbreviation/synonym
    mapping) -- so "Master's Degree" correctly resolves to "M.A./ M.S." or
    "M.S." even though neither shares an exact/substring/token match with the
    plain config string. NEVER overclaims: if no option is AT his actual
    level, returns the highest option STRICTLY BELOW it (truthfully also
    held); abstains (returns "") only if the form offers nothing at or below
    his level. Falls back to the raw `configured` string (for `_snap_to_option`
    to do its best with) when there are no options, or when `configured`
    itself doesn't name a recognizable level (a config problem, not something
    to silently abstain on).
    """
    if not options:
        return configured
    user_rank = _degree_level_rank(configured)
    if user_rank is None:
        return configured
    ranked = [(opt, _degree_level_rank(opt)) for opt in options]
    for opt, rank in ranked:
        if rank == user_rank:
            return opt
    below = [(opt, rank) for opt, rank in ranked
             if rank is not None and rank < user_rank]
    if below:
        return max(below, key=lambda pair: pair[1])[0]
    return ""


# LIVE BUG (Verkada "What is your major GPA (on a 4.0 scale) for your most
# recent degree program?*" -- also "cumulative GPA" / "GPA on a 4.0 scale" /
# "What is your GPA?"): a `type="number"`-style GPA field used to fall
# through to the generic free-text/essay branch, which produced an LLM
# sentence ("My major GPA for my M.S. ... is 4.0.") instead of the bare
# numeric value the control actually needs. Answered from
# screener.gpa (the applicant's real, confirmed MOST RECENT degree GPA, "4.0") --
# blank (never a guessed number) if unset.
_GPA_QUESTION_RE = re.compile(r"\bgpa\b|grade\s*point\s*average", re.IGNORECASE)


def is_gpa_question(question: str) -> bool:
    """True if `question` asks for the applicant's GPA (major/cumulative,
    any scale wording) -- answered from screener.gpa, never guessed."""
    return bool(_GPA_QUESTION_RE.search(question or ""))


# KILL SHOT #1 (adversarial audit): `is_gpa_question` alone always answered
# screener.gpa -- the applicant's MOST-RECENT (M.S., Example State) GPA, 4.0 -- even
# when the question explicitly asks about his UNDERGRADUATE (Caldwell
# University) degree, whose real GPA is a DIFFERENT, true number: 3.55. Typing
# 4.0 for an undergrad-qualified question would submit a false number under
# the applicant's real name. The GPA question is now routed by degree qualifier:
#   - explicitly UNDERGRADUATE / bachelor's / B.S. / B.A.  -> screener.
#     undergraduate_gpa (3.55)
#   - explicitly GRADUATE / master's / M.S. / current(-program) / most-recent
#     -> screener.gpa (4.0)
#   - a CROSS-DEGREE ask ("cumulative GPA across all degrees", "combined
#     GPA", "overall GPA across all schools") has NO single truthful number --
#     NEVER averaged/blended; left blank (-> needs_human)
#   - a bare, unqualified "What is your GPA?" defaults to the MOST-RECENT
#     degree (screener.gpa, 4.0) -- the standard interpretation.
# Checked in this order (cross-degree FIRST) so a sentence mentioning BOTH
# "undergraduate" and "graduate" ("cumulative GPA across all degrees,
# undergraduate and graduate") is correctly treated as cross-degree, not
# accidentally routed to one specific degree.
_UNDERGRAD_GPA_RE = re.compile(
    r"undergrad(?:uate)?\b|\bbachelor'?s?\b|\bb\.?\s?s\.?\b|\bb\.?\s?a\.?\b",
    re.IGNORECASE)
_GRADUATE_GPA_RE = re.compile(
    r"\bgraduate\b|\bmaster'?s?\b|\bm\.?\s?s\.?\b|\bcurrent(?:ly)?\b|"
    r"most[- ]recent|current\s+program",
    re.IGNORECASE)
_CROSS_DEGREE_GPA_RE = re.compile(
    r"across\s+all\s+(?:degrees|schools|institutions|programs)|"
    r"combined\s+gpa\b|\bgpa\b.{0,15}combined|"
    r"\bboth\s+degrees\b|\ball\s+degrees\b|"
    r"across\s+.{0,40}?\bstudies\b",
    re.IGNORECASE)

# FIX 2 (gavin-redteam re-attack): the phrase-level regex above only ever
# caught "across all (degrees|schools|institutions|programs)" and adjacent
# "combined GPA" -- it missed a single GPA question that names BOTH degree
# levels without one of those exact phrasings ("GPA (undergraduate and
# graduate combined)?", "combined undergraduate and graduate GPA",
# "cumulative GPA (undergraduate and graduate)", "total GPA across your
# Bachelor's and Master's", "GPA across your undergraduate and graduate
# studies"), each of which still wrongly fell through to the single-degree
# undergrad/graduate branches and returned one false number. The general
# rule (checked in `_is_cross_degree_gpa_question`, BEFORE the undergrad/
# graduate qualifier branches): a question naming BOTH an undergraduate-level
# marker (undergraduate/undergrad/bachelor's/B.S./B.A.) AND a graduate-level
# marker (graduate/master's/M.S./M.A. -- NOT the broader `_GRADUATE_GPA_RE`,
# whose "current"/"most-recent" fallback wording would false-positive as a
# "graduate marker" on an otherwise plain undergrad-only question) has no
# single truthful number and must be blank, same as the explicit
# "both degrees"/"all degrees"/"across ... studies" phrasings above.
_GRAD_LEVEL_MARKER_RE = re.compile(
    r"\bgraduate\b|\bmaster'?s?\b|\bm\.?\s?s\.?\b|\bm\.?\s?a\.?\b",
    re.IGNORECASE)


def _is_cross_degree_gpa_question(question: str) -> bool:
    """True if a GPA question spans MULTIPLE degrees with no single truthful
    answer (e.g. "cumulative GPA across all degrees", "combined GPA",
    "overall GPA across all schools", "GPA (undergraduate and graduate
    combined)", "total GPA across your Bachelor's and Master's") -- never
    averaged/blended into an invented number; left blank (-> needs_human)."""
    q = question or ""
    if _CROSS_DEGREE_GPA_RE.search(q):
        return True
    return bool(_UNDERGRAD_GPA_RE.search(q) and _GRAD_LEVEL_MARKER_RE.search(q))


def _is_undergraduate_gpa_question(question: str) -> bool:
    """True if a GPA question is explicitly qualified to the UNDERGRADUATE /
    Bachelor's degree -- answered from screener.undergraduate_gpa (3.55),
    NEVER the graduate screener.gpa (4.0)."""
    return bool(_UNDERGRAD_GPA_RE.search(question or ""))


def _is_graduate_gpa_question(question: str) -> bool:
    """True if a GPA question is explicitly qualified to the GRADUATE /
    Master's / current(-program) / most-recent degree -- answered from
    screener.gpa (4.0)."""
    return bool(_GRADUATE_GPA_RE.search(question or ""))


def _race_answer(options: list[str] | None) -> str:
    """Truthful race/ethnicity answer. On a GRANULAR dropdown that lists specific
    Asian sub-groups (Central/East/South/Southeast Asian) but no plain "Asian",
    return the applicant's confirmed sub-group (eeo.race_detailed -> "South
    Asian") so it snaps to that exact option -- never the wrong one via an
    "Asian" substring hitting "Central Asian". A plain form (an "Asian" option)
    gets eeo.race_ethnicity ("Asian"). Falls back to the plain value.
    """
    vals = field_values()
    plain = (vals.get("race", "") or "").strip()
    detailed = (vals.get("race_detailed", "") or "").strip()
    if options:
        low = [(o or "").strip().lower() for o in options]
        has_plain = any(o == plain.lower() for o in low)
        # granular form (a sub-group option present) with NO plain "Asian": return
        # the FULL matching option text so the snap is exact and never a substring
        # mis-hit ("Asian" -> "Central Asian").
        if detailed and not has_plain:
            for o in options:
                if detailed.lower() in (o or "").lower():
                    return o
            # A single grouped option "Asian (East, South, and Southeast)":
            # the plain group whose parenthetical names his sub-region.
            sub = detailed.lower().replace(plain.lower(), "").strip()
            for o in options:
                ol = (o or "").strip().lower()
                if plain and ol.startswith(plain.lower() + " (") and sub and \
                        re.search(rf"\b{re.escape(sub)}\b", ol):
                    return o
    return plain or detailed


# Seasonal availability: month -> season for a "Winter/Spring/Summer/Fall <year>"
# start-date dropdown. December graduation -> "Winter <year>" (Dec is winter).
_MONTH_TO_SEASON = {
    "january": "Winter", "february": "Winter", "december": "Winter",
    "march": "Spring", "april": "Spring", "may": "Spring",
    "june": "Summer", "july": "Summer", "august": "Summer",
    "september": "Fall", "october": "Fall", "november": "Fall",
}
_SEASON_OPTION_RE = re.compile(r"\b(winter|spring|summer|fall|autumn)\b\s*\d{4}",
                               re.IGNORECASE)


def _seasonal_availability_option(options: list[str] | None) -> str:
    """For a start-date dropdown offering SEASON+YEAR options ("Winter 2026",
    "Spring 2027"), return the season+year matching the configured start month/
    year (December 2026 -> "Winter 2026"). "" if the options aren't seasonal or
    the profile month/year is unset (never a guess)."""
    if not options or not any(_SEASON_OPTION_RE.search(o or "") for o in options):
        return ""
    scr = config.screener_prefs()
    month = (scr.get("start_date_month", "") or "").strip().lower()
    year = (scr.get("start_date_year", "") or "").strip()
    season = _MONTH_TO_SEASON.get(month, "")
    if not season or not year:
        return ""
    return f"{season} {year}"


def _work_auth_status_option(options: list[str] | None) -> str | None:
    """The work-authorization STATUS option matching the profile: authorized to
    work WITHOUT needing sponsorship (work_authorization.requires_sponsorship is
    false), e.g. "I am authorized to work for any employer". Returns None if no
    option clearly means that (never guesses a visa/sponsorship status).
    """
    if not options:
        return None
    if str(field_values().get("requires_sponsorship", "")).strip().lower() != "no":
        return None  # profile needs sponsorship -> don't claim "any employer"
    for o in options:
        ol = (o or "").lower()
        if re.search(r"authori[sz](?:ed|ation).{0,30}(?:any\s+employer|without|"
                     r"do(?:es)?\s*n[o']?t\s+require|no\s+sponsor)", ol):
            return o
    # A bare "I am authorized to work ..." with no sponsorship/visa caveat.
    for o in options:
        ol = (o or "").lower()
        if re.search(r"\bauthori[sz]ed to work\b", ol) and not re.search(
                r"sponsor|visa|require|not\s+authori[sz]ed|status|unknown", ol):
            return o
    return None


def is_policy_compliance_acknowledgement(question: str) -> bool:
    """True for a POLICY / interview-conduct / working-arrangement acknowledgment
    the user opted to accept (AI-usage policy, code of conduct, "comply with
    these guidelines", "acknowledge this is a hybrid role") -> answered
    affirmatively. A genuinely binding legal/financial commitment
    (_HARD_LEGAL_COMMITMENT_RE: background check, non-compete, IP assignment,
    arbitration, drug test, confidentiality/NDA, at-will employment) is
    excluded FIRST and never auto-accepted."""
    q = question or ""
    if _HARD_LEGAL_COMMITMENT_RE.search(q):
        return False
    return bool(_POLICY_ACK_RE.search(q))


def is_substantive_consent(question: str) -> bool:
    """True if `question` is a consent/agreement/authorization that is ALSO
    substantive (background/drug/credit check, non-compete, arbitration,
    AI-assistance policy, marketing opt-in, IP assignment, ...). Such a question
    must resolve to a BLANK (-> needs_human) and must NEVER be answered by the
    LLM fallback -- the user opted in to auto-affirm only ROUTINE consents (see
    is_standard_consent_acknowledgement). Without this, re-enabling the LLM would
    let it answer "Yes" to "Do you consent to a background check?" and defeat the
    substantive-consent protection."""
    q = question or ""
    return bool(_CONSENT_SHAPE_RE.search(q) and _SUBSTANTIVE_CONSENT_RE.search(q))


def is_standard_consent_acknowledgement(
        question: str, options: list[str] | None = None) -> bool:
    """True ONLY for a genuinely ROUTINE application consent the user opted in to
    auto-affirm: (a) a privacy-policy / data-processing acknowledgement, or (b)
    the applicant certifying their OWN submitted information is truthful. The
    allowlist (`_STANDARD_CONSENT_RE`) is deliberately narrow; a SUBSTANTIVE or
    unusual attestation is additionally excluded by `_SUBSTANTIVE_CONSENT_RE`
    (checked FIRST). Everything else -> False -> honest blank -> needs_human, so
    a materially-committing term is never auto-accepted on the applicant's
    behalf. Hardened per gavin-redteam (allowlist-first, not denylist-first).

    LIVE BUG (Lyft "Please review the linked document:*", a required
    react-select whose SOLE option reads "I acknowledge that I have read and
    understood the terms of the Lyft Candidate Privacy Notice."): the QUESTION
    label itself carries none of `_STANDARD_CONSENT_RE`'s usual privacy
    vocabulary -- the disclosure it's actually acknowledging lives entirely in
    the one option's text -- so this always fell through to an honest-but-
    wrong blank. When `options` names EXACTLY ONE non-declining choice (the
    clear acknowledgment option, not a Yes/No pair), that option's text is
    folded into BOTH the substantive-exclusion check and the allowlist check
    below, so a privacy notice surfaced only through its option text is still
    recognized. This is NOT a loophole for a binding combined attestation:
    Coinbase's real "...Global Data Privacy Notice and US Arbitration
    Agreement..." option still contains "arbitrat", which
    `_SUBSTANTIVE_CONSENT_RE` catches in the SAME combined text, so that one
    correctly stays excluded -> needs_human."""
    q = question or ""
    combined = q
    if options:
        non_decline = [o for o in options
                       if o and not _CONSENT_DECLINE_RE.search(o.strip())]
        if len(non_decline) == 1:
            combined = f"{q} {non_decline[0]}"
    if _SUBSTANTIVE_CONSENT_RE.search(combined):
        return False
    return bool(_STANDARD_CONSENT_RE.search(combined))


# LIVE BUG (Flatiron Health "NOTE TO CALIFORNIA RESIDENTS:" control, required,
# blanked to needs_human): the CA/CCPA privacy-notice HEADING itself carries
# none of `_STANDARD_CONSENT_RE`'s usual "privacy policy/notice"-style
# vocabulary (the actual disclosure text lives in a linked/collapsed block the
# short form label doesn't repeat), so `is_standard_consent_acknowledgement`
# never fires even though this is, in substance, exactly the same routine
# privacy-notice acknowledgment the user opted to auto-affirm ("privacy" ->
# standard consent). Deliberately NARROW: matched by the CA-privacy-notice
# HEADING wording only ("note to california residents" / "california consumer
# privacy [act]" / "CCPA"), never a generic catch-all.
_CA_RESIDENT_NOTICE_RE = re.compile(
    r"note to california residents|california consumer privacy|\bccpa\b",
    re.IGNORECASE)


def is_ca_resident_notice(question: str) -> bool:
    """True for the CCPA / "NOTE TO CALIFORNIA RESIDENTS:" privacy-notice
    acknowledgment heading (proven live on Flatiron Health) -- a routine
    privacy disclosure, answered the same affirmative way as
    is_standard_consent_acknowledgement's privacy-policy branch."""
    return bool(_CA_RESIDENT_NOTICE_RE.search(question or ""))


_CONSENT_DECLINE_RE = re.compile(
    r"\bno\b|decline|disagree|do not|don'?t|prefer not|i have not|i haven'?t|"
    r"reject|refuse|\bopt.?out\b|cancel|dismiss|\bwithout\b|unable",
    re.IGNORECASE)
_CONSENT_AFFIRM_RE = re.compile(
    r"acknowledg|i have read|read and|i agree|i understand|i certify|i consent|"
    r"^\s*yes\b|^\s*i do\b|confirm",
    re.IGNORECASE)


def affirmative_consent_option(options: list[str] | None) -> str:
    """The affirmative choice for a standard consent control, or "" if none can
    be picked confidently (-> honest blank). Never returns a decline/No."""
    if not options:
        return "Yes"
    for o in options:
        ol = (o or "").strip()
        if _CONSENT_AFFIRM_RE.search(ol) and not _CONSENT_DECLINE_RE.search(ol):
            return o
    # A single non-declining option IS the affirmative (e.g. "I acknowledge ...").
    non_decline = [o for o in options
                   if o and not _CONSENT_DECLINE_RE.search(o.strip())]
    if len(non_decline) == 1:
        return non_decline[0]
    for o in options:
        if (o or "").strip().lower() == "yes":
            return o
    return ""


# --------------------------------------------------------------------------- #
# "Do you have experience in <confirmed domain>?"  ->  a truthful, RELIABLE Yes.
#
# This is the ONLY place such a question is answered deterministically, and it
# is deliberately NARROW to preserve the honesty invariant (never fabricate an
# answer). gavin-redteam proved a loose version fabricates in realistic ways;
# every guard below maps to one of those attacks:
#
#   * INTERROGATIVE LEAD required ("do you have"/"have you"/"do you possess"/
#     "do you bring") -> an imperative prompt ("Describe your risk-modeling
#     experience") never yields a nonsensical "Yes".
#   * The confirmed domain must be the DIRECT OBJECT of "experience/background/
#     expertise (in|with|using|...) <domain>", WORD-BOUNDED. This rejects:
#       - buried-clause hijacks ("experience managing teams that build risk
#         models", "experience deploying risk models to production",
#         "experience auditing third-party risk models") -- the skill actually
#         asked about (managing/deploying/auditing) is NOT the confirmed domain;
#       - possessive/product familiarity ("experience with our risk model" --
#         "our" is not allowed filler, so it never matches) -- asks about the
#         employer's product, not the applicant's domain experience;
#       - substring bleed ("b|riskModel", "aste|risk models", "f|risk") -- the
#         \b word boundary makes "risk model"/"risk data science" match only as
#         whole words.
#   * NEGATION / hypothetical rejected ("no experience", "lack", "do not have",
#     "without", "never", "if not", "willing to learn") -> no false "Yes, I have
#     no experience".
#
# A remaining honesty risk is handled at the CALL SITE, not here: even a bare
# "Yes" for a genuinely confirmed domain must NOT be snapped up into a GRADED
# option ("Yes, extensive experience" / "expert level") -- that would fabricate
# an EXTENT the applicant never confirmed. answer_custom_question therefore only
# commits the "Yes" when a PLAIN yes/no option exists (or the field is
# free-text); a graded dropdown resolves to an honest blank (-> needs_human).
# --------------------------------------------------------------------------- #
_EXPERIENCE_LEAD_RE = re.compile(
    r"\b(?:do you have|have you(?:\s+ever)?|do you possess|do you bring)\b",
    re.IGNORECASE)

# Negated / hypothetical framings under which a flat "Yes" would be false.
_EXPERIENCE_NEGATION_RE = re.compile(
    r"\bno experience\b|\block\b|\black(?:s|ing)?\b|\bdo(?:es)? not have\b|"
    r"\bdon'?t have\b|\bwithout\b|\bnever\b|\bif not\b|\bwilling to learn\b|"
    r"\binterested in learning\b|\bwould you like to\b",
    re.IGNORECASE)

# Filler allowed between the "experience in/with" preposition and the domain.
# Deliberately EXCLUDES bare "the" and any possessive (our/your/their/its): a
# bare "the"/possessive right before the domain signals a SPECIFIC product
# ("experience with the risk model our team uses", "... our risk model") rather
# than the applicant's general domain experience, so it must NOT match.
_EXP_FILLER = r"(?:a\s+|an\s+|field\s+of\s+|area\s+of\s+|the\s+field\s+of\s+|the\s+area\s+of\s+)?"
# Optional gerund between "experience" and the preposition, so "experience
# WORKING with ML" / "experience BUILDING NLP pipelines" / "experience
# DEVELOPING deep learning models" resolve the same as bare "experience with X".
_EXP_PREP = (r"(?:\s+(?:independently|hands-on))?"
             r"(?:\s+(?:working|building|develop\w*|design\w*|using|train\w*|"
             r"applying|leveraging|deploying|programming|coding)"
             r"(?:\s+and\s+(?:building|develop\w*|train\w*|deploying))?)?"
             r"(?:\s+(?:in|with|using|around|on|of|for|at))?\s*")

# FIX 10 (Con #5, adversarial audit): a confirmed GENERIC domain ("risk
# modeling", "risk model") must NOT auto-Yes when it is a modifier of a
# DIFFERENT, more specific specialization the applicant never confirmed --
# proven: "risk modeling for credit derivatives" and "risk model validation"
# wrongly matched the plain "risk modeling"/"risk model" confirmation. Two
# narrowing shapes immediately AFTER the matched domain are checked:
#   - a trailing "for <noun>" SCOPE ("... for credit derivatives") -- but NOT
#     "for <N> years" (a common, truthful DURATION filler, e.g. "experience in
#     risk modeling for 5 years"), which must still resolve to a plain Yes.
#   - a narrowing SUFFIX word directly appended to the domain ("validation",
#     "governance", "audit(ing)", "attestation", "methodology", "development")
#     -- "risk model validation"/"risk modeling methodology" is a distinct
#     specialization from plain "risk model"/"risk modeling" (gavin-redteam
#     re-attack, live: "risk modeling methodology" wrongly matched the plain
#     "risk modeling" confirmation and reached a "Yes" -- "methodology" and
#     "development" added to this suffix list to close that gap).
# Either narrowing -> this domain is skipped (not returned); if no confirmed
# domain matches without narrowing, the question falls through to the
# existing snap/LLM path (an honest blank -> needs_human), never a fabricated
# Yes. A plain "Do you have experience in risk modeling?" (no narrowing tail)
# still matches and returns "Yes" as before.
_EXP_NARROWING_SUFFIX_RE = re.compile(
    # An optional intervening object noun (model/system/pipeline/framework) may
    # sit between the confirmed domain and the narrowing word, so "machine
    # learning MODEL governance" / "ML MODEL validation" narrows just like the
    # bare "risk model validation" -- a governance/validation/audit SUBFIELD the
    # applicant never confirmed, distinct from the plain domain. Plain
    # "experience with machine learning models" (no narrowing word) is untouched.
    r"^\s+(?:(?:model|models|systems?|pipelines?|frameworks?)\s+)?"
    r"(?:validation|governance|audit(?:ing)?|attestation|methodology|"
    r"development|compliance|oversight|assurance)\b", re.IGNORECASE)
_EXP_NARROWING_FOR_RE = re.compile(
    r"^\s+for\s+(?!\d+\s*years?\b)\S", re.IGNORECASE)

# --------------------------------------------------------------------------- #
# FIX 1 (gavin-redteam re-attack): `is_confirmed_experience_question` above
# correctly returns None for an UNCONFIRMED (or narrowed-into-unconfirmed)
# domain -- PROVEN LIVE, that "abstain" used to mean "fall through to the
# snap/LLM path below", and the live local model reliably bridges from
# the applicant's real, grounded risk-domain experience to a FABRICATED "Yes" for a
# specialization he never confirmed ("risk model validation", "risk modeling
# audit", "risk model development", "risk modeling methodology" -- all 3/3
# "Yes" against the live model). A binary yes/no EXPERIENCE-CLAIM question
# must NEVER be answered by the LLM, confirmed domain or not.
#
# `is_experience_claim_question` detects the general SHAPE of such a
# question -- REGARDLESS of which domain/skill it names -- so the call site
# can gate on it independent of `is_confirmed_experience_question`'s (correct,
# narrow) domain matching:
#   - "do you have (any/hands-on) experience (in|with) X"
#   - "have you (ever) had/worked with experience ..."
#   - "do you possess/bring experience ..."
#   - "are you experienced (in|with) X"
#   - "have you worked with X"
#   - a bare "experience (in|with) X?" label
# The call site (answer_custom_question) resolves a BINARY (plain Yes/No)
# option set for such a question ONLY via the deterministic confirmed-domain
# path; if that does not yield a confident "Yes" it ABSTAINS to blank
# (-> needs_human) rather than falling through to the LLM -- see that elif
# chain for the exact gate. Free-text "describe your experience with X"
# prose questions are UNAFFECTED (no options to gate on) and keep the
# existing LLM-grounded path with its own fabrication guard.
# --------------------------------------------------------------------------- #
_EXPERIENCE_CLAIM_RE = re.compile(
    r"\b(?:do you have|have you(?:\s+ever)?|do you possess|do you bring)\b"
    r"[^.?!]{0,60}?\b(?:experience|experienced|background|expertise)\b|"
    r"\b(?:are you experienced|have you worked)\b|"
    r"\bexperience\s+(?:in|with)\b[^.?!]*\?",
    re.IGNORECASE)


def is_experience_claim_question(question: str) -> bool:
    """True for the general SHAPE of a binary experience-claim question
    ("Do you have experience in/with X?", "Are you experienced in X?",
    "Have you worked with X?", "Experience with X?", ...) -- REGARDLESS of
    whether X is a domain the applicant confirmed. See the module comment
    above `_EXPERIENCE_CLAIM_RE` for why this exists as a separate, broader
    predicate from `is_confirmed_experience_question`."""
    return bool(_EXPERIENCE_CLAIM_RE.search(question or ""))


def is_confirmed_experience_question(question: str) -> str | None:
    """Return the CONFIRMED experience domain a "Do you have experience in
    <domain>?" question asks about, or None.

    Matches ONLY when: (a) the question has an interrogative lead
    (`_EXPERIENCE_LEAD_RE`), (b) it is NOT negated/hypothetical
    (`_EXPERIENCE_NEGATION_RE`), (c) a domain the applicant EXPLICITLY
    confirmed (config.confirmed_experience_domains) appears as the WORD-BOUNDED
    DIRECT OBJECT of "experience/background/expertise (in|with|...) <domain>",
    and (d) the matched domain is NOT immediately narrowed into a DIFFERENT,
    more specific specialization the applicant never confirmed (see
    `_EXP_NARROWING_SUFFIX_RE` / `_EXP_NARROWING_FOR_RE`).
    Any question that does not meet all four falls through to the existing
    snap/LLM path (an honest blank -> needs_human), NEVER a fabricated Yes/No.
    See the module comment above for the specific attacks each guard blocks.
    """
    q = (question or "")
    if not _EXPERIENCE_LEAD_RE.search(q):
        return None
    if _EXPERIENCE_NEGATION_RE.search(q):
        return None
    ql = q.lower()
    for domain in config.confirmed_experience_domains():
        if not domain:
            continue
        pat = (r"\b(?:experience|experienced|background|expertise)\b"
               + _EXP_PREP + _EXP_FILLER + r"\b" + re.escape(domain) + r"\b")
        m = re.search(pat, ql, re.IGNORECASE)
        if not m:
            # "Have you worked with APIs before?" -- same question, no "experience"
            m = re.search(r"\b(?:have|do)\s+you\s+(?:ever\s+)?(?:worked|work|built|used|developed)\s+"
                          r"(?:with\s+|on\s+|in\s+)?(?:an?\s+)?\b" + re.escape(domain) + r"\b",
                          ql, re.IGNORECASE)
        if not m:
            continue
        tail = ql[m.end():]
        if _EXP_NARROWING_SUFFIX_RE.match(tail) or _EXP_NARROWING_FOR_RE.match(tail):
            continue  # narrowed into an UNconfirmed specialization -- abstain
        return domain
    return None


# A form option that is a PLAIN affirmative -- exactly "yes" (or "y"), claiming
# no extent/seniority. Distinguishes a bare-Yes dropdown from a GRADED one
# ("Yes, extensive experience" / "Yes - expert level"), which must never receive
# a deterministic "Yes" (that would fabricate an extent). See
# answer_custom_question's is_confirmed_experience_question branch.
def _has_plain_affirmative_option(options: list[str] | None) -> bool:
    if not options:
        return False
    for o in options:
        norm = re.sub(r"[.,!;:\s]+$", "", (o or "").strip().lower())
        if norm in ("yes", "y"):
            return True
    return False


# --------------------------------------------------------------------------- #
# Profile-fact answers (v2). Each rule maps a narrowly-worded question to ONE
# fact the applicant confirmed himself (config/profile.yaml -> screener.*). A rule
# whose profile key is unset returns None, so nothing is ever guessed.
# Non-US locations are excluded from the in-office rule: he relocates within
# the US only.
# --------------------------------------------------------------------------- #
_NON_US_PLACE_RE = re.compile(
    r"\b(?:toronto|vancouver|montreal|canada|london|united kingdom|\buk\b|"
    r"dublin|ireland|berlin|germany|paris|france|amsterdam|india|bangalore|"
    r"bengaluru|singapore|tokyo|japan|sydney|australia|tel aviv|israel|mexico)\b")

_US_PLACE_RE = re.compile(
    r"\b(?:new york|nyc|san francisco|sf\b|bay area|seattle|boston|austin|chicago|los angeles|"
    r"denver|atlanta|washington,? d\.?c|miami|philadelphia|baltimore|united states|usa|u\.s\.)")

_PROFILE_FACT_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"may we contact your (?:current )?employer|"
                r"contact your (?:current|present) employer"), "may_contact_current_employer"),
    (re.compile(r"notice period"), "notice_period"),
    (re.compile(r"year (?:in which )?your (?:most recent )?(?:university )?degree "
                r"(?:was )?conferred|year in which your most recent .{0,30}degree"),
     "degree_conferred_year"),
    (re.compile(r"referred .{0,40}by (?:a )?senior leader|referred .{0,60}decision.?maker"),
     "referred_by_senior_leader"),
    (re.compile(r"accept the (?:listed|posted|stated) (?:salary|pay|compensation) range|"
                r"(?:salary|pay|compensation) range .{0,40}(?:acceptable|work for you)"),
     "accept_listed_salary_range"),
    (re.compile(r"\b(?:18|eighteen)\+? (?:years|yrs)(?: of age| old)?|at least 18\b|"
                r"over the age of 18"), "age_18_plus"),
    (re.compile(r"where do you currently (?:reside|live)|"
                r"which of the following locations do you live"), "current_residence"),
    (re.compile(r"languages? (?:do )?you speak|speak fluently"), "languages_fluent"),
    (re.compile(r"(?:hybrid|in[- ]office|in[- ]person|in the office|days? (?:a|per) week|"
                r"office expectation|on-?site)"
                r".{0,160}(?:able|willing|acknowledge|meet|comfortable|agree)|"
                r"(?:able|willing|acknowledge|meet|comfortable|agree).{0,160}"
                r"(?:hybrid|in[- ]office|in[- ]person|in the office|office expectation|on-?site)"),
     "accept_in_office_or_hybrid"),
]


def profile_fact_answer(question: str, options: list[str] | None = None) -> str | None:
    """Answer from a confirmed profile fact, or None if no rule applies."""
    q = " ".join((question or "").lower().split())
    scr = config.screener_prefs()
    # Relocation is confirmed for the US only: a question about relocating to /
    # working from a non-US place is truthfully "No", never "Yes".
    if re.search(r"relocat|work (?:out of|from|in) .{0,40}office", q) and _NON_US_PLACE_RE.search(q) \
            and not _US_PLACE_RE.search(q):
        return "No"   # "New York OR London office" offers a US office (Edra 2026-12-19)
    for pattern, key in _PROFILE_FACT_RULES:
        if not pattern.search(q):
            continue
        if key == "accept_in_office_or_hybrid" and _NON_US_PLACE_RE.search(q):
            return None
        val = scr.get(key)
        if val in (None, "", []):
            return None
        if key == "languages_fluent" and isinstance(val, str):
            val = [v.strip() for v in val.split(",") if v.strip()]
        if isinstance(val, list):
            if options:
                picks = [o for o in options if any(v.lower() == o.strip().lower() for v in val)]
                return ", ".join(picks) if picks else None
            return ", ".join(val)
        return str(val)
    return None


def answer_custom_question(question: str, options: list[str] | None = None, *,
                           job: dict[str, Any] | None = None,
                           keywords: list[str] | None = None) -> str:
    """Answer a free-text or multiple-choice screener question.

    Uses profile facts; if Ollama is up it may phrase a free-text answer, using
    the optional ``job`` context and ``keywords`` to make it role-specific.
    Never fabricates. For yes/no auth/sponsorship it maps deterministically.

    ``job`` and ``keywords`` are optional so legacy callers
    (``answer_custom_question(question, options)``) keep working unchanged.
    """
    p = config.profile()
    vals = field_values()
    scr = config.screener_prefs()
    q = question.lower()

    # -------------------------------------------------------------------- #
    # Deterministic answers, in STRICT PRIORITY ORDER. The order matters:
    # negatively-framed authorization questions (sponsorship / visa /
    # restrictive-covenant) are resolved BEFORE the affirmative
    # "authorized-to-work -> Yes" rule and BEFORE the willingness rule, because
    # they share vocabulary ("work authorization", "employer", "work for...")
    # that would otherwise hijack them into the wrong answer. Likewise the new
    # availability/start-date screener-preference checks (16-18) are resolved
    # BEFORE the willingness rule (20), which would otherwise swallow "When
    # can you start?" via its own "can you start" vocabulary.
    #
    #   1. references / reference letters -> "Available upon request." (never
    #      fabricate a referee name/contact)
    #   2. writing sample / research statement -> generated from REAL published
    #      work (tailor.writing_sample), never invented
    #   3. e-signature ("Affirmation" / "Authorization and Acknowledgement" /
    #      "Signature") -> the candidate's own real full name, never the bio
    #   4. education start/end YEAR      -> the REAL degree dates, never a
    #      guess and never the bio (a `type="number"` field rejects prose)
    #   5. sponsorship / visa          -> No   (the applicant needs no sponsorship)
    #   6. visa STATUS possession (F1/CPT/OPT/H1B/...) -> No (or blank if the
    #      profile ever needed sponsorship -- see is_visa_possession_question)
    #   7. restriction / non-compete   -> No   (not bound by any agreement)
    #   8. authorized to work          -> Yes
    #   9. current employer            -> current_employer (factual, not bio)
    #  10. current job title / role    -> current_title    (factual, not bio)
    #  11. current/former employee OR prior applicant of the hiring company
    #      (or a named affiliate)      -> No (the applicant's only real employer is
    #      Example State University -- never the hiring company itself)
    #  12. "are/do you based/located in <PLACE>?" -> Yes iff PLACE matches
    #      the applicant's real city/state, else No -- never a guess
    #  13. veteran/disability/gender/hispanic/race -> profile EEO
    #  14. salary / compensation       -> salary_expectation (screener.
    #      desired_salary, if configured, else the legacy compensation fields)
    #  15. years of professional experience -> screener.
    #      years_professional_experience (blank/needs_human if unset -- NEVER
    #      a guessed number)
    #  16. how did you hear / referral -> screener.how_heard (blank if unset)
    #  17. start date month/year sub-fields -> screener.start_date_month/year
    #      (checked BEFORE 18 -- a qualified label like "Desired start date
    #      month" would otherwise ALSO match 18's broader phrasing)
    #  18. availability / desired start date / when can you start ->
    #      screener.availability
    #  19. how long/how many years active on a third-party platform -> blank
    #      (no truthful profile basis -- NEVER fabricate a number)
    #  20. willingness / availability  -> Yes
    #  21. "if yes, explain" conditional free-text -> N/A (never the bio)
    #  22. else -> LLM essay from profile facts (why_interested only here)
    # -------------------------------------------------------------------- #
    if is_reference_question(q):
        # NEVER fabricate a referee's name/email/phone. Honest, standard answer;
        # a required file-upload reference field is simply left unfilled by the
        # driver, surfacing honestly as needs_human rather than inventing one.
        ans = "Available upon request."
    elif is_writing_sample_label(q):
        ans = tailor.writing_sample(job) or p.get("screener_defaults", {}).get(
            "why_interested", "I am an ML researcher focused on empirical model evaluation."
        )
    elif (v2_ans := profile_fact_answer(question, options)) is not None:
        # Facts the applicant confirmed on 2026-12-17 (screener.* in profile.yaml).
        # Checked early: several of these ("May we contact your current
        # employer?") were previously hijacked by broader rules below.
        ans = v2_ans
    elif is_e_signature_label(q) and not _SUBSTANTIVE_CONSENT_RE.search(question):
        # A bare "type your name to sign" line -- the candidate's own real,
        # true name affirms/consents (see is_e_signature_label's docstring),
        # never the "why interested" essay. GUARD (gavin-redteam): an e-signature
        # whose surrounding label is a SUBSTANTIVE authorization (a background-
        # check / IP-assignment / arbitration "Authorization and Acknowledgement"
        # section) must NOT be auto-SIGNED with the applicant's legal name -- that
        # is a materially-committing act, left blank (-> needs_human) for the
        # human to sign themselves.
        ans = vals["full_name"]
    elif is_edu_start_year_label(q) and not is_availability_start_year_label(q):
        # An explicitly QUALIFIED "desired/expected/... start date year" is
        # the AVAILABILITY sub-field (handled by is_availability_start_year_
        # label further below), not the education entry's start year, even
        # though it also matches this broader "start ... year" pattern -- see
        # the availability start-date module comment for why a bare,
        # UNQUALIFIED "Start date year" is deliberately left as-is here.
        ans = _real_education_years()[0]
    elif is_edu_end_year_label(q):
        ans = _real_education_years()[1]
    elif is_auth_without_sponsorship_question(q):
        ans = vals["authorized_no_sponsorship"]
    elif (re.search(r"sponsor|require.*visa|visa.*sponsor", q)
          and not re.search(r"\bsponsored\)?\s+relocat", q)):
        ans = "No"
    elif is_visa_possession_question(q):
        # A specific visa STATUS possession question (not the general
        # sponsorship question above) -- grounded in the SAME
        # requires_sponsorship fact; see is_visa_possession_question's
        # module comment. Blank (never a guessed visa category) if the
        # profile ever needs sponsorship.
        ans = "No" if vals["requires_sponsorship"] == "No" else ""
    elif re.search(
            # See the matching LABEL_HINTS entry's module comment (Flatiron
            # Health "restrictions ON your ability" -- the noun form, not just
            # "restrict/restricts/restricting your ability").
            r"bound by (?:any )?agreement|restrict\w*\s*(?:on|to|in)?\s*your ability|"
            r"non-?compete|restrictive covenant|prevent you from working|"
            r"agreements?.*(?:restrict|prevent)", q):
        ans = vals["restriction"]
    elif (re.search(r"\bauthorized\b|legally.*work|work.*authorization", q)
          and not is_policy_compliance_acknowledgement(question)):
        # ... but NOT when "authorized" merely appears inside a policy
        # acknowledgment ("unless explicitly authorized by the hiring team ... you
        # acknowledge and agree to adhere to these guidelines" -- Waymo's AI
        # policy), which would hijack it to a spurious "Yes" that then blanks the
        # "I acknowledge the above policies" react-select. The policy-ack handler
        # below answers those correctly.
        #
        # A work-auth STATUS dropdown lists phrases ("I am authorized to work for
        # any employer" / "I require sponsorship ...") that a plain "Yes" can't
        # snap to. Pick the truthful status (authorized, no sponsorship -- per
        # work_authorization.requires_sponsorship=false) when such options are
        # offered; else a plain Yes.
        opt = _work_auth_status_option(options) if options else None
        ans = opt if opt else "Yes"
    elif is_company_relationship_question(q):
        # "Are you currently a Twitch employee?" / "Are you a current
        # employee with Amazon or any Amazon subsidiary ...?" / "Have you
        # previously applied to / been employed by ...?" / "Are you currently
        # or have you ever worked for Airbnb in any capacity?" / "Do you
        # confirm that you've been in your current role at Anduril for 9
        # Months?" (an internal-transfer TENURE question) -- see
        # is_company_relationship_question's module comment. the applicant's only
        # real employer on file is never the hiring company. Checked BEFORE the
        # current-employer/title rules below: a relationship question like the
        # Airbnb one contains "currently"/"role"/"position" and would otherwise
        # be hijacked by the current-title rule (-> a wrong job-title answer
        # that then snaps to a blank on a Yes/No control).
        #
        # HONESTY GUARD: "No" is only ever COMMITTED when the control actually
        # offers a No/negative option (or is free-text) -- if a form's ONLY
        # option is an affirmative "Yes, I confirm I have been at Anduril 9
        # months" (no decline), `_snap_to_option` below finds no exact/
        # substring/polarity match for "No" against it and correctly falls
        # through to its own blank-safe tail (no decline/"Other" option
        # either), leaving the control genuinely blank -> needs_human, rather
        # than ever auto-selecting that fabricated affirmative confirmation.
        ans = "No"
    elif is_conflict_of_interest_question(q):
        # "CONFLICT OF INTEREST*" (proven live, Anduril) -- see
        # is_conflict_of_interest_question's module comment. Checked BEFORE
        # the current-employer/title rules below so a longer sentence variant
        # ("Please describe any conflicts of interest with your current
        # employer") is never hijacked into a job-title/employer answer.
        ans = _conflict_of_interest_answer(options)
    elif re.search(r"(?:current|recent|present).*employer|current\s*company", q):
        ans = vals["current_employer"]
    elif re.search(
            r"(?:current|recent|present).*(?:job\s*title|title|role|position)", q):
        ans = vals["current_title"]
    elif is_continental_us_residence_question(q):
        # Truthful ONLY when the applicant's REAL state is in the continental US
        # (contiguous 48 + DC); Alaska/Hawaii/territory/unknown -> honest blank.
        st = (vals.get("state") or "").strip().upper()
        ans = ("Yes" if st and st not in _NON_CONTINENTAL_STATES
               and st in _US_STATE_ABBR_TO_NAME else "")
    elif (re.match(r"^(?:are|do|will|is)\s+you\s+(?:currently\s+|now\s+|presently\s+)?"
                   r"(?:based|located|residing|living)\s+in\b", q.strip())
          and re.search(r"\bor\s+(?:are\s+you\s+)?(?:willing|open|able)\s+to\s+re-?locat", q)
          and _willing_to_relocate()):
        # "Are you located in or willing to relocate to the NYC area?" -- any
        # based-in-OR-relocate compound (the place may sit after "relocate to"):
        # truthfully Yes when he is willing to relocate (anywhere in the US).
        ans = "Yes"
    elif (re.match(r"^(?:are|would|will)\s+you\s+(?:be\s+)?(?:open|willing)\s+to\s+"
                   r"(?:an?\s+)?(?:\(?(?:sponsored|company[- ]sponsored|paid)\)?\s+)?relocat", q.strip())
          and not _NON_US_PLACE_RE.search(q)):
        # "Are you open to (sponsored) relocation to SF?" -- a plain US relocation
        # willingness question (Prime Intellect 2026-12-19: answered "No").
        ans = "Yes" if _willing_to_relocate() else "No"
    elif is_based_in_or_relocate_question(q):
        # "Are you currently based in US or willing to relocate to US?" -- a
        # COMPOUND question; checked BEFORE the plain based-in question below
        # so its own broader place-capture doesn't misfire on it first (see
        # `_BASED_IN_OR_RELOCATE_RE`'s module comment for the live "No"
        # honesty bug this fixes). Truthful "Yes" whenever EITHER half holds.
        place = is_based_in_or_relocate_question(q).group("place")
        ans = "Yes" if (_place_matches_profile(place) or _willing_to_relocate()) else "No"
    elif is_based_in_question(q):
        # "Are you located in the greater Seattle area?" / "Are you
        # currently based in San Francisco?" -- compare the named place
        # against the applicant's REAL address; see is_based_in_question's
        # module comment.
        place = is_based_in_question(q).group("place")
        ans = "Yes" if _place_matches_profile(place) else "No"
    elif re.search(r"veteran|\bmilitary\b|have you served|military\s*status", q):
        ans = vals["veteran_status"]
    elif re.search(r"disab", q):
        ans = vals["disability_status"]
    elif re.search(r"gender", q):
        ans = vals["gender"]
    elif re.search(r"hispanic|latino", q):
        ans = vals["hispanic_latino"]
    elif re.search(r"\brac(?:e|ial)\b|ethnic", q):
        # Truthful race answer, preferring the SPECIFIC sub-group on a granular
        # dropdown (see _race_answer): a form listing "Central/East/South/
        # Southeast Asian" (no plain "Asian") gets the applicant's confirmed "South
        # Asian"; a plain form gets "Asian". Never a substring mis-match (the old
        # "Asian" answer wrongly hit "Central Asian").
        ans = _race_answer(options)
    elif re.search(
            r"(?:do you |will you |would you )?accept.{0,30}"
            r"(?:salary|pay|compensation|pay\s*range|salary\s*range)|"
            r"comfortable with.{0,20}(?:salary|pay|compensation)\s*range|"
            r"agree.{0,20}(?:salary|pay|compensation)\s*range", q):
        # "Do you accept the listed salary range for this position?" -> Yes
        # (the applicant, 2026-08-04: "salary yes"). Checked BEFORE the generic
        # salary/compensation NUMBER rule below (which would return "80000" and
        # then blank a Yes/No control).
        ans = "Yes"
    elif is_school_specify_question(q):
        # "Please specify your school" text field (revealed after picking "Other"
        # in a school dropdown) -> the configured school ("Caldwell University").
        ans = scr.get("school_when_other", "")
    elif is_highest_education_level_question(q):
        # "What is your highest level of education ...?" -> Master's (the applicant's
        # M.S.). Resolved by LEVEL, not literal string, so an abbreviated
        # option ("M.A./ M.S.", "M.S.") is matched correctly and never
        # overclaimed -- see `highest_education_answer`'s module comment.
        configured = scr.get("highest_education_level", "") or "Master's Degree"
        ans = highest_education_answer(configured, options)
    elif is_gpa_question(q):
        # "What is your major/cumulative GPA (on a 4.0 scale)...?" -- a
        # numeric field, not an essay. See is_gpa_question's module comment.
        # KILL SHOT #1 fix: routed by degree qualifier (undergrad vs
        # graduate vs cross-degree) -- see _is_undergraduate_gpa_question /
        # _is_graduate_gpa_question / _is_cross_degree_gpa_question's
        # docstrings. Never a guessed/blended number.
        if _is_cross_degree_gpa_question(q):
            ans = ""
        elif _is_undergraduate_gpa_question(q):
            ans = scr.get("undergraduate_gpa", "")
        elif _is_graduate_gpa_question(q):
            ans = scr.get("gpa", "")
        else:
            # A bare, unqualified "What is your GPA?" -- defaults to the
            # MOST-RECENT degree (the standard interpretation).
            ans = scr.get("gpa", "")
    elif re.search(r"salary|compensation", q):
        ans = vals["salary_expectation"]
    elif _ml_domain_years(q):
        # "How many years of hands-on experience in data science, machine
        # learning, or applied analytics?" -- every named domain is his own ML
        # field, so the confirmed ML years (screener.years_experience_ml).
        ans = _ml_domain_years(q)
    elif is_years_professional_experience_question(q):
        # "Years of professional experience?" -- no single objectively-true
        # number to derive from the resume; answered ONLY from the
        # applicant's own configured preference, blank (never guessed) if
        # unset (see is_years_professional_experience_question's docstring).
        ans = scr.get("years_professional_experience", "")
    elif is_how_heard_question(q):
        # "How did you hear about this opportunity/role/<Company>?" -- every
        # job here is sourced from the hiring company's OWN job board, so
        # this is answered from the applicant's configured, truthful
        # screener.how_heard preference -- NEVER the old hardcoded,
        # unconfigured guess (see is_how_heard_question's module comment).
        pref = scr.get("how_heard", "")
        # LIVE BUG (Samsara/Coinbase/Datadog real captures): when options are
        # given AND the configured preference itself denotes the company's
        # own site, resolve straight to the REAL, company-specific option via
        # the dedicated matcher (see its module comment above
        # `_how_heard_option_tokens`) instead of the generic preference
        # string, which the generic `_snap_to_option` below can't reliably
        # place onto e.g. "Samsara Careers Site" without risking a false
        # match onto an unrelated channel. A differently-configured
        # preference (e.g. "LinkedIn") is untouched and falls through to the
        # plain preference string + generic snap, same as before.
        if options and _is_company_site_preference(pref):
            ans = _match_how_heard_company_option(
                options, str((job or {}).get("company", "") or ""))
            if not ans:
                # No "<Company> careers site" option (PDT: Word of mouth /
                # Campus / Recruiter / Google / Job Board). The posting really
                # was found on the company's public ATS job board, so the
                # truthful nearest option is a job-board/online one, else Other.
                for pat in (r"\bjob\s*boards?\b", r"\bonline\b|\binternet\b|\bweb\s*search\b",
                            r"^\s*other\b"):
                    hit = next((o for o in options if re.search(pat, o, re.I)), "")
                    if hit:
                        ans = hit
                        break
        else:
            ans = pref
    elif is_availability_start_month_label(q):
        # Checked BEFORE the general availability sentence-question below --
        # "Desired start date month" would otherwise ALSO match that broader
        # question's own "desired start date" phrasing and be answered with
        # the full "December 2026" string instead of just "December".
        ans = scr.get("start_date_month", "")
    elif is_availability_start_year_label(q):
        ans = scr.get("start_date_year", "")
    elif is_availability_question(q):
        # A SEASON+YEAR dropdown ("Winter 2026" / "Spring 2027") can't take the
        # configured date string ("December 16, 2026"); map month->season first.
        ans = _seasonal_availability_option(options) or scr.get("availability", "")
        if not options and re.search(r"\bdate\b|mm\s*/\s*dd|pick\s+date", q):
            # A date-picker box can't take "Immediately": give a real date, the
            # later of today and the configured earliest start.
            import datetime as _dt
            es = str(((p.get("availability") or {}).get("earliest_start")) or "")
            try:
                d = max(_dt.date.today(), _dt.date.fromisoformat(es))
            except ValueError:
                d = _dt.date.today()
            ans = d.strftime("%m/%d/%Y")
    elif is_confirmed_experience_question(question):
        # "Do you have experience in <domain>?" where <domain> is one the
        # applicant EXPLICITLY confirmed (config.confirmed_experience_domains) ->
        # a truthful, RELIABLE "Yes" (replaces the flaky LLM/snap fallback that
        # intermittently blanked this confirmed answer -- see
        # is_confirmed_experience_question's docstring). An UNconfirmed domain is
        # never matched; it falls through to the snap/LLM path, never a
        # fabricated Yes/No.
        #
        # HONESTY (gavin-redteam kill-shot): commit "Yes" ONLY when a PLAIN
        # yes/no option exists, or the field is free-text (no options). On a
        # GRADED dropdown ("Yes, extensive experience" / "Yes - expert level" /
        # "Novice/Proficient/Expert" / "0-2 years"), a bare "Yes" would be
        # snapped up into a specific EXTENT/seniority the applicant never
        # confirmed -- so leave it BLANK (-> honest needs_human) instead of
        # fabricating a level. (`options is None` -> free-text -> "Yes" is a
        # truthful, extent-free answer.)
        ans = "Yes" if _has_plain_affirmative_option(options) or not options else ""
    elif options and _has_plain_affirmative_option(options) and \
            is_experience_claim_question(question):
        # FIX 1 (gavin-redteam re-attack): a BINARY yes/no experience-claim
        # question that did NOT resolve via the confirmed-domain branch above
        # (unconfirmed domain, or a confirmed domain narrowed into a
        # different, unconfirmed specialization -- see
        # is_confirmed_experience_question's docstring) must NEVER fall
        # through to the LLM/snap path below, which the live model proved
        # will fabricate a "Yes" from the applicant's real, grounded risk-domain
        # experience. Abstain -> blank (-> honest needs_human). Never
        # fabricate a "No" either -- see is_experience_claim_question's
        # module comment. Free-text (options is falsy) is UNAFFECTED by this
        # branch and keeps the existing LLM-grounded prose path.
        ans = ""
    elif _YEARS_WORD_RE.search(question) and _is_skill_scoped_years_question(question):
        # FIX (gavin-redteam final pass): a YEARS-of-experience question scoped
        # to a SPECIFIC skill/tech/domain ("How many years of experience with
        # Python/Kubernetes/accounting?") has NO truthful configured answer --
        # the screener "3" is TOTAL professional experience only
        # (is_years_professional_experience_question is deliberately False for
        # these). It must NOT fall through to the LLM/snap path below, which the
        # live model proved will MINT a number (generate "I have 3 years of ML
        # experience ..." -> snapped to "3") for a skill grounded nowhere.
        # Abstain -> blank (-> honest needs_human), mirroring the binary
        # experience-claim gate above; never fabricate a per-skill year count.
        # The `_YEARS_WORD_RE` guard keeps this to genuine NUMBER-of-years asks:
        # a free-text "Describe your experience with Kubernetes" (no "years")
        # still keeps the LLM-grounded prose path.
        ans = ""
    elif is_ca_resident_notice(question):
        # "NOTE TO CALIFORNIA RESIDENTS:" (CCPA privacy-notice heading) --
        # see is_ca_resident_notice's module comment: it is, in substance, a
        # routine privacy-notice acknowledgment, but the short heading itself
        # doesn't carry is_standard_consent_acknowledgement's usual "privacy
        # policy/notice" wording, so it is matched narrowly here instead.
        # Checked BEFORE is_standard_consent_acknowledgement only so this
        # module comment documents the live bug at its actual match site;
        # the two handlers never compete for the same question in practice.
        ans = affirmative_consent_option(options) if options else "Yes"
    elif is_standard_consent_acknowledgement(question, options):
        # A ROUTINE application consent the user opted in to auto-affirm (privacy
        # policy / data-processing / truthfulness certification / "I have read
        # and acknowledge ..."). Pick the affirmative option; a SUBSTANTIVE or
        # unusual attestation is excluded inside the handler and never reaches
        # here (stays an honest blank -> needs_human for the human to decide).
        # Uses ORIGINAL-case `question` (matcher is case-insensitive). `options`
        # is passed through so a privacy notice surfaced only via its SOLE
        # option text (Lyft's Candidate Privacy Notice react-select) is still
        # recognized -- see is_standard_consent_acknowledgement's module
        # comment for why the Coinbase privacy+arbitration combo still stays
        # excluded.
        ans = affirmative_consent_option(options)
    elif is_text_message_consent(question):
        # Consent to RECEIVE text/SMS/WhatsApp updates about the application --
        # the applicant opted to accept these ("just click yes"). Checked BEFORE
        # is_substantive_consent (whose sms/text/marketing terms would otherwise
        # blank it). Snaps to the affirmative option ("Yes - I consent to
        # receiving text messages").
        ans = "Yes"
    elif is_policy_compliance_acknowledgement(question):
        # A POLICY / interview-conduct / working-arrangement acknowledgment the
        # user opted to accept ("i acknowledge all the things necessary"): AI-
        # usage policy, code of conduct, "comply with these guidelines",
        # "acknowledge this is a hybrid role". The applicant commits to their own
        # conduct. Binding legal/financial commitments are excluded inside the
        # handler and still surface to the human. Checked BEFORE
        # is_substantive_consent (whose "AI"/"interview process"/"code of
        # conduct" terms would otherwise blank these).
        ans = affirmative_consent_option(options) if options else "Yes"
    elif is_substantive_consent(question):
        # A SUBSTANTIVE consent/authorization (background check, drug/credit
        # check, non-compete, arbitration, AI-assistance policy, marketing
        # opt-in, IP assignment, ...). NEVER auto-answered -- explicitly blank so
        # it can't fall through to the LLM below (which would happily answer
        # "Yes"). Left for the human (-> needs_human).
        ans = ""
    elif is_unanswerable_activity_duration_question(q):
        # "How many years have you been active on the platform?" -- no
        # truthful profile basis; NEVER fabricate a number (see
        # is_unanswerable_activity_duration_question's module comment).
        ans = ""
    elif is_cities_available_question(q):
        # "In what cities are you available to work?" -- see the module
        # comment above `_CITIES_AVAILABLE_RE` for the live "Yes" hint-hijack
        # this fixes. Checked BEFORE the willingness rule below, whose own
        # "able to work" alternative used to (accidentally) swallow this via
        # the substring "avail-ABLE TO work".
        ans = _cities_available_answer(options)
    elif re.search(
            # `\bable` (word-bounded on the LEFT) so "available to work" can
            # no longer satisfy this via its trailing "-able to work"
            # substring (see `_CITIES_AVAILABLE_RE`'s module comment) --
            # "(un)able to work"/"not able to work" still match correctly,
            # since each has a real word boundary immediately before "able".
            r"\bwilling\b|\brelocat|\bable to (?:work|commute|start|be present)|"
            r"can you (?:work|commute|start|travel|attend|be present)|"
            r"comfortable (?:work|com|be)|open to (?:work|reloc|commut)|"
            r"work (?:from|in|at) (?:the )?office|"
            r"days?\s*(?:per|a)\s*week.*(?:office|onsite|on-?site|in[- ]person)|"
            r"in[- ]?(?:person|office).*(?:days?|week)", q):
        # the applicant is remote-preferred but WILLING TO RELOCATE, so genuine
        # willingness / location-flexibility questions answer affirmatively.
        ans = "Yes"
    elif re.search(
            r"\bif (?:yes|so|applicable|selected|checked|any|the above)\b|"
            r"if (?:you (?:answered|selected|chose) )?(?:yes|no)\b", q):
        # A conditional "if yes, please explain/comment/provide details" field.
        # The related base answer is "No", so there is nothing to explain — must
        # NOT dump the why_interested bio here.
        ans = "N/A"
    elif _DEMOGRAPHIC_FREE_RE.search(q):
        # A demographic/identity question that no branch above recognized
        # ("racial/ethnic background" once slipped past `race|ethnicit`) must
        # NEVER reach the essay writer: grounded in the CV it once wrote an identity claim
        # from a paper topic in the CV.
        # Blank -> leave unfilled / needs a human.
        return ""
    else:
        # Free-text. "Why us / why you" questions get a specific answer from
        # Claude grounded in the posting + this job's CV content (essay.py);
        # anything else, or if that fails, the local model from profile facts.
        from .. import essay
        # Every open free-text question reaching this branch goes to Claude,
        # grounded in the posting and the job's CV content (the local model
        # invented facts on open questions).
        q_for_writer = question
        if options and len(options) >= 3 and sum(len(o) > 35 for o in options) >= 2:
            # Self-assessment statements ("Which statement best reflects your AWS
            # experience?"): a free-text essay snapped to the nearest option picked
            # "minimal or no experience" for a CV full of AWS work. Let the writer
            # choose the option itself, from the CV.
            q_for_writer = (question + "\n\nReply with exactly one of these options, copied "
                            "verbatim, choosing the most accurate one the CV supports "
                            "(never overclaim, never underclaim):\n"
                            + "\n".join(f"- {o}" for o in options))
        ans = essay.write(job, q_for_writer, force=True)
        if not ans:
            facts = _profile_facts(p)
            res = _answer_via_llm(question, facts, job, keywords)
            ans = res.text if res.ok and res.text else p.get("screener_defaults", {}).get(
                "why_interested", "I am an ML researcher focused on empirical model evaluation."
            )

    ans = postprocess.clean(ans)

    # If options are given, snap the answer to the closest option.
    if options:
        ans = _snap_to_option(ans, options)
    return ans


# Demographic self-ID questions we have NO truthful profile answer for. For
# these we NEVER fabricate an identity: if the control offers a decline / "prefer
# not to answer" option we pick it; otherwise we return "" so the caller leaves
# the field blank (a required one then surfaces as needs_human — never a guess).
# NOTE: "transgender" contains the substring "gender", so this MUST be consulted
# BEFORE the generic gender->Male mapping, or "person of transgender experience"
# would wrongly resolve to "Male". "gender identity" (which we DO answer as Male)
# is deliberately not matched here.
_NO_ANSWER_DEMOGRAPHIC_RE = re.compile(
    r"sexual\s+orientation|\btransgender\b|person\s+of\s+trans|"
    r"communit(?:y|ies)\s+(?:do\s+)?you\s+(?:belong|identify)|neuro\s*(?:diverse|divergen)|"
    r"\btrans\s+experience\b|gender\s+identity.*transgender",
    re.IGNORECASE)

# Option text that offers a way to decline self-identification.
_DECLINE_RE = re.compile(
    r"decline\s+to\s+(?:self[\s-]?identify|answer|state|disclose|respond)|"
    r"prefer\s+not\s+to\s+(?:say|answer|disclose|respond|identify|state)|"
    r"(?:do\s+not|don'?t)\s+(?:wish|want)\s+to\s+(?:answer|disclose|respond|"
    r"say|(?:self[\s-]?)?identify)|"
    r"choose\s+not\s+to\s+(?:answer|disclose|identify)|"
    r"\bi\s+prefer\s+not\b|rather\s+not\s+say|not\s+to\s+disclose|"
    r"prefer\s+not\s+to\s+disclose",
    re.IGNORECASE)


def _is_no_answer_demographic(label: str) -> bool:
    """True for demographic self-ID questions with no truthful profile answer."""
    return bool(_NO_ANSWER_DEMOGRAPHIC_RE.search(label or ""))


def _decline_option(options: list[str] | None) -> str | None:
    """Return the first 'decline / prefer not to answer' option, if any."""
    for opt in options or []:
        if _DECLINE_RE.search(opt or ""):
            return opt
    return None


_US_STATE_ABBR_TO_NAME = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas",
    "CA": "California", "CO": "Colorado", "CT": "Connecticut", "DE": "Delaware",
    "FL": "Florida", "GA": "Georgia", "HI": "Hawaii", "ID": "Idaho",
    "IL": "Illinois", "IN": "Indiana", "IA": "Iowa", "KS": "Kansas",
    "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine", "MD": "Maryland",
    "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi",
    "MO": "Missouri", "MT": "Montana", "NE": "Nebraska", "NV": "Nevada",
    "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico", "NY": "New York",
    "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma",
    "OR": "Oregon", "PA": "Pennsylvania", "RI": "Rhode Island", "SC": "South Carolina",
    "SD": "South Dakota", "TN": "Tennessee", "TX": "Texas", "UT": "Utah",
    "VT": "Vermont", "VA": "Virginia", "WA": "Washington", "WV": "West Virginia",
    "WI": "Wisconsin", "WY": "Wyoming", "DC": "District of Columbia",
}
_US_STATE_NAME_TO_ABBR = {v.lower(): k for k, v in _US_STATE_ABBR_TO_NAME.items()}


def _state_snap_candidates(value: str) -> list[str]:
    """US-state snap candidates (abbrev + full name) derivable from `value`.

    "Anytown, MD" / "MD" / "Maryland" -> ["MD", "Maryland"] (both forms, so a
    state dropdown listing either snaps). Empty when `value` carries no
    recognizable US state, so a non-location value never yields spurious state
    candidates.
    """
    v = (value or "").strip()
    direct = _us_state_alt_form(v)
    if direct:
        return [v, direct]
    if "," in v:  # "City, ST" / "City, State" -> the part after the last comma
        tail = v.rsplit(",", 1)[-1].strip()
        alt = _us_state_alt_form(tail)
        if alt:
            return [tail, alt]
    return []


def _us_state_alt_form(value: str) -> str | None:
    """The equivalent US-state form: abbreviation <-> full name.

    "MD" -> "Maryland", "Maryland" -> "MD". None if `value` isn't a US state.
    Lets a truthful state answer snap to a dropdown that lists the OTHER form.
    """
    v = (value or "").strip()
    if len(v) == 2 and v.upper() in _US_STATE_ABBR_TO_NAME:
        return _US_STATE_ABBR_TO_NAME[v.upper()]
    if v.lower() in _US_STATE_NAME_TO_ABBR:
        return _US_STATE_NAME_TO_ABBR[v.lower()]
    return None


_ARRANGEMENT_Q_RE = re.compile(
    r"open to (?:working|work)|work(?:ing)? (?:arrangement|setting|model|environment)s?|"
    r"which (?:work )?(?:locations?|setups?) .*(?:onsite|on-site|hybrid|remote)", re.IGNORECASE)
_ARRANGEMENT_OPT_RE = re.compile(r"^\s*(on-?site|in-?office|in office|hybrid|remote)\s*$", re.IGNORECASE)


# "Are you CURRENTLY within commuting distance of / within 50 miles of our
# Moscow, ID office?" asks where he lives NOW, not willingness. Live bug
# (Lightcast, 2026-12-18): the willingness rules answered "Yes" for a Perry
# Hall, MD applicant. Yes only if the question names his own city/state;
# a named place near home that isn't his city -> human; otherwise No.
_CURRENT_DISTANCE_RE = re.compile(
    r"\b(?:currently|presently|now)\b.{0,40}\b(?:within|live|reside|located|based)\b.{0,60}"
    r"(?:commut|\bmiles?\b|\bkm\b|office|area)"
    r"|\bwithin (?:a )?commut\w* distance\b"
    r"|\b(?:do you|are you)\s+(?:currently\s+)?(?:live|reside)\s+within\s+\d+\s*(?:miles?|km)",
    re.IGNORECASE)
_NEAR_HOME = re.compile(r"\b(?:Maryland|Baltimore|Towson|Washington,? D\.?C|Annapolis|Columbia, MD|"
                        r"Silver Spring|Bethesda|Rockville|Arlington|Alexandria)\b", re.IGNORECASE)


def _current_distance_answer(label: str, options: list[str] | None) -> str | None:
    if not _CURRENT_DISTANCE_RE.search(label or ""):
        return None
    if re.search(r"willing|relocat(?:e|ion)\s*\?\s*$", label.split("?")[0] + "?", re.IGNORECASE) \
            and not re.search(r"currently|presently", label, re.IGNORECASE):
        return None
    # "If you're currently located outside X, are you open to relocate?" -- the
    # question actually asked is the relocation one, not where he lives now.
    if re.search(r"(?:open|willing|able)\s+to\s+relocat\w*", label.strip(), re.IGNORECASE):
        return None   # "... open to relocating to San Francisco?" (Interface AI 2026-12-19)
    addr = config.profile().get("address", {}) or {}
    city, state = (addr.get("city") or ""), (addr.get("state") or "")
    if city and re.search(re.escape(city), label, re.IGNORECASE):
        ans = "Yes"
    elif _NEAR_HOME.search(label) or (state and re.search(rf"\b{re.escape(state)}\b", label)):
        return "__HUMAN__"
    else:
        ans = "No"
    return _snap_to_option(ans, options) if options else ans


# "Were you referred by, or do you personally know, a current <Co> employee?
# ... If you do not have a specific employee name to provide, select No."
_KNOW_EMPLOYEE_RE = re.compile(
    r"\b(?:referred by|personally know|know (?:anyone|someone|a current)|related to)\b.{0,60}\b(?:employee|work(?:s|ing)? (?:at|for))",
    re.IGNORECASE)


def _know_employee_answer(label: str, options: list[str] | None) -> str | None:
    if not _KNOW_EMPLOYEE_RE.search(label or ""):
        return None
    heard = str((config.profile().get("screener", {}) or {}).get("how_heard", "")).lower()
    if "refer" in heard:
        return None
    return _snap_to_option("No", options) if options else "No"


_HYBRID_YN_RE = re.compile(
    r"\b(?:open|willing|comfortable|able)\b.{0,40}\b(?:hybrid|on-?site|in[- ]office|in[- ]person)\b"
    r"|\b(?:hybrid|on-?site|in[- ]office)\b.{0,60}\b(?:open|willing|comfortable|okay|ok)\b",
    re.IGNORECASE)


# "What level of travel are you willing and able to do?" with graded options
# (0% / up to 10% / 10-25% / 25-50% / ...): screener.travel_level (the applicant,
# 2026-12-18: moderate, 25-50%), snapped to the option that starts with it.
_TRAVEL_LEVEL_RE = re.compile(r"\b(?:level|amount|how much|percent(?:age)?)\b.{0,30}\btravel", re.IGNORECASE)


_BACHELOR_DONE_RE = re.compile(
    r"\b(?:when|what\s+year|year)\b.{0,60}\b(?:complete|completed|graduat\w*|finish\w*|earn\w*)\b.{0,60}\bbachelor", re.I | re.S)


def _bachelor_completion_answer(label: str, options: list[str] | None) -> str | None:
    """'When did you complete ... your bachelor's degree?' -> the profile date
    (December 2023), snapped to a year option, else 'Other' when offered."""
    if not _BACHELOR_DONE_RE.search(label or ""):
        return None
    sd = (config.profile().get("screener") or {})
    done = str(sd.get("bachelor_completed", "") or "").strip()
    if not done:
        return None
    if not options:
        return done
    year = re.search(r"(19|20)\d\d", done)
    for o in options:
        if year and o.strip() == year.group(0):
            return o
    for o in options:
        if done.lower() in o.lower() or (year and year.group(0) in o and not re.search(r"(19|20)\d\d.*(19|20)\d\d", o)):
            return o
    for o in options:
        if o.strip().lower() in ("other", "other (please specify)", "before " + (year.group(0) if year else "")):
            return o
    for o in options:
        if year and re.match(r"(?:before|prior to|earlier than)\s+(\d{4})", o.strip(), re.I) and \
                int(re.match(r"\D*(\d{4})", o.strip()).group(1)) > int(year.group(0)):
            return o
    return None


def _travel_level_answer(label: str, options: list[str] | None) -> str | None:
    if not options or not _TRAVEL_LEVEL_RE.search(label or ""):
        return None
    want = str((config.profile().get("screener", {}) or {}).get("travel_level", "")).strip()
    if not want:
        return None
    lead = re.match(r"\s*(\d+)", want)
    for o in options:
        if o.strip().lower().startswith(want.lower()):
            return o
    if lead:
        for o in options:
            if re.match(rf"\s*{lead.group(1)}\s*%", o):
                return o
    return None


# "Which office are you applying to? (Select both if appropriate)" (Mercor):
# a multi-select of US offices. the applicant relocates anywhere in the US and accepts
# in-office work, so every US office is a truthful pick. Only when the label
# invites several picks; a single-choice office question stays with a human.
_OFFICE_CHOICE_RE = re.compile(
    r"\bwhich (?:of our )?(?:offices?|locations?|sites?|hubs?)\b.{0,60}"
    r"\b(?:apply|applying|interested|prefer|work (?:from|in|out of))")
_MULTI_PICK_RE = re.compile(r"select (?:both|all|any|multiple)|all that apply|check all|one or more")


_PREFERRED_OFFICE_RE = re.compile(
    r"\bpreferred\b.{0,40}\b(?:office|location|site|hub)\b|"
    r"\b(?:office|location|site|hub)\b.{0,30}\bprefer")


def _office_choice_answer(label: str, options: list[str] | None,
                          job: dict | None = None) -> str | None:
    q = " ".join((label or "").lower().split())
    if options and job and _PREFERRED_OFFICE_RE.search(q) and not _MULTI_PICK_RE.search(q):
        # Single-choice "preferred office": the office the posting itself is
        # based in (Aurora 2026-12-18), given relocation + in-office are OK.
        sd = config.screener_prefs()
        if _willing_to_relocate() and \
                str(sd.get("accept_in_office_or_hybrid", "")).strip().lower() in ("yes", "true"):
            loc = str(job.get("location") or "").lower()
            hits = [o for o in options
                    if (o or "").split(",")[0].strip().lower()
                    and (o or "").split(",")[0].strip().lower() in loc]
            if len(hits) == 1:
                return hits[0]
        return None
    if not options or not _OFFICE_CHOICE_RE.search(q) or not _MULTI_PICK_RE.search(q):
        return None
    if not _willing_to_relocate() or any(_NON_US_PLACE_RE.search((o or "").lower()) for o in options):
        return None
    sd = config.screener_prefs()
    if str(sd.get("accept_in_office_or_hybrid", "")).strip().lower() not in ("yes", "true"):
        return None
    return ", ".join(options)


def _work_arrangement_answer(label: str, options: list[str] | None) -> str | None:
    """All acceptable arrangements for a multi-select Onsite/Hybrid/Remote question,
    or None when this isn't one (every option must be an arrangement)."""
    # Yes/No "Are you open to working in a hybrid setup, 3 days/week onsite at
    # our Redwood City office?" (Character AI): his screener answer, with
    # relocation anywhere in the US already covered by the profile.
    if options and _HYBRID_YN_RE.search(label or "") and \
            {o.strip().lower() for o in options} <= {"yes", "no"}:
        prof = config.profile()
        sd = (prof.get("screener") or {}) if isinstance(prof, dict) else {}
        ok = str(sd.get("accept_in_office_or_hybrid", "")).strip().lower() in ("yes", "true")
        return _snap_to_option("Yes" if ok else "No", options)
    if not options or not _ARRANGEMENT_Q_RE.search(label or ""):
        return None
    if not all(_ARRANGEMENT_OPT_RE.match(o or "") for o in options):
        return None
    prof = config.profile()
    sd = (prof.get("screener") or {}) if isinstance(prof, dict) else {}
    office_ok = str(sd.get("accept_in_office_or_hybrid", "")).strip().lower() in ("yes", "true")
    picks = [o for o in options
             if re.match(r"\s*remote", o, re.I) or office_ok]
    return ", ".join(picks) if picks else ""


# "Are you located in <US place> and able to come into the office ...?" with an
# explicit relocation choice among the options (Unlearn: "Yes" / "Yes and Open
# to relocation" / "Not open to relocation" / "No"). the applicant is not located there
# but is willing to relocate anywhere in the US (preferences.willing_to_relocate),
# so the truthful pick is the option that says he is open to relocation -- never
# a bare "No" that hides it. Non-US places stay with the US-only rule.
_LOCATED_IN_RE = re.compile(r"\b(?:located|based|live|reside)\b.{0,80}\b(?:in|near|within)\b")


def _open_to_relocation_option(label: str, options: list[str] | None) -> str | None:
    if not options or not _willing_to_relocate():
        return None
    q = " ".join((label or "").lower().split())
    if not _LOCATED_IN_RE.search(q) or _NON_US_PLACE_RE.search(q):
        return None
    picks = [o for o in options
             if re.search(r"open to relocat|willing to relocat", (o or "").lower())
             and not re.search(r"\bnot\b|\bno\b|unwilling", (o or "").lower())]
    return picks[0] if len(picks) == 1 else None


# Three narrowly-worded questions answered from confirmed profile facts
# (Rwazi form): "May we contact references...?" (profile.references listed and
# screener.may_contact_current_employer == Yes), "how soon can you start?" with
# timing options (availability: immediately -> the soonest option offered), and
# "current country, city, and timezone" (address + US Eastern time for MD).
_REFS_CONTACT_RE = re.compile(r"\b(?:may|can) we contact (?:your )?references\b")
_START_SOON_RE = re.compile(r"how soon (?:can|could|would) you (?:start|begin|join)")
_COUNTRY_CITY_TZ_RE = re.compile(r"country.{0,20}city.{0,30}time ?zone|city.{0,20}country.{0,30}time ?zone")
_EASTERN_STATES = {"MD", "DC", "VA", "NY", "NJ", "PA", "MA", "CT", "DE", "NC", "SC", "GA", "FL",
                   "ME", "NH", "VT", "RI", "OH", "MI", "WV"}


def _profile_fact_misc_answer(label: str, options: list[str] | None) -> str | None:
    q = " ".join((label or "").lower().split())
    p = config.profile()
    scr = config.screener_prefs()
    if _REFS_CONTACT_RE.search(q):
        if p.get("references") and str(scr.get("may_contact_current_employer", "")).lower() == "yes":
            return _snap_to_option("Yes", options) if options else "Yes"
        return None
    if _START_SOON_RE.search(q) and options:
        avail = str(scr.get("availability") or p.get("availability", {}).get("notice_period") or "").lower()
        if "immediate" in avail:
            # Available immediately, but he holds a TA role: a two-week window
            # is the believable, truthful pick; else a week; else the soonest.
            for pat in (r"14 days|two weeks|2 weeks", r"7 days|one week|1 week"):
                hit = [o for o in options if re.search(pat, o.lower())]
                if hit:
                    return hit[0]
            return options[0]
        return None
    if _COUNTRY_CITY_TZ_RE.search(q):
        a = p.get("address", {}) or {}
        city, st, country = a.get("city"), a.get("state"), a.get("country")
        if city and st and country and str(st).upper() in _EASTERN_STATES:
            return f"{country}, {city}, {st} (Eastern Time, ET)"
        return None
    return None


_US_PERSON_RE = re.compile(r"\bu\.?s\.? person\b|export administration regulations|\bitar\b|\bexport control")
_RECORDING_RE = re.compile(r"\b(?:record|recording|transcrib\w*)\b.{0,80}\binterviews?\b|\binterviews?\b.{0,80}\b(?:record|recorded|recording|transcrib\w*)\b")
_DECLINE_FREE_RE = re.compile(r"declin\w* (?:will|does) not (?:affect|impact|influence)|(?:will|does) not (?:affect|impact) your (?:candidacy|application)")


def _optional_recording_consent_decline(label: str, options: list[str] | None) -> str | None:
    q = " ".join((label or "").lower().split())
    opts_txt = " ".join(options or []).lower()
    if not (_RECORDING_RE.search(q) and _DECLINE_FREE_RE.search(q)
            and ("consent" in q or "consent" in opts_txt or "opt in" in q)):
        return None
    if options:
        no = [o for o in options if re.match(r"\s*no\b", o or "", re.I)]
        return no[0] if len(no) == 1 else None
    return "No"


_DEMOGRAPHIC_FREE_RE = re.compile(
    r"\b(?:rac(?:e|ial)|ethnic\w*|gender|sex|sexual|orientation|lgbt\w*|transgender|"
    r"pronouns?|disab\w*|veteran|religio\w*|nationality|citizenship|age|birth)\b")
_CURRENT_SCHOOL_RE = re.compile(r"\b(?:school|university|college|institution)\b.{0,30}\b(?:currently|now) (?:attend|enrolled)|\bcurrently (?:attend|enrolled)\b|\bcurrent (?:school|university|college)\b")
_UG_GPA_FAMILY_RE = re.compile(r"\b(?:undergrad\w*|bachelor\W?s?)\b.{0,30}\bgpa\b|\bgpa\b.{0,30}\b(?:undergrad\w*|bachelor)")
_RELATIVES_RE = re.compile(r"\b(?:relatives?|family members?)\b.{0,60}\b(?:employed|work(?:ing)?|current(?:ly)?)\b")


def _salary_band_pick(value: Any, options: list[str] | None) -> str | None:
    """The option whose dollar band contains the numeric salary ``value``.

    Handles "$A - $B", "Under $A"/"Less than $A", "$A+"/"$A or more". Returns
    None when the value isn't a number or no option is a dollar band.
    """
    m = re.fullmatch(r"\$?\s*([\d,]+)(?:\.\d+)?\s*[kK]?", str(value or "").strip())
    if not m or not options:
        return None
    amt = int(m.group(1).replace(",", ""))
    if str(value).strip().lower().endswith("k"):
        amt *= 1000
    num = lambda t: int(t.replace(",", ""))
    for opt in options:
        o = str(opt)
        nums = [num(x) for x in re.findall(r"\$\s*([\d,]{4,})", o)]
        if len(nums) == 2 and nums[0] <= amt <= nums[1]:
            return opt
        if len(nums) == 1:
            if re.search(r"under|less than|below|<", o, re.I) and amt < nums[0]:
                return opt
            if re.search(r"\+|or more|and above|above|over", o, re.I) and amt >= nums[0]:
                return opt
    return None


def _gpa_range_pick(gpa: float, options: list[str]) -> str | None:
    hits = []
    for o in options:
        t = (o or "").strip()
        m = re.match(r"^\s*(\d(?:\.\d+)?)\s*[-\u2013to]+\s*(\d(?:\.\d+)?)\s*$", t)
        if m and float(m.group(1)) <= gpa <= float(m.group(2)):
            hits.append(o)
            continue
        m = re.match(r"^\s*(<|>|<=|>=|\u2264|\u2265)\s*(\d(?:\.\d+)?)\s*$", t)
        if m:
            op, v = m.group(1), float(m.group(2))
            if (op in ("<",) and gpa < v) or (op in (">",) and gpa > v) or \
               (op in ("<=", "\u2264") and gpa <= v) or (op in (">=", "\u2265") and gpa >= v):
                hits.append(o)
    return hits[0] if len(hits) == 1 else None


def _education_family_fact(label: str, options: list[str] | None) -> str | None:
    q = " ".join((label or "").lower().split())
    sd = config.screener_prefs()
    if _CURRENT_SCHOOL_RE.search(q) and "gpa" not in q:
        cur = str(sd.get("current_school") or "").strip()
        if not cur:
            return None
        if options:
            exact = [o for o in options if cur.lower() in (o or "").lower()]
            if exact:
                return exact[0]
            other = [o for o in options if re.match(r"\s*other\b", o or "", re.I)]
            return other[0] if other else None
        return cur
    # Bare education-entry fields ("Degree", "Discipline", "Field of study", "Major")
    # sit next to School = current_school, so they describe the M.S. (Astera 2026-12-19:
    # the writer paired Example State with "Bachelor's" / "Economics").
    if re.fullmatch(r"(?:highest\s+)?degree(?:\s+(?:type|level|earned))?\s*\*?", q):
        lvl = str(sd.get("highest_education_level") or "").strip()  # "Master's Degree"
        if not lvl:
            return None
        if not options:
            return lvl
        pick = [o for o in options if re.search(r"\bmaster'?s?\b|\bm\.?s\.?\b", o or "", re.I)
                and not re.search(r"business|m\.?b\.?a", o or "", re.I)]
        return pick[0] if pick else None
    if re.fullmatch(r"(?:discipline|field\s+of\s+study|major|area\s+of\s+study)\s*\*?", q):
        prefs = ("Advanced Computing", "Computer Science", "Computer and Information Science",
                 "Computer Engineering", "Information Technology")
        if not options:
            return "Advanced Computing"
        for want in prefs:
            hit = [o for o in options if (o or "").strip().lower() == want.lower()]
            if hit:
                return hit[0]
        return None
    if _UG_GPA_FAMILY_RE.search(q):
        g = str(sd.get("undergraduate_gpa") or "").strip()
        try:
            gv = float(g)
        except ValueError:
            return None
        return _gpa_range_pick(gv, options) if options else g
    if _RELATIVES_RE.search(q) and not re.search(r"\bwhat\b|\bname\b|\brelationship\b", q):
        r = str(sd.get("relatives_at_company") or "").strip()
        if not r:
            return None
        return _snap_to_option(r, options) if options else r
    return None


_IMMIGRATION_CASE_RE = re.compile(
    r"immigration\s+(?:case|petition|application|process)|"
    r"pending\s+(?:green\s+card|petition|i-?485|i-?140|adjustment)|"
    r"h-?1b\s+(?:extension|transfer|petition)|green\s+card\s+(?:process|application|petition)",
    re.IGNORECASE)



# --------------------------------------------------------------------------- #
# Salary expectation (the applicant 2026-12-19): posted range -> its midpoint; no posted
# range -> screener.desired_salary (80000).
# --------------------------------------------------------------------------- #
_SALARY_Q_RE = re.compile(
    r"salary|compensation\s*(?:expectation|requirement)|expected\s*(?:pay|comp|base)|"
    r"desired\s*(?:pay|comp|base)|pay\s*expectation|(?:base|total)\s*comp", re.I)
_SALARY_NOT_RE = re.compile(r"\b(?:acceptable|comfortable|okay|ok with|aligned?|agree|align)\b", re.I)
_RANGE_RE = re.compile(
    r"\$\s*(\d{2,3}(?:,\d{3})+|\d{2,3}(?:\.\d+)?\s*[kK]?)\s*(?:USD\s*)?(?:-|\u2013|\u2014|to)\s*"
    r"\$?\s*(\d{2,3}(?:,\d{3})+|\d{2,3}(?:\.\d+)?\s*[kK])")


def _money(tok: str) -> int:
    tok = tok.replace(",", "").replace(" ", "")
    return int(float(tok[:-1]) * 1000) if tok[-1:] in "kK" else int(tok)


def posted_salary_range(job: dict[str, Any] | None) -> tuple[int, int] | None:
    """The posting's yearly USD base range: the ATS's structured band first, else the
    first '$149,000 - $160,000' / '$200K - $400K' range in the text (hourly skipped)."""
    if not job:
        return None
    raw = job.get("raw_json")
    try:
        rj = json.loads(raw) if isinstance(raw, str) else (raw or {})
    except ValueError:
        rj = {}
    sal = (rj or {}).get("salary") if isinstance(rj, dict) else None
    if isinstance(sal, dict) and sal.get("min") and sal.get("max"):
        return int(sal["min"]), int(sal["max"])
    text = re.sub(r"<[^>]+>", " ", job.get("description") or "")
    for m in _RANGE_RE.finditer(text):
        g1, g2 = m.group(1).strip(), m.group(2).strip()
        if g1[-1:].isdigit() and "," not in g1:
            if g2[-1:] not in "kK":
                continue            # "$150 - $250": not a yearly band
            g1 += "K"               # "$150–250K": the K covers both ends
        lo, hi = _money(g1), _money(g2)
        tail = text[m.end():m.end() + 25].lower()
        if re.search(r"hour|/\s*hr|per\s*hr", tail):
            continue
        if 20000 <= lo <= hi <= 2000000:
            return lo, hi
    return None


def salary_expectation_answer(label: str, options: list[str] | None,
                              job: dict[str, Any] | None) -> str | None:
    """Free-text salary-expectation answer, or None when this rule does not apply."""
    if not _SALARY_Q_RE.search(label or "") or _SALARY_NOT_RE.search(label or ""):
        return None
    if options:
        return None
    rng = posted_salary_range(job)
    if rng:
        return str(int(round((rng[0] + rng[1]) / 2 / 1000.0)) * 1000)
    return None

_START_Q_RE = re.compile(r"\b(?:start|begin|join|available|availability|earliest)\b", re.IGNORECASE)


def start_date_for_picker(label: str, today=None) -> str:
    """A DATE-PICKER start-date field (Arena 2026-12-19: "When could you start
    working?" rejected "Immediately"): the later of availability.earliest_start
    and today, as MM/DD/YYYY. Any other date question -> "" (never guessed)."""
    import datetime as _dt
    if not _START_Q_RE.search(label or ""):
        return ""
    today = today or _dt.date.today()
    raw = str(((config.profile() or {}).get("availability") or {}).get("earliest_start") or "").strip()
    try:
        d = max(_dt.date.fromisoformat(raw), today)
    except ValueError:
        return ""
    return d.strftime("%m/%d/%Y")


def answer_for_field(label: str, options: list[str] | None = None, *,
                     job: dict[str, Any] | None = None,
                     keywords: list[str] | None = None) -> str:
    """Resolve the value to enter for ANY control (text/select/radio/custom).

    Deterministic profile mapping wins (name/email/EEO/auth/etc.); otherwise the
    question is answered via ``answer_custom_question`` (LLM + safe fallback).
    When ``options`` are given the result is snapped to the closest one, so this
    also drives native selects, custom dropdowns, and radio groups.
    """
    # An answer the applicant confirmed for this EXACT label (screener.custom_answers)
    # beats every heuristic (Tenex 2026-12-19: a relocation rule returned ""
    # before the stored answer was reached). Eligibility labels can't be stored.
    _exact = config.custom_answer(label)
    if _exact:
        _snapped = _snap_to_option(_exact, options) if options else _exact
        if _snapped:
            return _snapped
    # No-answer demographic self-ID (sexual orientation / "person of transgender
    # experience"): never fabricate an identity. Pick a decline option if offered;
    # otherwise return "" so the (required) control stays empty -> needs_human.
    # Checked FIRST so "transgender" is not hijacked by the gender->Male mapping.
    if _is_no_answer_demographic(label):
        return _decline_option(options) or ""
    sal = salary_expectation_answer(label, options, job)
    if sal is not None:
        return sal
    # Optional interview-recording consent ("we use BrightHire to record and
    # transcribe interviews ... Declining will not affect your candidacy"):
    # never consent on the applicant's behalf; declining commits him to nothing and the
    # form says it costs nothing, so pick the "No" option.
    dec = _optional_recording_consent_decline(label, options)
    if dec is not None:
        return dec
    # GPA threshold yes/no ("Do you have a GPA (current studies or most recent) of
    # 3.3 or higher?" -- Celonis 2026-12-19 came back null): compare the real GPA
    # for the degree the question names with the threshold. Cross-degree asks
    # stay blank (no single truthful number).
    m_gpa = re.search(r"\bgpa\b.{0,80}?\b([1-4](?:\.\d{1,2})?)\s*(?:/\s*4(?:\.0)?\s*)?(?:or\s+(?:higher|above|greater|better)|\+)",
                      label or "", re.IGNORECASE)
    if m_gpa and options and {o.strip().lower() for o in options} >= {"yes", "no"} \
            and not _CROSS_DEGREE_GPA_RE.search(label or ""):
        scr = (config.profile() or {}).get("screener") or {}
        key = "undergraduate_gpa" if (_UNDERGRAD_GPA_RE.search(label or "")
                                      and not _GRADUATE_GPA_RE.search(label or "")) else "gpa"
        try:
            have = float(str(scr.get(key) or "").strip())
        except ValueError:
            have = None
        if have is not None:
            want = "yes" if have >= float(m_gpa.group(1)) else "no"
            return next(o for o in options if o.strip().lower() == want)
    if (re.match(r"^\s*(?:\d+(?:[-.]\d+)*\.?\s*)?if\s+(?:yes|so|you\s+(?:answered|selected|said)\s+[\"'\u201c]?yes|you\s+(?:do\s+|will\s+)?(?:require|need)\b)",
                 label or "", re.IGNORECASE)
            # Arena 2026-12-19: "If yes, please select the option that best describes
            # your situation:" names the visa only in its options.
            and re.search(r"visa|sponsor|immigration|h-?1b", (label or "") + " " + " ".join(options or []), re.IGNORECASE)
            and not (config.profile().get("work_authorization") or {}).get("requires_sponsorship")):
        # "2-1. If Yes: what visa sponsorship will you require? Do you hold a
        # valid U.S. visa?" -- a follow-up to a sponsorship question he answered
        # "No"; a bare "No" here would read as "holds no valid visa".
        # When every option names a visa type (Tabs 2026-12-19: "New employment
        # visa sponsorship" / "Transfer ..."), no option is true: leave it blank.
        if options:
            na = _snap_to_option("N/A", options)
            return na if re.search(r"n/?a|not applicable|none|^no\b", na or "", re.IGNORECASE) else ""
        return "N/A"
    # Short factual education fields ("What institution(s) did you graduate from?",
    # "What was your major/minor?") got 150-word essays (Raindrop 2026-12-19).
    if not options:
        scr = (config.profile() or {}).get("screener") or {}
        if re.search(r"(?:which|what)\s+(?:institution|school|universit|college)s?(?:\(s\))?\s+(?:did|have)\s+you\s+(?:graduate|attend|stud)|"
                     r"(?:institution|school|universit|college)s?(?:\(s\))?\s+(?:you\s+)?(?:graduated|attended)\b",
                     label or "", re.IGNORECASE) and scr.get("schools_attended"):
            return str(scr["schools_attended"])
        if re.search(r"^\s*(?:what\s+(?:was|is)\s+your\s+)?(?:major|field\s+of\s+study|area\s+of\s+study)(?:\s*(?:/|and|or)\s*minor)?\s*\??\s*$",
                     label or "", re.IGNORECASE) and scr.get("majors"):
            return str(scr["majors"])
    # Employee-referral questions (SafetyKit 2026-12-19: yes/no came back null and
    # "If so, which team member referred you?" got the how-heard answer "Company
    # website"). No referrer is on file unless screener.referrer names one.
    _referrer = str(((config.profile() or {}).get("screener") or {}).get("referrer") or "").strip()
    if not _referrer:
        if re.search(r"\bwho\s+referred\s+you|\bwhich\s+(?:team\s+member|employee|person)\b.{0,20}\brefer|"
                     r"\bname\s+of\s+(?:your\s+|the\s+)?(?:referr(?:er|al)|employee\s+who\s+referred)|"
                     r"^\s*if\s+(?:so|yes)\b.{0,40}\breferr|^\s*if\s+you\s+were\s+referred\b", label or "", re.IGNORECASE):
            # Tenex 2026-12-19: "...list their name. If this is not applicable,
            # please list N/A." -- the form asks for N/A in that case.
            return "N/A" if (not options and re.search(r"\bN/?A\b", label or "")) else ""
        if options and {o.strip().lower() for o in options} >= {"yes", "no"} and re.search(
                r"\b(?:were|was|are)\s+you\s+referred\b|\bdid\s+(?:a|an|any)\s+.{0,30}\brefer\s+you\b|"
                r"\breferred\s+by\s+(?:a|an)\s+(?:current\s+)?(?:employee|team\s+member|friend)", label or "", re.IGNORECASE):
            return next(o for o in options if o.strip().lower() == "no")
    sm = re.search(r"\b(twitter|x\.com|facebook|instagram|tiktok|mastodon|bluesky|threads|youtube)\b",
                   label or "", re.IGNORECASE)
    if sm and not options:
        # Social-media URL fields: his own link if the profile has one, else
        # blank (never "N/A" from the essay writer in a URL box).
        links = (config.profile() or {}).get("links") or {}
        return str(links.get(sm.group(1).lower(), "") or "").strip()
    # "Earliest you would be available to start?" with duration options ("One week",
    # "Two weeks", "One month +"): he is available immediately (screener.availability),
    # so the shortest option is the truthful one (Fluidstack 2026-12-19 left it blank).
    if options and is_availability_question(label or "") and all(
            re.search(r"week|month|day|immediate|asap|now", o or "", re.I) for o in options):
        avail = str(((config.profile() or {}).get("screener") or {}).get("availability", "")).lower()
        if avail.startswith("immediate") or avail in ("now", "asap"):
            imm = [o for o in options if re.search(r"immediate|asap|right away|now", o, re.I)]
            if imm:
                return imm[0]
            _n = {"one": 1, "two": 2, "three": 3, "four": 4, "six": 6}
            def _days(o: str) -> float:
                m = re.search(r"(\d+|one|two|three|four|six)\s*(day|week|month)", o, re.I)
                if not m:
                    return 1e9
                k = m.group(1).lower(); k = _n.get(k, k)
                return float(k) * {"day": 1, "week": 7, "month": 30}[m.group(2).lower()] + (0.5 if "+" in o else 0)
            return min(options, key=_days)
    # "Office Location" picker listing the company's offices: the office of the job
    # being applied to (Fluidstack 2026-12-19: SF job, left blank).
    if options and job and re.search(r"^\s*(?:preferred\s+)?office\s+location\s*\*?\s*$|which office", label or "", re.I):
        loc = str(job.get("location") or "").lower()
        city = re.split(r"[,(/;-]", loc)[0].strip()
        hits = [o for o in options if city and city in o.lower()]
        if len(hits) == 1:
            return hits[0]
    # On-site / hub question whose options include "not currently in <place> but open to
    # relocation": he lives in Anytown, MD and relocates anywhere in the US (Gamma
    # 2026-12-19 picked "No, I am looking for remote opportunities" -- false).
    if options and _willing_to_relocate() and re.search(
            r"on-?site|in[- ]office|office|currently (?:located|based)|days? (?:a|per) week|hybrid|bay area|relocat",
            label or "", re.I):
        # "Yes, but I would require relocation" (Cogent 2026-12-19 picked "Yes, I can
        # work in New York" -- reads as local) counts as the relocation answer too.
        reloc = [o for o in options if (re.search(r"\b(?:open|willing|able|happy)\s+to\s+relocat", o or "", re.I)
                                        or re.match(r"\s*yes\b.*\b(?:require|need)s?\s+(?:to\s+)?relocat", o or "", re.I))
                 and not re.search(r"\b(?:not|un)\s*(?:open|willing|able)\s+to\s+relocat", o or "", re.I)
                 and not _NON_US_RELOC_OPT_RE.search(o or "")]
        if len(reloc) == 1:
            return reloc[0]
        if len(reloc) > 1:
            # Several cities he would relocate to ("I live in / am willing to relocate to
            # NYC" / "... SF", Clay 2026-12-19): all are true; take the one nearest Maryland.
            near = [o for o in reloc if re.search(r"\b(?:NYC|New York|DC|D\.C\.|Washington|Baltimore|"
                                                   r"Philadelphia|Boston|Virginia|Maryland|East Coast)\b", o)]
            return (near or reloc)[0]
    # Commuting-distance / hub questions whose options mix "remote role", "I would need to
    # relocate", "not willing to relocate", "I am local" (Akasa 2026-12-19 picked "not
    # willing" -- false: he relocates anywhere in the US).
    if options and re.search(r"commut|office hub|within .{0,20}distance", label or "", re.I) and any(
            re.search(r"relocat", o or "", re.I) for o in options):
        remote_job = False
        if job:
            try:
                rj = json.loads(job.get("raw_json") or "{}") if isinstance(job.get("raw_json"), str) else {}
            except ValueError:
                rj = {}
            remote_job = bool(rj.get("isRemote")) or str(rj.get("workplaceType") or "").lower() == "remote"
            # The feed's remote flag can be wrong (Akasa: "must be based in either the SF Bay
            # Area or NYC and attend our in office days") -- the posting text wins.
            if remote_job and re.search(
                    r"must\s+be\s+based\s+in|in[- ]office\s+days|\b(?:hybrid|onsite|on-site)\b|"
                    r"days?\s+(?:a|per)\s+week\s+in\s+(?:the\s+|our\s+)?office|\(\s*\d-\d\s*x\s*/\s*week",
                    str(job.get("description") or ""), re.I):
                remote_job = False
        if remote_job:
            hit = [o for o in options if re.search(r"remote\s+role|applying\s+for\s+a\s+remote", o or "", re.I)]
            if hit:
                return hit[0]
        willing = str(config.screener_prefs().get("willing_to_relocate") or "").lower().startswith("y")
        if willing:
            hit = [o for o in options if re.search(r"relocat", o or "", re.I)
                   and not re.search(r"\bnot\b|unwilling|n't", o or "", re.I)]
            if hit:
                return hit[0]
    # Attention checks: "To confirm you read instructions, select the SECOND option".
    _ord = re.search(r"\b(?:select|choose|pick|click)\s+(?:the\s+)?(first|second|third|fourth|fifth|last)\s+(?:option|answer|choice)",
                     label or "", re.IGNORECASE)
    if options and _ord:
        idx = {"first": 0, "second": 1, "third": 2, "fourth": 3, "fifth": 4, "last": -1}[_ord.group(1).lower()]
        if -len(options) <= idx < len(options):
            return options[idx]
    # "If you were referred by an employee, list their name. Leave blank if not."
    if not options and re.search(r"referr?ed by", label or "", re.IGNORECASE) and re.search(
            r"\bname\b", label or "", re.IGNORECASE):
        heard = str((config.profile().get("screener", {}) or {}).get("how_heard", "")).lower()
        if "refer" not in heard:
            return ""
    if options and re.search(r"where are you (?:currently )?(?:based|located)|where do you (?:currently )?live|current (?:location|metro)",
                             label or "", re.IGNORECASE):
        addr = config.profile().get("address", {}) or {}
        home = [x for x in (addr.get("city"), addr.get("state"), "Baltimore", "Maryland") if x]
        if not any(re.search(re.escape(h), o, re.IGNORECASE) for h in home for o in options):
            other = [o for o in options if re.search(r"\bother\b", o, re.IGNORECASE)
                     and re.search(r"\b(?:US|U\.S\.|United States|USA)\b", o)]
            if len(other) == 1:
                # "Where are you based?" [NYC metro, Atlanta metro, Other US city, Outside US]
                return other[0]
    if (options and _willing_to_relocate()
            and re.search(r"location\(s\)|which locations?|select .*locations?", label or "", re.IGNORECASE)
            and re.search(r"willing|able|open", label or "", re.IGNORECASE)):
        us = [o for o in options if re.search(r"\b(?:USA|United States|U\.S\.)\b", o)
              or any(re.search(r",\s*" + ab + r"\b", o) for ab in _US_STATE_ABBR_TO_NAME)]
        if us:
            # "Which location(s) are you willing to be located in?" -- he will
            # relocate anywhere in the US (never abroad).
            return ", ".join(us)
    if re.search(r"work\s+authori[sz]ation", label or "", re.IGNORECASE) and re.search(
            r"detail|additional|explain|describe", label or "", re.IGNORECASE) and not options:
        return str((config.profile().get("work_authorization") or {}).get("authorized_statement", "") or "")
    if options and _willing_to_relocate() and re.search(
            r"geographic|location|relocat|where .* (?:work|based)|work arrangement|commut",
            label or "", re.IGNORECASE):
        reloc = [o for o in options if re.search(r"\bwilling to relocate\b", o, re.IGNORECASE)
                 and not re.search(r"\bnot\b|\bunwilling\b", o, re.IGNORECASE)]
        if len(reloc) == 1:
            # "What is your current geographic availability?" with a "willing
            # to relocate if selected" option: his confirmed relocation answer.
            return reloc[0]
    if _IMMIGRATION_CASE_RE.search(label or "") and not re.search(r"sponsor", label or "", re.IGNORECASE):
        # "Do you have an active immigration case (H-1B extension, green
        # card)?" -- a fact only the applicant knows; never inferred from work
        # authorization. Configured screener.active_immigration_case or blank.
        v = str(config.screener_prefs().get("active_immigration_case", "") or "").strip()
        return (_snap_to_option(v, options) if options and v else v) or ""
    fact = _education_family_fact(label, options)
    if fact is not None:
        return fact
    # Export-control "U.S. person" status (EAR/ITAR: citizen, permanent
    # resident or protected individual). Work authorization does not settle it,
    # so it is answered only from an explicit profile fact
    # (work_authorization.us_person: true/false), never inferred.
    if _US_PERSON_RE.search(" ".join((label or "").lower().split()) + " " + " ".join(options or []).lower()):
        up = (config.profile().get("work_authorization") or {}).get("us_person")
        if up is None:
            return ""
        if options:
            pick = [o for o in options if re.search(r"\bnot a u\.?s\.? person", o, re.I)] if up is False \
                else [o for o in options if re.search(r"\bi am a u\.?s\.? person", o, re.I)]
            if up is False:
                pick = [o for o in pick if not re.search(r"\bi am a (?:current )?citizen or permanent resident of cuba", o, re.I)
                        and re.search(r"\bnot a (?:current )?citizen or permanent resident of cuba", o, re.I)] or []
            return pick[0] if len(pick) == 1 else ""
        return "Yes" if up else "No"
    # Numbered reference CONTACT field ("Reference 1 Name/Email/Phone/...").
    # Checked BEFORE map_label_to_value, which would otherwise wrongly fill a
    # field like "Reference 1 Phone" with the APPLICANT'S OWN phone number via
    # the generic phone/email/name LABEL_HINTS -- see reference_slot_and_field's
    # module comment. Truthful and never fabricated: an unconfigured slot/
    # field resolves to "" (-> honest needs_human), never someone's real
    # profile contact info repurposed for a different person.
    slot = reference_slot_and_field(label)
    if slot is not None:
        ans = _reference_slot_value(*slot)
        return _snap_to_option(ans, options) if options else ans
    # "Open to working (select all that apply): Onsite / Hybrid / Remote".
    # Multi-select work-arrangement question: every arrangement the profile
    # accepts (remote preferred; in-office/hybrid accepted per screener
    # accept_in_office_or_hybrid). Joined with ", " for the browser to tick.
    arr = _work_arrangement_answer(label, options)
    if arr is not None:
        return arr
    office = _office_choice_answer(label, options, job)
    if office is not None:
        return office
    trav = _travel_level_answer(label, options)
    if trav is not None:
        return trav
    bach = _bachelor_completion_answer(label, options)
    if bach is not None:
        return bach
    reloc = _open_to_relocation_option(label, options)
    if reloc is not None:
        return reloc
    misc = _profile_fact_misc_answer(label, options)
    if misc is not None:
        return misc
    dist = _current_distance_answer(label, options)
    if dist == "__HUMAN__":
        return None
    if dist is not None:
        return dist
    know = _know_employee_answer(label, options)
    if know is not None:
        return know
    # An answer the applicant typed once on the local website for this exact
    # label (profile.yaml screener.custom_answers). It exists because the
    # paths below came up empty for this label before, so it goes first.
    # Eligibility labels can't be stored there (web/profile_store.py).
    custom = config.custom_answer(label)
    if custom:
        snapped = _snap_to_option(custom, options) if options else custom
        if snapped:
            return snapped
    mapped = map_label_to_value(label)
    if mapped:
        if not options:
            return mapped
        if (re.match(r"\s*(?:are|is)\s+you\s+(?:legally\s+)?authori[sz]ed\s+to\s+work", label or "", re.I)
                and not any(_norm_snap_key(o) in ("yes", "no") for o in options)):
            st = _work_auth_status_option(options)
            if st:
                return st
        snapped = _snap_to_option(mapped, options)
        if not snapped:
            # A state/location dropdown lists FULL state names ("Maryland") or
            # abbreviations, while the profile stores "City, ST" ("Anytown,
            # MD") or a bare state. Retry snapping the STATE in both forms so a
            # truthful location answer isn't dropped to a false blank (proven
            # live: Pinterest "What U.S. State ...", Nextdoor "Where do you
            # currently reside?" -- a state dropdown).
            for cand in _state_snap_candidates(mapped):
                snapped = _snap_to_option(cand, options)
                if snapped:
                    break
        if snapped:
            return snapped
        # A numeric salary answer ("80000") vs a dropdown of salary BANDS
        # ("$80,000 - $89,999", "Under $40,000", "$225,000+"): pick the band
        # that contains the profile figure (EQT 2026-12-18 returned a false
        # blank). Only for salary/compensation labels.
        if re.search(r"salary|compensation|pay", label or "", re.I):
            band = _salary_band_pick(mapped, options)
            if band:
                return band
        # The label-hint mapping produced a value that does NOT fit the given
        # options -- a broad hint ("salary" -> "80000") matching a yes/no
        # question ("Do you accept the listed salary range?"). Rather than
        # return a false blank, FALL THROUGH to answer_custom_question's richer,
        # intent-aware handlers (acceptance/policy/experience/...), which also
        # snap. This makes map_label_to_value non-terminal whenever its value
        # can't apply, fixing a whole class of hint-hijack blanks.
    from .. import essay
    if job and essay.is_tiered_question(label, options):
        # Graded self-assessment: never default to the strongest claim.
        return essay.pick_tier(job, label, list(options or []))
    return answer_custom_question(label, options=options, job=job, keywords=keywords)


# Generic tokens that carry no role signal for keyword extraction.
_KW_STOP = {"the", "a", "an", "and", "or", "of", "for", "to", "in", "on", "at",
            "with", "senior", "staff", "principal", "lead", "junior", "sr", "jr",
            "ii", "iii", "iv", "i", "remote", "hybrid", "onsite"}

# Domain terms worth surfacing from a job description when present.
_KW_DOMAIN = ("llm", "evaluation", "reinforcement learning", "rlhf", "nlp",
              "alignment", "safety", "machine learning", "deep learning",
              "research", "pytorch", "inference", "pre-training", "post-training",
              "fine-tuning", "agents", "multimodal")


def derive_keywords(job: dict[str, Any] | None, limit: int = 10) -> list[str]:
    """Salient role keywords from a job's title + description (pure helper).

    Threaded into answer generation so free-text answers stay role-specific.
    """
    if not job:
        return []
    title = str(job.get("title", "") or "")
    desc = str(job.get("description", "") or "").lower()
    kws: list[str] = []
    for tok in re.findall(r"[a-zA-Z][a-zA-Z0-9+#./-]{2,}", title.lower()):
        if tok not in _KW_STOP and tok not in kws:
            kws.append(tok)
    for term in _KW_DOMAIN:
        if term in desc and term not in kws:
            kws.append(term)
    return kws[:limit]


# Filler words ignored when matching an answer to an option by token overlap.
# Negation words are handled by _is_negative (polarity gate), so they are dropped
# from the token set here.
_SNAP_STOP = {"i", "a", "an", "the", "am", "is", "are", "to", "of", "or", "and",
              "in", "my", "do", "does", "not", "no", "nor", "yes", "have", "has",
              "for", "on", "as", "at", "with", "that", "this", "you", "your",
              "will", "would", "any"}

# KILL SHOT #3 (adversarial audit, "Company Alumni Job Board"): tokens so
# GENERIC to job-application forms that sharing ONLY one of them between a
# desired answer and an option is NOT a trustworthy signal of a real match --
# e.g. desired "Company website" shares only the token "company" with the
# option "Company Alumni Job Board" (a completely different, unrelated
# choice), yet the OLD single-candidate tie-break (`len(tied) == 1`) still
# committed to it. These are dropped from consideration as the SOLE basis for
# a match, on top of (not instead of) `_SNAP_STOP` (which is about grammatical
# filler; this set is about job-board/application vocabulary that recurs
# across many unrelated options).
_SNAP_GENERIC_TOKENS = {
    "company", "website", "job", "board", "career", "careers", "portal",
    "site", "page", "the", "a", "of", "and", "role", "position",
    "application", "apply", "form", "online",
}

_NEGATION_RE = re.compile(
    r"\bnot\b|\bno\b|\bnone\b|\bnever\b|\bdecline\b|\bwithout\b|do(?:es)?n'?t|"
    r"\bdon\b|\bam not\b", re.IGNORECASE)


def _is_negative(s: str) -> bool:
    """True if a phrase reads as a negative / declining answer (polarity gate)."""
    return bool(_NEGATION_RE.search(s or ""))


# Gender self-ID synonyms so a profile "Male"/"Female" lands on a form that
# instead labels its options "Man"/"Woman" (and vice-versa). Consulted BEFORE the
# generic substring match, which would otherwise snap "Male" onto "Female"
# (because "male" is a substring of "female") — a fabricated demographic answer.
_GENDER_SYNONYMS: dict[str, set[str]] = {
    "male": {"male", "man"},
    "man": {"male", "man"},
    "female": {"female", "woman"},
    "woman": {"female", "woman"},
}

# All gender terms (both polarities) — used to veto a substring/fallback match
# that would land "Male" on "Female" (because "male" is a substring of "female").
_ALL_GENDER_TERMS = {"male", "man", "female", "woman"}

# LIVE BUG (Samsara "What is the highest level of education you have
# completed?" react-select, options ['High School Diploma/GED','Associate',
# 'Bachelor’s','Master’s','PhD','JD']): the option text uses a CURLY/typographic
# apostrophe (U+2019 RIGHT SINGLE QUOTATION MARK, "Master’s"), copy-pasted
# straight out of a design doc, while our truthful answer ("Master's Degree")
# is typed with a plain ASCII apostrophe (U+0027). The two are visually
# identical but byte-for-byte different, so every comparison below (exact,
# substring) silently failed to match and a CORRECT answer blanked to
# needs_human. Normalized here for COMPARISON ONLY -- `_norm_snap_key` is never
# used to build the returned value, so the option text handed back to the
# caller (and ultimately typed/selected on the real page) is always the
# ORIGINAL, unmodified option string.
_CURLY_PUNCT_TRANSLATION = str.maketrans({
    "’": "'",  # RIGHT SINGLE QUOTATION MARK -> '
    "‘": "'",  # LEFT SINGLE QUOTATION MARK -> '
    "“": '"',  # LEFT DOUBLE QUOTATION MARK -> "
    "”": '"',  # RIGHT DOUBLE QUOTATION MARK -> "
})


def _norm_snap_key(s: str) -> str:
    """Lowercased, whitespace-collapsed comparison key for `_snap_to_option`,
    with curly quotes/apostrophes mapped to their ASCII equivalents -- see the
    module comment above `_CURLY_PUNCT_TRANSLATION`. Comparison-only; never
    used for the value actually returned/typed."""
    normalized = (s or "").translate(_CURLY_PUNCT_TRANSLATION)
    return re.sub(r"\s+", " ", normalized).strip().lower()


def _range_option_for(v: float, options: list[str]) -> str | None:
    """The option whose numeric range ("0-5 years", "$76,000 - $85,000", "8 +",
    "Less than 1", "20+ years") contains v, or None if options are not ranges."""
    ranges = []
    for opt in options:
        o = (opt or "").replace(",", "").lower()
        m = re.search(r"(\d+(?:\.\d+)?)\s*(?:-|–|—|to)\s*\$?\s*(\d+(?:\.\d+)?)", o)
        if m:
            ranges.append((float(m.group(1)), float(m.group(2)), opt))
            continue
        m = re.search(r"(\d+(?:\.\d+)?)\s*\+|(?:more than|over|at least)\s*\$?(\d+(?:\.\d+)?)", o)
        if m:
            ranges.append((float(m.group(1) or m.group(2)), float("inf"), opt))
            continue
        m = re.search(r"(?:less than|under|fewer than)\s*\$?(\d+(?:\.\d+)?)", o)
        if m:
            ranges.append((float("-inf"), float(m.group(1)) - 1e-9, opt))
            continue
        m = re.fullmatch(r"\s*\$?(\d+(?:\.\d+)?)\s*(?:years?|yrs?)?\s*", o)
        if m:
            ranges.append((float(m.group(1)), float(m.group(1)) + 0.999, opt))
    if len(ranges) < 2:
        return None
    # Half-open first ("2 - 3" / "3 - 4": 3 years is "3 - 4"), then closed with
    # integer slack ("6-7 years" holds 7.5; "$76,000 - $85,000" holds 85,000).
    for lo, hi, opt in ranges:
        if lo <= v < hi:
            return opt
    for lo, hi, opt in ranges:
        if lo <= v <= hi + 0.999:
            return opt
    return None


def _snap_to_option(answer: str, options: list[str]) -> str:
    # RED TEAM FINDING (FIX 6): an empty/blank answer (e.g. a blank profile
    # field reaching answer_custom_question, or a demographic question with
    # no truthful answer -- see _is_no_answer_demographic) used to fall
    # through every branch below and land on the FIRST substring check ("" in
    # ol is always True), fabricating an affirmative answer from options[0]
    # (e.g. "I am a veteran", "Yes"). Guarded here so a genuinely blank answer
    # ALWAYS stays blank -- the caller then leaves the control unfilled,
    # surfacing honestly as needs_human, rather than snapping to a fabricated
    # option.
    if not answer or not answer.strip():
        return ""
    a = _norm_snap_key(answer)
    for opt in options:
        if _norm_snap_key(opt) == a:
            return opt
    # Numeric answer into range options ("3" -> "0-5 years", never "12-13 years"
    # by a substring hit on the 3; Kobie 2026-12-18).
    num = re.fullmatch(r"\$?\s*(\d[\d,]*(?:\.\d+)?)\s*(?:\+|years?|yrs?)?", a)
    if num:
        v = float(num.group(1).replace(",", ""))
        hit = _range_option_for(v, options)
        if hit is not None:
            return hit
    # Gender synonym match (before substring, to avoid Male -> Female).
    syn = _GENDER_SYNONYMS.get(a)
    if syn:
        for opt in options:
            if _norm_snap_key(opt) in syn:
                return opt
    for opt in options:
        ol = _norm_snap_key(opt)
        # Gender-opposite veto: if the answer is a gender term, a bare substring
        # hit onto a DIFFERENT gender term is a fabrication — skip it (the synonym
        # pass above already handled the correct same-gender match).
        if syn and ol in _ALL_GENDER_TERMS and ol not in syn:
            continue
        if a in ("yes", "no") and not re.search(rf"\b{a}\b", ol):
            continue          # "No" must not hit "now" (Intercom 2026-12-19)
        if a in ol:
            return opt
    # An option named INSIDE the answer: whole-word only ("Go" must not hit "good",
    # Tenex 2026-12-19), and the option the answer names FIRST wins.
    named = []
    for opt in options:
        ol = _norm_snap_key(opt)
        if not ol or (syn and ol in _ALL_GENDER_TERMS and ol not in syn):
            continue
        if a in ("yes", "no") and not re.search(rf"\b{a}\b", ol):
            continue
        m = re.search(rf"(?<![\w+#]){re.escape(ol)}(?![\w+#])", a)
        if m:
            named.append((m.start(), opt))
    if named:
        return min(named, key=lambda t: t[0])[1]
    # Yes/No snapping.
    if a.startswith("y"):
        for opt in options:
            if opt.strip().lower().startswith("y"):
                return opt
    if a.startswith("n"):
        for opt in options:
            ol = opt.strip().lower()
            # "No"/"Not ..."/"Never" but not "Now ..." or "N/A" (Intercom 2026-12-19).
            if ol.startswith("n") and not re.match(r"now\b|n/?a\b", ol):
                return opt
    # Negation-aware token overlap: pick the option that shares the most
    # meaningful words with the answer, but ONLY among options with the same
    # polarity (negative vs affirmative). This snaps long EEO phrasings safely —
    # the profile's "I am not a protected veteran" lands on a form's "I am not a
    # veteran" and NEVER on "I am a protected veteran" — so we never fabricate an
    # affirmative demographic answer. Falls through to blank-safe defaults below.
    #
    # FIX 11 (RED TEAM FINDING, real captured Gusto form): the OLD version of
    # this loop committed to whichever option had the HIGHEST overlap count
    # even when that count was a WEAK, AMBIGUOUS tie -- proven live: the
    # answer "Company job board" shares exactly ONE token ("company") with
    # THREE different real Gusto options ("Company Blog", "Company Employee",
    # "Company Website"), and the old code silently picked whichever one
    # happened to be listed FIRST ("Company Blog") -- a fabricated, untrue
    # answer with no real reasoning behind it (proof: reversing the option
    # order flips the "answer"). A tie is only trustworthy when it resolves
    # to exactly ONE option, or the shared overlap is a genuinely
    # high/multi-word match (>=2 distinguishing tokens) -- a single shared
    # generic token split across MULTIPLE options is exactly the ambiguous
    # case that must NOT be guessed. `strong_match` stays None in that case,
    # and this function falls through to the anti-fabrication tail below
    # instead of committing to an arbitrary tied option.
    #
    # KILL SHOT #3 (adversarial audit): the guard above only protected a
    # MULTI-WAY tie -- when exactly ONE option happened to share a SINGLE
    # GENERIC token with the answer (e.g. desired "Company website" vs the
    # unrelated option "Company Alumni Job Board", sharing only "company"),
    # `len(tied) == 1` still committed to it, a fabrication with no real
    # support. A candidate is now only ever considered a match (regardless of
    # tie count) when its shared-token set contains at least one NON-generic
    # token (`_SNAP_GENERIC_TOKENS`) -- an overlap resting SOLELY on generic
    # job-board vocabulary is never trustworthy, so it's excluded from
    # `counts` entirely and this falls through to the anti-fabrication tail.
    a_neg = _is_negative(a)
    a_tokens = {t for t in re.findall(r"[a-z]+", a) if t not in _SNAP_STOP}
    strong_match: str | None = None
    if a_tokens:
        counts: dict[str, int] = {}
        for opt in options:
            ol = opt.lower()
            if _is_negative(ol) != a_neg:
                continue  # opposite polarity — refuse to snap onto it
            o_tokens = {t for t in re.findall(r"[a-z]+", ol) if t not in _SNAP_STOP}
            overlap = a_tokens & o_tokens
            if overlap and not overlap <= _SNAP_GENERIC_TOKENS:
                counts[opt] = len(overlap)
        if counts:
            best_n = max(counts.values())
            tied = [opt for opt, n in counts.items() if n == best_n]
            if best_n >= 2 or len(tied) == 1:
                strong_match = tied[0]
    if strong_match is not None:
        return strong_match
    # Polarity-safe fallback. A NEGATIVE/declining answer (e.g. the profile's
    # "I am not a protected veteran" against a form's "I have not served in the
    # military", which shares no distinguishing token) must NEVER default to
    # options[0] when that option is affirmative — that would fabricate an
    # affirmative demographic/veteran claim. Prefer the first same-polarity
    # (negative) option; a decline option, being negative, is picked here too.
    if a_neg:
        for opt in options:
            if _is_negative(opt.lower()):
                return opt
    if not options:
        return answer
    # Gender-opposite veto on the default too: never fabricate the opposite gender
    # as a last resort. If EVERY option is an opposite-gender term, leave blank.
    if syn and all(o.strip().lower() in _ALL_GENDER_TERMS
                   and o.strip().lower() not in syn for o in options):
        return ""
    # FIX 11 (continued): every match strategy above (exact / gender-synonym /
    # substring / yes-no / high-overlap token match) has now failed to find a
    # trustworthy answer -- committing to an arbitrary listed-first option
    # here would fabricate one with no real grounding (this is exactly how
    # "Company job board" -> "Company Blog" happened). Prefer, in order: (a) a
    # decline/neutral option ("prefer not to say", "decline to self-
    # identify", ...) if the form offers one -- it is always truthfully
    # applicable as a non-answer; (b) a bare "Other" option, likewise always
    # truthfully applicable; (c) blank, so the caller leaves a (required)
    # control genuinely empty and it surfaces honestly as needs_human instead
    # of a silently wrong guess.
    decline = _decline_option(options)
    if decline:
        return decline
    other = next((opt for opt in options if opt.strip().lower() == "other"), None)
    if other:
        return other
    return ""


def _profile_facts(p: dict[str, Any]) -> str:
    sd = p.get("screener_defaults", {})
    return (
        f"Name: {p.get('identity',{}).get('full_name','')}. "
        f"Degree: {sd.get('highest_degree','')}. "
        f"ML experience: {sd.get('years_experience_ml','')} years. "
        f"Interest: {sd.get('why_interested','')} "
        f"Work authorized in US, no sponsorship needed."
    )


def build_plan(job: dict[str, Any], resume_path, cover_path=None) -> dict[str, Any]:
    """Compute the full fill plan WITHOUT a browser (used by dry-run + tests)."""
    vals = field_values()
    return {
        "url": job.get("apply_url") or job.get("url"),
        "resume_path": str(resume_path) if resume_path else None,
        "cover_path": str(cover_path) if cover_path else None,
        "values": vals,
    }


# --------------------------------------------------------------------------- #
# Post-submit verification (PURE: operate on text/HTML strings, no browser).
# These are the honesty guardrails: a "submitted" status is only ever returned
# when detect_success_signal is positive, and a submit attempt that yields
# validation errors becomes "failed".
# --------------------------------------------------------------------------- #

# Positive confirmation phrases seen on ATS thank-you / success pages.
SUCCESS_SIGNALS: list[str] = [
    r"thank you for (?:applying|your (?:application|interest|submission))",
    r"thanks for applying",
    r"application (?:has been |was )?received",
    r"we(?:'ve| have)? received your application",
    r"we received your application",
    r"your application (?:has been|was) (?:submitted|received|sent)",
    r"successfully submitted",
    r"submission (?:was )?successful",
    r"application (?:successfully )?(?:submitted|complete[d]?|sent)",
    r"we'll be in touch",
    r"we will be in touch",
    r"you(?:'ve| have)? applied",
]

# URL fragments that indicate a confirmation / post-submit state.
SUCCESS_URL_FRAGMENTS: list[str] = [
    "thank", "thanks", "confirm", "submitted", "success",
    "complete", "received", "application-received", "post-apply",
]

# Phrases/markers that indicate a validation failure after a submit attempt.
#
# NOTE: deliberately does NOT include a bare "required field" pattern. Almost
# every ATS form (including a post-submit thank-you page that still renders
# the same layout/legend) shows the benign instructional legend "* indicates a
# required field" / "* Required fields" -- that is NOT a validation failure,
# and matching it here produced a false 'failed' outcome for what may have
# been a genuinely successful submit (see _BENIGN_REQUIRED_LEGEND_RE below,
# which additionally scrubs that legend before this list is even applied).
#
# NOTE 2: deliberately does NOT include "select" in the "please ..." phrase
# below. A `<select>` almost always keeps its blank/default option in the DOM
# reading "Please select..." / "Please select an option" REGARDLESS of
# whether the field was correctly filled (the placeholder <option> element
# persists even after a different option is chosen) -- this is benign static
# markup, not an error, and is especially common on a SPA-style ATS page where
# the original form is merely hidden (not removed) behind a later step (e.g. a
# verification-code prompt), so its untouched placeholder text is still
# present in `page.content()`. Matching it here produced a false 'failed' for
# a form that had, in fact, filled and submitted correctly.
ERROR_SIGNALS: list[str] = [
    r"(?:this field |[a-z ]{0,20})is required",
    r"please (?:fill|complete|enter|provide|correct)",
    r"cannot be (?:blank|empty)",
    r"must be (?:provided|completed|filled)",
    r"invalid (?:email|phone|input|value|entry)",
    r"there (?:was|were) (?:an? )?(?:error|problem)",
    r"something went wrong",
]

# <script>/<style> block contents are never actually VISIBLE page text, but
# page.content() embeds their raw source verbatim -- and it is extremely
# common for a form's OWN client-side submit-gating script to build a string
# literal like "'" + label + "' is required" (to render into the DOM only
# once, and only if, a required field is actually still empty). The
# ERROR_SIGNALS scan below is a full-document text scan, not tag-aware, so
# without stripping these blocks first it would misread that harmless source
# code -- present in the DOM for the ENTIRE lifetime of a pristine, correctly
# filled, successfully-submitted page -- as an actual currently-visible
# validation error. Stripped before either detection signal runs, exactly
# like _BENIGN_REQUIRED_LEGEND_RE / _CODE_PROMPT_RE below.
_SCRIPT_STYLE_RE = re.compile(r"<(script|style)\b[^>]*>.*?</\1>",
                              re.IGNORECASE | re.DOTALL)

# HTML comments are equally never visible page text (e.g. this very codebase's
# own test fixtures embed author's-note comments like "must be filled
# truthfully from the profile" that happen to share ERROR_SIGNALS vocabulary
# ("must be filled")) -- stripped for the same reason as script/style above.
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)

# A `type="hidden"` <input> is NEVER visible page text either -- proven live
# (Binance jobs.lever.co/binance/61081858-.../apply): Lever seeds its
# client-side app by embedding each custom-question CARD's entire config
# (every dropdown option, every question's own PROMPT text) as one big JSON
# blob living in exactly such a hidden input's `value` attribute
# (`<input type="hidden" value="{&quot;fields&quot;:[{...,&quot;text&quot;:
# &quot;If you have one, please provide your Telegram, Skype and/or WeChat
# ID...&quot;,...}]}" name="cards[...][baseTemplate]">`). A custom question's
# own prompt can legitimately contain ERROR_SIGNALS vocabulary ("please
# ... provide ...") that has nothing to do with any validation failure, and
# the plain full-document ERROR_SIGNALS scan below -- a raw string scan, not
# tag/attribute aware -- would otherwise misread it as one (this is what
# produced the real 'validation error(s) already visible ... [please
# provide]' false positive). Stripped for the same reason as script/style/
# comment content above: never rendered, so never actually "visible" text.
_HIDDEN_INPUT_RE = re.compile(r'<input\b[^>]*\btype\s*=\s*["\']hidden["\'][^>]*>',
                              re.IGNORECASE)

# Greenhouse's own dedicated HELP/DESCRIPTION container for a question --
# `<div id="question_XXXX-description" class="question-description">...
# </div>`, linked to its control via `aria-describedby` -- is instructional
# copy about how to answer, never an error (a genuine error lives in the
# SEPARATE, sibling `...-error` element `aria-describedby` also references).
# Proven live to legitimately start with imperative ERROR_SIGNALS vocabulary
# TWICE on GRVTY job-boards.greenhouse.io/grvty/jobs/4273921009 alone: "...if
# you are applying for a position that requires a U.S. Security Clearance,
# please provide the level of U.S. Security Clearance that you have today."
# and "Please provide your current mailing address. This information will be
# kept confidential ..." -- both completely normal instructional help text,
# neither an error, on a form that was filled correctly. Uses a backreference
# so this only ever closes at ITS OWN matching close tag (Greenhouse always
# uses <div>, but this stays tag-agnostic defensively).
_QUESTION_DESCRIPTION_RE = re.compile(
    r'(<(?P<qdtag>\w+)\b[^>]*\bclass="[^"]*\bquestion-description\b[^"]*"[^>]*>)'
    r'.*?(</(?P=qdtag)>)',
    re.IGNORECASE | re.DOTALL,
)


def _blank_question_description(m: "re.Match[str]") -> str:
    return f"{m.group(1)} {m.group(3)}"


# A <label>'s (or a <fieldset>'s <legend>'s) own text is USUALLY a QUESTION
# PROMPT, never a validation-error message -- proven live twice:
#   * Reddit job-boards.greenhouse.io/reddit/8029120: `<label ...>Please
#     provide the name of your current (or most recent) company<span
#     aria-hidden="true">*</span></label>` -- a completely normal,
#     correctly-answered screener question whose OWN wording happens to open
#     with "Please provide" -- an extremely common, totally unremarkable way
#     to phrase a form question (same for "please enter"/"please
#     fill"/"please complete"),
#   * Torc Robotics job-boards.greenhouse.io/torcrobotics/8567705002:
#     `<legend class="label checkbox__description">If you checked any of the
#     boxes above ... then please provide additional information regarding
#     your immigration and residency status ...</legend>` -- the SAME pattern
#     for a checkbox GROUP's own overall question, whose group label is a
#     <legend>, not a <label>.
# The ERROR_SIGNALS phrase scan below is a raw, tag-unaware string scan over
# the WHOLE document, so without this it misreads either question's own
# prompt as an "error already visible" (root cause of the real false positive
# 'validation error(s) already visible ... [please provide]' on forms that
# were, in fact, completely and correctly filled).
#
# FIX 10 (RED TEAM FINDING): the ORIGINAL version of this scrub assumed "a
# GENUINE error is never delivered by writing it into the <label>/<legend> of
# the field/group it concerns -- it always lives in its OWN, separate,
# error-flagged element". That assumption is false: some ATS forms render the
# error DIRECTLY inside the label, e.g. `<label class="error">Please enter a
# valid email address</label>` (or a <label>/<legend> that wraps a nested
# `role="alert"`/`aria-invalid="true"` child). Blindly blanking every
# <label>/<legend>'s inner text -- regardless of whether it is itself
# error-flagged -- blinded exactly that real error to both the structural
# parser (which never even sees the text once it's blanked) and the
# ERROR_SIGNALS phrase scan. Fixed by `_blank_label_text` below: a
# <label>/<legend> that itself carries an error/invalid/danger CLASS, or
# wraps a `role="alert"` / `aria-invalid="true"` descendant, is left
# UNTOUCHED (never blanked) -- every other, benign question-text
# <label>/<legend> (the overwhelming majority) is still scrubbed exactly as
# before.
# Keeps the tags themselves (only blanks the inner text) so this scrub never
# disturbs surrounding structure. Uses a backreference so a <label> only ever
# closes at its OWN </label> (never cross-matching a <legend>'s close, or
# vice versa). The inner content is captured as its own group so
# `_blank_label_text` can inspect it before deciding whether to blank it.
_LABEL_TEXT_RE = re.compile(
    r"(<(?P<tag>label|legend)\b[^>]*>)(.*?)(</(?P=tag)>)",
    re.IGNORECASE | re.DOTALL,
)

# A <label>/<legend> carrying one of these as its OWN class is itself an
# error message, not a benign question prompt -- see FIX 10 above. Excludes
# _OFFICE_SPELLCHECK_CLASS_RE the same way the structural _ErrorTextParser
# does, for the same reason (Word/Office's own squiggly-underline markup
# happens to contain "error" as a bare substring in its class name).
_LABEL_ERROR_CLASS_RE = re.compile(r"error|invalid|danger", re.IGNORECASE)

# A nested descendant structurally flagged as an error/alert INSIDE a
# <label>/<legend> -- e.g. a real error <span> nested inside the label that
# wraps a field, or an `aria-invalid="true"` marker on the label's own
# control (rare, but some frameworks put the control inside the label).
_NESTED_ALERT_RE = re.compile(
    r'\brole\s*=\s*["\']alert["\']|\baria-invalid\s*=\s*["\']true["\']',
    re.IGNORECASE,
)


def _label_class_attr(open_tag: str) -> str:
    m = re.search(r'\bclass\s*=\s*(["\'])(.*?)\1', open_tag, re.IGNORECASE | re.DOTALL)
    return m.group(2) if m else ""


def _label_carries_error_signal(open_tag: str, inner: str) -> bool:
    """True if a matched <label>/<legend> is ITSELF error-flagged (own class,
    or a nested role=alert/aria-invalid descendant) -- see FIX 10 above."""
    cls = _label_class_attr(open_tag)
    if cls and _LABEL_ERROR_CLASS_RE.search(cls) and not _OFFICE_SPELLCHECK_CLASS_RE.search(cls):
        return True
    return bool(_NESTED_ALERT_RE.search(inner))


def _blank_label_text(m: "re.Match[str]") -> str:
    open_tag, inner, close_tag = m.group(1), m.group(3), m.group(4)
    if _label_carries_error_signal(open_tag, inner):
        # This <label>/<legend> is ITSELF error-flagged -- leave it untouched
        # so its text survives for the structural parser / ERROR_SIGNALS scan
        # below (see FIX 10 above).
        return m.group(0)
    return f"{open_tag} {close_tag}"


# Greenhouse (and others) redundantly duplicate a <label>'s exact text onto
# the paired control's `aria-label="..."` attribute (see the Reddit example
# above: the same "Please provide the name of ..." string appears a SECOND
# time, verbatim, as `<input aria-label="Please provide the name of your
# current (or most recent) company" ...>`), and ALSO duplicate a checkbox
# GROUP's <legend> text onto a NON-standard `description="..."` attribute on
# every checkbox in that group (see the Torc Robotics example above:
# `<input description="If you checked any of the boxes above ... then please
# provide additional information ..." required type="checkbox" ...>`) --
# stripped for the identical reason as _LABEL_TEXT_RE: both attributes mirror
# a question's own prompt, neither is ever itself an error message. Handles
# either quote style (real markup is always double-quoted, but this is
# cheap insurance).
_ARIA_LABEL_ATTR_RE = re.compile(r"""\baria-label\s*=\s*(["'])(?:(?!\1).)*\1""",
                                 re.IGNORECASE | re.DOTALL)
_DESCRIPTION_ATTR_RE = re.compile(r"""\bdescription\s*=\s*(["'])(?:(?!\1).)*\1""",
                                  re.IGNORECASE | re.DOTALL)

# Microsoft Word/Office's OWN spell-check/grammar-check squiggly-underline
# markup survives verbatim when a job DESCRIPTION (never the application
# form itself) is authored in Word and pasted into Greenhouse's rich-text
# editor -- proven live (Torc Robotics job-boards.greenhouse.io/torcrobotics/
# 8567705002): `<span class="NormalTextRun SpellingErrorV2Themed ...">
# Torc'rs</span>` flags the company's own internal team-member slang as an
# unrecognized word to WORD's spellchecker -- nothing to do with THIS
# application's form state at all, yet "SpellingErrorV2Themed" contains
# "error" as a bare substring, which the broad `_ErrorTextParser._ERROR_HINT`
# class-name match would otherwise catch (root cause of a real false
# positive: "Torc'rs" reported as a "validation error already visible" on a
# form that was, in fact, completely and correctly filled). Authoring a job
# description in Word/Office and pasting it into an ATS is extremely common,
# so this is excluded explicitly (by class-name pattern) rather than
# narrowing `_ERROR_HINT`'s substring match generally, which is deliberately
# broad to catch many different real error-class naming conventions without
# an exhaustive enumeration.
_OFFICE_SPELLCHECK_CLASS_RE = re.compile(r"spellingerror|grammarerror", re.IGNORECASE)

# CONTRACT: detect_validation_errors expects BROWSER-SERIALIZED HTML only --
# i.e. `page.content()` from a live Playwright page (its only two callers).
# The tag-to-close regexes above (_SCRIPT_STYLE_RE, _HTML_COMMENT_RE,
# _LABEL_TEXT_RE) are lazy matches with no nesting/balance awareness; on a
# browser-serialized DOM that is safe (the HTML5 parser has already closed
# every <script>/<style>/<label>/<legend>/comment, so a real role="alert"
# error element can never be physically nested inside one), but on RAW,
# non-normalized HTML (a raw httpx-fetched page, a hand-written fixture with
# an unclosed <style>/<label>/<!--) a stray unclosed token could let `.*?`
# run past and
# swallow a genuine visible error -> a false negative that lets a broken form
# through. Do NOT feed this function raw/un-parsed HTML without first adding a
# tag-balance/length guard. (gilfoyle + gavin review -- LOW: unreachable via
# the current callers.)

# The benign "* indicates a required field" / "* Required fields" legend shown
# on the pristine (empty) form -- and very often STILL rendered on the
# post-submit / thank-you page since it is part of the static form layout, not
# form STATE. This is informational copy, never a validation failure, and is
# scrubbed out of the text before the ERROR_SIGNALS scan below so it can never
# be mistaken for one (root cause of a real successful submit being
# mis-recorded as 'failed' -- see detect_validation_errors).
_BENIGN_REQUIRED_LEGEND_RE = re.compile(
    r"[\*x•]?\s*(?:indicates?|denotes?|marks?)\s+(?:an?\s+)?required\s+fields?\b|"
    r"fields?\s+(?:marked|denoted)\s+(?:with\s+)?(?:an?\s+)?\*\s*(?:are|is)\s+required|"
    r"\*\s*required\s+fields?\b",
    re.IGNORECASE,
)

# A bare required-field marker with no actual error text -- e.g. a per-field
# `<span class="required">*</span>` asterisk (an extremely common, purely
# decorative "this field is required" convention, present on EVERY required
# field on a pristine or successfully-submitted form) captured in isolation by
# the structural parser below. Never a validation failure by itself. Includes
# "✱" (U+2731 HEAVY ASTERISK) -- Lever's own required-marker glyph (see a real
# Lever custom-question card: `<span class="required">✱</span>`) -- also
# consulted by `_FormExtractor.handle_data` below (via the SAME regex) so this
# marker glyph never overwrites the real, still-pending "nearby" label text
# for a control that immediately follows it.
_BARE_REQUIRED_MARKER_RE = re.compile(r"^[\*x•✱]+$")

# The prose an ATS shows on its emailed-verification-code step ("please
# provide the security code we emailed you", "enter the code we sent you",
# "check your email for a code", ...). This is an INSTRUCTION, never a
# validation failure -- but it happens to share vocabulary with ERROR_SIGNALS
# ("please provide" / "please enter") that would otherwise misclassify a
# legitimate code-entry step as 'failed'. Scrubbed out before ERROR_SIGNALS is
# applied, exactly like _BENIGN_REQUIRED_LEGEND_RE above. The driver's own
# code-step handling (see apply/_driver.py _handle_verification_code) is what
# actually SERVICES this step (fetches + enters the code); this regex only
# prevents detect_validation_errors from misreading its own instructional copy.
_CODE_PROMPT_RE = re.compile(
    r"enter the (?:security\s+|verification\s+|one[\s-]*time\s+)?code "
    r"(?:we(?:'ve| have)?|that we(?:'ve| have)?|you(?:'ve| have)?) "
    r"(?:just\s+)?(?:emailed|sent)(?:\s+to)?\s+you|"
    r"please provide the (?:security\s+|verification\s+|one[\s-]*time\s+)?code"
    r"(?:\s+(?:we(?:'ve| have)?|that we(?:'ve| have)?)\s+(?:just\s+)?"
    r"(?:emailed|sent)\s+you)?|"
    r"we(?:'ve| have)?\s+(?:just\s+)?emailed you a (?:security\s+|"
    r"verification\s+|one[\s-]*time\s+)?code|"
    r"check your email for a (?:security\s+|verification\s+|one[\s-]*time\s+)?code|"
    r"(?:security|verification)\s+code\s+(?:we(?:'ve| have)?|that we(?:'ve| have)?)"
    r"\s+(?:just\s+)?(?:emailed|sent)\s+you|"
    r"sent you an email containing a (?:security\s+|verification\s+|"
    r"one[\s-]*time\s+)?code|"
    # Real Greenhouse split-OTP wording ("A verification code was sent to
    # <email>. ... enter the 8-character code to confirm you are a human."):
    # a passive "code was sent to" clause (no input-directed "you"/"we've")
    # plus the "enter the N-character code" instruction that names the
    # segmented widget by its box count rather than by "we emailed/sent you".
    r"(?:security|verification|one[\s-]*time)\s+code\s+was\s+sent\s+to|"
    r"enter\s+the\s+\S+[\s-]*character\s+code",
    re.IGNORECASE,
)

# Lever's own resume-upload widget ships this "file too large" error message
# in the DOM from initial page load, on EVERY posting -- proven live (WHOOP,
# Match Group, Binance x2, Agile Defense, and every other Lever posting
# fetched during this investigation):
#   <span class="resume-upload-oversize"><p class="error-message">File
#   exceeds the maximum upload size of <b>100MB</b>. Please try a smaller
#   size.</p></span>
# is present on a PRISTINE, freshly-loaded page -- before any file was ever
# chosen -- gated purely by a CSS class Lever's own client JS toggles on an
# ancestor only once a genuinely oversized file is actually selected. This
# function has no way to check computed visibility (see the CONTRACT note
# above), so its `class="error-message"` looks structurally identical to a
# real, currently-shown error to the parser below. This is Lever's static
# template text, not form STATE -- for a normal-sized résumé (ours always
# is) it is never an actual validation failure, and is scrubbed the same way
# as the benign required-field legend / code-prompt copy above (root cause
# of the real "1 validation error(s) already visible" false positive seen on
# WHOOP/Match Group/Binance/Agile Defense -- ALL Lever, ALL this exact
# message, none a genuine oversize upload).
_LEVER_RESUME_OVERSIZE_RE = re.compile(
    r"file exceeds the maximum upload size of\s*\d+\s*[mMgGkK][bB]\s*\.?\s*"
    r"please try a smaller size\.?",
    re.IGNORECASE,
)


def looks_like_code_prompt(text: str) -> bool:
    """True if `text` reads as an ATS emailed-verification-code prompt.

    Independent of whether a fillable code INPUT was structurally located (see
    ``verify_code.find_code_field``) -- used as a fallback signal so the
    driver never mistakes a code-entry step (however its DOM is shaped) for a
    validation failure, and so ``detect_validation_errors`` never misreads
    this instructional prose as an error (see _CODE_PROMPT_RE above).
    """
    return bool(_CODE_PROMPT_RE.search(text or ""))


def detect_success_signal(text: str) -> tuple[bool, str]:
    """True + the matched phrase if `text` contains a confirmation signal."""
    low = (text or "").lower()
    for pat in SUCCESS_SIGNALS:
        m = re.search(pat, low)
        if m:
            return True, m.group(0).strip()
    return False, ""


def url_indicates_success(url: str) -> bool:
    """Heuristic: a URL that changed into a confirmation/thank-you route."""
    low = (url or "").lower()
    return any(frag in low for frag in SUCCESS_URL_FRAGMENTS)


def verify_submission(page_text: str, current_url: str,
                      url_before: str | None = None, *,
                      page_text_before: str | None = None) -> tuple[bool, str]:
    """Decide whether a submit truly succeeded.

    Positive ONLY when the page shows a confirmation phrase that is NEWLY
    present (see FIX 4 below), or the URL moved into a recognizable
    confirmation state that differs from where we submitted. Returns
    (success, signal_description).

    FIX 4 (RED TEAM FINDING, "false 'submitted'"): the text path used to
    accept a SUCCESS_SIGNALS phrase match anywhere in the post-click page
    text, with no change-detection -- but SUCCESS_SIGNALS deliberately
    includes weak, common boilerplate ("we'll be in touch", "you have
    applied", "thank you for your interest") that can appear in static page
    chrome/footers/EEO notices that were ALREADY on the page before the click
    (a no-op submit, a validation failure that re-rendered the same page,
    ...), producing a false 'submitted' outcome. ``page_text_before`` (the
    page's body text captured immediately BEFORE the submit click) closes
    this: when it is supplied, a text signal only counts if it was ABSENT
    from that pre-submit snapshot -- i.e. genuinely NEW after the click.

    ``page_text_before`` is optional and keyword-only so every existing
    caller keeps working unchanged. When it is NOT supplied (unavailable),
    this falls back to today's behavior (any matching phrase counts) but
    flags the result as unverified-against-change in the returned signal
    description, so callers/logs can tell the two cases apart -- the caller
    should pass ``page_text_before`` (the pre-click ``page.inner_text("body")``)
    whenever it has it, to get the full guarantee.
    """
    ok, phrase = detect_success_signal(page_text)
    if ok:
        if page_text_before is None:
            return True, (f"success text: {phrase!r} (UNVERIFIED against "
                          "pre-submit page text -- none captured)")
        if phrase.lower() not in (page_text_before or "").lower():
            return True, f"success text: {phrase!r} (newly present)"
        # The matched phrase was ALREADY on the page before the click (static
        # boilerplate/chrome) -- this is NOT evidence the submit succeeded.
        # Fall through to the URL check below instead of trusting it.
    if url_indicates_success(current_url) and current_url != (url_before or ""):
        return True, f"confirmation url: {current_url}"
    return False, ""


class _ErrorTextParser(HTMLParser):
    """Collect visible text from error/alert-flagged elements in an HTML doc.

    NOTE: `_ERROR_HINT` deliberately does NOT include a bare "required" class
    keyword. "required" is an extremely common, purely decorative CSS-class
    convention marking a field as mandatory (e.g. `class="field required"`
    wrapping every mandatory field on a pristine OR successfully-submitted
    form) -- it says nothing about whether that field is currently INVALID.
    Matching it here scooped up benign per-field asterisk markers as bogus
    "errors" (root cause of a real, accepted Greenhouse submission being
    misreported as 'failed'). A genuine "this field is required" validation
    message is still caught independently by the ERROR_SIGNALS phrase scan
    below, and a truly invalid field is still caught via aria-invalid/role or
    an actual error/invalid/danger class.

    Also excludes a class matching `_OFFICE_SPELLCHECK_CLASS_RE`
    ("SpellingErrorV2Themed", ...) -- Microsoft Word/Office's own
    spell-check/grammar-check squiggly-underline markup, which survives
    verbatim in a job DESCRIPTION pasted from Word into Greenhouse's rich-text
    editor and contains "error" as a bare substring (proven live: Torc
    Robotics flagging its own "Torc'rs" team-member slang as an "error"). See
    _OFFICE_SPELLCHECK_CLASS_RE's module-level comment for the full incident.
    """

    _ERROR_HINT = re.compile(r"error|invalid|danger|field-message|form-message",
                             re.IGNORECASE)

    def __init__(self) -> None:
        super().__init__()
        self.errors: list[str] = []
        self._depth = 0            # nesting depth inside an error region
        self._buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _VOID_TAGS:
            # Void elements (input, br, img, hr, ...) are frequently written
            # WITHOUT a self-closing slash ("<input ...>"), so no matching
            # handle_endtag call will ever fire for them here. Letting one
            # perturb `_depth` (as this used to) permanently desyncs the
            # counter -- e.g. every required <input> nested inside a
            # `class="field required"` wrapper would leave that region "open"
            # forever, silently merging ALL subsequent page text (unrelated
            # benign copy, other fields, even the submit button's own label)
            # into one bogus "error" string. A void element never holds text
            # of its own anyway, so skipping it here loses no real signal.
            return
        a = {k: (v or "") for k, v in attrs}
        cls = a.get("class", "")
        is_err = (
            a.get("aria-invalid", "").lower() == "true"
            or a.get("role", "").lower() == "alert"
            or (bool(self._ERROR_HINT.search(cls))
                and not _OFFICE_SPELLCHECK_CLASS_RE.search(cls))
            or bool(self._ERROR_HINT.search(a.get("data-error", "")))
        )
        if is_err:
            if self._depth == 0:
                self._buf = []
            self._depth += 1
        elif self._depth > 0:
            self._depth += 1

    def handle_endtag(self, tag: str) -> None:
        if self._depth > 0:
            self._depth -= 1
            if self._depth == 0:
                txt = _norm_ws(" ".join(self._buf))
                if txt:
                    self.errors.append(txt)
                self._buf = []

    def handle_data(self, data: str) -> None:
        if self._depth > 0 and data.strip():
            self._buf.append(data)


# Max length of a text BLOCK whose plain (un-classed) text may still count as a
# validation error in the ERROR_SIGNALS phrase scan. A genuine validation error
# rendered as plain text -- one NOT wrapped in an error class/role/aria-invalid
# (those are caught independently by _ErrorTextParser) -- is always a SHORT,
# standalone message ("This field is required.", "Please enter a valid email
# address.", "Please complete this required field."). Job-description prose and
# EEO boilerplate legitimately reuse the very same vocabulary but only ever as
# LONG paragraphs. Proven live against Gusto's "Data Scientist, Risk" Greenhouse
# posting: an office-expectations paragraph ("...a secure, reliable, and
# consistent internet connection is required.", 184 chars) and the EEO statement
# ("...please fill out this form...", 963 chars) each FALSELY tripped the
# pre-submit gate on an otherwise cleanly-filled form. Both are far longer than
# any real inline/summary validation message, so a per-block length gate cleanly
# separates them from genuine errors.
_ERROR_PHRASE_BLOCK_MAXLEN = 120

# A "soft alert" marker: a container class/role that signals a notification /
# summary / flash / banner region WITHOUT being one of the hard error-severity
# classes _ErrorTextParser already collects (error/invalid/danger/field-message/
# form-message). A top-of-form aggregate error banner or flash toast is exactly
# the verbose (>120-char) message that the per-block length gate would otherwise
# wrongly discard, and its container class is frequently one of these generic
# severities (Bootstrap `alert alert-warning`, Rails `flash`, `banner`,
# `notice`, `toast`). When a block sits inside such a container, the length gate
# is BYPASSED for it -- but an ERROR_SIGNALS phrase match is STILL required, so a
# benign hero/cookie/promo banner carrying no error phrase is never flagged.
# (Regression caught by gavin-redteam: a `class="alert alert-warning"` summary
# banner ">120 chars" slipped the gate; the old flat scan caught it.) Deliberately
# NARROW -- bare "message" is excluded (success-message / chat-message would taint
# benign regions); only form-/field-message are hard-matched by _ErrorTextParser
# already. `\b` word boundaries keep "alert" from matching e.g. "alerting-copy".
_SOFT_ALERT_CLASS_RE = re.compile(
    r"\b(?:alert|warning|notice|flash|banner|toast|snackbar|danger|error|"
    r"invalid|form-message|field-message)\b", re.IGNORECASE)
_SOFT_ALERT_ROLES = {"alert", "status", "alertdialog"}


class _BlockTextParser(HTMLParser):
    """Segment a document's visible text by innermost BLOCK-level element.

    Attributes each text run to the innermost enclosing block-level element so
    detect_validation_errors's ERROR_SIGNALS phrase scan can apply a per-block
    length gate (see _ERROR_PHRASE_BLOCK_MAXLEN). Inline tags (span/a/b/i/em/
    strong/label/small/sup/sub/...) do NOT open a new block -- their text flows
    into the enclosing block, so a `<span>please fill out</span>` embedded in a
    paragraph is measured as part of that whole paragraph, never as a short
    standalone hit. Stray text outside any block, and any block left unclosed by
    malformed markup, is still flushed (via `blocks`) so no real error text is
    ever silently dropped.

    Each block also carries an `alertish` flag: True when the block element (or
    an enclosing block, or an inline child) carries a `_SOFT_ALERT_CLASS_RE`
    class or a `_SOFT_ALERT_ROLES` role. detect_validation_errors bypasses the
    length gate for alertish blocks so a verbose aggregate error/flash banner is
    still caught (see `_SOFT_ALERT_CLASS_RE`).
    """

    _BLOCK = {"div", "p", "section", "article", "li", "td", "th", "tr", "ul",
              "ol", "form", "fieldset", "header", "footer", "main", "aside",
              "nav", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "dd",
              "dt", "dl", "table", "tbody", "thead", "figure", "figcaption"}

    def __init__(self) -> None:
        super().__init__()
        # Each frame: {"buf": [str], "alert": bool}. Index 0 = document root.
        self._stack: list[dict] = [{"buf": [], "alert": False}]
        self._closed: list[tuple[str, bool]] = []

    @staticmethod
    def _is_alertish(a: dict[str, str]) -> bool:
        return (bool(_SOFT_ALERT_CLASS_RE.search(a.get("class", "")))
                or a.get("role", "").strip().lower() in _SOFT_ALERT_ROLES)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k: (v or "") for k, v in attrs}
        alertish = self._is_alertish(a)
        if tag in self._BLOCK and tag not in _VOID_TAGS:
            parent_alert = self._stack[-1]["alert"]
            self._stack.append({"buf": [], "alert": parent_alert or alertish})
        elif alertish:
            # An inline element carrying a soft-alert marker taints its block.
            self._stack[-1]["alert"] = True

    def handle_endtag(self, tag: str) -> None:
        # Only pop for a real, matched block open (never the root frame).
        if tag in self._BLOCK and len(self._stack) > 1:
            frame = self._stack.pop()
            txt = _norm_ws(" ".join(frame["buf"]))
            if txt:
                self._closed.append((txt, frame["alert"]))

    def handle_data(self, data: str) -> None:
        if data.strip():
            self._stack[-1]["buf"].append(data)

    @property
    def blocks(self) -> list[tuple[str, bool]]:
        # (text, alertish) for finished blocks, plus the root frame and any
        # still-open (malformed) frames -- so text is length-gated per innermost
        # block but nothing is ever lost.
        out = list(self._closed)
        for frame in self._stack:
            txt = _norm_ws(" ".join(frame["buf"]))
            if txt:
                out.append((txt, frame["alert"]))
        return out


def _BlockTextParser_blocks(html: str) -> list[tuple[str, bool]]:
    """(text, alertish) innermost-block segments of `html` (see _BlockTextParser)."""
    p = _BlockTextParser()
    p.feed(html or "")
    return p.blocks


def detect_validation_errors(html: str) -> list[str]:
    """Return de-duplicated visible error messages found in a form's HTML.

    Combines two signals: (1) text inside elements flagged as errors
    (aria-invalid, role=alert, error-ish class names) and (2) explicit failure
    phrases (ERROR_SIGNALS) found anywhere in the document. Before either
    signal runs, `<script>`/`<style>` block source and two benign,
    instructional pieces of copy are scrubbed out (and filtered again as a
    final pass), so none of them is ever mistaken for an actual validation
    failure:
      * `<script>`/`<style>` contents -- source code, never actually VISIBLE
        page text, but present verbatim in page.content() (see
        _SCRIPT_STYLE_RE),
      * a `type="hidden"` <input>'s `value` attribute -- e.g. Lever's own
        custom-question-card JSON config, which can legitimately embed
        ERROR_SIGNALS vocabulary as part of a question's PROMPT text (see
        _HIDDEN_INPUT_RE) -- never rendered, so never actually visible either,
      * the "* indicates a required field" legend (a real success page still
        rendering that static legend must never flip a submit to 'failed'),
      * an emailed-verification-code prompt ("please provide the security
        code we emailed you", "enter the code we sent you", ...) -- the
        driver's OWN code-entry step is what services this (see
        apply/_driver.py _handle_verification_code); it must never be
        misread here as a validation error either,
      * Lever's own static "File exceeds the maximum upload size of 100MB"
        resume-widget copy (see _LEVER_RESUME_OVERSIZE_RE) -- present on
        EVERY Lever posting from initial page load, gated by a CSS class
        this function cannot evaluate, so it is otherwise indistinguishable
        from a real, currently-shown error,
      * a <label>'s/<legend>'s own inner text (UNLESS that label/legend is
        itself error-flagged -- an own error/invalid/danger class, or a
        nested role=alert/aria-invalid descendant -- in which case it is left
        untouched so a genuine error nested in a label/legend, e.g.
        `<label class="error">Please enter a valid email address</label>`,
        is never blinded; see FIX 10 / `_label_carries_error_signal`),
        Greenhouse's dedicated `class="question-description"` help-text
        container, and any `aria-label="..."` / `description="..."` attribute
        mirroring either (see _LABEL_TEXT_RE / _QUESTION_DESCRIPTION_RE /
        _ARIA_LABEL_ATTR_RE / _DESCRIPTION_ATTR_RE) -- a question's (or
        checkbox GROUP's) own prompt or help text (e.g. "Please provide the
        name of your current ... company", "... then please provide
        additional information regarding your immigration and residency
        status", "Please provide your current mailing address.") is never
        itself a validation-error message, however imperative its wording,
      * a class matching _OFFICE_SPELLCHECK_CLASS_RE (Word/Office's own
        spell-check/grammar-check squiggly-underline markup surviving in a
        pasted job description) -- see _ErrorTextParser's docstring.
    """
    # Collapse whitespace runs (incl. newlines/indentation from real HTML
    # source formatting) to a single space BEFORE the scrub regexes run.
    # _BENIGN_REQUIRED_LEGEND_RE / _CODE_PROMPT_RE hardcode literal single
    # spaces between the words of their prose (e.g. "please provide the ...
    # code"), and real markup frequently line-wraps that exact prose across
    # multiple lines (as Greenhouse's own code-step copy does) -- without this
    # normalization a scrub regex can partially miss a wrapped phrase and
    # leak a fragment (e.g. a bare "please provide") into the ERROR_SIGNALS
    # scan below, misreading a legitimate code-entry prompt as a validation
    # error. Safe for the structural parser too: it only affects whitespace
    # between tokens, never `<`/`>`/quote structure.
    no_code_blocks = _SCRIPT_STYLE_RE.sub(" ", html or "")
    no_code_blocks = _HTML_COMMENT_RE.sub(" ", no_code_blocks)
    no_code_blocks = _HIDDEN_INPUT_RE.sub(" ", no_code_blocks)
    no_code_blocks = _LABEL_TEXT_RE.sub(_blank_label_text, no_code_blocks)
    no_code_blocks = _QUESTION_DESCRIPTION_RE.sub(_blank_question_description, no_code_blocks)
    no_code_blocks = _ARIA_LABEL_ATTR_RE.sub(" ", no_code_blocks)
    no_code_blocks = _DESCRIPTION_ATTR_RE.sub(" ", no_code_blocks)
    ws_normalized = _norm_ws(no_code_blocks)
    # Scrub the benign legend + code-prompt copy before either signal runs, so
    # neither the structural (aria-invalid/role=alert/error-class) parser nor
    # the ERROR_SIGNALS phrase scan below can pick either up as an error.
    scrubbed_html = _BENIGN_REQUIRED_LEGEND_RE.sub(" ", ws_normalized)
    scrubbed_html = _CODE_PROMPT_RE.sub(" ", scrubbed_html)
    scrubbed_html = _LEVER_RESUME_OVERSIZE_RE.sub(" ", scrubbed_html)

    errors: list[str] = []
    try:
        p = _ErrorTextParser()
        p.feed(scrubbed_html)
        errors.extend(e for e in p.errors if e)
    except Exception:
        pass

    # ERROR_SIGNALS phrase scan -- BLOCK-AWARE. A genuine validation error
    # rendered as plain, un-classed text (error/alert/aria-invalid ones are
    # already collected by _ErrorTextParser above) is a SHORT, standalone
    # message; job-description prose and EEO boilerplate reuse the same
    # vocabulary only inside LONG paragraphs. Attribute each phrase match to its
    # innermost block and only let it count when that block is short enough to
    # plausibly BE a standalone error (<= _ERROR_PHRASE_BLOCK_MAXLEN) -- UNLESS
    # the block sits in a soft-alert/flash/banner container (`alertish`), in
    # which case a verbose aggregate error banner must still be caught, so the
    # length gate is bypassed (a phrase match is still required). On any parser
    # failure, fall back to a whole-document ungated scan (never less safe).
    try:
        scan_units: list[tuple[str, bool, bool]] = [
            (text, True, alertish)
            for (text, alertish) in _BlockTextParser_blocks(scrubbed_html)]
    except Exception:
        scan_units = [(scrubbed_html, False, True)]
    for text, length_gated, alertish in scan_units:
        if (length_gated and not alertish
                and len(text) > _ERROR_PHRASE_BLOCK_MAXLEN):
            continue
        low = text.lower()
        for pat in ERROR_SIGNALS:
            for m in re.finditer(pat, low):
                snippet = _norm_ws(m.group(0))
                if snippet:
                    errors.append(snippet)

    # De-dup preserving order, drop near-empty / any residual legend/code-
    # prompt/bare-required-marker text (e.g. a lone per-field "*" asterisk,
    # never a validation failure by itself).
    seen: set[str] = set()
    out: list[str] = []
    for e in errors:
        key = e.lower().strip()
        if (key and key not in seen
                and not _BENIGN_REQUIRED_LEGEND_RE.search(e)
                and not _CODE_PROMPT_RE.search(e)
                and not _LEVER_RESUME_OVERSIZE_RE.search(e)
                and not _BARE_REQUIRED_MARKER_RE.match(e.strip())):
            seen.add(key)
            out.append(e.strip())
    return out


# --------------------------------------------------------------------------- #
# Pure HTML form-field extraction (used by tests + as the driver's fill plan).
# Resolves each control's label by priority: aria-label -> <label for> ->
# wrapping <label> -> aria-labelledby -> placeholder -> nearby text -> name/id.
# --------------------------------------------------------------------------- #

_VOID_TAGS = {"input", "br", "img", "hr", "meta", "link", "source", "area",
              "base", "col", "embed", "param", "track", "wbr"}


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip()


class _FormExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.fields: list[dict[str, Any]] = []
        self.label_for: dict[str, str] = {}    # control-id -> <label for=...> text
        self.id_text: dict[str, str] = {}      # any element id -> its text (labelledby)
        self._containers: list[dict[str, Any]] = []
        self._labels: list[dict[str, Any]] = []
        self._last_text = ""

    def handle_starttag(self, tag, attrs):
        a = {k: (v or "") for k, v in attrs}
        if tag == "label":
            self._labels.append({"for": a.get("for", ""), "text": "", "controls": []})
        if tag in ("input", "textarea", "select"):
            self._add_field(tag, a)
        if tag not in _VOID_TAGS:
            self._containers.append({"id": a.get("id", ""), "tag": tag, "text": ""})

    def handle_startendtag(self, tag, attrs):
        a = {k: (v or "") for k, v in attrs}
        if tag == "label":
            # self-closing label is unusual but handle gracefully
            lab = {"for": a.get("for", ""), "text": "", "controls": []}
            if lab["for"]:
                self.label_for.setdefault(lab["for"], "")
        if tag in ("input", "textarea", "select"):
            self._add_field(tag, a)

    def handle_endtag(self, tag):
        if tag == "label" and self._labels:
            lab = self._labels.pop()
            text = _norm_ws(lab["text"])
            if lab["for"]:
                self.label_for[lab["for"]] = text
            for f in lab["controls"]:
                if not f.get("_wrap_label"):
                    f["_wrap_label"] = text
        for i in range(len(self._containers) - 1, -1, -1):
            if self._containers[i]["tag"] == tag:
                c = self._containers.pop(i)
                if c["id"]:
                    self.id_text[c["id"]] = _norm_ws(c["text"])
                break

    def handle_data(self, data):
        stripped = data.strip()
        # A bare required-marker glyph ("*", "✱", ...) on its own is never
        # substantive label text -- e.g. Lever's own custom-question markup
        # renders the REAL question in one sibling div and JUST the "✱"
        # marker in the very next span before the control
        # (`<div class="text">What is your desired salary?<span
        # class="required">✱</span></div>...<input .../>`), so blindly
        # overwriting `_last_text` here would make EVERY such control's
        # "nearby" fallback resolve to the SAME bare "✱" -- collapsing every
        # distinct required custom question on the form under one identical
        # label (root cause of a real Lever incident: several DIFFERENT
        # required questions were silently left blank because the fill
        # pass's own de-dup treated their identical bogus "✱" label as
        # "already handled"). Skipping the update here lets `_last_text`
        # keep the real, still-pending question text instead.
        if stripped and not _BARE_REQUIRED_MARKER_RE.match(stripped):
            self._last_text = data
        for c in self._containers:
            c["text"] += data
        for lab in self._labels:
            lab["text"] += data

    def _add_field(self, tag, a):
        typ = (a.get("type") or ("textarea" if tag == "textarea"
               else "select" if tag == "select" else "text")).lower()
        f = {
            "tag": tag,
            "type": typ,
            "id": a.get("id", ""),
            "name": a.get("name", ""),
            "placeholder": a.get("placeholder", ""),
            "aria_label": a.get("aria-label", ""),
            "aria_labelledby": a.get("aria-labelledby", ""),
            "required": ("required" in a) or (str(a.get("aria-required", "")).lower() == "true"),
            "value": a.get("value", ""),
            "nearby": _norm_ws(self._last_text),
            "_wrap_label": "",
        }
        self.fields.append(f)
        if self._labels:
            self._labels[-1]["controls"].append(f)


# Generic, non-distinguishing placeholder boilerplate that some ATSs reuse
# across EVERY custom free-text question on a form -- most concretely a raw
# Lever "custom question" card (see tests/fixtures/apply/lever_custom_questions.html,
# captured live from jobs.lever.co/agile-defense/.../apply): each question's
# <input>/<textarea> has NO id, NO wrapping <label>, and NO aria-labelledby
# (the real question text lives in a plain sibling `<div class="text">...`),
# so `placeholder` would otherwise be the first non-empty signal `_resolve_label`
# finds -- and Lever hardcodes the SAME placeholder ("Type your response") on
# every one of its free-text custom questions. Trusting it here silently
# collapses every distinct required question under one identical resolved
# label, so the fill pass's own `key in filled` de-dup (meant to skip a
# control it has ALREADY handled) instead skips every genuinely DIFFERENT
# question after the first one -- leaving them blank at submit time (the real
# incident: "required fields empty after fill: Type your response"). Excluding
# this one known-generic placeholder here makes resolution fall through to
# `nearby`, which recovers the real, distinguishing question text instead.
_GENERIC_PLACEHOLDER_RE = re.compile(r"^type your response$", re.IGNORECASE)


def _resolve_label(f: dict[str, Any], label_for: dict[str, str],
                   id_text: dict[str, str]) -> str:
    if f["aria_label"]:
        return f["aria_label"]
    if f["id"] and label_for.get(f["id"]):
        return label_for[f["id"]]
    if f.get("_wrap_label"):
        return f["_wrap_label"]
    if f["aria_labelledby"]:
        joined = " ".join(t for t in (id_text.get(i, "")
                          for i in f["aria_labelledby"].split()) if t)
        if joined:
            return joined
    if f["placeholder"] and not _GENERIC_PLACEHOLDER_RE.match(f["placeholder"].strip()):
        return f["placeholder"]
    if f["nearby"]:
        return f["nearby"]
    return f["name"] or f["id"]


def extract_form_fields(html: str) -> list[dict[str, Any]]:
    """Parse form controls from an HTML string into label-resolved descriptors.

    Each descriptor: {tag, type, id, name, label, required, value, placeholder,
    aria_label}. Pure — used by unit tests and as the browser driver's fill map.
    """
    p = _FormExtractor()
    p.feed(html or "")
    out: list[dict[str, Any]] = []
    for f in p.fields:
        label = _resolve_label(f, p.label_for, p.id_text)
        out.append({
            "tag": f["tag"],
            "type": f["type"],
            "id": f["id"],
            "name": f["name"],
            "label": label,
            "required": f["required"],
            "value": f["value"],
            "placeholder": f["placeholder"],
            "aria_label": f["aria_label"],
        })
    return out


# Control types that never hold a user-entered required text value.
_NON_TEXT_TYPES = {"hidden", "submit", "button", "reset", "image"}


def find_missing_required_fields(fields: list[dict[str, Any]]) -> list[str]:
    """Given field descriptors, return labels of required controls left empty.

    A control counts as filled if it has a non-blank `value`. File/checkbox/
    radio controls are assessed by the caller (their state is not in `value`),
    so only text-like controls are judged here.
    """
    missing: list[str] = []
    for f in fields:
        if not f.get("required"):
            continue
        typ = (f.get("type") or "").lower()
        if typ in _NON_TEXT_TYPES or typ in ("file", "checkbox", "radio"):
            continue
        if not str(f.get("value") or "").strip():
            missing.append(f.get("label") or f.get("name") or f.get("id") or "unknown field")
    return missing
