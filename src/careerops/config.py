"""Load YAML config (profile/search/companies) and .env secrets."""

from __future__ import annotations

import functools
import logging
import os
from typing import Any

import yaml

from . import paths

log = logging.getLogger(__name__)


def _load_yaml(path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@functools.lru_cache(maxsize=1)
def profile() -> dict[str, Any]:
    """Real profile (git-ignored). Falls back to the example if absent."""
    data = _load_yaml(paths.PROFILE_YAML)
    if not data:
        data = _load_yaml(paths.PROFILE_EXAMPLE)
    return data


def _clean_scalar(v: Any) -> str:
    """Coerce a YAML scalar to a plain string, treating an unfilled
    ``"TODO: ..."`` placeholder (profile.example.yaml's convention -- see
    ``apply/base.py``'s ``clean_link``) or ``None`` as unset (``""``).

    This is what stops profile.example.yaml's own placeholder text from ever
    being typed into a live form as if it were a real, truthful answer when a
    fresh checkout has no ``profile.yaml`` yet and ``profile()`` falls back to
    the example (see this module's ``profile()`` docstring).
    """
    if v is None:
        return ""
    s = str(v).strip()
    return "" if s.upper().startswith("TODO") else s


def transcript_path() -> str:
    """Absolute path to the academic-transcript PDF (profile.yaml
    resume.transcript_pdf), uploaded to a form's "transcript" file field when
    required. "" if unset or the file is missing (the field is then left
    unfilled -> needs_human; the resume is NEVER uploaded into a transcript
    field)."""
    import os
    rel = str((profile().get("resume", {}) or {}).get("transcript_pdf", "") or "").strip()
    if not rel:
        return ""
    p = rel if os.path.isabs(rel) else str(_repo_root() / rel)
    return p if os.path.isfile(p) else ""


def _repo_root():
    from pathlib import Path
    return Path(__file__).resolve().parents[2]


def screener_prefs() -> dict[str, str]:
    """The ``screener:`` preferences block from profile.yaml (real,
    git-ignored) -- truthful, CONFIGURED defaults for recurring screener
    question CLASSES (how did you hear / availability / desired start date /
    desired salary / pronouns / years of professional experience).

    Every value here must be something the applicant actually confirmed --
    never a guess. A key that is absent, ``null``, blank, or an unfilled
    ``"TODO: ..."`` placeholder resolves to ``""`` so the caller
    (``apply/base.py``) always falls through to its existing deterministic/
    LLM path, or an honest blank (-> needs_human upstream) -- this accessor
    itself never invents a value.
    """
    cfg = profile().get("screener", {})
    if not isinstance(cfg, dict):
        return {}
    return {str(k): _clean_scalar(v) for k, v in cfg.items()}


def undergraduate_gpa() -> str:
    """the applicant's REAL, CONFIRMED undergraduate/bachelor's GPA (Caldwell
    University, 3.55/4.0) -- from ``screener.undergraduate_gpa`` in
    profile.yaml. Mirrors how the (graduate/most-recent) ``screener.gpa`` is
    read via ``screener_prefs()``; kept as a SEPARATE key/accessor because the
    two are different, real numbers for different degrees and must never be
    conflated or blended (see ``apply/base.py``'s
    ``is_gpa_question``/``_is_undergraduate_gpa_question``). "" if unset --
    never guessed."""
    return screener_prefs().get("undergraduate_gpa", "")


def confirmed_experience_domains() -> list[str]:
    """Domains the applicant has EXPLICITLY confirmed having experience in --
    from ``screener.confirmed_experience_domains`` in profile.yaml (real,
    git-ignored). Used by ``apply/base.py``'s ``is_confirmed_experience_question``
    to answer a "Do you have experience in <X>?" screener question with a
    truthful, RELIABLE "Yes" (instead of the flaky LLM/snap fallback) -- but
    ONLY for a domain listed here, one the applicant actually confirmed. A
    domain NOT listed here is never matched, so an unconfirmed experience
    question still falls through to the existing path (never a fabricated Yes,
    never a fabricated No). Defaults to an EMPTY list -- never invented.

    Each entry is lower-cased and stripped; blank/non-string entries are
    dropped. Stored as a LIST (not via ``screener_prefs()``, which flattens
    every value to a scalar).
    """
    scr = profile().get("screener", {})
    raw = scr.get("confirmed_experience_domains", []) if isinstance(scr, dict) else []
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for d in raw:
        s = str(d).strip().lower()
        # Skip blanks and unfilled TODO placeholders (never a real domain).
        if s and not s.startswith("todo"):
            out.append(s)
    return out


def _custom_label_key(label: str) -> str:
    return " ".join(str(label).replace("*", " ").split()).rstrip(" :").casefold()


def custom_answer(label: str) -> str:
    """The answer the applicant typed ONCE on the local website for this exact
    screener label -- ``screener.custom_answers`` in profile.yaml, a list of
    ``{label, answer}`` written by ``web/profile_store.py``. Matching is exact
    after case/whitespace/required-asterisk normalization (never fuzzy, so a
    stored answer is never reused for a different question). Eligibility
    labels (work authorization, sponsorship, ...) can't be stored there.
    Returns "" when there is no stored answer.
    """
    scr = profile().get("screener", {})
    raw = scr.get("custom_answers", []) if isinstance(scr, dict) else []
    if not isinstance(raw, list) or not label:
        return ""
    key = _custom_label_key(label)
    for e in raw:
        if (isinstance(e, dict) and isinstance(e.get("label"), str)
                and isinstance(e.get("answer"), str)
                and _custom_label_key(e["label"]) == key):
            return _clean_scalar(e["answer"])
    return casual_answer(label)


# the applicant 2026-12-25: for casual/personal "fun" questions (favorite food, hobby,
# how did you learn to code ...) short invented-but-harmless answers are fine.
# NOT for credentials, experience, eligibility or anything an employer could
# verify as a claim about his work history.
_CASUAL = (
    (r"favou?rite (junk )?(food|snack|meal)|junk food", "Pizza"),
    (r"favou?rite (drink|beverage|coffee|tea)", "Iced coffee"),
    (r"favou?rite (movie|film|show)", "Interstellar"),
    (r"favou?rite (book)", "Thinking, Fast and Slow"),
    (r"favou?rite (sport|team)", "Soccer"),
    (r"favou?rite (color|colour)", "Blue"),
    (r"favou?rite (programming )?language", "Python"),
    (r"favou?rite (animal|pet)", "Dogs"),
    (r"favou?rite (place|city|place to visit|travel)", "Kathmandu"),
    (r"hobby|hobbies|passion or obsession|outside of (engineering|work|coding)|for fun|free time",
     "Hiking and cooking. I like trying a new trail or a new recipe most weekends."),
    (r"how did you (first )?(learn|get started|start) (to )?(code|coding|programming)",
     "I taught myself Python in college by building small data projects, then kept going through "
     "research that needed real code."),
    (r"fun fact|something interesting about you|tell us something",
     "I grew up in Nepal and now run machine learning experiments for a living."),
)


def casual_answer(label: str) -> str:
    import re
    low = _custom_label_key(label)
    if not low or len(low) > 400:
        return ""
    for pat, ans in _CASUAL:
        if re.search(pat, low):
            return ans
    return ""


def references() -> list[dict[str, str]]:
    """The ``references:`` list from profile.yaml (real, git-ignored) -- each
    entry a real ``{name, email, phone, relationship, title, company}``.

    Defaults to an EMPTY list -- never fabricated. A form's numbered
    "Reference 1/2/3" contact fields are filled from this list positionally
    (see ``apply/base.py``'s ``_reference_slot_value``); any slot beyond what
    is configured here, or any field the applicant hasn't provided for a
    configured referee, is left BLANK, surfacing honestly as needs_human
    rather than inventing a person or contact detail.
    """
    raw = profile().get("references", [])
    if not isinstance(raw, list):
        return []
    out: list[dict[str, str]] = []
    for entry in raw:
        if isinstance(entry, dict):
            out.append({str(k): _clean_scalar(v) for k, v in entry.items()})
    return out


@functools.lru_cache(maxsize=1)
def search() -> dict[str, Any]:
    return _load_yaml(paths.SEARCH_YAML)


@functools.lru_cache(maxsize=1)
def companies() -> list[dict[str, Any]]:
    return _load_yaml(paths.COMPANIES_YAML).get("companies", [])


# Default source toggles. ATS APIs default ON (reliable core); web-search
# discovery and the anti-automation sources (LinkedIn/Indeed) default OFF so a
# plain run stays reliable and respectful until the user opts in.
_SOURCE_DEFAULTS = {
    "greenhouse": True,
    "lever": True,
    "ashby": True,
    # Sourcing/discovery only -- apply forms not yet driver-hardened (see
    # orchestrate.AUTO_APPLY_ATS). Default ON like the core ATS APIs since
    # fetching is safe; the auto-apply gate is what keeps them recommend-only.
    "workable": True,
    "smartrecruiters": True,
    "recruitee": True,
    "aggregators": False,
    "linkedin": False,
    "indeed": False,
    "websearch": False,
}


def sources_enabled() -> dict[str, bool]:
    """Merged view of the search.yaml `sources:` toggle block over defaults."""
    cfg = search().get("sources") or {}
    merged = dict(_SOURCE_DEFAULTS)
    for k, v in cfg.items():
        merged[str(k)] = bool(v)
    return merged


def retry_max() -> int:
    """Max total apply attempts (initial + retries) for a RECOVERABLE failure.

    Read from ``search.yaml``'s ``retry_max:`` key (default 5 if absent, so the
    schema stays back-compatible with existing search.yaml files). See
    ``orchestrate._apply_with_retries`` for what counts as recoverable.
    """
    try:
        return max(1, int(search().get("retry_max", 5)))
    except (TypeError, ValueError):
        return 5


def job_timeout_seconds() -> int:
    """Per-job wall-clock budget (seconds) for a single ``apply_to`` attempt.

    Read from ``search.yaml``'s ``job_timeout_seconds:`` key (default 240 = 4
    minutes if absent). A hung Playwright / Ollama / network call inside a
    single apply attempt is abandoned after this many seconds -- treated as a
    recoverable ``failed: timeout`` -- instead of hanging the whole scheduled
    run (and holding guardrails.run_lock, and the DB, indefinitely). See
    orchestrate._apply_with_retries.
    """
    try:
        return max(1, int(search().get("job_timeout_seconds", 240)))
    except (TypeError, ValueError):
        return 240


def run_timeout_seconds() -> int:
    """Overall wall-clock ceiling (seconds) for one run_pipeline apply phase.

    Read from ``search.yaml``'s ``run_timeout_seconds:`` key (default 3600 = 1
    hour if absent). Once the apply loop has been running this long, the run
    stops attempting further jobs (remaining eligible jobs are deferred to the
    next run, same as a cap-reached skip) -- this is what turns a "3 hour
    hung scheduled run holding the DB lock" incident into a bounded run that
    always finishes and releases guardrails.run_lock.
    """
    try:
        return max(1, int(search().get("run_timeout_seconds", 3600)))
    except (TypeError, ValueError):
        return 3600


def per_application_email() -> bool:
    """Whether to email the owner immediately after each LIVE application
    finishes (company/title/outcome/Q&A + tailored résumé attached -- see
    ``digest.send_application_email`` and ``orchestrate``).

    Read from ``search.yaml``'s ``per_application_email:`` key; defaults to
    ``True`` (on) so the owner is notified per-job without needing to opt in.
    Dry-run applications never send this email regardless of this toggle.
    Even when on, the send is a silent no-op if SMTP isn't configured (see
    ``digest._creds_ready``) -- it never crashes the apply.
    """
    return bool(search().get("per_application_email", True))


_ABSTENTION_MODES = {"shadow", "enforce"}


def _abstention_cfg() -> dict:
    """The ``abstention:`` block from search.yaml as a dict, fail-safe.

    If the key is absent -> ``{}``. If it is present but NOT a mapping (a
    malformed YAML edit, e.g. ``abstention: "enforce_hard_gate: true"`` as a
    flat scalar), warn and treat it as empty rather than letting ``.get`` raise
    ``AttributeError`` out of a config accessor -- so a bad config can never
    crash the gate; it degrades to safe defaults with a visible log line.
    """
    cfg = search().get("abstention", {})
    if cfg is None:
        return {}
    if not isinstance(cfg, dict):
        log.warning("config: 'abstention' is not a mapping (got %s) -- ignoring "
                    "it and using safe defaults", type(cfg).__name__)
        return {}
    return cfg


def abstention_mode() -> str:
    """Pre-submit abstention gate mode: 'shadow' (observe-only, never blocks) or
    'enforce' (a score at/above the threshold converts a would-be submit into
    needs_human -- see apply/abstention.py, apply/_driver.py's drive_form).

    Env ``CAREEROPS_ABSTENTION_MODE`` beats ``search.yaml``'s
    ``abstention.mode:`` key; defaults to ``'shadow'`` if neither is set, so a
    plain checkout never enforces without an explicit opt-in.

    Any value other than ``'shadow'``/``'enforce'`` (e.g. a typo like
    ``'enforcing'``) is NOT silently treated as shadow -- it is logged as a
    warning and still defaults to ``'shadow'`` (fail-safe: a misconfigured
    value can never accidentally enforce), so a bad config is visible in the
    logs instead of quietly behaving as if nothing were wrong.
    """
    override = env("CAREEROPS_ABSTENTION_MODE")
    raw = override if override else _abstention_cfg().get("mode", "shadow")
    mode = str(raw).strip().lower()
    if mode not in _ABSTENTION_MODES:
        log.warning(
            "config: invalid abstention mode %r (expected one of %s) -- "
            "defaulting to 'shadow'", raw, sorted(_ABSTENTION_MODES),
        )
        return "shadow"
    return mode


def abstention_threshold() -> float:
    """Score at/above which the abstention gate would block a submit.

    Read from ``search.yaml``'s ``abstention.provisional_threshold:`` key
    (default 0.5). Phase 1 (shadow mode) never acts on this; it is only used
    to compute ``AbstentionDecision.would_block`` for observability/logging.
    """
    try:
        return float(_abstention_cfg().get("provisional_threshold", 0.5))
    except (TypeError, ValueError):
        return 0.5


def abstention_epsilon() -> float:
    """Phase-2 per-ATS target false-submit rate for the conformal predictor.

    Read from ``search.yaml``'s ``abstention.epsilon:`` key (default 0.02).
    Unused in Phase 1 (shadow mode); reserved for the Phase-2 calibration.
    """
    try:
        return float(_abstention_cfg().get("epsilon", 0.02))
    except (TypeError, ValueError):
        return 0.02


def enforce_hard_gate() -> bool:
    """Whether the DETERMINISTIC pre-submit correctness gate
    (``apply.abstention.deterministic_block``) is active.

    Defaults to ``True`` -- unlike ``abstention_mode()``'s soft/calibrated risk
    score (opt-in via ``'enforce'``, Phase 2), this gate only fires on plain
    correctness checks (a required field still empty, a validation error
    already on the page, no résumé uploaded), so it enforces from day one
    rather than waiting for calibration. Read from ``search.yaml``'s
    ``abstention.enforce_hard_gate:`` key; set to ``false`` only to fully
    disable it (e.g. while debugging a suspected false positive).

    Validated like ``abstention_mode()``: only an explicit boolean ``false``
    disables the gate. A key that is absent OR present-but-not-a-real-bool
    (``null``/``0``/``""``/a stray value from a YAML authoring slip) keeps the
    gate ON and, for the not-a-bool case, logs a warning -- so a broken config
    can never silently switch off the deterministic broken-form check.
    """
    cfg = _abstention_cfg()
    if "enforce_hard_gate" not in cfg:
        return True
    val = cfg.get("enforce_hard_gate")
    if isinstance(val, bool):
        return val
    log.warning(
        "config: invalid abstention.enforce_hard_gate %r (expected true/false) "
        "-- keeping the deterministic broken-form gate ON", val)
    return True


def load_env() -> None:
    """Load .env into os.environ if python-dotenv is available. Idempotent."""
    try:
        from dotenv import load_dotenv

        load_dotenv(paths.ENV_FILE)
    except Exception:
        # Minimal manual parse fallback.
        if paths.ENV_FILE.exists():
            for line in paths.ENV_FILE.read_text().splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def env(key: str, default: str | None = None) -> str | None:
    load_env()
    return os.environ.get(key, default)


def clear_cache() -> None:
    """Reset cached config (useful in tests)."""
    profile.cache_clear()
    search.cache_clear()
    companies.cache_clear()
