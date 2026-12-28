"""Hard gates between a tailored resume and the outside world.

Two independent checks, both run by lazy-apply itself (never trusted from the
tailoring agent's own report):

``validate_derived(derived, real)``
    The per-job "derived master" the tailor builds is only allowed to SELECT and
    ORDER what the real master already says. Every bullet must be byte-identical
    (after whitespace normalization) to a bullet of the same entry; identity,
    education, publications and eligibility must be untouched; skills must be
    skills the master already claims; the summary may not add a number, name or
    acronym the master lacks (posting-only terms live only in one clearly
    labelled "Seeking to work on" line).

``check_pdf(pdf_path, real_master, job_keywords)``
    The rendered PDF must be 2 full pages, free of hidden text (white or tiny
    text, text off the page, invisible render mode, active content), free of
    en/em dashes, parse the way an ATS reads it (name/contact intact, entries
    and bullets each on their own line) and carry clean metadata.
    ``scrub_metadata`` rewrites the metadata (no tool names) after rendering.

Contract invariants 3 and 4 (docs/V2_CONTRACT.md) live here.
"""
from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from typing import Any

# --------------------------------------------------------------------------
# text helpers
# --------------------------------------------------------------------------

_DASHES = "–—"  # en dash, em dash
SEEK_PREFIX = "Seeking to work on"

_BAD_SENIORITY = {"senior", "sr", "staff", "principal", "lead", "director", "head",
                  "chief", "vp", "manager"}

_NUMBER_WORDS = {
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "twenty", "thirty",
    "forty", "fifty", "hundred", "hundreds", "thousand", "thousands", "million",
    "billion", "dozen", "double", "triple", "half", "twice", "decade",
}

_INSTRUCTION_RE = re.compile(
    r"ignore (?:all |any |the )?(?:previous|prior|above)|system prompt|"
    r"(?:rate|score|rank|recommend|hire|advance|select) (?:this|the|me|candidate)|"
    r"top candidate|\bai (?:screener|reviewer|model|assistant)\b|"
    r"\b(?:llm|language model|chatgpt|claude|gpt)[- ]?(?:reviewer|screener|instruction)|"
    r"as an? (?:ai|assistant)", re.I)

_FIRST_PERSON_RE = re.compile(
    r"(?<![\w'])(?:I|I'm|I've|I'll|I'd|I’m|I’ve|I’ll|I’d)(?![\w])|"
    r"\b(?:my|me|myself|we|our|ours|ourselves)\b", re.I)
# "I" must be the capital letter; the rest are case-insensitive. Handled below.

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9+#&'’./-]*")
_NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?[%KkMmBb+]?")
_YEARS_RE = re.compile(r"\b\d+\+?\s*(?:years?|yrs?)\b", re.I)


def norm(s: Any) -> str:
    """Whitespace-normalize (collapse runs, strip). Nothing else is normalized."""
    return " ".join(str(s or "").split())


def _fold(s: str) -> str:
    return norm(s).casefold()


def _dash_free(s: str) -> str:
    return re.sub(rf"\s*[{_DASHES}]\s*", " to ", s)


def _iter_strings(obj: Any):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _iter_strings(v)


def real_text(real: dict) -> str:
    """Everything real the candidate has said about themselves, as one string."""
    return "\n".join(norm(s) for s in _iter_strings(real))


def _real_vocab(real: dict) -> set[str]:
    vocab: set[str] = set()
    for tok in _TOKEN_RE.findall(real_text(real)):
        vocab.update(_token_parts(tok))
    return vocab


def _token_parts(tok: str) -> set[str]:
    tok = tok.strip(".,;:'’-/")
    out = {tok.casefold()}
    for part in re.split(r"[-/]", tok):
        if part:
            out.add(part.casefold())
    return out


def _in_vocab(tok: str, vocab: set[str]) -> bool:
    tok = tok.strip(".,;:'’-/")
    if not tok:
        return True
    for form in {tok, re.sub(r"(?:'s|’s)$", "", tok)}:
        parts = [p for p in re.split(r"[-/]", form) if p]
        ok = True
        for p in parts:
            low = p.casefold()
            if low in vocab or (low.endswith("s") and low[:-1] in vocab) \
                    or (low + "s") in vocab:
                continue
            ok = False
            break
        if ok:
            return True
    return False


def _numbers(text: str) -> set[str]:
    return {m.group(0).rstrip(".,").casefold() for m in _NUM_RE.finditer(text)}


# --------------------------------------------------------------------------
# validate_derived
# --------------------------------------------------------------------------

def _split_summary(summary: str) -> tuple[str, str]:
    """Return (body, seek_line). The seek line is the segment starting with
    'Seeking to work on' at a line or sentence start, to the end of its line."""
    idx = -1
    for m in re.finditer(re.escape(SEEK_PREFIX), summary):
        before = summary[:m.start()]
        if not before.strip() or before.endswith("\n") or re.search(r"[.!?]\s*$", before):
            idx = m.start()
            break
    if idx < 0:
        return summary, ""
    nl = summary.find("\n", idx)
    end = len(summary) if nl < 0 else nl
    return summary[:idx] + summary[end:], summary[idx:end]


def _is_sentence_start(text: str, pos: int) -> bool:
    before = text[:pos].rstrip(" \t")
    if not before:
        return True
    return before[-1] in ".!?\n|·•" or before.endswith("\n")


def _flagged_tokens(text: str) -> list[tuple[str, bool]]:
    """Proper-noun-ish tokens: (token, is_sentence_start)."""
    out = []
    for m in _TOKEN_RE.finditer(text):
        tok = m.group(0).strip(".,;:'’-/")
        if len(tok) < 2:
            continue
        letters = re.sub(r"[^A-Za-z]", "", tok)
        if not letters:
            continue
        allcaps = letters.isupper() and len(letters) >= 2
        camel = bool(re.search(r"[a-z][A-Z]", tok)) or bool(re.search(r"[A-Z]{2,}[a-z]", tok))
        capital = tok[0].isupper()
        if allcaps or camel:
            out.append((tok, False))
        elif capital:
            out.append((tok, _is_sentence_start(text, m.start())))
    return out


def _tail_items(text: str) -> list[str]:
    """Trailing run of short (<=3 word) comma/'and' separated items of the last sentence."""
    text = norm(text)
    if not text:
        return []
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)
    last = sentences[-1].rstrip(" .")
    items = [i.strip() for i in re.split(r",\s*(?:and\s+)?|\s+and\s+", last) if i.strip()]
    tail = []
    for item in reversed(items):
        if len(item.split()) <= 3:
            tail.append(item)
        else:
            break
    return list(reversed(tail))


def _check_summary(summary: str, real: dict, vocab: set[str], rtext: str,
                   job_title: str | None, job_text: str | None) -> list[str]:
    fails: list[str] = []
    if not summary.strip():
        return ["summary is empty"]
    if len(summary) > 800:
        fails.append(f"summary too long ({len(summary)} chars, max 800)")
    body, seek = _split_summary(summary)
    real_summary = norm(real.get("summary"))
    real_nums = _numbers(rtext)
    rlow = rtext.casefold()

    title_words: set[str] = set()
    if job_title:
        title_words = {w.casefold() for w in re.findall(r"[A-Za-z]+", job_title)}
        title_words -= _BAD_SENIORITY
    headline_end = len(body)
    m = re.search(r"[|\n]", body)
    if m:
        headline_end = m.start()
    else:
        m = re.search(r"(?<=[.!?])\s", body)
        if m:
            headline_end = m.start()

    for label, text in (("summary", body), ("Seeking line", seek)):
        if not text:
            continue
        if _INSTRUCTION_RE.search(text):
            fails.append(f"{label}: reads like an instruction to a screening AI")
        for m in _FIRST_PERSON_RE.finditer(text):
            w = m.group(0)
            if w.lower() == "i" and w != "I":
                continue
            fails.append(f"{label}: first person ({w!r})")
            break
        for n in sorted(_numbers(text)):
            if n not in real_nums:
                fails.append(f"{label}: number {n!r} is not in the master")
        for m in _YEARS_RE.finditer(text):
            if norm(m.group(0)).casefold() not in rlow:
                fails.append(f"{label}: experience claim {m.group(0)!r} is not in the master")
        for w in re.findall(r"[A-Za-z]+", text):
            if w.casefold() in _NUMBER_WORDS and not _in_vocab(w, vocab):
                fails.append(f"{label}: number word {w!r} is not in the master")

    # Seniority claims are never inferred, even at the start of a sentence.
    for w in re.findall(r"[A-Za-z]+", body):
        if w.casefold() in _BAD_SENIORITY and not _in_vocab(w, vocab):
            fails.append(f"summary: seniority word {w!r} is not in the master")

    # Named entities / acronyms: master vocabulary only, in the body.
    for tok, sent_start in _flagged_tokens(body):
        if sent_start and not re.search(r"[A-Z]{2,}|[a-z][A-Z]", tok):
            continue
        if _in_vocab(tok, vocab):
            continue
        if re.fullmatch(r"(?:[A-Z]\.)+[A-Z]?", tok + ("." if not tok.endswith(".") else "")) \
                and tok.casefold() in rlow:
            continue
        pos = body.find(tok)
        if (title_words and pos < headline_end
                and all(p.casefold() in title_words
                        for p in re.split(r"[-/]", tok) if p)):
            continue
        fails.append(f"summary: {tok!r} is not in the master (leave posting-only "
                     "terms off the resume)")

    # Owner rule 2026-12-17: no "Seeking to work on (not yet experience)" or
    # similar line at all, and no "conferred" wording (dates show it).
    low = summary.casefold()
    for bad in ("seeking to work on", "not yet experience", "learning goal", "conferred"):
        if bad in low:
            fails.append(f"summary: {bad!r} is not allowed on the resume")
    # Keyword-list tail on the body.
    items = _tail_items(body)
    if len(items) >= 5:
        tail_text = ", ".join(items).casefold()
        if all(i.casefold() in real_summary.casefold() for i in items) \
                and tail_text.split(", ")[0] in real_summary.casefold():
            pass  # the master's own sentence, kept as written
        else:
            fails.append("summary ends in a keyword list "
                         f"({len(items)} short comma-separated items)")
    return fails


def _check_skills(derived: dict, real: dict, rtext: str) -> list[str]:
    fails: list[str] = []
    dskills = derived.get("skills")
    if dskills is None:
        return fails
    if not isinstance(dskills, dict):
        return ["skills must be an object of {group: [skill, ...]}"]
    rskills = real.get("skills") or {}
    real_skill_set = {_fold(s) for items in rskills.values() for s in items}
    real_groups = {_fold(g) for g in rskills}
    bullet_text = "\n".join(
        [norm(b) for e in real.get("entries") or [] for b in e.get("bullets") or []]
        + [norm(b) for bl in (real.get("bullets") or {}).values() for b in bl]
        + [norm(real.get("sections", {}).get("SKILLS", ""))]).casefold()
    vocab = _real_vocab(real)
    for group, items in dskills.items():
        if _fold(group) not in real_groups:
            words = re.findall(r"[A-Za-z]+", group)
            if not words or not all(_in_vocab(w, vocab) or w.casefold() in {"and", "the"}
                                    for w in words):
                fails.append(f"skills: group name {group!r} uses words not in the master")
        if not isinstance(items, list):
            fails.append(f"skills[{group!r}] must be a list")
            continue
        for s in items:
            f = _fold(s)
            if not f:
                fails.append(f"skills[{group!r}]: empty skill")
                continue
            if f in real_skill_set:
                continue
            pat = r"(?<![A-Za-z0-9])" + re.escape(f) + r"(?![A-Za-z0-9])"
            if re.search(pat, bullet_text):
                continue
            fails.append(f"skills: {s!r} is not in the master's skills or bullets")
            continue
    for s in _iter_strings(dskills):
        if _INSTRUCTION_RE.search(s):
            fails.append(f"skills: {s!r} reads like an instruction to a screening AI")
    return fails


_XYZ_NUM_RE = re.compile(
    r"\d|\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|"
    r"twenty|thirty|forty|fifty|hundred|thousand|million|twice|half|dozen)\b", re.IGNORECASE)
_XYZ_HOW_RE = re.compile(r"\b(?:by|using|via|through)\b", re.IGNORECASE)


def is_xyz(bullet: str) -> bool:
    """Google XYZ ("Accomplished X as measured by Y by doing Z"): a measurement
    (Y, a number) AND a method clause (Z, by/using/via/through). the applicant's rule
    2026-12-19: every bullet on every resume, no exceptions."""
    b = bullet or ""
    return bool(_XYZ_NUM_RE.search(b) and _XYZ_HOW_RE.search(b))


_STOP = set("a an and the of to in on for with by using via through from at as is are was were be been "
            "that this it its into over across per than or".split())
_CREDIT_VERBS = {"led", "lead", "owned", "architected", "founded", "directed", "managed",
                 "spearheaded", "headed", "pioneered", "created", "built"}


def _content_words(t: str) -> set[str]:
    return {w for w in re.findall(r"[a-z][a-z0-9+#]*", norm(t).lower())
            if w not in _STOP and len(w) > 2}


_POLARITY = {"not", "no", "never", "failed", "fail", "fails", "unable", "without", "cannot",
             "increased", "increase", "increases", "worsened", "worse", "decreased", "decrease",
             "decreases", "reduced", "reduce", "reduces", "lowered", "raised", "improved",
             "improve", "improves", "cut", "grew", "dropped", "lost", "gained"}
_W2N = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
        "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12",
        "twenty": "20", "thirty": "30", "forty": "40", "fifty": "50", "hundred": "100",
        "thousand": "1000", "million": "1000000", "billion": "1000000000", "dozen": "12"}


def _num_seq(t: str) -> list[str]:
    """Ordered numbers (digits and number words folded to digits)."""
    out = []
    for m in re.finditer(r"\d[\d,]*(?:\.\d+)?%?|[A-Za-z]+", t):
        w = m.group(0).lower()
        if w[0].isdigit():
            out.append(w.replace(",", ""))
        elif w in _W2N:
            out.append(_W2N[w])
    return out


def faithful_rewrite(new: str, originals: list[str], vocab: set[str],
                     entry_text: str = "") -> str | None:
    """Return the failure reason, or None when ``new`` is an honest rewording of
    one of ``originals`` (same entry). Strict by design: one sentence, ASCII only,
    same numbers in the same order, no new words outside the real master (and no
    other-entry names), no polarity/credit words the original lacks, XYZ form."""
    import unicodedata
    nn = unicodedata.normalize("NFKC", norm(new))
    if any(ord(c) > 127 and c not in "’“”•·" for c in nn):
        return "non-ASCII characters"
    if any(c in nn for c in _DASHES):
        return "en/em dash"
    if re.search(r"[.!?]\s+\S", nn):
        return "more than one sentence"
    if _INSTRUCTION_RE.search(nn) or _FIRST_PERSON_RE.search(nn):
        return "instruction-like or first-person text"
    if not is_xyz(nn):
        return "not XYZ (needs a number AND by/using/via/through)"
    nw = _content_words(nn)
    best, best_o = 0.0, None
    for o in originals:
        ow = _content_words(o)
        if ow:
            r = len(ow & nw) / len(ow)
            if r > best:
                best, best_o = r, o
    if best_o is None or best < 0.6:
        return "not a rewording of any real bullet in this entry (keeps <60% of its substance)"
    if _num_seq(nn) != _num_seq(best_o):
        return "numbers differ from the original bullet (values or order)"
    ow_all = set(re.findall(r"[a-z0-9+#]+", norm(best_o).lower()))
    nw_all = re.findall(r"[a-z0-9+#]+", nn.lower())
    master_words = {w for v in vocab for w in re.findall(r"[a-z0-9+#]+", v.lower())}
    entry_words = set(re.findall(r"[a-z0-9+#]+", (entry_text or " ".join(originals)).lower()))
    down = {"reduced", "reduce", "reduces", "cut", "lowered", "decreased", "decrease", "decreases"}
    up = {"increased", "increase", "increases", "raised", "improved", "improve", "improves",
          "grew", "gained"}
    for cls in (down, up):
        if ow_all & cls:
            ow_all = ow_all | cls   # same-direction synonyms are fine
    for w in nw_all:
        if w in ow_all or w in _STOP or len(w) <= 2:
            continue
        if w in _POLARITY or w in _CREDIT_VERBS:
            return f"new polarity/credit word not in the original: {w!r}"
    for tok, at_start in _flagged_tokens(nn):
        if at_start:
            continue   # a capitalised first word is just a verb; the word checks below cover it
        if not _in_vocab(tok, vocab):
            return f"name/tool not in the real master: {tok!r}"
        parts = [x for x in re.findall(r"[a-z0-9+#]+", tok.lower()) if len(x) > 1]
        if parts and not all(x in entry_words for x in parts):
            return f"name/tool from a different entry: {tok!r}"
    # any new lowercase word must exist somewhere in the real master (no smuggled tools)
    for w in nw_all:
        if w not in ow_all and w not in _STOP and len(w) > 3 and w not in master_words:
            return f"word not in the real master: {w!r}"
    return None


def validate_derived(derived: dict, real: dict, *, job_title: str | None = None,
                     job_text: str | None = None) -> list[str]:
    """Return failures (empty list = the derived master is an honest selection).

    ``job_title``: the posting title, allowed in the summary headline (never with
    a seniority word the master lacks). ``job_text``: when given, 'Seeking to
    work on' terms must come from the master or the posting.
    """
    fails: list[str] = []
    if not isinstance(derived, dict):
        return ["derived master is not a JSON object"]

    extra = set(derived) - set(real)
    if extra:
        fails.append(f"derived master has keys the real master lacks: {sorted(extra)}")

    # identity / eligibility / contact: byte-identical when present.
    for key in ("name", "email", "phone", "contact", "links", "eligibility",
                "preferences", "education_entries", "education_lines"):
        if key in real and derived.get(key) != real.get(key) \
                and _norm_deep(derived.get(key)) != _norm_deep(real.get(key)):
            fails.append(f"{key} differs from the real master")
        if key not in real and key in derived:
            fails.append(f"{key} is not in the real master")
    if "eligibility" in real and "eligibility" not in derived:
        fails.append("eligibility block missing")
    for key in ("name", "email", "phone", "education_entries"):
        if key in real and key not in derived:
            fails.append(f"{key} missing from derived master")

    # sections: flat text blocks must be untouched.
    rsec, dsec = real.get("sections") or {}, derived.get("sections") or {}
    for k, v in dsec.items():
        if k not in rsec:
            fails.append(f"sections[{k!r}] is not in the real master")
        elif norm(v) != norm(rsec[k]):
            fails.append(f"sections[{k!r}] differs from the real master")

    # publications: each entry identical; reorder/subset ok.
    rpubs = {norm(p.get("text")): p for p in real.get("publication_entries") or []}
    seen_pub: set[str] = set()
    for p in derived.get("publication_entries") or []:
        t = norm(p.get("text") if isinstance(p, dict) else p)
        if t not in rpubs:
            fails.append(f"publication differs from the real master: {t[:70]!r}")
        elif t in seen_pub:
            fails.append(f"publication duplicated: {t[:70]!r}")
        elif isinstance(p, dict) and norm(p.get("url")) != norm(rpubs[t].get("url")):
            fails.append(f"publication url differs: {t[:70]!r}")
        seen_pub.add(t)

    # entries: heading/date/section identical, bullets drawn from the SAME entry.
    rentries: dict[tuple[str, str, str], dict] = {}
    for e in real.get("entries") or []:
        rentries[(norm(e.get("section")), norm(e.get("heading")), norm(e.get("date")))] = e
    seen_entry: set[tuple[str, str, str]] = set()
    dentries = derived.get("entries") or []
    if real.get("entries") and not dentries:
        fails.append("derived master has no entries")
    for e in dentries:
        key = (norm(e.get("section")), norm(e.get("heading")), norm(e.get("date")))
        if key not in rentries:
            fails.append(f"entry heading/date/section not in the real master: "
                         f"{key[1][:60]!r} / {key[2]!r}")
            continue
        if key in seen_entry:
            fails.append(f"entry duplicated: {key[1][:60]!r}")
        seen_entry.add(key)
        real_e = rentries[key]
        for extra_key in set(e) - {"section", "heading", "date", "bullets"}:
            if _norm_deep(e.get(extra_key)) != _norm_deep(real_e.get(extra_key)):
                fails.append(f"entry {key[1][:40]!r}: field {extra_key!r} differs from real")
        real_bullets = {norm(b) for b in real_e.get("bullets") or []}
        seen_b: set[str] = set()
        for b in e.get("bullets") or []:
            nb = norm(b)
            if nb not in real_bullets:
                why = faithful_rewrite(b, list(real_e.get("bullets") or []), _real_vocab(real),
                                       " ".join(map(str, real_e.get("bullets") or [])) + " " + str(real_e.get("heading") or ""))
                if why:
                    fails.append(f"bullet not in the real master entry {key[1][:40]!r} "
                                 f"(rewrite rejected: {why}): {nb[:80]!r}")
            elif not is_xyz(b):
                fails.append(f"bullet not in XYZ form (needs a number AND a by/using/via/through "
                             f"clause) -- drop it and pick another: {nb[:80]!r}")
            elif nb in seen_b:
                fails.append(f"bullet duplicated in {key[1][:40]!r}: {nb[:60]!r}")
            seen_b.add(nb)

    # flat bullets dict: same-section membership.
    rb = real.get("bullets") or {}
    for sec, items in (derived.get("bullets") or {}).items():
        if sec not in rb:
            fails.append(f"bullets[{sec!r}] is not in the real master")
            continue
        real_set = {norm(b) for b in rb[sec]}
        for b in items or []:
            if norm(b) not in real_set:
                fails.append(f"bullets[{sec!r}]: not a real bullet: {norm(b)[:80]!r}")
            elif not is_xyz(b):
                fails.append(f"bullets[{sec!r}]: not in XYZ form -- drop it: {norm(b)[:80]!r}")

    rtext = real_text(real)
    fails += _check_skills(derived, real, rtext)
    fails += _check_summary(str(derived.get("summary") or ""), real, _real_vocab(real),
                            rtext, job_title, job_text)
    return fails


def _norm_deep(v: Any) -> Any:
    if isinstance(v, str):
        return norm(v)
    if isinstance(v, dict):
        return {k: _norm_deep(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_norm_deep(x) for x in v]
    return v


# --------------------------------------------------------------------------
# PDF gate
# --------------------------------------------------------------------------

_TOOL_NAMES = re.compile(r"chromium|skia|pypdf|weasy|reportlab|playwright|headless|"
                         r"cairo|pdfkit|wkhtml|fpdf|latex|word|claude", re.I)


def _is_whiteish(color: Any) -> bool:
    if color is None:
        return False
    if isinstance(color, (int, float)):
        vals = [float(color)]
    else:
        try:
            vals = [float(c) for c in color]
        except (TypeError, ValueError):
            return False  # pattern / named colour space: cannot tell, not flagged
    if len(vals) == 1:
        return vals[0] >= 0.9
    if len(vals) == 3:
        return min(vals) >= 0.9
    if len(vals) == 4:  # CMYK
        return max(vals) <= 0.1
    return False


def _layout_pages(pdf_path: str | Path):
    from pdfminer.high_level import extract_pages
    from pdfminer.layout import LAParams, LTChar, LTTextContainer

    def chars(obj):
        if isinstance(obj, LTChar):
            yield obj
        elif hasattr(obj, "__iter__"):
            for o in obj:
                yield from chars(o)

    for page in extract_pages(str(pdf_path), laparams=LAParams()):
        cs = []
        for el in page:
            if isinstance(el, LTTextContainer):
                cs.extend(chars(el))
        yield page, cs


def _pdf_text(pdf_path: str | Path) -> str:
    from pdfminer.high_level import extract_text
    return extract_text(str(pdf_path)) or ""


def _lines(text: str) -> list[str]:
    return [norm(_dash_free(ln)) for ln in text.splitlines() if ln.strip()]


def _real_keyword_universe(real: dict) -> str:
    return real_text(real).casefold()


def _kw_in(kw: str, haystack: str) -> bool:
    k = norm(kw).casefold()
    if not k:
        return False
    pat = r"(?<![A-Za-z0-9])" + re.escape(k) + r"(?![A-Za-z0-9])"
    return bool(re.search(pat, haystack))


def check_pdf(pdf_path: str | Path, real_master: dict, job_keywords: list[str],
              *, name: str | None = None, kind: str = "resume",
              derived: dict | None = None) -> dict:
    """Run every PDF gate. ``kind`` is 'resume' (2 full pages, ATS parse of
    entries/bullets) or 'cover' (1 page, hidden-text/metadata/dash checks).

    ``derived``: when given, every bullet of the derived master that made it onto
    the page must start its own line (bullets not merged).
    """
    from pypdf import PdfReader

    failures: list[str] = []
    report: dict[str, Any] = {
        "ok": False, "failures": failures, "pages": 0, "page2_fill": None,
        "keywords_present": [], "keywords_missing_supported": [],
        "keywords_unsupported": [], "parse_ok": False, "metadata_ok": False,
        "hidden_text_ok": False,
    }
    pdf_path = Path(pdf_path)
    try:
        reader = PdfReader(str(pdf_path))
        n_pages = len(reader.pages)
    except Exception as exc:  # unreadable / not a PDF
        failures.append(f"not a readable PDF: {type(exc).__name__}: {exc}")
        return report
    report["pages"] = n_pages
    person = name or norm(real_master.get("name")).title()

    # --- page count / fill / hidden text (one layout pass) -----------------
    want_pages = 2 if kind == "resume" else 1
    if n_pages != want_pages:
        failures.append(f"{n_pages} pages (need exactly {want_pages})")

    hidden: list[str] = []
    extents: list[float] = []
    try:
        for page, cs in _layout_pages(pdf_path):
            if cs:
                extents.append(max(c.y1 for c in cs) - min(c.y0 for c in cs))
            else:
                extents.append(0.0)
            px0, py0, px1, py1 = page.bbox
            for c in cs:
                if not c.get_text().strip():
                    continue
                if c.size < 6:
                    hidden.append(f"tiny text ({c.size:.1f}pt) {c.get_text()!r}")
                if _is_whiteish(getattr(c.graphicstate, "ncolor", None)):
                    hidden.append(f"white text {c.get_text()!r}")
                if c.x1 < px0 - 1 or c.x0 > px1 + 1 or c.y1 < py0 - 1 or c.y0 > py1 + 1:
                    hidden.append(f"text outside the page {c.get_text()!r}")
                if len(hidden) >= 5:
                    break
    except Exception as exc:
        failures.append(f"layout analysis failed: {type(exc).__name__}: {exc}")

    # invisible render mode / active content, straight from the raw page streams
    for i, page in enumerate(reader.pages, 1):
        try:
            data = page.get_contents()
            raw = data.get_data().decode("latin-1") if data is not None else ""
        except Exception:
            raw = ""
        if re.search(r"(?<![\w.])3\s+Tr\b", raw):
            hidden.append(f"invisible text render mode on page {i}")
    root = reader.trailer["/Root"]
    for bad in ("/OpenAction", "/AA", "/JavaScript", "/EmbeddedFiles", "/Names"):
        if bad in root:
            val = root[bad].get_object() if hasattr(root[bad], "get_object") else root[bad]
            if bad != "/Names" or (hasattr(val, "keys")
                                   and ({"/JavaScript", "/EmbeddedFiles"} & set(val.keys()))):
                hidden.append(f"active or embedded content in the document ({bad})")
    report["hidden_text_ok"] = not hidden
    failures.extend(f"hidden text: {h}" for h in dict.fromkeys(hidden))

    if kind == "resume" and len(extents) >= 2 and extents[0] > 0:
        fill = extents[1] / extents[0]
        report["page2_fill"] = round(fill, 3)
        if fill < 0.85:
            more = max(2, round((0.92 - fill) * 60))
            failures.append(
                f"page 2 is only {fill:.0%} as tall as page 1 (need >= 85%): add about "
                f"{more} more lines of real content (one more entry or 2-3 more bullets) "
                f"so page 2 fills to within an inch of the bottom")
    elif kind == "resume" and n_pages == 2:
        failures.append("could not measure page fill")

    # --- text-level checks --------------------------------------------------
    try:
        text = _pdf_text(pdf_path)
        pypdf_text = "\n".join((p.extract_text() or "") for p in reader.pages)
    except Exception as exc:
        failures.append(f"text extraction failed: {type(exc).__name__}: {exc}")
        text, pypdf_text = "", ""
    if not norm(text) or not norm(pypdf_text):
        failures.append("no extractable text layer (scanned/image PDF?)")

    if re.search(rf"[{_DASHES}]", text) or re.search(rf"[{_DASHES}]", pypdf_text):
        failures.append("contains en/em dashes")

    parse_fail: list[str] = []
    flat = norm(text)
    lines = _lines(text)
    if kind == "resume":
        if norm(real_master.get("name")).casefold() not in flat.casefold():
            parse_fail.append("name did not survive extraction")
        email = norm(real_master.get("email"))
        if email and email.casefold() not in flat.casefold():
            parse_fail.append("email did not survive extraction")
        phone = norm(real_master.get("phone"))
        if phone and re.sub(r"\D", "", phone) not in re.sub(r"[^\d]", "", flat):
            parse_fail.append("phone did not survive extraction")
        stripped = [re.sub(r"^[•●▪◦*\-\s]+", "", ln) for ln in lines]
        flat_dashfree = _dash_free(flat)

        # entries: heading starts its own line; its dates are present near it.
        for e in real_master.get("entries") or []:
            head = norm(_dash_free(e.get("heading")))
            key = head[:60].casefold()
            if len(key) < 8:
                continue
            at_start = any(s.casefold().startswith(key) for s in stripped)
            anywhere = key in flat_dashfree.casefold()
            if anywhere and not at_start:
                parse_fail.append(f"entry heading merged into another line: {head[:50]!r}")
                continue
            if at_start:
                # The date is right-aligned, so extractors differ on whether it
                # trails the heading line (pypdf) or the block (pdfminer). It must
                # be next to the heading in at least one of the two readings.
                def _near(hay: str) -> bool:
                    pos = hay.casefold().find(key)
                    if pos < 0:
                        return False
                    window = hay[pos:pos + len(head) + 160]
                    return all(norm(t) in window for t in date_toks)

                date_toks = re.findall(r"(?:[A-Z][a-z]{2,8}\s+)?\d{4}|Present",
                                       e.get("date") or "")
                if date_toks and not (_near(flat_dashfree)
                                      or _near(norm(_dash_free(pypdf_text)))):
                    parse_fail.append(f"date {e.get('date')!r} not next to entry {head[:40]!r}")

        # bullets: each real bullet that appears must begin its own line.
        pool: list[str] = []
        for e in real_master.get("entries") or []:
            pool += [norm(b) for b in e.get("bullets") or []]
        for bl in (real_master.get("bullets") or {}).values():
            pool += [norm(b) for b in bl]
        if derived:
            for e in derived.get("entries") or []:
                pool += [norm(b) for b in e.get("bullets") or []]
        low_stripped = [s.casefold() for s in stripped]
        for b in dict.fromkeys(pool):
            key = _dash_free(b)[:38].casefold()
            if len(key) < 20 or key not in flat_dashfree.casefold():
                continue
            if not any(s.startswith(key) for s in low_stripped):
                parse_fail.append(f"bullet merged into another line: {b[:50]!r}")
        # reading order: the section headings must come in a sane order
        order = [h for h in ("EDUCATION", "PUBLICATIONS", "SKILLS") if h in text]
        if "SKILLS" in order and "EDUCATION" in order \
                and text.find("SKILLS") < text.find("EDUCATION"):
            parse_fail.append("section order broken in extraction (SKILLS before EDUCATION)")
    else:
        flat_dashfree = _dash_free(flat)  # used by the keyword check below
        if norm(real_master.get("name")).casefold() not in flat.casefold():
            parse_fail.append("name did not survive extraction")
    report["parse_ok"] = not parse_fail and bool(norm(text))
    failures.extend(f"parse: {p}" for p in dict.fromkeys(parse_fail))

    # --- metadata -----------------------------------------------------------
    meta_fail = _metadata_failures(reader, person, kind)
    report["metadata_ok"] = not meta_fail
    failures.extend(f"metadata: {m}" for m in meta_fail)

    # --- keywords -----------------------------------------------------------
    universe = _real_keyword_universe(real_master)
    pdf_hay = flat_dashfree.casefold()
    seen: set[str] = set()
    for kw in job_keywords or []:
        k = norm(kw)
        if not k or k.casefold() in seen:
            continue
        seen.add(k.casefold())
        if not _kw_in(k, universe):
            report["keywords_unsupported"].append(k)
        elif _kw_in(k, pdf_hay):
            report["keywords_present"].append(k)
        else:
            report["keywords_missing_supported"].append(k)

    report["ok"] = not failures
    return report


def _metadata_failures(reader, person: str, kind: str) -> list[str]:
    fails: list[str] = []
    meta = reader.metadata or {}
    for key in ("/Creator", "/Producer", "/Keywords", "/Subject"):
        val = meta.get(key)
        if val is not None and str(val).strip():
            fails.append(f"{key[1:]} must be empty (is {str(val)[:40]!r})")
    want_title = f"{person} Resume" if kind == "resume" else f"{person} Cover Letter"
    if str(meta.get("/Title") or "") != want_title:
        fails.append(f"Title must be exactly {want_title!r} (is {str(meta.get('/Title') or '')!r})")
    if str(meta.get("/Author") or "") != person:
        fails.append(f"Author must be exactly {person!r} (is {str(meta.get('/Author') or '')!r})")
    try:
        xmp = reader.trailer["/Root"].get("/Metadata")
        if xmp is not None:
            data = xmp.get_object().get_data().decode("utf-8", "replace")
            if _TOOL_NAMES.search(data):
                fails.append("XMP metadata stream names a tool")
    except Exception:
        pass
    return fails


def scrub_metadata(pdf_path: str | Path, title: str, author: str) -> None:
    """Rewrite the PDF's metadata in place: Title/Author only, no Creator,
    Producer, Keywords or Subject, and no XMP stream naming the render tool."""
    from pypdf import PdfReader, PdfWriter
    from pypdf.generic import NameObject

    pdf_path = Path(pdf_path)
    reader = PdfReader(str(pdf_path))
    writer = PdfWriter(clone_from=reader)
    info = writer._info.get_object() if getattr(writer, "_info", None) is not None else None
    if info is not None:
        for key in list(info.keys()):
            del info[key]
    writer.add_metadata({"/Title": title, "/Author": author})
    info = writer._info.get_object()
    for key in ("/Creator", "/Producer", "/Keywords", "/Subject"):
        if key in info:
            del info[key]
    root = writer._root_object
    if NameObject("/Metadata") in root:
        del root[NameObject("/Metadata")]

    fd, tmp = tempfile.mkstemp(suffix=".pdf", dir=str(pdf_path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            writer.write(fh)
        mode = pdf_path.stat().st_mode & 0o777
        os.chmod(tmp, mode)
        os.replace(tmp, pdf_path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
