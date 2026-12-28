"""Deterministic text post-processing: strip en/em dashes and reduce AI tells.

This runs on ALL generated text (resume bullets, summaries, cover letters,
screener answers) regardless of whether the LLM or the fallback produced it.
Pure functions only, so they are unit-tested directly.

Rules
-----
1. Remove em dashes (U+2014) and en dashes (U+2013), replacing with a comma,
   period, or plain hyphen depending on context, so the output reads naturally
   and contains none of the dash characters graders flag.
2. Also normalize the ASCII " - " spaced-hyphen dash usage into commas.
3. Reduce common LLM "tells": stock transition phrases and hype adjectives.
4. Normalize smart quotes and collapse whitespace.
"""

from __future__ import annotations

import re

EM_DASH = "—"
EN_DASH = "–"
MINUS = "−"

# Phrases that read as AI boilerplate -> softened/removed.
_TELL_PHRASES = [
    (r"\bIn today's (?:fast-paced|ever-changing|rapidly evolving)[^.,]*[.,]\s*", ""),
    (r"\bIt is important to note that\s*", ""),
    (r"\bIt's worth noting that\s*", ""),
    (r"\bAs an? (?:AI|language model)[^.]*\.\s*", ""),
    (r"\bI am excited to\b", "I would like to"),
    (r"\bI'm thrilled to\b", "I would like to"),
    (r"\bLeveraging\b", "Using"),
    (r"\bleverage\b", "use"),
    (r"\bLeverage\b", "Use"),
    (r"\bdelve into\b", "examine"),
    (r"\bDelve into\b", "Examine"),
    (r"\bseamless(?:ly)?\b", "reliable"),
    (r"\bcutting-edge\b", "modern"),
    (r"\bstate-of-the-art\b", "strong"),
    (r"\brobustly\b", "reliably"),
    (r"\ba testament to\b", "evidence of"),
    (r"\bplethora of\b", "many"),
    (r"\bmyriad of\b", "many"),
    (r"\btapestry of\b", "range of"),
]


def strip_dashes(text: str) -> str:
    """Replace em/en dashes (and spaced ASCII dashes) with natural punctuation.

    - "word — word"  -> "word, word"
    - "word—word"    -> "word, word"
    - "2020 – 2024"  -> "2020 to 2024"  (numeric ranges read better as 'to')
    - stray leading/trailing dashes are dropped.
    """
    if not text:
        return text
    t = text.replace(MINUS, "-")

    # Date ranges with a month/year on either side: "Jan 2025 – Dec 2026",
    # "May 2025 – Present" -> "to".
    _date_tok = (r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s*\d{0,4}"
                 r"|\d{4}|Present|Current|Now")
    t = re.sub(rf"({_date_tok})\s*[{EM_DASH}{EN_DASH}]\s*({_date_tok})",
               r"\1 to \2", t, flags=re.IGNORECASE)

    # Plain numeric ranges: 2020–2024, 12%–2% -> "to".
    t = re.sub(rf"(\d)\s*[{EM_DASH}{EN_DASH}]\s*(\d)", r"\1 to \2", t)

    # Spaced dash between words -> comma.
    t = re.sub(rf"\s*[{EM_DASH}{EN_DASH}]\s*", ", ", t)

    # Collapse an accidental double comma or ", ." produced above.
    t = re.sub(r",\s*,", ",", t)
    t = re.sub(r",\s*\.", ".", t)
    t = re.sub(r"\s+,", ",", t)

    # Spaced ASCII hyphen used as a dash (" - ") -> comma, but keep hyphenated
    # compound words (fine-tuning) and numeric ranges untouched.
    t = re.sub(r"(?<=\w)\s+-\s+(?=\w)", ", ", t)

    return t


def reduce_ai_tells(text: str) -> str:
    if not text:
        return text
    t = text
    for pat, repl in _TELL_PHRASES:
        t = re.sub(pat, repl, t)
    return t


def normalize_quotes(text: str) -> str:
    if not text:
        return text
    return (text.replace("‘", "'").replace("’", "'")
            .replace("“", '"').replace("”", '"')
            .replace("…", "..."))


def collapse_ws(text: str) -> str:
    if not text:
        return text
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean(text: str) -> str:
    """Full deterministic clean applied to every generated string."""
    t = normalize_quotes(text)
    t = reduce_ai_tells(t)
    t = strip_dashes(t)
    t = collapse_ws(t)
    return t


def has_fancy_dash(text: str) -> bool:
    """True if any en/em/minus dash remains (used by tests/QA)."""
    return any(c in (text or "") for c in (EM_DASH, EN_DASH, MINUS))
