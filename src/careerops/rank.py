"""Free local ranking of ``found`` jobs: which one to send to the Claude fit score next.

The Claude fit call is the expensive step and its bar is high (fit >= 85, or 90
when the posting asks for more than 3 years, nothing unmet, 80% fully met, top
10% of the pool). So the job picked next should be the one most likely to clear
that bar. ``rank_score`` estimates it from free signals only (no Claude, no
network): the cached embedding similarity plus rules that mirror what the fit
scorer actually rejects on.

* title family -- LLM / eval / agent / applied-research titles score up, titles
  that name a stack the CV lacks (robotics, perception, GPU, recsys...) down.
* posting text -- distinct CV-strength terms (evaluation, benchmarks, LLM agents,
  RAG, clinical...) and master-CV skills it mentions, minus distinct core
  requirements the CV has no evidence for (distributed pre-training, CUDA,
  Spark/Databricks, robotics, wet lab...).
* gates the fit decision applies -- years asked > 3 (bar rises to 90), PhD
  required, senior / tech-lead scope.
* a title-only posting (no description) cannot be confirmed by the scorer and
  has never cleared 68, so it is ranked low.

The score is only an ordering. It never drops a job: the existing rules
(prefilter, per-company limit, small companies first, big-per-day cap, stale
postings) all still apply on top of it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

# ---------------------------------------------------------------------------
# term lists (lower-case regex fragments, matched on word boundaries)
# ---------------------------------------------------------------------------
# Titles that are the applicant's core targets (master CV: LLM evaluation research,
# agents, clinical/health AI, benchmarks).
_TITLE_UP = {
    r"eval(uation)?s?": 8, r"benchmark\w*": 8, r"safety": 5, r"alignment": 3,
    r"llm": 6, r"language model\w*": 5, r"nlp": 5, r"agents?|agentic": 6,
    r"applied (ai|research)": 6, r"generative ai|gen ?ai": 4,
    r"research engineer": 5, r"ai engineer": 4, r"founding": 3,
    r"associate|junior|early[- ]career|new grad|entry": 6,
    r"health\w*|clinical|medical": 5, r"data quality|validation": 4,
}
# Titles that name a domain or stack the CV has no evidence for.
_TITLE_DOWN = {
    r"robot\w*|perception|autonomous|self[- ]driving|lidar|3d": 14,
    r"gpu|cuda|hardware|silicon|compiler|kernel|fpga|asic": 16,
    r"infra(structure)?|platform|systems|mlops|devops": 10,
    r"pre-?training|distributed": 12,
    r"recommend\w*|recsys|ranking|ads|advertising|search|personali[sz]ation": 9,
    r"speech|audio|voice|music": 7, r"vision|image|video|multimodal": 6,
    r"fraud|risk|credit|quant\w*|trading": 8,
    r"mass spec\w*|chemist\w*|biolog\w*|immuno\w*|oncolog\w*|wet lab": 10,
    r"analytics|business intelligence|bi\b": 7,
    r"lead|manager|head of|director|principal|staff": 12,
    r"iii|iv|v\b|[3-9]\b": 8,   # level 3+ ("Engineer III", "Scientist 4")
}
# Description terms the CV backs with real entries (counted once each).
_DESC_UP = [
    r"evaluat\w+", r"evals?", r"benchmark\w*", r"llms?", r"large language models?",
    r"agents?|agentic", r"rag|retrieval[- ]augmented", r"prompt\w*", r"red[- ]team\w*",
    r"ai safety|model safety|safety evaluation", r"nlp|natural language",
    r"clinical|healthcare|health care|patient\w*", r"fairness|bias", r"audit\w*",
    r"calibrat\w+", r"experiment(al)? design|ablation\w*", r"statistic\w*",
    r"pytorch", r"hugging ?face|transformers", r"mcp|model context protocol",
    r"tool use|function calling", r"fine-?tun\w+|lora|dpo", r"embeddings?",
    r"publications?|published|papers?", r"data quality|annotation|labeling",
]
# Core requirements the CV has no evidence for (each distinct hit counts).
_DESC_DOWN = [
    r"robot\w*", r"manipulation", r"perception", r"lidar|point clouds?|slam|ros2?\b",
    r"autonomous (driving|vehicles?)|self-driving", r"cuda", r"triton",
    r"gpu kernels?|kernel development", r"rtl|verilog|fpga|asic",
    r"multi-node|distributed training|fsdp|deepspeed|megatron|nccl",
    r"pre-?training (at scale|large)|large-scale pre-?training", r"jax|tpus?",
    r"kubernetes|k8s", r"spark|pyspark|databricks|snowflake|dbt|airflow|kafka|hadoop",
    r"scala|java\b|golang|rust\b|c#|\.net", r"recommendation systems?|recommender",
    r"ads? ranking|ad tech|advertising", r"fraud|kyc|kyb|anti-money", r"trading|quantitative finance",
    r"mass spectrometry|proteomics|wet[- ]lab|immunolog\w*|oncolog\w*|pathology",
    r"diffusion models?", r"computer vision|image segmentation|object detection",
    r"speech synthesis|tts|text-to-speech", r"ios|android|swift|kotlin",
    r"(mandarin|chinese|japanese|korean) (proficiency|fluency|speaking)",
    r"inference (optimization|serving) at scale|vllm|sglang|tensorrt",
    r"quantization (algorithms?|aware)|fixed-point",
]
# "5+ years of experience", "4-12 years building", "at least 10 years of
# professional experience", "5+ years in ML". The lower end of a range counts;
# "new grad through 5-6 years" is an open range and is ignored.
_YEARS = re.compile(
    r"(?<![\d.])(\d{1,2})\s*(?:\+|plus)?\s*(?:(?:-|–|to)\s*\d{1,2}\s*\+?\s*)?years?(?:'|’)?\s+"
    r"(?=(?:of\s+)?(?:[a-z/&,\-]+\s+){0,5}?experience|in\s|of\s|building|working|developing|"
    r"designing|doing|hands-on|professional|industry|relevant|post)", re.I)
_YEARS_OPEN = re.compile(r"(new grad|entry[- ]level|0)\s*(through|to|-|–)\s*~?\s*$", re.I)
_PHD_REQ = re.compile(
    r"ph\.?\s?d\.?\s*(?:degree\s*)?(?:is\s+)?(?:required|is a must|needed)|"
    r"(?:requires?|must have)\s+(?:a\s+)?ph\.?\s?d|"
    r"ph\.?\s?d\.?\s+in\s+[a-z ,]{3,60}(?:required|\(required\))", re.I)
_PHD_OK = re.compile(r"ph\.?\s?d\.?[^.]{0,80}\bor\b[^.]{0,40}(master|m\.s|equivalent|experience)|"
                     r"(master|m\.s\.?)[^.]{0,40}\bor\b[^.]{0,20}ph\.?\s?d", re.I)
_SENIOR_SCOPE = re.compile(
    r"tech(nical)? lead|lead(ing)? a team|manag(e|ing) (a )?team|people manage\w*|"
    r"mentor(ing)? (junior|other) engineers|staff[- ]level|senior[- ]level", re.I)
_SHORT_DESC = 300


def _rx(frag: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![a-z0-9])(?:{frag})(?![a-z0-9])", re.I)


_TITLE_UP_RX = [(_rx(k), w) for k, w in _TITLE_UP.items()]
_TITLE_DOWN_RX = [(_rx(k), w) for k, w in _TITLE_DOWN.items()]


def _group_rx(frags: list[str]) -> re.Pattern[str]:
    """One pass over the text for a whole list: each fragment is a named group,
    so the distinct fragments matched are the distinct ``lastgroup`` names."""
    alts = "|".join(f"(?P<g{i}>{re.sub(r'[(](?![?])', '(?:', f)})" for i, f in enumerate(frags))
    return re.compile(rf"(?<![a-z0-9])(?:{alts})(?![a-z0-9])")


def _distinct(rx: re.Pattern[str], low: str) -> int:
    return len({m.lastgroup for m in rx.finditer(low)})


_DESC_UP_RX = _group_rx(_DESC_UP)
_DESC_DOWN_RX = _group_rx(_DESC_DOWN)


def master_terms(master: dict[str, Any] | None) -> list[str]:
    """Short skill names from the master CV skills block (e.g. 'pytorch', 'fastapi')."""
    out: set[str] = set()
    for items in ((master or {}).get("skills") or {}).values():
        for s in items or []:
            for part in re.split(r"[,;()]", str(s)):
                part = part.strip().lower()
                if 2 <= len(part) <= 30 and len(part.split()) <= 3 and not part[0].isdigit():
                    out.add(part)
    return sorted(out)


def load_terms() -> list[str]:
    """Master-CV skill terms, or [] when the master CV can't be read."""
    from . import fit
    try:
        return master_terms(fit.load_master())
    except (OSError, ValueError):
        return []


@lru_cache(maxsize=8)
def _terms_rx(terms: tuple[str, ...]) -> re.Pattern[str] | None:
    if not terms:
        return None
    alt = "|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True))
    return re.compile(rf"(?<![a-z0-9])(?:{alt})(?![a-z0-9])")


@dataclass
class Rank:
    score: float
    parts: dict[str, float] = field(default_factory=dict)


def years_asked(text: str) -> int | None:
    """Largest 'N+ years ... experience' minimum in the posting (None if none)."""
    t = text or ""
    vals = [int(m.group(1)) for m in _YEARS.finditer(t)
            if not _YEARS_OPEN.search(t[max(0, m.start() - 30):m.start()])]
    vals = [v for v in vals if 1 <= v <= 20]
    return max(vals) if vals else None


def phd_required(text: str) -> bool:
    t = text or ""
    return bool(_PHD_REQ.search(t)) and not _PHD_OK.search(t)


def _get(job: Any, key: str) -> Any:
    try:
        return job[key]
    except (KeyError, IndexError, TypeError):
        return None


def rank_score(job: Any, terms: list[str] | None = None,
               similarity: float | None = None, use_similarity: bool = True) -> Rank:
    """Higher = more likely to clear the Claude fit bar. Pure; no I/O."""
    title = str(_get(job, "title") or "")
    desc = str(_get(job, "description") or "")
    p: dict[str, float] = {}
    p["title_up"] = min(14.0, float(sum(w for rx, w in _TITLE_UP_RX if rx.search(title))))
    p["title_down"] = -min(24.0, float(sum(w for rx, w in _TITLE_DOWN_RX if rx.search(title))))
    if len(desc) < _SHORT_DESC:
        # Title-only posting: the scorer can't confirm requirements (max 68 so far).
        p["short_posting"] = -18.0
    else:
        low = desc.lower()
        up = _distinct(_DESC_UP_RX, low)
        down = _distinct(_DESC_DOWN_RX, low)
        trx = _terms_rx(tuple(terms or ()))
        cv_hits = len({m.group(0) for m in trx.finditer(low)}) if trx else 0
        p["cv_strengths"] = 1.2 * min(up, 14)
        p["cv_skills"] = 0.5 * min(cv_hits, 12)
        p["unmet_stack"] = -3.5 * min(down, 6)
        y = years_asked(desc)
        if y is not None and y > 3:
            p["years"] = -(6.0 + 2.0 * min(y - 4, 4))   # bar rises to 90 above 3 years
        if phd_required(desc):
            p["phd"] = -10.0
        if _SENIOR_SCOPE.search(desc):
            p["senior_scope"] = -5.0
    if use_similarity:
        s = similarity if similarity is not None else _get(job, "prefilter_score")
        if s is not None:
            p["similarity"] = 100.0 * (float(s) - 0.65)
    return Rank(round(sum(p.values()), 2), {k: round(v, 2) for k, v in p.items()})


def scored(rows: list[Any], master: dict[str, Any] | None = None,
           scores: dict[int, float] | None = None) -> list[tuple[Any, Rank]]:
    """(row, Rank) pairs best-first by ``rank_score`` (stable; ties keep the incoming order)."""
    terms = master_terms(master) if master is not None else load_terms()
    scores = scores or {}
    pairs = [(r, rank_score(r, terms, scores.get(_get(r, "job_id")))) for r in rows]
    return sorted(pairs, key=lambda p: -p[1].score)


def order(rows: list[Any], master: dict[str, Any] | None = None,
          scores: dict[int, float] | None = None) -> list[Any]:
    """Rows best-first by ``rank_score`` (stable; ties keep the incoming order)."""
    return [r for r, _ in scored(rows, master, scores)]
