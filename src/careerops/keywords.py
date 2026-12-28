"""Keyword extraction from a job description (role/skill term mining).

Goal: pull the 15 to 20 most salient role and skill terms out of a JD so the
tailoring layer can truthfully surface the candidate's matching real skills and
so the answer/cover-letter layer can mirror the posting's language.

Design
------
Deterministic first. The core extractor is pure: a curated ML/research skill
lexicon (multi-word aware, canonically cased) plus a frequency signal over the
remaining vocabulary. No network, no randomness, stable output for stable input.

LLM-assisted optional. ``extract_keywords(..., use_llm=True)`` will ask Ollama
for extra terms and merge them in, but it degrades gracefully to the pure result
if Ollama is down or returns junk. The apply/tailor flows call the pure path.

Truthfulness note: this module only reads the JD. It never invents candidate
facts. Downstream code decides which extracted terms are truthful to surface.
"""

from __future__ import annotations

import re
from collections import Counter

# --------------------------------------------------------------------------
# Curated ML / research skill lexicon.
#
# Each entry is the canonical display form. Matching is case-insensitive on
# word boundaries, so "Machine Learning", "machine learning" and "MACHINE
# LEARNING" in the JD all resolve to the canonical "Machine Learning". Multi
# word phrases are inherently more salient than lone tokens and are weighted
# up accordingly during ranking.
# --------------------------------------------------------------------------
LEXICON: tuple[str, ...] = (
    # Core ML / DL
    "Machine Learning", "Deep Learning", "Reinforcement Learning",
    "Supervised Learning", "Unsupervised Learning", "Self-Supervised Learning",
    "Transfer Learning", "Representation Learning", "Neural Networks",
    "Transformers", "Attention", "Convolutional Neural Networks",
    "Recurrent Neural Networks", "Graph Neural Networks", "Diffusion Models",
    "Generative AI", "Foundation Models", "Large Language Models", "LLM", "LLMs",
    "Multimodal",
    # NLP / vision / speech
    "Natural Language Processing", "NLP", "Computer Vision", "Speech Recognition",
    "Information Retrieval", "Recommendation Systems", "Ranking",
    # Techniques
    "Fine-Tuning", "Pretraining", "RLHF", "Prompt Engineering",
    "Retrieval-Augmented Generation", "RAG", "Embeddings", "Vector Databases",
    "Quantization", "Distillation", "Feature Engineering", "Hyperparameter Tuning",
    "Data Augmentation", "Semi-Supervised Learning", "Active Learning",
    # Evaluation / research quality
    "Empirical Evaluation", "Model Evaluation", "Benchmarks", "Benchmarking",
    "Ablation", "Ablations", "Reproducibility", "Experiment Design",
    "Statistical Analysis", "Hypothesis Testing", "A/B Testing", "Metrics",
    "Evaluation", "Experimentation",
    # Safety / trust
    "Robustness", "Alignment", "Interpretability", "Explainability", "Fairness",
    "Bias", "Red Teaming", "Adversarial Robustness", "Out-of-Distribution",
    "Uncertainty Quantification", "Calibration", "Failure Modes", "Safety",
    "Trustworthy AI", "Responsible AI",
    # Research vocabulary
    "Research", "Publications", "First-Author", "Peer-Reviewed",
    "NeurIPS", "ICML", "ICLR", "ACL", "EMNLP", "CVPR", "AAAI", "KDD",
    # ML systems / MLOps
    "Distributed Training", "Model Deployment", "Inference", "Serving", "MLOps",
    "Data Pipelines", "ETL", "Feature Store", "Model Monitoring", "Scalability",
    "Latency", "Throughput", "GPU", "CUDA", "TPU",
    # Frameworks / libraries
    "PyTorch", "TensorFlow", "JAX", "Scikit-Learn", "Hugging Face",
    "Transformers Library", "Pandas", "NumPy", "SciPy", "Ray", "Spark",
    "Kubernetes", "Docker", "Airflow", "MLflow", "Weights & Biases",
    # Languages
    "Python", "C++", "SQL", "Java", "Scala", "R", "Rust", "Go", "JavaScript",
    "TypeScript",
    # Cloud
    "AWS", "GCP", "Azure", "SageMaker", "Vertex AI",
    # Math / stats
    "Linear Algebra", "Probability", "Statistics", "Optimization",
    "Bayesian Inference", "Causal Inference", "Time Series",
    # Collaboration signals
    "Cross-Functional", "Stakeholders", "Mentorship", "Technical Leadership",
)

# Precompiled matchers, longest phrase first so multi-word terms win over the
# single tokens they contain.
_LEXICON_SORTED: tuple[str, ...] = tuple(
    sorted(LEXICON, key=lambda s: len(s.split()), reverse=True)
)


def _boundary_pattern(term: str) -> re.Pattern[str]:
    # Escape, then let any internal whitespace match runs of whitespace (JDs are
    # frequently line-wrapped mid-phrase, e.g. "large language\n  models").
    esc = re.escape(term)
    esc = re.sub(r"\\?\s+", r"\\s+", esc)
    return re.compile(rf"(?<![\w&+#]){esc}(?![\w&+#])", re.IGNORECASE)


_LEXICON_RES: list[tuple[str, re.Pattern[str]]] = [
    (term, _boundary_pattern(term)) for term in _LEXICON_SORTED
]

# Generic word miner for the frequency signal.
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z+#.]{2,}")
_STOP = set(
    """the and for with you your our are that this from will have has had they
them their about into over under more most such can may per each role team work
working experience years year strong ability able across using use used help
build building make making including include includes new key who what when
where which while would could should within without also plus etc job jobs
candidate candidates position positions requirements responsibilities preferred
required qualifications must nice looking seeking join company companies world
people day days week weeks time apply application applicants please email hiring
opportunity opportunities benefits location remote hybrid onsite full part
degree phd master masters bachelor bachelors field related equivalent plus
years good great excellent ideal ideally well like well being like well etc
""".split()
)


def _frequency_terms(text: str, taken: set[str]) -> list[tuple[str, int]]:
    """Rank remaining single-word vocabulary by frequency (JD-salient nouns)."""
    counts: Counter[str] = Counter()
    for w in _WORD_RE.findall(text or ""):
        lw = w.lower().strip(".")
        if len(lw) < 4 or lw in _STOP or lw in taken:
            continue
        counts[lw] += 1
    # Sort by count desc, then alphabetically for stable output.
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return ranked


def _lexicon_hits(text: str) -> list[tuple[str, int]]:
    """Canonical lexicon terms present in the text, with occurrence counts."""
    hits: list[tuple[str, int]] = []
    seen_lower: set[str] = set()
    for term, pat in _LEXICON_RES:
        n = len(pat.findall(text or ""))
        if n and term.lower() not in seen_lower:
            hits.append((term, n))
            seen_lower.add(term.lower())
    return hits


def _dedupe_preserve(terms: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for t in terms:
        key = t.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(t)
    return out


def extract_keywords(job_description: str, n: int = 20, *,
                     title: str = "", use_llm: bool = False) -> list[str]:
    """Extract the ``n`` most salient role/skill keywords from a JD.

    Deterministic by default. Curated lexicon hits (canonically cased, multi
    word aware) rank first, weighted by phrase length and by extra emphasis when
    the term also appears in the job ``title``. Frequency terms fill the tail.

    ``use_llm=True`` merges Ollama-suggested terms in, degrading gracefully to
    the pure result if the model is unavailable or returns nothing usable.
    """
    text = f"{title}\n{title}\n{job_description or ''}"  # title double-weighted
    title_l = (title or "").lower()

    # 1. Lexicon hits, scored: base count + phrase-length bonus + title bonus.
    scored: list[tuple[float, str]] = []
    taken_lower: set[str] = set()
    for term, cnt in _lexicon_hits(text):
        words = len(term.split())
        score = cnt + (words - 1) * 2.0
        if term.lower() in title_l:
            score += 3.0
        scored.append((score, term))
        # Reserve the term's own tokens so the frequency pass does not repeat.
        for tok in re.split(r"[^\w]+", term.lower()):
            if tok:
                taken_lower.add(tok)
        taken_lower.add(term.lower())
    scored.sort(key=lambda x: (-x[0], x[1]))
    ordered = [t for _, t in scored]

    # 2. Frequency tail for anything salient the lexicon missed.
    if len(ordered) < n:
        for word, cnt in _frequency_terms(job_description, taken_lower):
            if cnt < 2 and len(ordered) >= max(8, n // 2):
                break
            ordered.append(word)
            taken_lower.add(word)
            if len(ordered) >= n * 2:
                break

    ordered = _dedupe_preserve(ordered)

    # 3. Optional LLM augmentation (never blocks, never fabricates candidate
    #    facts; it only proposes additional JD terms).
    if use_llm:
        extra = _llm_keywords(job_description, title)
        if extra:
            ordered = _dedupe_preserve(ordered + extra)

    return ordered[:n]


def _llm_keywords(job_description: str, title: str) -> list[str]:
    """Best-effort LLM keyword suggestions. Returns [] on any failure."""
    try:
        from . import llm
    except Exception:
        return []
    if not llm.is_available():
        return []
    prompt = (
        "Extract the 20 most important skills and role keywords from this job "
        "posting. Return a comma separated list of short terms only, no numbering, "
        "no sentences.\n\n"
        f"TITLE: {title}\n\nPOSTING:\n{(job_description or '')[:20000]}\n\nKEYWORDS:"
    )
    res = llm.generate(prompt, temperature=0.1, timeout=30.0)
    if not res.ok or not res.text:
        return []
    raw = re.split(r"[,\n;]+", res.text)
    out: list[str] = []
    for chunk in raw:
        term = chunk.strip().strip("-*0123456789. ").strip()
        # Reject sentence-like or empty chunks.
        if 2 <= len(term) <= 40 and 1 <= len(term.split()) <= 4:
            out.append(term)
    return out[:25]
