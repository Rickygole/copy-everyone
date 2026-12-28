"""Tests for JD keyword extraction (deterministic, ML/research aware)."""

from careerops import keywords

SAMPLE_JD = """
We are hiring a Machine Learning Research Scientist to advance large language
models. You will design benchmarks, run ablations, and drive rigorous model
evaluation of robustness and alignment. Strong PyTorch and Python skills are
required. Experience with RLHF, retrieval-augmented generation (RAG), and
distributed training is preferred. Publications at NeurIPS or ICML are a plus.
You will collaborate cross-functionally to build trustworthy AI systems.
"""


def test_returns_salient_ml_terms():
    kws = keywords.extract_keywords(SAMPLE_JD, n=20,
                                    title="Machine Learning Research Scientist")
    low = {k.lower() for k in kws}
    # A spread of genuinely salient terms from the posting must appear.
    for expected in ("machine learning", "pytorch", "python", "robustness",
                     "alignment", "benchmarks", "rlhf", "rag"):
        assert expected in low, f"missing salient term: {expected}"


def test_respects_count_bound():
    for n in (5, 15, 20):
        kws = keywords.extract_keywords(SAMPLE_JD, n=n, title="")
        assert len(kws) <= n


def test_default_yields_fifteen_to_twenty():
    kws = keywords.extract_keywords(SAMPLE_JD, title="ML Research Scientist")
    assert 15 <= len(kws) <= 20


def test_stable_deterministic_output():
    a = keywords.extract_keywords(SAMPLE_JD, n=20, title="ML Research Scientist")
    b = keywords.extract_keywords(SAMPLE_JD, n=20, title="ML Research Scientist")
    assert a == b


def test_canonical_casing_for_multiword_terms():
    # Lowercased JD must still yield the canonical display form.
    kws = keywords.extract_keywords(SAMPLE_JD.lower(), n=20, title="")
    assert "Machine Learning" in kws
    assert "Large Language Models" in kws
    # No duplicate terms (case-insensitively).
    lowered = [k.lower() for k in kws]
    assert len(lowered) == len(set(lowered))


def test_title_terms_prioritized():
    kws = keywords.extract_keywords(SAMPLE_JD, n=8,
                                    title="Machine Learning Research Scientist")
    # Title-matching lexicon terms should surface in the top slots.
    assert "Machine Learning" in kws


def test_empty_input_is_safe():
    assert keywords.extract_keywords("", n=20) == []
    assert keywords.extract_keywords(None, n=20) == []  # type: ignore[arg-type]


def test_llm_disabled_still_returns_deterministic(monkeypatch):
    # With Ollama "down", use_llm=True must fall back to the pure result.
    monkeypatch.setattr("careerops.llm.is_available", lambda *a, **k: False)
    pure = keywords.extract_keywords(SAMPLE_JD, n=20, title="ML Research Scientist")
    with_llm = keywords.extract_keywords(SAMPLE_JD, n=20,
                                         title="ML Research Scientist", use_llm=True)
    assert with_llm == pure
    assert len(with_llm) > 0
