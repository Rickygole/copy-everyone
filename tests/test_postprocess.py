"""Tests for deterministic text post-processing (dash-stripping, AI-tells)."""

from careerops import postprocess as pp


def test_em_dash_becomes_comma():
    assert pp.strip_dashes("safety — constrained work") == "safety, constrained work"
    assert not pp.has_fancy_dash(pp.strip_dashes("a — b — c"))


def test_en_dash_removed():
    out = pp.strip_dashes("policy success 94% and other – notes")
    assert "–" not in out and "—" not in out


def test_numeric_range_becomes_to():
    assert pp.strip_dashes("Jan 2025 – Dec 2026") == "Jan 2025 to Dec 2026"
    assert pp.strip_dashes("2020—2024") == "2020 to 2024"


def test_hyphenated_words_preserved():
    # compound hyphens must survive
    out = pp.strip_dashes("fine-tuning with retrieval-augmented generation")
    assert "fine-tuning" in out and "retrieval-augmented" in out


def test_minus_sign_normalized():
    assert not pp.has_fancy_dash(pp.strip_dashes("delta of − 5 points"))


def test_reduce_ai_tells():
    out = pp.reduce_ai_tells("Leveraging cutting-edge, state-of-the-art models")
    assert "leverag" not in out.lower()
    assert "cutting-edge" not in out
    assert "state-of-the-art" not in out


def test_clean_full_pipeline_no_fancy_dash():
    text = "In today's fast-paced world, I leverage seamless — cutting-edge tools."
    out = pp.clean(text)
    assert not pp.has_fancy_dash(out)
    assert "leverage" not in out.lower()
    assert "—" not in out


def test_smart_quotes_normalized():
    assert pp.normalize_quotes("“hello’s”") == '"hello\'s"'


def test_empty_safe():
    assert pp.clean("") == ""
    assert pp.strip_dashes(None) is None
