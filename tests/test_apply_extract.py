"""Pure tests for HTML form-field extraction, label resolution, and
missing-required detection (no browser)."""

from pathlib import Path

from careerops.apply import base

FIX = Path(__file__).parent / "fixtures" / "apply"


def _by_name(fields, name):
    for f in fields:
        if f["name"] == name:
            return f
    return None


# ------------------------------- label resolution -------------------------- #

def test_greenhouse_label_for_association():
    email = base.config.profile().get("identity", {}).get("email", "")
    fields = base.extract_form_fields((FIX / "greenhouse_form.html").read_text())
    fn = _by_name(fields, "job_application[first_name]")
    em = _by_name(fields, "job_application[email]")
    assert fn and "first name" in fn["label"].lower()
    assert em and fn["required"] and em["required"]
    # Extracted labels must map to the right profile values.
    assert base.map_label_to_value(fn["label"]) == "Jane"
    assert base.map_label_to_value(em["label"]) == email


def test_lever_aria_and_wrapping_label():
    fields = base.extract_form_fields((FIX / "lever_form.html").read_text())
    name = _by_name(fields, "name")
    email = _by_name(fields, "email")
    # aria-label wins for Lever's label-less inputs.
    assert name and name["label"] == "Full name"
    assert email and email["label"] == "Email"
    # The textarea's label comes from the wrapping <label> text.
    ta = [f for f in fields if f["tag"] == "textarea"][0]
    assert "interested" in ta["label"].lower()


def test_placeholder_and_nearby_fallbacks():
    html = (
        '<input name="p" placeholder="Postal Code">'
        '<div>Desired Salary <input name="s"></div>'
    )
    fields = base.extract_form_fields(html)
    assert _by_name(fields, "p")["label"] == "Postal Code"
    # nearby-text fallback picks up preceding label text.
    assert "salary" in _by_name(fields, "s")["label"].lower()


def test_aria_labelledby_resolution():
    html = (
        '<span id="lbl">Home Address</span>'
        '<input name="addr" aria-labelledby="lbl">'
    )
    fields = base.extract_form_fields(html)
    assert _by_name(fields, "addr")["label"] == "Home Address"


# ------------ Lever custom-question label collision (real incident) ------- #
#
# Regression for "required fields empty after fill: Type your response, ✱"
# (Agile Defense 8389/8426, Samba TV, IFM): a Lever custom-question card has
# NO id and NO wrapping <label> on its control -- the real question lives in
# a plain sibling `<div class="text">`. Two DIFFERENT bugs used to collapse
# every such question under one identical, non-distinguishing label:
#   1. every free-text <input> shares the SAME generic placeholder ("Type
#      your response"), which used to outrank the (correct, distinguishing)
#      `nearby` fallback,
#   2. a placeholder-less <textarea>'s `nearby` fallback used to pick up the
#      bare "✱" required-marker glyph (the literal last text node before the
#      control) instead of the real question text before it.
# Fixed via base._GENERIC_PLACEHOLDER_RE (skip the known-generic placeholder)
# and base._BARE_REQUIRED_MARKER_RE (never let a bare marker glyph overwrite
# `_last_text`). See tests/fixtures/apply/lever_custom_questions.html (real
# captured DOM structure) and test_apply_lever_fill.py's end-to-end drive_form
# regression for the fill-collision this label fix ultimately prevents.

def test_lever_custom_text_questions_resolve_distinct_labels_not_placeholder():
    html = (FIX / "lever_custom_questions.html").read_text()
    fields = base.extract_form_fields(html)
    addr = _by_name(fields, "cards[3f515324-3a9c-413d-a153-a63ea77c7f68][field1]")
    salary = _by_name(fields, "cards[3f515324-3a9c-413d-a153-a63ea77c7f68][field3]")
    assert addr and "street address" in addr["label"].lower()
    assert salary and "desired salary" in salary["label"].lower()
    # Neither collapsed to the shared generic placeholder.
    assert addr["label"].strip().lower() != "type your response"
    assert salary["label"].strip().lower() != "type your response"
    assert addr["label"] != salary["label"]


def test_lever_custom_textarea_labels_skip_bare_required_marker():
    html = (FIX / "lever_custom_questions.html").read_text()
    fields = base.extract_form_fields(html)
    certs = _by_name(fields, "cards[87fc7bac-8906-4716-a90f-88001374394f][field3]")
    outside = _by_name(fields, "cards[261ffba7-51be-4afd-a589-e66a325252d1][field4]")
    assert certs and "certifications" in certs["label"].lower()
    assert outside and "outside employment" in outside["label"].lower()
    # Neither collapsed to the bare "✱" required-marker glyph.
    assert certs["label"].strip() != "✱"
    assert outside["label"].strip() != "✱"
    assert certs["label"] != outside["label"]


# --------------------------- missing-required detection -------------------- #

def test_missing_required_all_empty():
    fields = base.extract_form_fields((FIX / "greenhouse_form.html").read_text())
    missing = base.find_missing_required_fields(fields)
    low = " ".join(missing).lower()
    assert "first name" in low and "last name" in low and "email" in low
    # File input (resume) is judged by the caller, not here.
    assert not any("resume" in m.lower() or "cv" in m.lower() for m in missing)


def test_missing_required_respects_filled_values():
    fields = [
        {"label": "First Name", "type": "text", "required": True, "value": "Jane",
         "name": "fn", "id": ""},
        {"label": "Email", "type": "email", "required": True, "value": "",
         "name": "em", "id": ""},
        {"label": "Phone", "type": "tel", "required": False, "value": "",
         "name": "ph", "id": ""},
    ]
    missing = base.find_missing_required_fields(fields)
    assert missing == ["Email"]
