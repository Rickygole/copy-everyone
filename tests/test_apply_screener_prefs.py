"""SCREENER PREFERENCES (config/profile.yaml's `screener:` block) + REFERENCES
config + the `_snap_to_option` anti-fabrication fix.

Covers the top recurring required-question CLASSES from live data: "how did
you hear", availability/desired start date, desired salary, pronouns, and
years of professional experience -- each resolved to a truthful, CONFIGURED
value BEFORE the generic LLM/snap fallback, never a guess. Also covers the
new numbered reference-contact-field fill (from config.references(), DEFAULT
EMPTY -- never fabricated), and the real fabrication bug found on a live
captured Gusto form: `_snap_to_option` used to pick "Company Blog" for a
"how did you hear" answer that shared only the single generic token "company"
with THREE different real options -- proven by the option-order-flips-the-
"answer" test in test_apply_screener_truth.py's Gusto section. This file adds
a direct regression test using Gusto's REAL captured option list (see
/tmp/formcapture/gusto-15094.html) asserting the fix.
"""

from careerops import config
from careerops.apply import base

# The REAL "How did you hear about this opportunity?" checkbox-group options
# captured live from job-boards.greenhouse.io's Gusto posting (see
# /tmp/formcapture/gusto-15094.html) -- order preserved exactly as captured,
# since the original bug was proven by showing the "answer" flips when this
# list is reversed.
GUSTO_HOW_HEARD_OPTIONS = [
    "LinkedIn", "Glassdoor", "Indeed", "Facebook", "Built In Colorado",
    "News Article", "Conference or Meetup", "Company Blog",
    "Company Employee", "Company Website", "Billboard/Outdoor Ads",
]


# --------------------------------------------------------------------------- #
# config.screener_prefs() / config.references()
# --------------------------------------------------------------------------- #

def test_screener_prefs_reads_the_profile_screener_block(monkeypatch):
    # Hermetic: drive parsing off a FIXED fixture rather than the live,
    # git-ignored real profile.yaml (whose values the user edits over time --
    # e.g. availability "December 2026" -> "December 16, 2026" -- which used to
    # make this assertion go stale). This verifies screener_prefs()'s parsing,
    # not the current PII values.
    monkeypatch.setattr(config, "profile", lambda: {
        "screener": {
            "how_heard": "Company website",
            "availability": "December 16, 2026",
            "start_date_month": "December",
            "start_date_year": "2026",
            "desired_salary": "80000",
            "pronouns": "He/Him",
            "years_professional_experience": "",
        }
    })
    scr = config.screener_prefs()
    assert scr.get("how_heard") == "Company website"
    assert scr.get("availability") == "December 16, 2026"
    assert scr.get("start_date_month") == "December"
    assert scr.get("start_date_year") == "2026"
    assert scr.get("desired_salary") == "80000"
    assert scr.get("pronouns") == "He/Him"
    # Never guessed: an unset value stays blank (-> honest needs_human).
    assert scr.get("years_professional_experience", "") == ""


def test_screener_prefs_treats_todo_placeholder_and_missing_block_as_unset(monkeypatch):
    monkeypatch.setattr(config, "profile", lambda: {
        "screener": {"how_heard": "TODO: e.g. Company website", "availability": None}
    })
    scr = config.screener_prefs()
    assert scr.get("how_heard") == ""
    assert scr.get("availability") == ""

    monkeypatch.setattr(config, "profile", lambda: {})
    assert config.screener_prefs() == {}


def test_references_default_empty_and_never_fabricated(monkeypatch):
    monkeypatch.setattr(config, "profile", lambda: {})
    assert config.references() == []

    monkeypatch.setattr(config, "profile", lambda: {"references": [
        {"name": "Jane Doe", "email": "jane@example.com", "phone": "555-1234",
         "relationship": "Former Manager", "title": "Eng Manager",
         "company": "Example Corp"},
    ]})
    refs = config.references()
    assert len(refs) == 1
    assert refs[0]["name"] == "Jane Doe"
    assert refs[0]["email"] == "jane@example.com"


# --------------------------------------------------------------------------- #
# How did you hear about this opportunity / <Company>?
# --------------------------------------------------------------------------- #

def test_is_how_heard_question_detects_common_phrasings():
    for q in [
        "How did you hear about this opportunity? (select all that apply)",
        "How did you hear about Gusto?",
        "How did you hear about this role?",
        "Referral source",
        "Who referred you?",
    ]:
        assert base.is_how_heard_question(q), f"expected how-heard match: {q!r}"


def test_how_heard_answers_from_configured_truthful_value():
    ans = base.answer_custom_question(
        "How did you hear about this opportunity? (select all that apply)")
    assert ans == "Company website"


def test_how_heard_snaps_to_real_company_website_option_never_company_blog():
    # End-to-end through answer_for_field, exercising the REAL Gusto option
    # list -- must land on the genuine "Company Website" option and NEVER on
    # "Company Blog" (the proven live fabrication).
    ans = base.answer_for_field(
        "How did you hear about this opportunity? (select all that apply)",
        options=GUSTO_HOW_HEARD_OPTIONS)
    assert ans == "Company Website"
    assert ans != "Company Blog"

    # Same guarantee with the option list REVERSED -- a truthful match must
    # not depend on list order (this is exactly how the old bug was proven).
    ans_reversed = base.answer_for_field(
        "How did you hear about this opportunity? (select all that apply)",
        options=list(reversed(GUSTO_HOW_HEARD_OPTIONS)))
    assert ans_reversed == "Company Website"


def test_how_heard_never_matches_a_third_party_dressed_as_a_careers_site():
    """A foreign channel worded like a careers page/site (LinkedIn Careers Page,
    University Careers Site, Glassdoor Careers Page, On-site Career Fair) is NOT
    the hiring company's own site and must never be auto-selected -- it either
    picks the GENUINE company-site option present or abstains to blank."""
    q = "How did you hear about this job?"
    # false-only lists -> must abstain (blank), never the false channel. These
    # include the ALLOWLIST-class cases a brand denylist can never catch:
    # "Built In" tokenizes to built/in (never "builtin"); a homoglyph brand
    # evades an ASCII tokenizer; an arbitrary staffing/media brand is unlisted.
    for opts in (
        ["LinkedIn", "On-site Career Fair", "Indeed"],
        ["Glassdoor Careers Page", "LinkedIn"],
        ["Company on-site interview day", "LinkedIn"],
        ["Built In Careers Page"],
        ["Randstad Careers Site"],
        ["Ｌｉｎｋｅｄｉｎ Careers Page"],        # fullwidth homoglyph 'Linkedin'
        ["TechCrunch Careers Page", "Bloomberg Careers Page"],
    ):
        assert base.answer_for_field(q, options=opts) == "", opts
    # a genuine company-site option present alongside a foreign look-alike ->
    # the genuine one wins, never the foreign one.
    assert base.answer_for_field(q, options=["University Careers Site", "Company Website"]) == "Company Website"
    assert base.answer_for_field(q, options=["LinkedIn Careers Page", "Career Page", "Indeed"]) == "Career Page"
    assert base.answer_for_field(q, options=["Built In Careers Page", "Company Website"]) == "Company Website"


def test_how_heard_matches_the_hiring_companys_own_named_site():
    assert base._match_how_heard_company_option(
        ["Samsara Careers Site", "LinkedIn Jobs", "Company Alumni Job Board or LinkedIn Group"],
        "Samsara") == "Samsara Careers Site"
    assert base._match_how_heard_company_option(
        ["University Careers Site", "Acme Careers Page", "LinkedIn"], "Acme") == "Acme Careers Page"


def test_how_heard_blank_when_unconfigured(monkeypatch):
    monkeypatch.setattr(config, "profile", lambda: {"identity": {}, "screener": {}})
    ans = base.answer_custom_question("How did you hear about us?")
    assert ans == ""


# --------------------------------------------------------------------------- #
# Availability / desired start date / when can you start
# --------------------------------------------------------------------------- #

def test_is_availability_question_detects_common_phrasings():
    for q in [
        "What is your availability?",
        "What is your desired start date?",
        "When can you start?",
        "When could you start?",
        "What is your earliest start date?",
        "Expected start date",
    ]:
        assert base.is_availability_question(q), f"expected availability match: {q!r}"


def test_availability_question_answers_configured_date(monkeypatch):
    # Hermetic: fix the availability so the assertion never goes stale when the
    # user edits the real, git-ignored profile (e.g. "December 2026" ->
    # "December 16, 2026"). Verifies the availability answer path, not live PII.
    monkeypatch.setattr(config, "profile", lambda: {
        "screener": {"availability": "December 16, 2026"}})
    for q in ["What is your availability?", "When can you start?",
              "What is your desired start date?"]:
        assert base.answer_custom_question(q) == "December 16, 2026"


def test_availability_question_not_hijacked_by_willingness_rule(monkeypatch):
    # "When can you start?" contains "can you start", which the generic
    # willingness regex would otherwise match ("Yes") -- availability must be
    # checked first so this resolves to the real configured date, not "Yes".
    monkeypatch.setattr(config, "profile", lambda: {
        "screener": {"availability": "December 16, 2026"}})
    ans = base.answer_for_field("When can you start?")
    assert ans == "December 16, 2026"
    assert ans != "Yes"


def _profile_with_confirmed(domains):
    return lambda: {"screener": {"confirmed_experience_domains": domains}}


def test_confirmed_experience_question_answers_yes_for_confirmed_domain(monkeypatch):
    # A "Do you have experience in <domain>?" yes/no question where <domain> is
    # EXPLICITLY confirmed -> a reliable, truthful "Yes" (not the flaky LLM/snap
    # fallback). Live root cause: Gusto "Data Scientist, Risk" required risk
    # react-select intermittently left blank -> needs_human.
    monkeypatch.setattr(config, "profile",
                        _profile_with_confirmed(["risk data science",
                                                 "risk-related modeling"]))
    for q in [
        "Do you have experience in Risk data science and/or with risk-related modeling?",
        "Do you have experience with risk data science?",
        "Do you have a background in risk-related modeling?",
        "Do you have expertise in risk-related modeling?",
    ]:
        assert base.answer_for_field(q, options=["Yes", "No"]) == "Yes", q


def test_confirmed_experience_never_fabricates_yes(monkeypatch):
    # HONESTY: only CONFIRMED domains get "Yes". An unconfirmed domain, a
    # negated/hypothetical clause, or an imperative (non-yes/no) prompt that
    # merely CONTAINS a confirmed domain must NEVER resolve to a fabricated
    # "Yes" -- it falls through to the honest snap/LLM/blank path.
    monkeypatch.setattr(config, "profile",
                        _profile_with_confirmed(["risk data science",
                                                 "risk modeling", "risk model"]))
    # Unconfirmed domain -> no deterministic Yes.
    assert base.is_confirmed_experience_question(
        "Do you have experience in Kubernetes?") is None
    # Imperative (not a yes/no question) that names a confirmed domain -> no match.
    assert base.is_confirmed_experience_question(
        "Describe your risk modeling experience.") is None
    # No confirmed domains at all -> never matches.
    monkeypatch.setattr(config, "profile", _profile_with_confirmed([]))
    assert base.is_confirmed_experience_question(
        "Do you have experience in risk data science?") is None


def test_confirmed_experience_resists_gavin_redteam_attacks(monkeypatch):
    # Every case gavin-redteam proved would fabricate an answer. NONE may yield
    # a "Yes" (the matcher must return None, and answer_for_field must be blank).
    monkeypatch.setattr(config, "profile",
                        _profile_with_confirmed(["risk data science",
                                                 "risk-related modeling",
                                                 "risk modeling", "risk model"]))
    m = base.is_confirmed_experience_question
    # Object-hijack: the skill actually asked about is NOT the confirmed domain.
    for q in [
        "Have you worked with our risk model before?",              # employer's product
        "Do you have experience managing teams that build risk models?",
        "Do you have experience deploying risk models to production at scale?",
        "Do you have experience auditing third-party risk models?",
        "Do you have experience recruiting risk modeling talent?",
        # Negation / substring bleed.
        "Do you have NO experience in risk modeling?",
        "Do you have experience with brisk modeling?",
        "Do you have experience with asterisk models?",
    ]:
        assert m(q) is None, q

    def ans(q, opts):
        return base.answer_for_field(q, options=opts, job=None, keywords=[])

    # Snap-inflation kill-shot: even a CONFIRMED domain must NOT be inflated to a
    # graded seniority level the applicant never confirmed -> honest blank.
    for opts in (["Yes, extensive experience", "Yes, some experience", "No"],
                 ["Yes - expert level", "Yes - some familiarity", "No"],
                 ["Novice", "Proficient", "Expert"],
                 ["0-2 years", "3-5 years", "5+ years"]):
        assert ans("Do you have experience in risk modeling?", opts) == "", opts
    # But a PLAIN yes/no dropdown (and free-text) on a confirmed domain -> "Yes".
    assert ans("Do you have experience in risk data science?", ["Yes", "No"]) == "Yes"
    assert ans("Do you have experience in risk data science?", None) == "Yes"


def test_confirmed_experience_abstains_when_narrowed_into_unconfirmed_specialization(monkeypatch):
    # FIX 10 (Con #5, adversarial audit): a confirmed GENERIC domain ("risk
    # modeling", "risk model") must NOT auto-Yes when it is narrowed into a
    # DIFFERENT, more specific specialization the applicant never confirmed --
    # "risk modeling for credit derivatives" and "risk model validation" wrongly
    # matched the plain confirmation. Both must abstain (-> None -> needs_human).
    monkeypatch.setattr(config, "profile",
                        _profile_with_confirmed(["risk data science",
                                                 "risk-related modeling",
                                                 "risk modeling", "risk model"]))
    m = base.is_confirmed_experience_question
    assert m("Do you have experience in risk modeling for credit derivatives?") is None
    assert m("Do you have experience in risk model validation?") is None
    assert m("Do you have experience in risk model governance?") is None
    assert m("Do you have experience in risk modeling audit?") is None
    # A plain, unnarrowed confirmation still resolves to a truthful "Yes".
    assert m("Do you have experience in risk modeling?") == "risk modeling"
    # A trailing DURATION ("for <N> years") is NOT a narrowing specialization --
    # it must still resolve.
    assert m("Do you have experience in risk modeling for 5 years?") == "risk modeling"
    # Falls through to the existing snap/LLM path -- NEVER a fabricated "Yes"
    # for the narrowed, unconfirmed specialization.
    assert base.answer_for_field(
        "Do you have experience in risk model validation?", options=["Yes", "No"]) != "Yes"


def test_confirmed_core_ml_domains_answer_yes_with_gerund_but_narrowed_subfields_abstain(monkeypatch):
    # Jane's core areas (confirmed 2026-08-07): a "Do you have experience
    # (working with|building|developing) <ML/NLP/deep learning/Python/data
    # science>?" question -> truthful "Yes" (a gerund between "experience" and
    # the domain must not defeat the match). But a NARROWED subfield with an
    # intervening object noun ("machine learning MODEL governance", "ML MODEL
    # validation") is a distinct specialization -> abstain, never an overclaim.
    monkeypatch.setattr(config, "profile", _profile_with_confirmed(
        ["machine learning", "ml", "nlp", "deep learning", "pytorch",
         "python", "data science"]))
    yes = ["Yes", "No"]
    for q in ("Do you have experience working with ML and NLP models and building end-to-end pipelines?",
              "Do you have experience building NLP pipelines?",
              "Do you have experience developing deep learning models?",
              "Do you have experience with machine learning?",
              "Do you have experience with machine learning models?"):
        assert base.answer_for_field(q, options=yes) == "Yes", q
    for q in ("Do you have experience with machine learning model governance?",
              "Do you have experience with ML model validation?",
              "Do you have experience with deep learning model auditing?"):
        assert base.answer_for_field(q, options=yes) != "Yes", q
    # An unconfirmed skill/role is still abstained.
    assert base.answer_for_field(
        "Do you have experience working with Kubernetes?", options=yes) != "Yes"
    assert base.answer_for_field(
        "Do you have experience as a data analyst?", options=yes) != "Yes"


def test_binary_experience_claim_for_unconfirmed_domain_abstains_never_calls_llm(monkeypatch):
    # FIX 1 (gavin-redteam re-attack): proven live against the real local
    # model -- a binary yes/no experience-claim question for an UNCONFIRMED
    # (or narrowed-into-unconfirmed) domain used to fall through to the LLM,
    # which fabricated "Yes" 3/3 runs by bridging from Jane's real, grounded
    # risk-domain experience. It must now ABSTAIN -> blank (-> needs_human)
    # and must NEVER invoke the LLM fallback at all.
    monkeypatch.setattr(config, "profile",
                        _profile_with_confirmed(["risk data science",
                                                 "risk-related modeling",
                                                 "risk modeling"]))

    def _boom(*a, **k):
        raise AssertionError("LLM must never be consulted for a binary "
                              "yes/no experience-claim question")
    monkeypatch.setattr(base, "_answer_via_llm", _boom)

    for q in [
        "Do you have experience in risk model validation?",
        "Do you have experience in risk modeling audit?",
        "Do you have experience in risk model development?",
        "Do you have experience in risk modeling methodology?",
        "Do you have experience with Kubernetes?",
    ]:
        assert base.is_experience_claim_question(q) is True, q
        assert base.answer_for_field(q, options=["Yes", "No"]) == "", q

    # The confirmed-domain happy path is untouched: a plain, non-narrowed
    # confirmed domain still resolves to a truthful "Yes" -- never blanked by
    # the new gate.
    assert base.answer_for_field(
        "Do you have experience in risk modeling?", options=["Yes", "No"]) == "Yes"
    assert base.answer_for_field(
        "Do you have experience in risk data science?", options=["Yes", "No"]) == "Yes"


def test_experience_claim_question_is_binary_only_free_text_unaffected(monkeypatch):
    # Scope check: the abstain gate applies ONLY to a BINARY yes/no option
    # set. A free-text "describe your experience with X" prose question (no
    # options) must NOT be blanked by this gate -- it keeps the existing
    # LLM-grounded path with its own fabrication guard.
    monkeypatch.setattr(config, "profile",
                        _profile_with_confirmed(["risk data science"]))
    called = {}

    def _fake_llm(question, facts, job, keywords):
        called["hit"] = True
        return base.llm.LLMResult(ok=True, text="I have hands-on experience with Kubernetes.")
    monkeypatch.setattr(base, "_answer_via_llm", _fake_llm)
    ans = base.answer_custom_question(
        "Describe your hands-on experience with Kubernetes.")
    assert called.get("hit") is True
    assert ans


def test_state_residence_snaps_between_abbrev_and_full_name(monkeypatch):
    # "What U.S. State do you currently reside in?" -- the profile stores "MD"
    # but a dropdown may list full names ("Maryland") or abbreviations ("MD").
    # Either way the truthful state must snap, never a false blank (proven live
    # on Pinterest's Greenhouse form).
    monkeypatch.setattr(config, "profile", lambda: {
        "address": {"state": "MD", "city": "Anytown"}})
    q = "What U.S State do you currently reside in? *"
    assert base.answer_for_field(
        q, options=["Alabama", "California", "Maryland", "Texas"]) == "Maryland"
    assert base.answer_for_field(
        q, options=["CA", "MD", "NY", "TX"]) == "MD"
    assert base._us_state_alt_form("MD") == "Maryland"
    assert base._us_state_alt_form("Maryland") == "MD"
    assert base._us_state_alt_form("Narnia") is None


def test_standard_consent_auto_affirmed_but_substantive_left_blank():
    # User opted in to auto-affirm ROUTINE application consents (privacy policy /
    # data-processing / truthfulness certification). Proven live on Waymo / Lila
    # / Datadog / Airbnb Greenhouse forms (react-select consents).
    A = base.answer_for_field
    assert A("Please review and acknowledge our Candidate Privacy Policy linked below:",
             options=["I acknowledge that I have read"]).lower().startswith("i acknowledge")
    assert A("Privacy Notice", options=["I have read and acknowledge the Privacy Notice"])
    assert A("I certify that the information provided in this application is true and correct.",
             options=["Yes", "No"]) == "Yes"
    assert A("I understand my application will be processed in accordance with the privacy policy",
             options=["Yes", "No"]) == "Yes"
    # SUBSTANTIVE / unusual attestations must NEVER be auto-accepted (blank ->
    # needs_human). Waymo's "no AI assistance" is the canonical case -- an AI
    # must not agree to it on the applicant's behalf.
    assert base.is_standard_consent_acknowledgement(
        "To ensure a fair assessment, Waymo prohibits unauthorized outside "
        "assistance including artificial intelligence (AI) tools. By submitting "
        "you acknowledge and agree to adhere to these guidelines.") is False
    # gavin-redteam kill-list: binding attestations that bundle or mimic routine
    # consent wording must ALL stay False (allowlist-first design).
    for q in [
        "I agree to the terms of service and privacy policy.",
        "I have read and acknowledge the Code of Conduct.",
        "I acknowledge the terms of the offer including at-will employment.",
        "I acknowledge the confidentiality and IP assignment terms.",
        "I acknowledge the recording and monitoring policy.",
        "I acknowledge and agree to the SMS/texting terms.",
        "I acknowledge and accept the offer terms including relocation.",
        "I acknowledge the drug-testing policy.",
        "I acknowledge the drug and alcohol testing policy.",
        "I certify that all information is true and that I have never been convicted of a felony.",
        "I certify the information is true and complete and authorize you to verify prior convictions.",
        "I certify that all information is accurate and that I consent to be recorded.",
        "No use of LLMs or ChatGPT in the interview process.",
    ]:
        assert base.is_standard_consent_acknowledgement(q) is False, q
    # affirmative_consent_option never returns a reject/opt-out option.
    assert base.affirmative_consent_option(
        ["I reject and acknowledge the risks", "Cancel"]) == ""
    for q in ["Do you consent to a background check?",
              "Do you agree to the non-compete agreement?",
              "Do you consent to a drug screening?",
              "Do you agree to binding arbitration?"]:
        assert base.is_standard_consent_acknowledgement(q) is False, q
        # Never AUTO-AFFIRMED. Most stay blank (-> needs_human); the non-compete
        # is answered "No" (a truthful DECLINE) by the pre-existing restriction
        # handler, which is still the safe direction -- what matters is that a
        # substantive attestation is never turned into a "Yes"/agreement.
        assert A(q, options=["Yes", "No"]) in ("", "No"), q


def test_policy_compliance_ack_never_auto_affirms_confidentiality_or_at_will():
    # KILL SHOT #4 (adversarial audit): `is_policy_compliance_acknowledgement`
    # is checked BEFORE `is_substantive_consent` in the answer branch, and its
    # exclusion (`_HARD_LEGAL_COMMITMENT_RE`) used to omit confidentiality/NDA
    # and at-will employment, so these auto-answered "Yes" -- a binding legal
    # commitment the user never authorized. Both must now route to
    # needs_human (a blank "" answer), NOT an auto-affirmed "Yes".
    A = base.answer_for_field
    at_will_q = ("I acknowledge I am an at-will employee and agree to comply "
                 "with all company policies.")
    confidential_q = ("I acknowledge and agree to adhere to the company "
                       "confidentiality guidelines.")
    assert base.is_policy_compliance_acknowledgement(at_will_q) is False
    assert base.is_policy_compliance_acknowledgement(confidential_q) is False
    assert base.is_substantive_consent(at_will_q) is True
    assert base.is_substantive_consent(confidential_q) is True
    assert A(at_will_q, options=["Yes", "No"]) == ""
    assert A(confidential_q, options=["Yes", "No"]) == ""

    # The user DID authorize standard policy/AI/interview-conduct acks -- these
    # must still auto-affirm (regression guard: the fix must not overreach).
    assert A("I acknowledge I have read the candidate privacy policy",
             options=["Yes", "No"]) == "Yes"
    assert base.is_policy_compliance_acknowledgement(
        "I acknowledge and agree to comply with the AI usage policy.") is True


def test_continental_us_residence_grounded_in_real_state(monkeypatch):
    # "Do you reside within the continental US?" -> Yes ONLY when the real state
    # is continental; Alaska/Hawaii/unknown -> honest blank (proven live: Lila).
    q = "Do you currently reside within the continental United States?"
    monkeypatch.setattr(config, "profile", lambda: {"address": {"state": "MD"}})
    assert base.answer_for_field(q, options=["Yes", "No"]) == "Yes"
    monkeypatch.setattr(config, "profile", lambda: {"address": {"state": "HI"}})
    assert base.answer_for_field(q, options=["Yes", "No"]) == ""
    monkeypatch.setattr(config, "profile", lambda: {"address": {"state": ""}})
    assert base.answer_for_field(q, options=["Yes", "No"]) == ""


def test_company_relationship_worked_for_not_hijacked_by_current_title():
    # "Are you currently or have you ever worked for <company>?" contains
    # "currently"/"role"/"position" and used to be hijacked by the current-title
    # rule (-> a job-title answer that snapped to blank). Must resolve to "No".
    A = base.answer_for_field
    assert A("Are you currently or have you ever worked for Airbnb in any "
             "capacity? This could include a full-time role, internship, or "
             "contract position.", options=["Yes", "No"]) == "No"
    # No regression: genuine current-title / current-employer questions.
    assert A("What is your current job title?") == "Teaching Assistant"
    assert A("Who is your current employer?") == "Example State University"
    # A "worked WITH <tool>" skills question is NOT a company-relationship one.
    assert base.is_company_relationship_question(
        "Have you worked with PyTorch and distributed training?") is False


def test_start_date_month_and_year_subfields():
    assert base.answer_custom_question("Desired start date month") == "December"
    assert base.answer_custom_question("Expected start date year") == "2026"
    # A bare, unqualified "Start date month" is not claimed by anything else
    # (education tracks only start/end YEAR, never month) -- safe to resolve
    # from the same availability preference.
    assert base.answer_custom_question("Start date month") == "December"


def test_bare_start_date_year_stays_with_education_not_availability():
    # Deliberately UNCHANGED: a bare, unqualified "Start date year" is the
    # real, live, tested education-entry field (see
    # test_apply_screener_truth.py / the education start/end year module
    # comment in base.py) -- Jane's real degree start year (2025) legitimately
    # differs from his real availability year (2026), so this must NOT be
    # silently repointed at the availability preference.
    ans = base.answer_custom_question("Start date year")
    assert ans == "2025"


# --------------------------------------------------------------------------- #
# Desired salary / pronouns / years of professional experience
# --------------------------------------------------------------------------- #

def test_desired_salary_uses_configured_screener_value():
    assert base.field_values()["salary_expectation"] == "80000"
    assert base.answer_custom_question("What is your desired salary?") == "80000"


def test_pronouns_use_configured_screener_value():
    assert base.field_values()["pronouns"] == "He/Him"
    assert base.map_label_to_value("What are your pronouns?") == "He/Him"


def test_pronouns_derive_from_gender_when_unconfigured(monkeypatch):
    monkeypatch.setattr(config, "profile", lambda: {
        "eeo": {"gender": "Male"}, "screener": {}, "screener_defaults": {},
        "compensation": {},
    })
    assert base.field_values()["pronouns"] == "He/Him"

    monkeypatch.setattr(config, "profile", lambda: {
        "eeo": {"gender": "Non-binary"}, "screener": {}, "screener_defaults": {},
        "compensation": {},
    })
    # No unambiguous mapping for "Non-binary" -- never a guess.
    assert base.field_values()["pronouns"] == ""


def test_is_years_professional_experience_question_detects_common_phrasings():
    for q in [
        "How many years of professional experience do you have?",
        "Years of relevant experience",
        "Total years of experience",
        "How many years have you worked professionally?",
    ]:
        assert base.is_years_professional_experience_question(q), f"expected match: {q!r}"


def test_years_professional_experience_blank_when_unconfigured(monkeypatch):
    # Hermetic: when the value is UNSET it must NEVER be guessed -> blank. (The
    # live profile now sets "3" per Jane's instruction, so this monkeypatches an
    # empty screener to test the unset path rather than the current PII value.)
    monkeypatch.setattr(config, "profile", lambda: {
        "screener": {"years_professional_experience": ""},
        "screener_defaults": {}, "compensation": {}, "eeo": {},
    })
    ans = base.answer_custom_question("How many years of professional experience do you have?")
    assert ans == ""


def test_years_professional_experience_uses_configured_value_when_set(monkeypatch):
    monkeypatch.setattr(config, "profile", lambda: {
        "screener": {"years_professional_experience": "2"},
        "screener_defaults": {}, "compensation": {}, "eeo": {},
    })
    ans = base.answer_custom_question("Years of professional experience?")
    assert ans == "2"


def test_years_of_experience_skill_scoped_question_never_fabricates_a_number(monkeypatch):
    # KILL SHOT #2 (adversarial audit): "years of experience with <specific
    # skill/technology/domain>" must NOT be answered with the applicant's
    # confirmed TOTAL number ("3") -- that would fabricate a truthful-sounding
    # figure for a domain Jane may have ZERO real experience in. The
    # deterministic handler must abstain (never match) so the question falls
    # through to an honest blank/needs_human, never a guessed number.
    monkeypatch.setattr(config, "profile", lambda: {
        "screener": {"years_professional_experience": "3"},
        "screener_defaults": {}, "compensation": {}, "eeo": {},
    })
    # llm.answer_question must NEVER be consulted for these -- the deterministic
    # skill-scoped gate abstains at the call site (gavin final-pass fix). Make
    # it raise so any fall-through to the LLM is a hard failure, proving the
    # blank comes from the gate, not from a (fabricating) model answer.
    def _no_llm(*a, **k):
        raise AssertionError("llm.answer_question must not be called for skill-scoped years")
    monkeypatch.setattr("careerops.llm.answer_question", _no_llm)
    for q in [
        "How many years of experience do you have with Kubernetes?",
        "Years of experience with Rust",
        "Years of experience in accounting",
        "How many years of experience with Python do you have?",
    ]:
        assert not base.is_years_professional_experience_question(q), \
            f"must NOT match a skill-scoped years question: {q!r}"
        # Both free-text AND a numeric dropdown (the live leak: the model's
        # "3 years of ML experience" prose was snapped onto the "3" option)
        # must abstain to blank, never a fabricated number.
        assert base.answer_custom_question(q) == "", f"free-text must abstain: {q!r}"
        assert base.answer_custom_question(q, ["0", "1", "2", "3", "4", "5+"]) == "", \
            f"numeric-dropdown must abstain (no snapped number): {q!r}"

    # A GENUINELY total/general/overall question (no named skill) still
    # resolves to the confirmed configured number.
    for q in [
        "How many years of professional experience do you have?",
        "Total years of experience",
        "Years of work experience",
    ]:
        assert base.is_years_professional_experience_question(q), \
            f"expected a general years-of-experience match: {q!r}"
        assert base.answer_custom_question(q) == "3", q


# --------------------------------------------------------------------------- #
# Numbered reference contact fields ("Reference 1 Name/Email/Phone")
# --------------------------------------------------------------------------- #

def test_reference_slot_and_field_detects_numbered_labels():
    assert base.reference_slot_and_field("Reference 1 Name") == (1, "name")
    assert base.reference_slot_and_field("Reference #2 Email") == (2, "email")
    assert base.reference_slot_and_field("Reference 3 Phone Number") == (3, "phone")
    assert base.reference_slot_and_field("First Reference Name") == (1, "name")
    assert base.reference_slot_and_field("Second Reference's Email") == (2, "email")
    assert base.reference_slot_and_field("Reference 1 Company") == (1, "company")
    assert base.reference_slot_and_field("Reference 1 Relationship") == (1, "relationship")
    assert base.reference_slot_and_field("Reference 1 Title") == (1, "title")
    # A general free-text reference question is NOT a numbered slot field.
    assert base.reference_slot_and_field("Please provide 2 references.") is None
    assert base.reference_slot_and_field("First Name") is None


def test_reference_fields_filled_from_config(monkeypatch):
    monkeypatch.setattr(config, "profile", lambda: {"references": [
        {"name": "Jane Doe", "email": "jane@example.com", "phone": "555-1234",
         "relationship": "Former Manager", "title": "Eng Manager",
         "company": "Example Corp"},
    ]})
    assert base.answer_for_field("Reference 1 Name") == "Jane Doe"
    assert base.answer_for_field("Reference 1 Email") == "jane@example.com"
    assert base.answer_for_field("Reference 1 Phone") == "555-1234"
    assert base.answer_for_field("Reference 1 Relationship") == "Former Manager"
    assert base.answer_for_field("Reference 1 Title") == "Eng Manager"
    assert base.answer_for_field("Reference 1 Company") == "Example Corp"


def test_reference_fields_blank_when_slot_missing_never_fabricated(monkeypatch):
    monkeypatch.setattr(config, "profile", lambda: {"references": []})
    assert base.answer_for_field("Reference 1 Name") == ""
    assert base.answer_for_field("Reference 1 Email") == ""

    # Only 1 configured -- the 2nd/3rd slots must stay blank, never reuse the
    # 1st referee's info or fabricate a new person.
    monkeypatch.setattr(config, "profile", lambda: {"references": [
        {"name": "Jane Doe", "email": "jane@example.com"},
    ]})
    assert base.answer_for_field("Reference 1 Name") == "Jane Doe"
    assert base.answer_for_field("Reference 2 Name") == ""
    assert base.answer_for_field("Reference 2 Email") == ""


def test_reference_slot_never_uses_applicants_own_contact_info(monkeypatch):
    # Regression: "Reference 1 Phone"/"Reference 1 Email" contain the generic
    # substrings LABEL_HINTS maps to the APPLICANT'S OWN phone/email -- the
    # reference-slot check in answer_for_field must intercept these BEFORE
    # map_label_to_value, so an unconfigured reference slot never silently
    # reuses Jane's own contact info for a different, named person.
    monkeypatch.setattr(config, "profile", lambda: {"references": []})
    ans_phone = base.answer_for_field("Reference 1 Phone")
    ans_email = base.answer_for_field("Reference 1 Email")
    assert ans_phone == ""
    assert ans_email == ""


# --------------------------------------------------------------------------- #
# _snap_to_option anti-fabrication fix (FIX 11)
# --------------------------------------------------------------------------- #

def test_snap_to_option_never_fabricates_company_blog_for_weak_generic_tie():
    # Direct regression for the OLD fabrication: "Company job board" (the
    # OLD hardcoded default) shares only the single generic token "company"
    # with THREE different real Gusto options -- must not silently pick
    # whichever is listed first.
    ans = base._snap_to_option("Company job board", GUSTO_HOW_HEARD_OPTIONS)
    assert ans != "Company Blog"
    assert ans == ""


def test_snap_to_option_weak_tie_order_independent():
    # Proves the fix is genuinely order-independent (the original bug's own
    # smoking gun was that reversing the list flipped the fabricated "answer").
    forward = base._snap_to_option("Company job board", GUSTO_HOW_HEARD_OPTIONS)
    backward = base._snap_to_option(
        "Company job board", list(reversed(GUSTO_HOW_HEARD_OPTIONS)))
    assert forward == backward == ""


def test_snap_to_option_genuinely_unmatchable_answer_returns_blank():
    ans = base._snap_to_option(
        "I have no truthful basis to answer this",
        ["LinkedIn", "Glassdoor", "Indeed", "Company Website"])
    assert ans == ""


def test_snap_to_option_strong_exact_match_still_resolves():
    # A genuinely strong (exact) match must still resolve normally -- the fix
    # only refuses WEAK/AMBIGUOUS ties, never a real, unambiguous match.
    assert base._snap_to_option("Company website", GUSTO_HOW_HEARD_OPTIONS) == "Company Website"


def test_snap_to_option_high_overlap_multiword_match_still_resolves():
    # A genuinely high-overlap (>=2 distinguishing tokens) match is a
    # trustworthy, non-ambiguous signal and must still resolve.
    ans = base._snap_to_option(
        "I am not a protected veteran",
        ["I am not a protected veteran status", "I am a veteran", "Decline"])
    assert ans == "I am not a protected veteran status"


def test_snap_to_option_prefers_decline_option_over_blank_when_ambiguous():
    ans = base._snap_to_option(
        "Company job board",
        GUSTO_HOW_HEARD_OPTIONS + ["Prefer not to say"])
    assert ans == "Prefer not to say"


def test_snap_to_option_never_fabricates_on_single_generic_token_overlap():
    # KILL SHOT #3 (adversarial audit, "Company Alumni Job Board"): the OLD
    # single-candidate tie-break (`len(tied) == 1`) still committed when
    # exactly ONE option shared only a single GENERIC token with the desired
    # answer -- desired "Company website" shares only "company" with the
    # UNRELATED option "Company Alumni Job Board" (no "website"/"blog"/
    # "employee" overlap at all), which is not a trustworthy match.
    ans = base._snap_to_option(
        "Company website", ["LinkedIn", "Indeed", "Company Alumni Job Board", "Referral"])
    assert ans != "Company Alumni Job Board"
    assert ans == ""


def test_snap_to_option_exact_match_still_resolves_after_generic_token_fix():
    # A genuine EXACT/normalized match must still resolve -- the fix only
    # refuses a match resting SOLELY on a single generic token, never a real,
    # unambiguous match like LinkedIn -> LinkedIn.
    assert base._snap_to_option(
        "LinkedIn", ["LinkedIn", "Indeed", "Company Alumni Job Board", "Referral"]) == "LinkedIn"


def test_snap_to_option_normalizes_curly_apostrophe():
    # LIVE BUG (Samsara "What is the highest level of education you have
    # completed?" react-select): the real captured option text uses a CURLY
    # apostrophe ("Master’s", U+2019), while our truthful answer
    # ("Master's Degree") is typed with a plain ASCII apostrophe -- the two
    # used to compare unequal and a correct answer blanked to needs_human.
    options = ["High School Diploma/GED", "Associate", "Bachelor’s",
               "Master’s", "PhD", "JD"]
    ans = base._snap_to_option("Master's Degree", options)
    # Must snap to the REAL option -- and the returned text is the ORIGINAL,
    # un-normalized option string (curly apostrophe preserved), never a
    # rewritten/ASCII-ified value, since that's what must be typed/selected
    # on the real page.
    assert ans == "Master’s"
    assert "’" in ans

    # Curly double quotes are normalized the same way (comparison-only).
    assert base._snap_to_option(
        '"Remote"', ["Fully “Remote”", "Onsite"]) == "Fully “Remote”"

    # The straight/curly normalization must never fabricate a match that
    # wasn't otherwise there -- a genuinely different answer still misses.
    assert base._snap_to_option("Bachelor's Degree", options) == "Bachelor’s"
    assert base._snap_to_option("Doctorate", options) == ""


# --------------------------------------------------------------------------- #
# Flatiron Health screener fixes: education-conferred year, relocation
# willingness, current-employer restriction, and the CA-residents privacy
# notice -- four REQUIRED fields that all blanked to needs_human live even
# though each is truthfully answerable from the profile.
# --------------------------------------------------------------------------- #

def test_edu_end_year_label_detects_degree_conferred_and_graduation_phrasings():
    # The live Flatiron Health label phrases the education end-year question
    # very differently from the plain "Graduation year" / "End date year"
    # this was originally written for.
    for q in [
        "Please provide the year in which your most recent university degree "
        "was conferred. If you are currently enrolled in an academic program, "
        "please select your anticipated year of graduation.",
        "Graduation year",
        "End date year",
        "What year is your anticipated graduation?",
    ]:
        assert base.is_edu_end_year_label(q), f"expected edu-end-year match: {q!r}"


def test_flatiron_degree_conferred_question_answers_real_education_end_year():
    # Grounded in the REAL data/master_resume.json EDUCATION entry (Example State
    # State University, "Jan 2025 - Dec 2026") via _real_education_years() --
    # never a hardcoded "2026".
    q = ("Please provide the year in which your most recent university degree "
         "was conferred. If you are currently enrolled in an academic program, "
         "please select your anticipated year of graduation.")
    assert base._real_education_years()[1] == "2026"
    assert base.answer_custom_question(q) == base._real_education_years()[1]


def test_willing_to_relocate_question_answers_yes():
    # "the preferred primary location of the position" contains "preferred",
    # which used to be wrongly swallowed by the how-heard rule's unbounded
    # "referr" substring search (matches INSIDE "prefeRRed") before it ever
    # reached the willingness rule. Must resolve to the willingness "Yes",
    # never the how-heard preference.
    q = "Are you willing to relocate to the preferred primary location of the position?"
    assert base.is_how_heard_question(q) is False
    assert base.answer_custom_question(q) == "Yes"
    assert base.answer_for_field(q, options=["Yes", "No"]) == "Yes"


def test_how_heard_referr_word_boundary_regression():
    # The word-boundary fix must not break genuine referral/how-heard
    # detection.
    for q in ["Referral source", "Who referred you?", "How did you hear about us?"]:
        assert base.is_how_heard_question(q), f"expected how-heard match: {q!r}"
    assert base.is_how_heard_question(
        "Are you willing to relocate to the preferred location?") is False


def test_current_employer_restriction_question_answers_no(monkeypatch):
    # "restrictions ON your ability" (the NOUN form, with "on" in between) --
    # the old regex only matched "restrict/restricts/restricting YOUR ability"
    # with no words in between, so this fell through to the "current employer"
    # hint ("Example State University" doesn't fit a Yes/No control) and
    # surfaced as needs_human.
    monkeypatch.setattr(config, "profile", lambda: {
        "identity": {"full_name": "Jane Doe"},
        "screener_defaults": {"bound_by_restrictive_agreement": "No",
                              "current_employer": "Example State University"},
        "work_authorization": {"authorized_us": True, "requires_sponsorship": False},
        "eeo": {}, "compensation": {}, "address": {},
    })
    q = ("Does your current employer have any restrictions on your ability to "
         "work as a part time or full time employee at Flatiron Health?")
    assert base.answer_for_field(q, options=["Yes", "No"]) == "No"
    assert base.answer_custom_question(q, options=["Yes", "No"]) == "No"
    # Never hijacked into the (irrelevant) current-employer name.
    assert base.answer_for_field(q, options=["Yes", "No"]) != "Example State University"


def test_is_ca_resident_notice_detects_ccpa_heading():
    for q in [
        "NOTE TO CALIFORNIA RESIDENTS:",
        "California Consumer Privacy Act",
        "Please review the CCPA disclosure below.",
    ]:
        assert base.is_ca_resident_notice(q), f"expected CA-resident-notice match: {q!r}"
    assert base.is_ca_resident_notice("Are you a California resident?") is False


def test_ca_resident_notice_answers_affirmative_acknowledgement():
    # LIVE BUG (Flatiron Health): the short heading alone carries none of
    # is_standard_consent_acknowledgement's usual "privacy policy/notice"
    # vocabulary, so it used to fall through unanswered.
    q = "NOTE TO CALIFORNIA RESIDENTS:"
    assert base.answer_custom_question(
        q, options=["I acknowledge", "Decline"]) == "I acknowledge"
    assert base.answer_custom_question(q, options=["Yes", "No"]) == "Yes"
    # Free-text / no options -> a plain "Yes" (never a decline/blank).
    assert base.answer_custom_question(q) == "Yes"


# --------------------------------------------------------------------------- #
# GDPR disclosure / conflict of interest / company-tenure-confirmation
# react-select handlers (all live blockers, Snorkel / Anduril).
# --------------------------------------------------------------------------- #

def test_gdpr_disclosure_treated_as_standard_consent_acknowledgement():
    # LIVE BUG (Snorkel "GDPR Disclosure *", single option ["Acknowledge/
    # Confirm"]): a broad label-hint hijacked this into a work-authorization
    # sentence instead of acknowledging the routine EU-privacy disclosure --
    # GDPR is, in substance, exactly the same "privacy policy/data
    # processing" acknowledgement this allowlist already auto-affirms.
    assert base.is_standard_consent_acknowledgement("GDPR Disclosure") is True
    assert base.answer_for_field(
        "GDPR Disclosure", options=["Acknowledge/Confirm"]) == "Acknowledge/Confirm"
    assert base.answer_for_field("GDPR Disclosure", options=["Yes", "No"]) == "Yes"
    # The wider GDPR-family phrasing (acronym expansion / EU-specific /
    # notice-vs-disclosure wording) is recognized too, not just the bare
    # acronym.
    for q in ["General Data Protection Regulation Notice",
              "EU Data Protection Disclosure",
              "Please review the GDPR notice below."]:
        assert base.is_standard_consent_acknowledgement(q), f"expected GDPR-family match: {q!r}"
    # Never hijacked into an unrelated substantive attestation.
    assert base.is_standard_consent_acknowledgement(
        "Do you consent to a background check?") is False


def test_conflict_of_interest_question_answers_no():
    # LIVE BUG (Anduril "CONFLICT OF INTEREST*", options ["Yes","No"]): Jane
    # has no conflict of interest on file, so "No" is the truthful default.
    assert base.is_conflict_of_interest_question("CONFLICT OF INTEREST") is True
    assert base.is_conflict_of_interest_question("Any conflicts of interest?") is True
    assert base.answer_for_field("CONFLICT OF INTEREST", options=["Yes", "No"]) == "No"
    assert base.answer_custom_question(
        "CONFLICT OF INTEREST", options=["Yes", "No"]) == "No"
    # Free-text variant -> a plain, non-fabricating "None." (never the
    # why_interested bio dump).
    assert base.answer_custom_question(
        "Please describe any conflicts of interest.") == "None."
    # Not hijacked into an unrelated experience/interest question.
    assert base.is_conflict_of_interest_question(
        "Do you have experience in risk modeling?") is False


def test_company_tenure_confirmation_resolves_no_with_honesty_guard():
    # LIVE BUG (Anduril "Do you confirm that you've been in your current
    # role at Anduril for 9 Months?" -- an INTERNAL-TRANSFER tenure
    # question): Jane is EXTERNAL, so the "current role" wording used to be
    # hijacked into his real title ("Teaching Assistant"), which doesn't fit
    # a Yes/No control and blanked to needs_human.
    q = "Do you confirm that you've been in your current role at Anduril for 9 Months?"
    assert base.is_company_relationship_question(q) is True
    assert base.answer_for_field(q, options=["Yes", "No"]) == "No"
    assert base.answer_custom_question(q, options=["Yes", "No"]) == "No"
    # CRITICAL HONESTY GUARD: a control whose ONLY option is an affirmative
    # "Yes, I confirm ..." (no No/decline option) must NEVER be auto-selected
    # -- that would fabricate an employment claim Jane never made. Left
    # genuinely blank -> needs_human instead.
    only_yes = ["Yes, I confirm I have been at Anduril 9 months"]
    assert base.answer_for_field(q, options=only_yes) == ""
    assert base.answer_custom_question(q, options=only_yes) == ""
    # No regression: a genuine, unrelated current-title/employer question
    # (no "at <company>" tenure phrasing) is still answered from the
    # applicant's REAL title/employer, never swallowed by this rule.
    assert base.is_company_relationship_question("What is your current job title?") is False
    assert base.answer_for_field("What is your current job title?") == "Teaching Assistant"


# --------------------------------------------------------------------------- #
# GPA / graduation-year phrasing gap (live blockers, Verkada).
# --------------------------------------------------------------------------- #

def test_gpa_question_answered_from_configured_screener_value(monkeypatch):
    # LIVE BUG (Verkada "What is your major GPA (on a 4.0 scale) for your
    # most recent degree program?*"): a numeric field used to fall through
    # to the generic essay/LLM branch, producing a whole sentence instead of
    # the bare "4.0" the control needs.
    monkeypatch.setattr(config, "profile", lambda: {
        "identity": {"full_name": "Jane Doe"},
        "screener": {"gpa": "4.0"},
        "work_authorization": {"authorized_us": True, "requires_sponsorship": False},
        "eeo": {}, "compensation": {}, "address": {},
    })
    q = "What is your major GPA (on a 4.0 scale) for your most recent degree program?"
    assert base.is_gpa_question(q) is True
    assert base.answer_for_field(q) == "4.0"
    for q2 in ["What is your cumulative GPA?", "GPA on a 4.0 scale", "What is your GPA?"]:
        assert base.is_gpa_question(q2), f"expected GPA match: {q2!r}"
    # Unset -> honest blank, never a guessed number.
    monkeypatch.setattr(config, "profile", lambda: {
        "identity": {"full_name": "Jane Doe"},
        "work_authorization": {"authorized_us": True, "requires_sponsorship": False},
        "eeo": {}, "compensation": {}, "address": {},
    })
    assert base.answer_custom_question(q) == ""


def test_gpa_question_routes_by_degree_qualifier(monkeypatch):
    # KILL SHOT #1 (adversarial audit): `is_gpa_question` alone always
    # answered the graduate `screener.gpa` (4.0), even for an explicitly
    # UNDERGRADUATE-qualified question, whose real GPA is a DIFFERENT, true
    # number (3.55). The GPA answer must be routed by degree qualifier.
    monkeypatch.setattr(config, "profile", lambda: {
        "identity": {"full_name": "Jane Doe"},
        "screener": {"gpa": "4.0", "undergraduate_gpa": "3.55"},
        "work_authorization": {"authorized_us": True, "requires_sponsorship": False},
        "eeo": {}, "compensation": {}, "address": {},
    })
    # Undergraduate-qualified -> the REAL, different undergrad number.
    for q in [
        "What is your undergraduate GPA?",
        "What is your Bachelor's GPA?",
        "What was your B.S. GPA?",
    ]:
        assert base.answer_custom_question(q) == "3.55", q
    # Graduate-qualified, or a bare unqualified ask -> the most-recent (M.S.)
    # number, never the undergrad one.
    for q in [
        "What is your graduate GPA?",
        "What is your Master's GPA?",
        "What is your current GPA?",
        "What is your GPA?",
        "What is your cumulative GPA?",
    ]:
        assert base.answer_custom_question(q) == "4.0", q
    # A CROSS-DEGREE ask has NO single truthful number -- never blended/
    # averaged; must be left blank (-> needs_human).
    for q in [
        "What is your cumulative GPA across all degrees?",
        "What is your combined GPA?",
        "What is your overall GPA across all schools?",
    ]:
        assert base.answer_custom_question(q) == "", q


def test_gpa_question_cross_degree_guard_catches_both_markers(monkeypatch):
    # FIX 2 (gavin-redteam re-attack): the phrase-level cross-degree regex
    # alone missed a single GPA question naming BOTH degree levels without one
    # of its exact phrasings -- each of these wrongly returned a single false
    # number (3.55/4.0) before the fix. Must now be blank -> needs_human.
    monkeypatch.setattr(config, "profile", lambda: {
        "identity": {"full_name": "Jane Doe"},
        "screener": {"gpa": "4.0", "undergraduate_gpa": "3.55"},
        "work_authorization": {"authorized_us": True, "requires_sponsorship": False},
        "eeo": {}, "compensation": {}, "address": {},
    })
    for q in [
        "GPA (undergraduate and graduate combined)?",
        "What is your combined undergraduate and graduate GPA?",
        "Please provide your cumulative GPA (undergraduate and graduate).",
        "What is your total GPA across your Bachelor's and Master's?",
        "Average GPA across your undergraduate and graduate studies?",
        "Overall GPA (both degrees)?",
    ]:
        assert base._is_cross_degree_gpa_question(q) is True, q
        assert base.answer_custom_question(q) == "", q
    # Passing cases must stay intact: undergrad-only, graduate-only, bare.
    assert base.answer_custom_question("What is your undergraduate GPA?") == "3.55"
    assert base.answer_custom_question("What is your graduate GPA?") == "4.0"
    assert base.answer_custom_question("What is your GPA?") == "4.0"


def test_config_undergraduate_gpa_accessor_mirrors_gpa(monkeypatch):
    monkeypatch.setattr(config, "profile", lambda: {
        "screener": {"gpa": "4.0", "undergraduate_gpa": "3.55"}})
    assert config.undergraduate_gpa() == "3.55"
    monkeypatch.setattr(config, "profile", lambda: {"screener": {}})
    assert config.undergraduate_gpa() == ""


def test_graduation_year_verb_phrasing_matches_edu_end_year():
    # LIVE BUG (Verkada "What year did you graduate from your most recent
    # degree program?*"): names the same real degree END year as
    # "Graduation year" but as a VERB ("did you graduate"), which the old
    # noun-only regex never matched.
    q = "What year did you graduate from your most recent degree program?"
    assert base.is_edu_end_year_label(q) is True
    assert base.answer_for_field(
        q, options=["2028", "2027", "2026", "2025"]) == "2026"
    # A close variant phrasing is also recognized.
    assert base.is_edu_end_year_label("What year did you graduate?") is True
    # No regression: the existing noun-form/start-year detection is unchanged.
    assert base.is_edu_end_year_label("Graduation year") is True
    assert base.is_edu_start_year_label("Start date year") is True


# --------------------------------------------------------------------------- #
# FIX 2 (2026-08-06, honesty bug): "Are you currently based in <PLACE> or
# willing to relocate to <PLACE>?" -- a COMPOUND question the plain based-in
# matcher used to answer FALSELY as "No" by swallowing the whole "PLACE or
# willing to relocate to PLACE" clause as one bogus place. See
# `_BASED_IN_OR_RELOCATE_RE`'s module comment in apply/base.py.
# --------------------------------------------------------------------------- #

def _relocate_test_profile():
    return {
        "identity": {"full_name": "Jane Doe"},
        "address": {"city": "Anytown", "state": "MD", "country": "United States"},
        "preferences": {"willing_to_relocate": True},
        "work_authorization": {"authorized_us": True, "requires_sponsorship": False},
        "eeo": {}, "compensation": {}, "screener": {},
    }


def test_based_in_or_relocate_us_question_answers_yes(monkeypatch):
    monkeypatch.setattr(config, "profile", _relocate_test_profile)
    q = "Are you currently based in US or willing to relocate to US?"
    assert base.is_based_in_or_relocate_question(q) is not None
    assert base.answer_custom_question(q, options=["Yes", "No"]) == "Yes"
    assert base.answer_for_field(q, options=["Yes", "No"]) == "Yes"


def test_pure_non_us_residence_question_stays_truthful_no(monkeypatch):
    # No "willing to relocate" clause here -- a PURE residence question about
    # a place Jane does NOT live must stay a true "No", never hijacked into
    # a "Yes" by the compound-question fix above (he really IS US-based, but
    # this question is not about the US).
    monkeypatch.setattr(config, "profile", _relocate_test_profile)
    q = "Are you currently based in Germany?"
    assert base.is_based_in_or_relocate_question(q) is None
    assert base.is_based_in_question(q) is not None
    assert base.answer_custom_question(q, options=["Yes", "No"]) == "No"


def test_bare_willing_to_relocate_question_answers_yes(monkeypatch):
    monkeypatch.setattr(config, "profile", _relocate_test_profile)
    q = "Are you willing to relocate?"
    assert base.answer_custom_question(q, options=["Yes", "No"]) == "Yes"


def test_based_in_country_uses_exact_match_never_substring(monkeypatch):
    # A pure residence question about the applicant's REAL country must answer
    # "Yes" (he is US-based) -- but by EXACT country match, so the bare token
    # "us" can NEVER falsely match "Australia"/"Russia" (which literally contain
    # the substring "us"). Profile country is "United States".
    monkeypatch.setattr(config, "profile", _relocate_test_profile)
    for q in ("Are you currently based in the United States?",
              "Are you based in the US?",
              "Are you currently located in the USA?"):
        assert base.answer_custom_question(q, options=["Yes", "No"]) == "Yes", q
    for q in ("Are you based in Australia?",
              "Are you based in Russia?",
              "Are you currently based in Germany?"):
        assert base.answer_custom_question(q, options=["Yes", "No"]) == "No", q


def test_based_in_or_relocate_never_fabricates_when_not_willing(monkeypatch):
    # A NEGATIVE control: if the applicant were configured as NOT willing to
    # relocate and were genuinely not based in the named place, the compound
    # question must stay a truthful "No" -- never a fabricated "Yes".
    monkeypatch.setattr(config, "profile", lambda: {
        "identity": {"full_name": "Jane Doe"},
        "address": {"city": "Anytown", "state": "MD", "country": "United States"},
        "preferences": {"willing_to_relocate": False},
        "work_authorization": {"authorized_us": True, "requires_sponsorship": False},
        "eeo": {}, "compensation": {}, "screener": {},
    })
    q = "Are you currently based in Germany or willing to relocate to Germany?"
    assert base.answer_custom_question(q, options=["Yes", "No"]) == "No"


# --------------------------------------------------------------------------- #
# FIX 3 (2026-08-06, 9x in the backlog): "Please provide the year in which
# your most recent university degree was or will be awarded" used to fall
# through to the LLM essay branch and return a full sentence instead of the
# bare year a short/year-style field actually needs.
# --------------------------------------------------------------------------- #

def test_degree_year_was_or_will_be_awarded_answers_bare_year():
    q = ("Please provide the year in which your most recent university "
         "degree was or will be awarded")
    assert base.is_edu_end_year_label(q) is True
    assert base.answer_custom_question(q) == "2026"
    assert base.answer_for_field(
        q, options=["2028", "2027", "2026", "2025"]) == "2026"
