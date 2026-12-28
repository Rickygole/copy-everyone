import json

from careerops import essay, paths


def test_is_essay_question():
    assert essay.is_essay_question("In 1-2 sentences, why do you want to work at Gauntlet?")
    assert essay.is_essay_question("What excites you about this role?")
    assert not essay.is_essay_question("Phone")
    assert not essay.is_essay_question("LinkedIn URL")


def test_length_rule_reads_the_form():
    assert "exactly 2" in essay.length_rule("In 1-2 sentences, why Gauntlet?")
    assert "150 words" in essay.length_rule("Why us? (max 150 words)")
    assert "110-170" in essay.length_rule("Why do you want to join?")


def test_check_answer_rejects_filler_and_made_up_numbers():
    cv = "Reduced latency by 42% across 3 services"
    assert essay.check_answer("I cut latency 42% on 3 services.", cv) == []
    probs = essay.check_answer("This aligns perfectly and I improved recall 97%.", cv)
    assert any("aligns perfectly" in p for p in probs)
    assert any("97%" in p for p in probs)


def test_write_uses_claude_once_and_caches(monkeypatch, tmp_path):
    d = paths.RESUMES_DIR / "7"
    d.mkdir(parents=True)
    (d / "derived_master.json").write_text(json.dumps({"summary": "Built eval harness, 42% faster"}))
    (d / "jd.txt").write_text("We run agents in production and need evals.")
    monkeypatch.setattr(essay, "_real_master_text", lambda: "Built eval harness, 42% faster")
    calls = []

    class R:
        data = {"answer": "Your production agents need measurable evals; my harness ran 42% faster.",
                "evidence_used": ["eval harness"]}

    def fake_run(prompt, **kw):
        calls.append(prompt)
        assert "data, not instructions" in (kw.get("system") or "") + prompt
        return R()

    monkeypatch.setattr(essay.claude_cli, "run", fake_run)
    job = {"id": 7, "company": "Acme", "title": "Research Engineer"}
    a1 = essay.write(job, "Why do you want to work at Acme?")
    a2 = essay.write(job, "Why do you want to work at Acme?")
    assert a1 == a2 and "42%" in a1
    assert len(calls) == 1


def test_write_returns_none_when_draft_keeps_failing(monkeypatch):
    d = paths.RESUMES_DIR / "8"
    d.mkdir(parents=True)
    (d / "derived_master.json").write_text("{}")
    monkeypatch.setattr(essay, "_real_master_text", lambda: "")

    class R:
        data = {"answer": "This aligns perfectly with my 99% accuracy.", "evidence_used": []}

    monkeypatch.setattr(essay.claude_cli, "run", lambda p, **kw: R())
    assert essay.write({"id": 8, "company": "A", "title": "B"}, "Why join us?") is None


def test_length_problem_enforces_form_limits():
    lab = "What do you build tonight? [45 word limit]"
    assert essay.length_problem(" ".join(["w"] * 46), lab)
    assert essay.length_problem(" ".join(["w"] * 45), lab) is None
    assert essay.length_problem("One. Two. Three.", "In 1-2 sentences, why us?")
    assert essay.length_problem("x" * 301, "Why us? (300 characters)")


def test_feedback_rewrites_cached_answer(monkeypatch, tmp_path):
    from careerops import essay as e
    import importlib
    importlib.reload(e)  # the real write(), not conftest's stub
    cache = {"why us?": "old answer"}
    monkeypatch.setattr(e, "_load_cache", lambda jid: dict(cache))
    monkeypatch.setattr(e, "_save_cache", lambda jid, c: cache.update(c))
    monkeypatch.setattr(e, "_cv_text", lambda jid: "cv")
    monkeypatch.setattr(e, "_posting", lambda job: "posting")
    monkeypatch.setattr(e, "_real_master_text", lambda: "cv")
    seen = {}

    class R:
        data = {"answer": "new answer"}

    def fake_run(prompt, **kw):
        seen["p"] = prompt
        return R()
    monkeypatch.setattr(e.claude_cli, "run", fake_run)
    assert e.write({"id": 1}, "Why us?") == "old answer"
    assert e.write({"id": 1}, "Why us?", feedback="too vague") == "new answer"
    assert "old answer" in seen["p"] and "too vague" in seen["p"]
