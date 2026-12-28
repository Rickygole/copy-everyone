import time

from careerops import now, paths


def test_set_read_clear():
    now.set_step("tailor", {"id": 5, "company": "Acme", "title": "RE"})
    d = now.read()
    assert d["text"] == "Tailoring your resume" and d["company"] == "Acme" and d["job_id"] == 5
    now.clear()
    assert now.read() is None


def test_stale_ignored():
    now.set_step("score")
    p = paths.DATA_DIR / "now.json"
    import json
    d = json.loads(p.read_text())
    d["since"] = time.time() - 3600
    p.write_text(json.dumps(d))
    assert now.read() is None
