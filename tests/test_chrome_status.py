"""chrome_status: the browser gate parses list_connected_browsers' raw tool
result out of a stream-json transcript and leaves a notice the website shows."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from careerops import chrome_status as cs


def _browser(name: str) -> dict:
    return {"deviceId": "dev-" + name, "name": name, "osPlatform": "macOS", "isLocal": True}


def _transcript(tmp_path: Path, browsers, *, is_error=False, result_text="RUN_STATUS: done 1 job",
                extra_lists=()) -> Path:
    lines = [{"type": "system", "subtype": "init"}]

    def add_list(i, payload, err=False):
        tid = f"toolu_{i}"
        lines.append({"type": "assistant", "message": {"content": [
            {"type": "tool_use", "id": tid, "name": "mcp__claude-in-chrome__list_connected_browsers",
             "input": {}}]}})
        text = payload if isinstance(payload, str) else json.dumps(payload) + " 2 browsers are connected; ..."
        lines.append({"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": tid, "is_error": err,
             "content": [{"type": "text", "text": text}]}]}})

    if browsers is not None:
        add_list(0, browsers, is_error)
    for i, extra in enumerate(extra_lists, start=1):
        add_list(i, extra)
    lines.append({"type": "result", "subtype": "success", "is_error": False,
                  "result": result_text, "total_cost_usd": 0.01})
    p = tmp_path / "t.jsonl"
    p.write_text("\n".join(json.dumps(x) for x in lines) + "\nnot json\n")
    return p


def test_gate_one_browser_passes(tmp_path):
    assert cs.cmd_gate(_transcript(tmp_path, [_browser("Browser 1")])) == 0
    st = cs.read()
    assert st["state"] == "running" and not st["needs_user"]


def test_gate_two_browsers_stops_with_notice(tmp_path):
    rc = cs.cmd_gate(_transcript(tmp_path, [_browser("Browser 1"), _browser("Browser 2")]))
    assert rc == 10
    st = cs.read()
    assert st["state"] == "two_browsers" and st["needs_user"]
    assert st["detail"].startswith("Two Chrome browsers are connected; turn off the Claude "
                                   "extension in your main Chrome")
    assert "dev-" not in json.dumps(st)  # never store device ids


def test_gate_no_browser(tmp_path):
    assert cs.cmd_gate(_transcript(tmp_path, [])) == 11
    assert cs.read()["state"] == "no_browser"


def test_gate_tool_error_and_missing_call(tmp_path):
    assert cs.cmd_gate(_transcript(tmp_path, "Chrome extension not connected", is_error=True)) == 13
    assert cs.read()["state"] == "gate_error"
    assert cs.cmd_gate(_transcript(tmp_path, None)) == 13
    assert "never called" in cs.read()["detail"]


def test_gate_name_check(tmp_path):
    t = _transcript(tmp_path, [_browser("Browser 1")])
    assert cs.cmd_gate(t, want_name="lazy-apply") == 12
    assert cs.read()["state"] == "wrong_browser"
    t = _transcript(tmp_path, [_browser("lazy-apply")])
    assert cs.cmd_gate(t, want_name="lazy-apply") == 0


def test_finish_ok_and_agent_reported_two_browsers(tmp_path):
    assert cs.cmd_finish(_transcript(tmp_path, [_browser("B")]), "apply") == 0
    st = cs.read()
    assert st["state"] == "ok" and "done" in st["detail"]
    t = _transcript(tmp_path, None, result_text="stopping\nRUN_STATUS: two_browsers")
    assert cs.cmd_finish(t, "apply") == 10
    assert cs.read()["state"] == "two_browsers"


def test_finish_browser_listing_mid_run_wins(tmp_path):
    t = _transcript(tmp_path, [_browser("B")], extra_lists=[[_browser("A"), _browser("B")]],
                    result_text="RUN_STATUS: done")
    assert cs.cmd_finish(t, "apply") == 10
    assert cs.read()["state"] == "two_browsers"


def test_finish_without_result_is_failed(tmp_path):
    p = tmp_path / "t.jsonl"
    p.write_text('{"type":"system"}\n')
    assert cs.cmd_finish(p, "apply") == 1
    assert cs.read()["state"] == "failed"


def test_set_keep_notice(tmp_path):
    cs.write("two_browsers", cs.MSG_TWO.format(n="Two"))
    assert cs.main(["set", "idle", "queue empty", "--keep-notice"]) == 0
    assert cs.read()["state"] == "two_browsers"
    assert cs.main(["set", "idle", "queue empty"]) == 0
    assert cs.read()["state"] == "idle"


def test_run_status_parse():
    assert cs.run_status("x\nRUN_STATUS: done 2 submitted\n") == ("done", "2 submitted")
    assert cs.run_status("nothing") == ("", "")


@pytest.mark.parametrize("page", ["/needs-you", "/controls"])
def test_website_shows_notice(page, tmp_path):
    from careerops.web.app import create_app
    client = TestClient(create_app(8787), base_url="http://127.0.0.1:8787")
    assert "Chrome applier paused" not in client.get(page).text
    cs.write("two_browsers", cs.MSG_TWO.format(n="Two"))
    html = client.get(page).text
    assert "Chrome applier paused" in html
    assert "turn off the Claude extension in your main Chrome" in html


def test_main_requires_lazy_apply_name_by_default(monkeypatch, tmp_path):
    from careerops import chrome_status as cs
    monkeypatch.delenv("LAZY_APPLY_BROWSER_NAME", raising=False)
    seen = {}
    monkeypatch.setattr(cs, "cmd_gate", lambda t, want: seen.setdefault("want", want) and 0)
    cs.main(["gate", str(tmp_path / "t.jsonl")])
    assert seen["want"] == "lazy-apply"
    assert cs.judge({"ok": True, "browsers": [{"name": "Browser 2"}], "error": None},
                    "lazy-apply")[0] == "wrong_browser"


def _listing(*names):
    return {"ok": True, "error": "",
            "browsers": [{"name": n, "deviceId": f"dev-{i}"} for i, n in enumerate(names)]}


def test_two_browsers_ok_when_exactly_one_named_lazy_apply():
    from careerops import chrome_status as cs
    assert cs.judge(_listing("Browser 2", "lazy-apply"), "lazy-apply")[0] == "ok"
    assert cs.judge(_listing("Browser 1", "Browser 2"), "lazy-apply")[0] == "two_browsers"
    assert cs.judge(_listing("lazy-apply", "Lazy-Apply"), "lazy-apply")[0] == "two_browsers"
    assert cs.judge(_listing("Browser 2"), "lazy-apply")[0] == "wrong_browser"
    assert cs.judge(_listing("my lazy-apply old"), "lazy-apply")[0] == "wrong_browser"


def _use(name, **inp):
    return {"type": "assistant", "message": {"content": [
        {"type": "tool_use", "id": "x", "name": "mcp__claude-in-chrome__" + name, "input": inp}]}}


def test_violation_when_acting_before_selecting_or_selecting_other():
    from careerops import chrome_status as cs
    lst = _listing("Browser 2", "lazy-apply")
    good = [_use("select_browser", deviceId="dev-1"), _use("navigate", url="u")]
    assert cs.browser_violation(good, lst, "lazy-apply") == ""
    early = [_use("navigate", url="u"), _use("select_browser", deviceId="dev-1")]
    assert "before selecting" in cs.browser_violation(early, lst, "lazy-apply")
    other = [_use("select_browser", deviceId="dev-0"), _use("navigate", url="u")]
    assert "other than" in cs.browser_violation(other, lst, "lazy-apply")
    switch = [_use("switch_browser")]
    assert cs.browser_violation(switch, lst, "lazy-apply")
    # a single lazy-apply browser needs no explicit select
    assert cs.browser_violation([_use("navigate", url="u")], _listing("lazy-apply"),
                                "lazy-apply") == ""


def test_match_by_device_id_and_hide_it():
    from careerops import chrome_status as cs
    dev = "63e1fec1-b40d-42e5-835f-c43560f30023"
    lst = {"ok": True, "error": "", "browsers": [{"name": "Browser 1", "deviceId": dev},
                                                  {"name": "Browser 2", "deviceId": "other"}]}
    assert cs.judge(lst, dev)[0] == "ok"
    gone = {"ok": True, "error": "", "browsers": [{"name": "Browser 2", "deviceId": "other"}]}
    state, msg = cs.judge(gone, dev)
    assert state == "wrong_browser" and dev not in msg
