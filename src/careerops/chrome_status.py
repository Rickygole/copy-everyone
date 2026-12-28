"""Status of the unattended Chrome applier (scripts/chrome_cycle.sh).

The cycle runs headless ``claude -p --chrome``. Before it lets the agent near a
browser it runs a tiny gate session whose only allowed tool is
``list_connected_browsers`` and parses that tool's raw result out of the
stream-json transcript here (no model judgement involved). Exactly one
connected browser -> go; anything else -> stop and leave a notice for the applicant.

The last state is kept in ``data/chrome_status.json`` and shown by the local
website (Controls and Needs-you pages).

CLI (used by the shell script)::

    python -m careerops.chrome_status gate  TRANSCRIPT.jsonl   # exit 0 = exactly one browser
    python -m careerops.chrome_status finish TRANSCRIPT.jsonl  # after the apply / find-jobs run
    python -m careerops.chrome_status set STATE "detail" [--keep-notice]
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Iterable

from . import paths

# States that need the applicant to do something before scheduled applying can run.
NEEDS_USER = {"two_browsers", "no_browser", "wrong_browser", "gate_error"}

MSG_TWO = ("{n} Chrome browsers are connected; turn off the Claude extension in your "
           "main Chrome so scheduled applying can run.")
MSG_NONE = ("No Chrome browser is connected; open the Chrome profile 'lazy-apply' with "
            "the Claude extension on so scheduled applying can run.")
MSG_UNNAMED = ("{n} Chrome browsers are connected but {want} is not one of them. Open the "
               "lazy-apply Chrome profile (its window may be closed).")
MSG_DUP = ("More than one connected browser matches {want}; scheduled applying is paused.")
MSG_WRONG = ("The only connected Chrome is '{name}', not {want}. Open the lazy-apply Chrome "
             "profile (its window may be closed); scheduled applying only uses that one.")

_NUM_WORD = {2: "Two", 3: "Three", 4: "Four"}
_STATUS_LINE = re.compile(r"^\s*RUN_STATUS:\s*([a-z_]+)\s*(.*)$", re.M)


def status_path() -> Path:
    return paths.DATA_DIR / "chrome_status.json"


def read() -> dict[str, Any] | None:
    try:
        d = json.loads(status_path().read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(d, dict):
        return None
    d["needs_user"] = d.get("state") in NEEDS_USER
    return d


def write(state: str, detail: str = "", **extra: Any) -> dict[str, Any]:
    d = {"state": state, "detail": detail, "at": time.strftime("%Y-%m-%d %H:%M:%S"),
         **extra}
    p = status_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=2))
    tmp.replace(p)
    return d


# ---------------------------------------------------------------- transcript
def _events(lines: Iterable[str]) -> list[dict]:
    out = []
    for ln in lines:
        ln = ln.strip()
        if not ln.startswith("{"):
            continue
        try:
            d = json.loads(ln)
        except ValueError:
            continue
        if isinstance(d, dict):
            out.append(d)
    return out


def _blocks(ev: dict) -> list[dict]:
    msg = ev.get("message")
    content = msg.get("content") if isinstance(msg, dict) else None
    return [c for c in content if isinstance(c, dict)] if isinstance(content, list) else []


def _result_text(block: dict) -> str:
    c = block.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(x.get("text", "") for x in c if isinstance(x, dict))
    return ""


def browser_lists(events: list[dict]) -> list[dict]:
    """Every list_connected_browsers call in a transcript, in order:
    ``{"ok": bool, "browsers": [{"name":..}, ...], "error": str}``."""
    ids = {b.get("id") for ev in events for b in _blocks(ev)
           if b.get("type") == "tool_use"
           and str(b.get("name", "")).endswith("list_connected_browsers")}
    out = []
    for ev in events:
        for b in _blocks(ev):
            if b.get("type") != "tool_result" or b.get("tool_use_id") not in ids:
                continue
            text = _result_text(b)
            browsers = None
            if not b.get("is_error"):
                start = text.find("[")
                if start != -1:
                    try:
                        browsers, _ = json.JSONDecoder().raw_decode(text[start:])
                    except ValueError:
                        browsers = None
            if isinstance(browsers, list):
                out.append({"ok": True, "error": "",
                            "browsers": [{"name": str(x.get("name", "")),
                                          "deviceId": str(x.get("deviceId", "")),
                                          "isLocal": x.get("isLocal")}
                                         for x in browsers if isinstance(x, dict)]})
            else:
                out.append({"ok": False, "browsers": [], "error": text.strip()[:300]})
    return out


def judge(listing: dict | None, want_name: str = "") -> tuple[str, str]:
    """(state, message) for one browser listing. Only ``ok`` lets the run go on."""
    if listing is None:
        return "gate_error", "The browser check did not run (list_connected_browsers was never called)."
    if not listing["ok"]:
        return "gate_error", f"The browser check failed: {listing['error'] or 'no result'}"
    n = len(listing["browsers"])
    if n == 0:
        return "no_browser", MSG_NONE
    if not want_name:  # legacy: no name to go by -> exactly one browser
        if n > 1:
            return "two_browsers", MSG_TWO.format(n=_NUM_WORD.get(n, str(n)))
        return "ok", f"One Chrome browser connected ({listing['browsers'][0]['name']})."
    named = lazy_browsers(listing, want_name)
    if len(named) == 1:
        return "ok", (f"Using {_label(want_name)}"
                      + (f" ({n} connected)." if n > 1 else "."))
    if len(named) > 1:
        return "two_browsers", MSG_DUP.format(want=_label(want_name))
    if n == 1:
        return "wrong_browser", MSG_WRONG.format(name=listing["browsers"][0]["name"],
                                                 want=_label(want_name))
    return "two_browsers", MSG_UNNAMED.format(n=_NUM_WORD.get(n, str(n)), want=_label(want_name))


def lazy_browsers(listing: dict, want_name: str) -> list[dict]:
    """Browsers whose display name is exactly the lazy-apply name (case-insensitive)."""
    w = want_name.strip().lower()
    return [b for b in listing.get("browsers", [])
            if b.get("name", "").strip().lower() == w
            or (b.get("deviceId") and b["deviceId"].lower() == w)]


def _label(want_name: str) -> str:
    """Never put a device id in user-facing text."""
    return "the lazy-apply window" if re.fullmatch(r"[0-9a-fA-F-]{32,40}", want_name) \
        else f"'{want_name}'"


_BROWSER_ACTIONS = ("tabs_context_mcp", "tabs_create_mcp", "tabs_close_mcp", "navigate",
                    "read_page", "get_page_text", "find", "computer", "form_input",
                    "javascript_tool", "file_upload", "browser_batch")


def browser_violation(events: list[dict], listing: dict | None, want_name: str) -> str:
    """'' if every browser action happened in the lazy-apply browser, else why not.
    With several browsers connected, an action before select_browser(lazy-apply) or
    a select of any other device is a violation."""
    if not listing or not listing.get("ok"):
        return ""
    target = lazy_browsers(listing, want_name)
    target_id = target[0]["deviceId"] if len(target) == 1 else None
    need_select = len(listing["browsers"]) > 1
    selected = False
    for ev in events:
        for b in _blocks(ev):
            if b.get("type") != "tool_use":
                continue
            name = str(b.get("name", ""))
            if name.endswith("select_browser") or name.endswith("switch_browser"):
                dev = str((b.get("input") or {}).get("deviceId", ""))
                if name.endswith("switch_browser") or not target_id or dev != target_id:
                    return "selected a browser other than the lazy-apply one"
                selected = True
            elif any(name.endswith(a) for a in _BROWSER_ACTIONS):
                if need_select and not selected:
                    return "used a browser before selecting the lazy-apply one"
    return ""


def final_result(events: list[dict]) -> dict:
    for ev in reversed(events):
        if ev.get("type") == "result":
            return ev
    return {}


def run_status(text: str) -> tuple[str, str]:
    """The ``RUN_STATUS: <state> <detail>`` line the agent is told to end with."""
    found = _STATUS_LINE.findall(text or "")
    if not found:
        return "", ""
    state, detail = found[-1]
    return state, detail.strip()


# ---------------------------------------------------------------- commands
def cmd_gate(transcript: Path, want_name: str = "") -> int:
    events = _events(transcript.read_text(errors="replace").splitlines())
    lists = browser_lists(events)
    state, msg = judge(lists[0] if lists else None, want_name)
    if state == "ok":
        write("running", msg)  # clears any standing notice: the browser is fine now
        print(msg)
        return 0
    write(state, msg)
    print(msg)
    return {"two_browsers": 10, "no_browser": 11, "wrong_browser": 12}.get(state, 13)


def cmd_finish(transcript: Path, phase: str, want_name: str = "") -> int:
    """Summarise an apply / find-jobs run. A browser listing inside the run that
    isn't exactly one browser wins over whatever the agent said."""
    events = _events(transcript.read_text(errors="replace").splitlines())
    lists = browser_lists(events)
    for listing in lists:
        state, msg = judge(listing, want_name)
        if state != "ok":
            write(state, msg, phase=phase)
            print(msg)
            return 10
    bad = browser_violation(events, lists[0] if lists else None, want_name)
    if bad:
        msg = f"{phase}: STOPPED, the run {bad}. Check data/logs/chrome for the transcript."
        write("wrong_browser", msg, phase=phase)
        print(msg)
        return 10
    res = final_result(events)
    text = str(res.get("result") or "")
    agent_state, agent_detail = run_status(text)
    cost = res.get("total_cost_usd")
    if not res:
        write("failed", f"{phase}: the run ended without a result (killed or crashed).", phase=phase)
        print("no result")
        return 1
    if res.get("is_error") or res.get("subtype") not in (None, "success"):
        write("failed", f"{phase}: {res.get('subtype') or 'error'} {text[:200]}".strip(),
              phase=phase, cost_usd=cost)
        print("run error")
        return 1
    if agent_state in NEEDS_USER:
        msg = {"two_browsers": MSG_TWO.format(n="Two"), "no_browser": MSG_NONE}.get(
            agent_state, agent_detail or agent_state)
        write(agent_state, msg, phase=phase, cost_usd=cost)
        print(msg)
        return 10
    detail = f"{phase}: {agent_state or 'done'}" + (f" ({agent_detail})" if agent_detail else "")
    write("ok", detail, phase=phase, cost_usd=cost, summary=text[-1500:])
    print(detail)
    return 0


def main(argv: list[str]) -> int:
    # Fail closed: the one connected browser must be NAMED lazy-apply, so a lone
    # main Chrome (lazy-apply window closed) is never driven.
    want = os.environ.get("LAZY_APPLY_BROWSER_NAME", "").strip() or "lazy-apply"
    if len(argv) >= 2 and argv[0] == "gate":
        return cmd_gate(Path(argv[1]), want)
    if len(argv) >= 2 and argv[0] == "finish":
        return cmd_finish(Path(argv[1]), argv[2] if len(argv) > 2 else "apply", want)
    if len(argv) >= 2 and argv[0] == "set":
        keep = "--keep-notice" in argv
        args = [a for a in argv[1:] if a != "--keep-notice"]
        cur = read()
        if keep and cur and cur["needs_user"]:
            return 0  # an unresolved notice stays until a browser check passes
        write(args[0], args[1] if len(args) > 1 else "")
        return 0
    if argv and argv[0] == "show":
        print(json.dumps(read(), indent=2))
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
