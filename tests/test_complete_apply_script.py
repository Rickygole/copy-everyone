"""Regression tests for FIX 8: scripts/complete_apply.sh must force-reset
CAREEROPS_ALLOW_LIVE_SUBMIT to false at the START of the script (before ever
enabling it), not rely solely on the `trap ... EXIT` (which never fires on
kill -9 / an OOM kill).

Every test here runs the REAL script against a throwaway copy of the repo
tree (never the real repo's .env) and stubs out `uv` so nothing ever reaches
`careerops` / a browser / a network call -- no live submit is ever attempted,
matching the "no live submits" constraint on this task.
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_SRC = REPO_ROOT / "scripts" / "complete_apply.sh"


def _make_sandbox(tmp_path: Path, *, initial_flag: str, sleep_seconds: float = 0.0) -> dict:
    """Build an isolated <sandbox>/scripts/complete_apply.sh + <sandbox>/.env,
    plus a fake $HOME/.local/bin/uv stub, so running the script can never
    touch the real repo's .env or actually invoke careerops.

    Returns {"sandbox": Path, "env_file": Path, "env": dict} -- `env` is the
    subprocess environment to run the script with (HOME points at the fake
    home so the script's own `export PATH="$HOME/.local/bin:$PATH"` resolves
    to our stub `uv`, never a real one that might be installed there).
    """
    sandbox = tmp_path / "sandbox"
    (sandbox / "scripts").mkdir(parents=True)
    shutil.copy(SCRIPT_SRC, sandbox / "scripts" / "complete_apply.sh")

    env_file = sandbox / ".env"
    env_file.write_text(f"CAREEROPS_ALLOW_LIVE_SUBMIT={initial_flag}\n")

    fake_home = tmp_path / "fakehome"
    bin_dir = fake_home / ".local" / "bin"
    bin_dir.mkdir(parents=True)
    uv_stub = bin_dir / "uv"
    uv_stub.write_text(
        "#!/usr/bin/env bash\n"
        f"sleep {sleep_seconds}\n"
        "exit 0\n"
    )
    uv_stub.chmod(uv_stub.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)

    env = dict(os.environ)
    env["HOME"] = str(fake_home)
    # A minimal, real PATH so bash/sed/etc are still found; our fake $HOME's
    # .local/bin gets prepended by the script itself, ahead of all of this.
    env["PATH"] = "/usr/bin:/bin:/usr/local/bin"

    return {"sandbox": sandbox, "env_file": env_file, "env": env}


def _flag_value(env_file: Path) -> str:
    for line in env_file.read_text().splitlines():
        if line.startswith("CAREEROPS_ALLOW_LIVE_SUBMIT="):
            return line.split("=", 1)[1]
    raise AssertionError(f"no CAREEROPS_ALLOW_LIVE_SUBMIT line in {env_file}")


def test_normal_run_starting_from_false_ends_false(tmp_path):
    """Baseline: unchanged happy path -- disabled before, disabled after."""
    ctx = _make_sandbox(tmp_path, initial_flag="false")
    result = subprocess.run(
        ["bash", str(ctx["sandbox"] / "scripts" / "complete_apply.sh"), "123"],
        cwd=ctx["sandbox"], env=ctx["env"], capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert _flag_value(ctx["env_file"]) == "false"


def test_run_starting_from_leftover_true_flag_still_ends_false(tmp_path):
    """FIX 8's core case: .env already has CAREEROPS_ALLOW_LIVE_SUBMIT=true
    when the script starts (simulating a PRIOR run that was kill -9'd/OOM'd
    before its EXIT trap could fire and reset the flag). The script must
    still run successfully and leave the flag reset to false when it's done
    -- it must not treat an already-true flag as someone else's live submit
    left permanently armed."""
    ctx = _make_sandbox(tmp_path, initial_flag="true")
    result = subprocess.run(
        ["bash", str(ctx["sandbox"] / "scripts" / "complete_apply.sh"), "456"],
        cwd=ctx["sandbox"], env=ctx["env"], capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert _flag_value(ctx["env_file"]) == "false"


def test_reset_flag_called_before_enabling_in_script_source():
    """Structural check: the unconditional `reset_flag` call must appear
    BEFORE the enabling `sed` line (not just inside the EXIT trap), so a
    leftover 'true' from a killed prior run is always cleared first."""
    text = SCRIPT_SRC.read_text()
    enable_idx = text.index("CAREEROPS_ALLOW_LIVE_SUBMIT=false/CAREEROPS_ALLOW_LIVE_SUBMIT=true")
    # The line `reset_flag` (a bare call, not the trap registration or the
    # function definition itself) must occur before the enabling sed.
    bare_call_idx = text.index("\nreset_flag\n")
    assert bare_call_idx < enable_idx, (
        "reset_flag must be called unconditionally BEFORE the flag is "
        "enabled, so a leftover true (from a killed prior run) is always "
        "cleared first"
    )
    # The EXIT trap must still be registered too (defense in depth for the
    # NORMAL-exit case, kept in addition to the start-of-script reset).
    assert "trap reset_flag EXIT" in text


@pytest.mark.skipif(os.name != "posix", reason="SIGKILL semantics are POSIX-only")
def test_sigkill_mid_run_leaves_flag_true_but_next_run_recovers(tmp_path):
    """End-to-end proof of the fix: SIGKILL this run mid-flight (its EXIT
    trap never fires, so the flag is left armed) -- then a SUBSEQUENT
    invocation of the very same script must still start clean (force-reset
    before re-enabling) and end with the flag disabled again."""
    ctx = _make_sandbox(tmp_path, initial_flag="false", sleep_seconds=5.0)
    proc = subprocess.Popen(
        ["bash", str(ctx["sandbox"] / "scripts" / "complete_apply.sh"), "789"],
        cwd=ctx["sandbox"], env=ctx["env"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        # Give it time to run reset_flag -> enable -> reach the `uv` stub's
        # sleep (i.e. armed and mid-flight), then SIGKILL the whole process
        # group so the EXIT trap genuinely never runs (matches a real kill -9
        # / OOM kill -- no cleanup handler anywhere gets a chance to fire).
        time.sleep(1.0)
        proc.kill()  # SIGKILL
        proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)

    # The flag is left armed -- this is the vulnerability itself, and no fix
    # can intercept SIGKILL; it's expected and unavoidable for THIS run.
    assert _flag_value(ctx["env_file"]) == "true"

    # A subsequent run of the SAME script, starting from that leftover
    # true, must still force-reset first, then behave normally, and end
    # clean -- this is exactly what FIX 8 guarantees.
    ctx2 = dict(ctx)
    ctx2["env"] = ctx["env"]  # same fake HOME/.env
    result = subprocess.run(
        ["bash", str(ctx["sandbox"] / "scripts" / "complete_apply.sh"), "789"],
        cwd=ctx["sandbox"], env=ctx["env"], capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert _flag_value(ctx["env_file"]) == "false"
