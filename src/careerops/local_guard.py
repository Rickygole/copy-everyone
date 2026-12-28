"""Safety rails for running a local Ollama model next to everything else on this Mac.

A local model may only REDUCE Claude calls; it is never the sole judge of an apply
decision or employer-visible text. This module makes sure that a local call (a) never
starves the machine, (b) never runs two at once across processes, (c) switches itself
off when it is too slow or hangs, and (d) never silently truncates a prompt. Every
refusal is a plain ``None`` / ``(False, reason)`` so the caller falls back to Claude.

State lives in ``data/locks/`` (``ollama.lock`` = the cross-process lock,
``local_state.json`` = swap baseline + circuit breaker).
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import logging
import math
import os
import re
import subprocess
import time
from pathlib import Path
from urllib.parse import urlparse
from typing import Any, Iterator

from . import llm, paths

log = logging.getLogger(__name__)

GB = 1024 ** 3
MB = 1024 ** 2

CHARS_PER_TOKEN = 3.5
CTX_STEPS = (4096, 8192, 16384)      # num_ctx is rounded UP to one of these, max 16384
OUTPUT_TOKENS = 768                  # room reserved for the reply inside num_ctx
HEADROOM_GB = 1.5                    # free memory that must remain after the model + ctx
MAX_SWAP_GROWTH_MB = 256             # swap growth allowed since the previous local call
MIN_DECODE_TOK_S = 8.0               # slower than this => breaker opens
MIN_TOKENS_FOR_SPEED = 24            # too few generated tokens = timing noise
TIMEOUTS_TO_OPEN = 2                 # consecutive timeouts that open the breaker
BREAKER_SECONDS = 15 * 60
LOCK_WAIT_SECONDS = 60.0             # background callers may wait this long for the lock


# Set when the state file cannot be written: the breaker/swap history is then unknowable,
# so local stays OFF for the rest of this process (fail closed).
_STATE_BROKEN = False


def _dir() -> Path:
    d = paths.DATA_DIR / "locks"
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    with contextlib.suppress(OSError):
        os.chmod(d, 0o700)
    return d


def _state_path() -> Path:
    return _dir() / "local_state.json"


def _lock_path() -> Path:
    return _dir() / "ollama.lock"


# --------------------------------------------------------------------------
# tokens / context (never truncate)
# --------------------------------------------------------------------------

def estimate_tokens(text: str) -> int:
    """Never undercounts: ASCII at CHARS_PER_TOKEN chars/token, every non-ASCII UTF-8
    byte as one token (CJK/emoji can cost >1 token per character)."""
    text = text or ""
    n_ascii = sum(1 for c in text if ord(c) < 128)
    non_ascii_bytes = len(text.encode("utf-8", "replace")) - n_ascii
    return int(math.ceil(n_ascii / CHARS_PER_TOKEN)) + non_ascii_bytes


def choose_num_ctx(prompt_text: str, output_tokens: int = OUTPUT_TOKENS) -> int | None:
    """Smallest of 4096/8192/16384 that holds the prompt plus the reply, or None when
    even 16384 is too small. The caller must then NOT call the local model (and never
    cut the prompt down to fit)."""
    need = estimate_tokens(prompt_text) + output_tokens
    for step in CTX_STEPS:
        if need <= step:
            return step
    return None


# --------------------------------------------------------------------------
# memory gate
# --------------------------------------------------------------------------

def _sysctl(name: str) -> str:
    return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True,
                          timeout=5).stdout.strip()


def pressure_level() -> int | None:
    """kern.memorystatus_vm_pressure_level: 1 normal, 2 warn, 4 critical."""
    try:
        return int(_sysctl("kern.memorystatus_vm_pressure_level"))
    except Exception:  # noqa: BLE001
        return None


def available_bytes() -> int | None:
    """free + inactive + speculative + purgeable pages from vm_stat, in bytes."""
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
        m = re.search(r"page size of (\d+) bytes", out)
        page = int(m.group(1)) if m else 16384
        total = 0
        for label in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"):
            mm = re.search(rf"^{label}:\s+(\d+)", out, re.M)
            if mm:
                total += int(mm.group(1))
        return total * page
    except Exception:  # noqa: BLE001
        return None


def swap_used_bytes() -> int | None:
    try:
        m = re.search(r"used = ([\d.]+)([MG])", _sysctl("vm.swapusage"))
        if not m:
            return None
        return int(float(m.group(1)) * (GB if m.group(2) == "G" else MB))
    except Exception:  # noqa: BLE001
        return None


def _params_b(tag: str) -> float:
    m = re.search(r"(\d+(?:\.\d+)?)b", tag.lower())
    return float(m.group(1)) if m else 7.0


def model_bytes(tag: str) -> int:
    return llm.model_size_bytes(tag) or int(_params_b(tag) * 0.65 * GB)


def ctx_bytes(tag: str, num_ctx: int) -> int:
    """Conservative KV-cache estimate: ~64 KB/token for <=8B models, ~200 KB/token above."""
    per_tok = 64 * 1024 if _params_b(tag) <= 8 else 200 * 1024
    return num_ctx * per_tok


_CORRUPT = {"_corrupt": True}


def _load_state() -> dict[str, Any]:
    """{} when there is no state yet; a {"_corrupt": True} marker (callers fail closed)
    when the file exists but cannot be read or is not a JSON object."""
    path = _state_path()
    try:
        raw = path.read_text()
    except FileNotFoundError:
        return {}
    except Exception as e:  # noqa: BLE001
        log.warning("local_guard: cannot read %s (%s); local model stays off", path, e)
        return dict(_CORRUPT)
    try:
        state = json.loads(raw)
    except ValueError as e:
        log.warning("local_guard: corrupt state %s (%s); local model stays off", path, e)
        return dict(_CORRUPT)
    if not isinstance(state, dict):
        log.warning("local_guard: state %s is not an object; local model stays off", path)
        return dict(_CORRUPT)
    return state


def _save_state(state: dict[str, Any]) -> bool:
    """Atomic private write (0o600, O_EXCL|O_NOFOLLOW temp, then rename). On failure the
    in-process breaker flag is set so local stays off instead of running unguarded."""
    global _STATE_BROKEN
    state = {k: v for k, v in state.items() if k != "_corrupt"}
    final = _state_path()
    tmp = final.with_name(f"{final.name}.{os.getpid()}.tmp")
    try:
        with contextlib.suppress(FileNotFoundError):
            tmp.unlink()
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "w") as fh:
            fh.write(json.dumps(state))
        os.replace(tmp, final)
        return True
    except Exception as e:  # noqa: BLE001
        _STATE_BROKEN = True
        log.warning("local_guard: cannot write state (%s); local model off for this process", e)
        with contextlib.suppress(Exception):
            tmp.unlink()
        return False


def _host_is_loopback() -> bool:
    host = (llm._host() or "")
    name = (urlparse(host).hostname or "").lower()
    return name in ("localhost", "127.0.0.1", "::1")


def memory_gate(tag: str, num_ctx: int) -> tuple[bool, str]:
    """(ok, reason). Fails CLOSED: any reading that cannot be taken refuses the call."""
    level = pressure_level()
    if level != 1:
        return False, f"memory pressure level {level}"
    avail = available_bytes()
    if avail is None:
        return False, "cannot read vm_stat"
    resident = any(m.get("name") == tag or m.get("model") == tag for m in llm.loaded_models())
    need = (0 if resident else model_bytes(tag)) + ctx_bytes(tag, num_ctx) + int(HEADROOM_GB * GB)
    if avail < need:
        return False, f"available {avail / GB:.1f} GB < needed {need / GB:.1f} GB"
    swap = swap_used_bytes()
    state = _load_state()
    if state.get("_corrupt"):
        return False, "local state unreadable"
    last = state.get("swap_used")
    if swap is not None:
        if last is not None and swap - int(last) > MAX_SWAP_GROWTH_MB * MB:
            # the baseline is NOT advanced: the growth must be gone before local resumes
            return False, f"swap grew {(swap - int(last)) / MB:.0f} MB since last local call"
        state["swap_used"] = swap
        if not _save_state(state):
            return False, "cannot write local state"
    elif last is not None:
        return False, "cannot read swap usage"
    return True, "ok"


# --------------------------------------------------------------------------
# cross-process lock
# --------------------------------------------------------------------------

@contextlib.contextmanager
def ollama_lock(background: bool = False) -> Iterator[bool]:
    """Non-blocking exclusive lock; yields True when held, False when busy. Background
    callers retry for up to LOCK_WAIT_SECONDS, foreground callers never wait."""
    fd = os.open(_lock_path(), os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    fh = os.fdopen(fd, "a+")
    held = False
    try:
        deadline = time.monotonic() + (LOCK_WAIT_SECONDS if background else 0.0)
        while True:
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                held = True
                break
            except OSError:
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.5)
        yield held
    finally:
        if held:
            with contextlib.suppress(OSError):
                fcntl.flock(fh, fcntl.LOCK_UN)
        fh.close()


# --------------------------------------------------------------------------
# circuit breaker
# --------------------------------------------------------------------------

def breaker_open(now: float | None = None) -> bool:
    if _STATE_BROKEN:
        return True
    state = _load_state()
    if state.get("_corrupt"):
        return True
    try:
        off = float(state.get("off_until") or 0)
    except (TypeError, ValueError):
        return True
    return off > (now if now is not None else time.time())


def record_result(*, timed_out: bool = False, eval_count: int | None = None,
                  eval_duration_ns: int | None = None, now: float | None = None) -> None:
    """Feed one call's outcome to the breaker: decode speed below MIN_DECODE_TOK_S, or
    TIMEOUTS_TO_OPEN consecutive timeouts, turns local OFF for BREAKER_SECONDS."""
    now = now if now is not None else time.time()
    state = _load_state()
    if state.get("_corrupt"):
        state = {}          # rewriting a clean file is the only way back from corruption
    if timed_out:
        state["timeouts"] = int(state.get("timeouts") or 0) + 1
        if state["timeouts"] >= TIMEOUTS_TO_OPEN:
            state["off_until"] = now + BREAKER_SECONDS
            state["off_reason"] = f"{state['timeouts']} consecutive timeouts"
            state["timeouts"] = 0
    else:
        state["timeouts"] = 0
        if eval_count and eval_duration_ns and eval_count >= MIN_TOKENS_FOR_SPEED:
            tok_s = eval_count / (eval_duration_ns / 1e9)
            state["last_tok_s"] = round(tok_s, 2)
            if tok_s < MIN_DECODE_TOK_S:
                state["off_until"] = now + BREAKER_SECONDS
                state["off_reason"] = f"decode {tok_s:.1f} tok/s < {MIN_DECODE_TOK_S}"
    _save_state(state)


# --------------------------------------------------------------------------
# the one guarded entry point
# --------------------------------------------------------------------------

def guarded_generate(prompt: str, system: str | None, *, model: str,
                     fmt: dict[str, Any] | str | None, timeout: float,
                     background: bool = False) -> llm.LLMResult | None:
    """Run one local generation behind every guard. None = refused or failed (caller
    falls back to Claude). Temperature 0, fixed seed, thinking off."""
    if not _host_is_loopback():
        return None                       # prompts hold personal data: loopback Ollama only
    full_text = (system or "") + prompt
    num_ctx = choose_num_ctx(full_text)
    if num_ctx is None:
        return None                       # too long: never truncate, go to Claude
    if breaker_open():
        return None
    with ollama_lock(background) as held:
        if not held:
            return None
        if breaker_open():
            return None
        ok, _why = memory_gate(model, num_ctx)
        if not ok:
            return None
        r = llm.generate(prompt, system, temperature=0.0, timeout=timeout, seed=7,
                         model=model, num_ctx=num_ctx, fmt=fmt, think=None)
        if not r.ok:
            record_result(timed_out="timeout" in r.error.lower())
            return None
        st = r.stats or {}
        record_result(eval_count=st.get("eval_count"), eval_duration_ns=st.get("eval_duration"))
        return r
