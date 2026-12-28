"""The website's one write into config/profile.yaml: append a screener answer
under ``screener.custom_answers`` (a list of ``{label, answer}``).

Rules (plan Phase 6 hardening):
  * schema-validated: label str <= 300 chars, answer str <= 2000 chars;
  * work authorization / sponsorship (and the other eligibility facts) can
    never be written from the web -- those come from the fixed profile blocks;
  * the old file is copied to data/backups/ first (data/ is gitignored: the
    profile is PII);
  * written atomically (temp file in the same folder + os.replace), under an
    flock so two tabs can't interleave;
  * comments and layout elsewhere in the file are kept: only the
    custom_answers block is regenerated, and the result is re-parsed and
    compared with the expected data before it replaces the original.
"""
from __future__ import annotations

import copy
import datetime as dt
import fcntl
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

import yaml

from .. import config, paths

LABEL_MAX = 300
ANSWER_MAX = 2000
KEY = "custom_answers"

# Eligibility facts that only the fixed profile blocks may answer.
_FORBIDDEN = re.compile(
    r"authori[sz]|sponsor|\bvisa\b|citizen|immigra|green ?card|\bh-?1b\b|(?-i:\bOPT\b|\bCPT\b)|"
    r"right to work|work permit|eligib\w* to work|legally (?:able|allowed|permitted)|"
    r"security clearance|\bclearance\b|\bwork_authorization\b",
    re.I)
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


class ProfileError(ValueError):
    """Shown to the user as-is."""


def forbidden_label(label: str) -> bool:
    return bool(_FORBIDDEN.search(label or ""))


def _norm_label(s: str) -> str:
    return " ".join(s.split()).casefold()


def validate(label: Any, answer: Any) -> tuple[str, str]:
    if not isinstance(label, str) or not isinstance(answer, str):
        raise ProfileError("Question and answer must be text.")
    label = " ".join(label.split())
    answer = answer.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not label:
        raise ProfileError("The question is empty.")
    if not answer:
        raise ProfileError("Type an answer first.")
    if len(label) > LABEL_MAX:
        raise ProfileError(f"The question is longer than {LABEL_MAX} characters.")
    if len(answer) > ANSWER_MAX:
        raise ProfileError(f"The answer is longer than {ANSWER_MAX} characters ({len(answer)}).")
    if _CONTROL.search(label) or _CONTROL.search(answer.replace("\t", " ")):
        raise ProfileError("The answer contains control characters.")
    if forbidden_label(label):
        raise ProfileError("Work authorization, sponsorship, citizenship and clearance answers "
                           "can't be set from the website. Edit config/profile.yaml by hand.")
    return label, answer


class _Dumper(yaml.SafeDumper):
    """Multi-line answers as literal ``|`` blocks, so the file stays readable."""


def _str(dumper, s: str):
    style = "|" if "\n" in s and not any(ln != ln.rstrip() for ln in s.split("\n")) else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", s, style=style)


_Dumper.add_representer(str, _str)


def _block_lines(entries: list[dict[str, str]], indent: str) -> list[str]:
    if not entries:
        return [f"{indent}{KEY}: []\n"]
    body = yaml.dump(entries, Dumper=_Dumper, default_flow_style=False, allow_unicode=True,
                     sort_keys=False, width=10_000)
    inner = indent + "  "
    return [f"{indent}{KEY}:\n"] + [(inner + ln if ln else ln) + "\n" for ln in body.splitlines()]


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _render(text: str, entries: list[dict[str, str]]) -> str:
    """Rewrite only the screener.custom_answers block of ``text``."""
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    top = re.compile(r"^screener:\s*(#.*)?$")
    start = next((i for i, ln in enumerate(lines) if top.match(ln.rstrip("\n"))), None)
    if start is None:
        return "".join(lines) + "\nscreener:\n" + "".join(_block_lines(entries, "  "))
    end = next((i for i in range(start + 1, len(lines))
                if lines[i].strip() and not lines[i].startswith((" ", "\t", "#"))), len(lines))
    children = [i for i in range(start + 1, end)
                if lines[i].strip() and not lines[i].lstrip().startswith("#")]
    indent = " " * (_indent(lines[children[0]]) if children else 2)
    key_re = re.compile(rf"^{re.escape(indent)}{KEY}\s*:")
    k = next((i for i in range(start + 1, end) if key_re.match(lines[i])), None)
    block = _block_lines(entries, indent)
    if k is None:
        at = (children[-1] + 1) if children else start + 1
        # Skip continuation lines of the last child (deeper-indented values).
        while at < end and lines[at].strip() and _indent(lines[at]) > len(indent):
            at += 1
        return "".join(lines[:at] + block + lines[at:])
    j = k + 1
    while j < end:
        ln = lines[j]
        if not ln.strip():
            j += 1
            continue
        if _indent(ln) > len(indent) or (_indent(ln) == len(indent) and ln.lstrip().startswith("- ")):
            j += 1
            continue
        break
    # Don't swallow blank lines that separate the block from what follows.
    while j > k + 1 and not lines[j - 1].strip():
        j -= 1
    return "".join(lines[:k] + block + lines[j:])


def add_custom_answer(label: Any, answer: Any, profile_path: Path | None = None) -> Path:
    """Validate, back up, and atomically write. Returns the backup path."""
    label, answer = validate(label, answer)
    path = Path(profile_path or paths.PROFILE_YAML)
    if not path.is_file():
        raise ProfileError(f"{path} does not exist; create your profile first.")
    lock_path = path.with_name(path.name + ".lock")
    with open(lock_path, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            return _write_locked(path, label, answer)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _write_locked(path: Path, label: str, answer: str) -> Path:
    text = path.read_text(encoding="utf-8")
    try:
        data = yaml.safe_load(text) or {}
    except yaml.YAMLError as e:
        raise ProfileError(f"profile.yaml doesn't parse ({e.__class__.__name__}); fix it by hand first.")
    if not isinstance(data, dict):
        raise ProfileError("profile.yaml is not a mapping; fix it by hand first.")
    screener = data.get("screener")
    if screener is None:
        screener = {}
    if not isinstance(screener, dict):
        raise ProfileError("profile.yaml 'screener' is not a mapping; fix it by hand first.")
    current = screener.get(KEY) or []
    if not isinstance(current, list):
        raise ProfileError(f"profile.yaml 'screener.{KEY}' is not a list; fix it by hand first.")

    entries: list[dict[str, str]] = []
    for e in current:
        if not (isinstance(e, dict) and isinstance(e.get("label"), str)
                and isinstance(e.get("answer"), str)):
            raise ProfileError(f"profile.yaml 'screener.{KEY}' has an entry that isn't "
                               "{label, answer}; fix it by hand first.")
        if _norm_label(e["label"]) != _norm_label(label):
            entries.append({"label": e["label"], "answer": e["answer"]})
    entries.append({"label": label, "answer": answer})

    expected = copy.deepcopy(data)
    expected.setdefault("screener", {})
    if expected["screener"] is None:
        expected["screener"] = {}
    expected["screener"][KEY] = entries

    new_text = _render(text, entries)
    try:
        ok = yaml.safe_load(new_text) == expected
    except yaml.YAMLError:
        ok = False
    if not ok:
        # Unusual layout: fall back to a plain dump. Data is exact; comments
        # survive only in the backup.
        new_text = yaml.safe_dump(expected, default_flow_style=False, allow_unicode=True,
                                  sort_keys=False, width=10_000)
        if yaml.safe_load(new_text) != expected:
            raise ProfileError("Couldn't produce a valid profile.yaml; nothing was changed.")

    backup_dir = paths.DATA_DIR / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(backup_dir, 0o700)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    backup = backup_dir / f"profile.yaml.{stamp}"
    shutil.copy2(path, backup)
    os.chmod(backup, 0o600)

    mode = path.stat().st_mode & 0o777
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".profile.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(new_text)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    config.clear_cache()
    return backup
