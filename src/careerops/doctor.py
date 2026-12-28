"""Environment / dependency self-check."""

from __future__ import annotations

import importlib.util
import shutil
import stat
import subprocess
import sys

from . import config, paths

# launchd service labels installed by scripts/install_launchd.sh (informational).
LAUNCHD_LABELS = [
    "com.example.ollama",
    "com.example.lazyapply.run",
    "com.example.lazyapply.digest",
]


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _ok(label: str, present: bool, detail: str = "") -> None:
    mark = "OK  " if present else "MISS"
    line = f"[{mark}] {label}"
    if detail:
        line += f"  ({detail})"
    print(line)


def _loaded_launchd_labels() -> set[str] | None:
    """Return the set of loaded launchd labels, or None if launchctl is unavailable."""
    if shutil.which("launchctl") is None:
        return None
    try:
        out = subprocess.run(["launchctl", "list"], capture_output=True, text=True,
                             timeout=5.0)
    except Exception:
        return None
    if out.returncode != 0:
        return None
    loaded: set[str] = set()
    for line in out.stdout.splitlines()[1:]:
        cols = line.split("\t")
        if cols:
            loaded.add(cols[-1].strip())
    return loaded


def _report_launchd() -> None:
    loaded = _loaded_launchd_labels()
    if loaded is None:
        print("[--- ] launchctl not available (non-macOS or no PATH); skipping")
        return
    for label in LAUNCHD_LABELS:
        present = label in loaded
        _ok(label, present, "loaded" if present else "not loaded (run scripts/install_launchd.sh)")


def run_doctor() -> None:
    print("careerops doctor\n" + "=" * 40)
    print(f"python: {sys.version.split()[0]} ({sys.executable})")
    print()

    print("Core Python deps:")
    for mod in ("httpx", "yaml", "jinja2", "click", "rich", "dotenv"):
        _ok(mod, _has_module(mod))

    print("\nOptional / heavy deps:")
    _ok("pypdf (resume parse)", _has_module("pypdf"))
    _ok("weasyprint (PDF render)", _has_module("weasyprint"))
    _ok("playwright (form fill)", _has_module("playwright"))

    print("\nExternal tools:")
    _ok("ollama binary", shutil.which("ollama") is not None,
        shutil.which("ollama") or "not on PATH")

    # Ollama server reachable? + configured model present?
    ollama_up = False
    model_present = False
    want_model = config.env("OLLAMA_MODEL", "qwen2.5:7b") or "qwen2.5:7b"
    host = config.env("OLLAMA_HOST", "http://localhost:11434") or "http://localhost:11434"
    tag_names: list[str] = []
    try:
        import httpx

        r = httpx.get(f"{host}/api/tags", timeout=2.0)
        ollama_up = r.status_code == 200
        if ollama_up:
            tag_names = [m.get("name", "") for m in (r.json().get("models") or [])]
            # Match with or without an explicit :tag (e.g. qwen2.5 vs qwen2.5:7b).
            base = want_model.split(":")[0]
            model_present = any(
                t == want_model or t.split(":")[0] == base for t in tag_names
            )
    except Exception:
        ollama_up = False
    _ok(f"ollama server ({host})", ollama_up,
        "reachable" if ollama_up else "not running (heuristic fallback will be used)")
    _ok(f"ollama model '{want_model}'", model_present,
        "pulled" if model_present else (
            "not pulled; run: ollama pull " + want_model if ollama_up
            else "server down"))

    print("\nlaunchd services (informational):")
    _report_launchd()

    print("\nConfig files:")
    _ok("config/profile.yaml", paths.PROFILE_YAML.exists(), "git-ignored, your real data")
    _ok("config/profile.example.yaml", paths.PROFILE_EXAMPLE.exists())
    _ok("config/search.yaml", paths.SEARCH_YAML.exists())
    _ok("config/companies.yaml", paths.COMPANIES_YAML.exists())
    _ok(".env", paths.ENV_FILE.exists(), "git-ignored secrets")
    if paths.ENV_FILE.exists():
        mode = stat.S_IMODE(paths.ENV_FILE.stat().st_mode)
        perms_ok = (mode & 0o077) == 0  # no group/other read/write/execute
        _ok(".env permissions (600 expected)", perms_ok,
            oct(mode) if perms_ok else f"{oct(mode)} -- run: chmod 600 .env")

    print("\nData:")
    _ok("data/master_resume.pdf", paths.MASTER_RESUME_PDF.exists())
    _ok("data/master_resume.json", paths.MASTER_RESUME_JSON.exists(), "run: careerops source builds DB")
    _ok("data/career.db", paths.DB_PATH.exists())

    print("\nSafety:")
    print(f"[{'ON ' if paths.KILL_SWITCH.exists() else 'off'}] kill-switch file "
          f"({paths.KILL_SWITCH}) — submits blocked when present")
