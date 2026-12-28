"""Central path resolution for the project.

Everything is anchored at the repo root so the code works no matter what the
current working directory is (important for launchd/cron runs).
"""

from __future__ import annotations

import os
from pathlib import Path

# src/careerops/paths.py -> repo root is three parents up.
ROOT = Path(__file__).resolve().parents[2]


def _root() -> Path:
    override = os.environ.get("CAREEROPS_ROOT")
    return Path(override).resolve() if override else ROOT


CONFIG_DIR = _root() / "config"
DATA_DIR = _root() / "data"
RESUMES_DIR = DATA_DIR / "resumes"
LOGS_DIR = DATA_DIR / "logs"

PROFILE_YAML = CONFIG_DIR / "profile.yaml"
PROFILE_EXAMPLE = CONFIG_DIR / "profile.example.yaml"
SEARCH_YAML = CONFIG_DIR / "search.yaml"
COMPANIES_YAML = CONFIG_DIR / "companies.yaml"
ENV_FILE = _root() / ".env"

DB_PATH = DATA_DIR / "career.db"
MASTER_RESUME_PDF = DATA_DIR / "master_resume.pdf"
MASTER_RESUME_JSON = DATA_DIR / "master_resume.json"

# Phase-2 abstention gate: the calibrated split/Mondrian-conformal model
# written by `careerops calibrate-abstention` (see apply/conformal.py) and
# read by apply/abstention.py's evaluate(). Derived from career.db -- not
# checked in (data/ is gitignored), same as the DB itself.
MODEL_PATH = DATA_DIR / "abstention_model.json"

# Attended-mode email verification-code handoff file. A human operator writes
# an emailed code into this file; the apply driver polls it. data/ is gitignored.
VERIFICATION_CODE_FILE = DATA_DIR / "verification_code.txt"

# Kill-switch: if this file exists, no submits (even in live mode) are allowed.
KILL_SWITCH = _root() / "STOP"


def ensure_dirs() -> None:
    for d in (DATA_DIR, RESUMES_DIR, LOGS_DIR, CONFIG_DIR):
        d.mkdir(parents=True, exist_ok=True)
