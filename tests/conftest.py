"""Global pytest fixtures.

CRITICAL SAFETY FIXTURE: `_isolate_careerops_data` below is autouse (applies
to every single test, with zero opt-in required) and redirects every
`careerops.paths` location that holds mutable runtime state -- the SQLite DB,
the resumes/logs directories, the cross-process run lock, the verification-
code handoff file, and the kill-switch marker -- to a fresh, throwaway
directory under pytest's per-test `tmp_path`.

Why this exists: before this fixture, tests that exercised
`db.mark_submit_clicked` / `orchestrate.apply_one` / `drive_form`'s live path
(anything that doesn't go out of its way to pass an explicit db_path) fell
through to `paths.DB_PATH`'s default, which resolves to the REAL
`data/career.db` at the repo root. That happened for real: a test run wrote
bogus `submit_clicked` rows against a real Anthropic job, and those rows then
leaked into the owner's real daily digest email. This fixture makes that
class of bug structurally impossible: every test starts from a DB/lock/file
tree that does not exist until the test creates it, and is thrown away
(via pytest's own tmp_path cleanup) once the test ends.

This works because every module that consumes these paths (careerops.db,
careerops.guardrails, careerops.apply._driver, careerops.verify_code, ...)
reads the `paths.X` attribute at call time (e.g. `paths.DB_PATH`,
`paths.DATA_DIR / ".run.lock"`) rather than caching a copy at import time, so
monkeypatching the attributes on the `careerops.paths` module object here is
sufficient to redirect every downstream caller for the duration of the test.
"""

from __future__ import annotations

import imaplib
import smtplib

import pytest

from careerops import paths


class RealNetworkBlocked(RuntimeError):
    """Raised if any test code ever reaches a real smtplib/imaplib connection.

    This is a loud, structural failure by design: a test that hits this is
    trying to talk to a real mail server and MUST be fixed (mock
    ``smtplib.SMTP`` / clear creds explicitly), not silently allowed through.
    """


class _NoNetworkSMTP:
    """Global safety-net double for ``smtplib.SMTP`` / ``smtplib.SMTP_SSL``
    and ``imaplib.IMAP4_SSL``: constructing it always raises instead of
    opening a socket. A test that wants to exercise the real send/read
    codepath patches ``smtplib.SMTP`` (or ``digest.smtplib.SMTP`` -- the same
    module object) with its own recording fake (see ``_FakeSMTP`` in
    tests/test_digest.py and tests/test_orchestrate.py) and sets fake creds
    via ``monkeypatch.setenv`` -- both simply override this session-wide
    default for that one test, exactly like any other monkeypatch.
    """

    def __init__(self, *args, **kwargs):
        raise RealNetworkBlocked(
            f"blocked a REAL {self.__class__.__name__} network connection "
            f"(args={args!r}) -- a test must mock smtplib.SMTP/SMTP_SSL "
            "(and set fake creds) to exercise a send/read path; it must "
            "never fall through to a real server"
        )


@pytest.fixture(autouse=True)
def _block_real_smtp(monkeypatch):
    """GLOBAL, belt-and-suspenders safety net: NO test may ever send a real
    email or read a real inbox, even one that forgets to mock SMTP/IMAP.

    Two independent layers here; either alone would be enough, but a real
    incident happened because neither existed:

    1. ``smtplib.SMTP`` / ``smtplib.SMTP_SSL`` / ``imaplib.IMAP4_SSL`` are
       patched to ``_NoNetworkSMTP``, which RAISES on construction instead of
       opening a socket. ``careerops.digest`` does ``import smtplib`` /
       ``import imaplib`` at module scope and calls e.g. ``smtplib.SMTP(...)``
       at call time, so patching the attribute on the shared module object
       here redirects every caller, including ``digest.smtplib.SMTP`` (same
       object) -- for the whole test session, no per-test opt-in required.
    2. The SMTP/IMAP credential env vars are cleared (set to ``""``), so
       ``careerops.digest._creds_ready()`` is False by default and
       ``send_email``/``fetch_verification_code`` short-circuit to a no-op
       BEFORE ever constructing an SMTP/IMAP object, for any test that
       doesn't explicitly opt in to the send path.

    A test that DOES want to exercise the real send codepath sets its own
    fake creds (``monkeypatch.setenv("SMTP_USERNAME", ...)`` etc, see
    ``_setup_send_creds`` in tests/test_digest.py / tests/test_orchestrate.py)
    and its own recording ``smtplib.SMTP`` double -- both are just later
    monkeypatch calls within that one test, which naturally win over (and are
    unwound before) this autouse fixture's defaults.

    Why this exists: a real pytest run sent ~10 real "Applied: ..." emails
    from the real Gmail account to the real inbox, because several
    run_pipeline/apply_one tests exercised the LIVE (dry_run=False)
    "submitted" outcome without mocking smtplib.SMTP or clearing creds --
    those tests picked up the REAL .env credentials via ``config.env()`` and
    dialed out to the real SMTP server. This fixture makes that entire class
    of leak structurally impossible: even a test that forgets to mock SMTP
    now fails loudly (``RealNetworkBlocked``) instead of silently sending.
    """
    for key in (
        "SMTP_USERNAME", "SMTP_APP_PASSWORD", "SMTP_HOST", "SMTP_PORT",
        "DIGEST_TO", "IMAP_USERNAME", "IMAP_APP_PASSWORD", "IMAP_HOST",
        "IMAP_PORT",
    ):
        monkeypatch.setenv(key, "")
    monkeypatch.setattr(smtplib, "SMTP", _NoNetworkSMTP)
    monkeypatch.setattr(smtplib, "SMTP_SSL", _NoNetworkSMTP)
    monkeypatch.setattr(imaplib, "IMAP4_SSL", _NoNetworkSMTP)


@pytest.fixture(autouse=True)
def _isolate_careerops_data(tmp_path, monkeypatch):
    """Redirect all careerops data paths (DB, resumes, logs, run lock,
    verification-code file, kill switch) to a per-test tmp_path.

    Autouse: every test gets this for free, no import or opt-in needed. A
    test that needs the real repo `config/` files (profile.yaml etc.) is
    unaffected -- only the *data* paths listed in `paths.py` are redirected,
    never `CONFIG_DIR`/`PROFILE_YAML`/`SEARCH_YAML`/`COMPANIES_YAML`.
    """
    data_dir = tmp_path / "data"

    monkeypatch.setattr(paths, "DATA_DIR", data_dir)
    monkeypatch.setattr(paths, "DB_PATH", data_dir / "career.db")
    monkeypatch.setattr(paths, "RESUMES_DIR", data_dir / "resumes")
    monkeypatch.setattr(paths, "LOGS_DIR", data_dir / "logs")
    monkeypatch.setattr(paths, "VERIFICATION_CODE_FILE", data_dir / "verification_code.txt")
    # KILL_SWITCH is normally anchored at the repo ROOT (not under DATA_DIR) --
    # redirect it too, so no test can ever create/observe the real STOP file.
    monkeypatch.setattr(paths, "KILL_SWITCH", tmp_path / "STOP")
    # Phase-2 abstention gate's calibrated model (see apply/conformal.py):
    # redirect it too, and clear its lru_cache both before AND after the
    # test, so no test can ever read the real data/abstention_model.json (or
    # leak a cached ConformalModel into a later test that expects no model).
    monkeypatch.setattr(paths, "MODEL_PATH", data_dir / "abstention_model.json")
    from careerops.apply import conformal

    conformal.load_model.cache_clear()

    # Hard stop: nothing under pytest may resolve into the real data dir (db.connect also
    # refuses to open the real career.db while PYTEST_CURRENT_TEST is set).
    real = (paths.ROOT / "data").resolve()
    for attr in ("DATA_DIR", "DB_PATH", "RESUMES_DIR", "LOGS_DIR"):
        got = getattr(paths, attr).resolve()
        assert got != real and real not in got.parents, f"paths.{attr} still points at the real data dir"

    yield data_dir

    conformal.load_model.cache_clear()


@pytest.fixture(autouse=True)
def _reset_verify_code_consumed_registry():
    """Clear ``verify_code``'s process-wide consumed-code registry before AND
    after every test.

    That registry (``_RUN_CONSUMED_CODE_IDS``, see verify_code.py) is
    deliberately module-level/process-wide so it spans an entire apply batch
    in production (many jobs applied sequentially in one process) -- but that
    same persistence would leak a "consumed" message identity from one test
    into an unrelated later test in the same pytest process without this
    reset.
    """
    from careerops import verify_code

    verify_code.reset_consumed_code_ids()
    yield
    verify_code.reset_consumed_code_ids()


@pytest.fixture(autouse=True)
def _no_real_liveness_http(request, monkeypatch):
    """Posting-liveness checks never hit the network in tests: report 'open'
    unless a test (test_liveness.py) exercises the real function."""
    if request.module.__name__.endswith("test_liveness"):
        return
    from careerops import liveness
    monkeypatch.setattr(liveness, "check_url", lambda url, timeout=15.0: "open")


@pytest.fixture(autouse=True)
def _no_real_essay_calls(request, monkeypatch):
    """Essay answers never call Claude in tests unless test_essay.py drives it."""
    if request.module.__name__.endswith("test_essay"):
        return
    from careerops import essay
    monkeypatch.setattr(essay, "write", lambda job, label, force=False: None)


@pytest.fixture(autouse=True)
def _no_real_jd_fetch(request, monkeypatch):
    """Full-posting fetches never hit the network in tests."""
    if request.module.__name__.endswith("test_jd_full"):
        return
    from careerops import jd_full
    monkeypatch.setattr(jd_full, "fetch_page_text", lambda url, timeout=20.0: "")


@pytest.fixture(autouse=True)
def _night_mode_by_default(request, monkeypatch):
    """Fit rules depend on Eastern time (night = top candidates only). Tests run
    under the night rules unless test_fit_modes.py drives the clock itself."""
    if request.module.__name__.endswith("test_fit_modes"):
        return
    from careerops import fit
    monkeypatch.setattr(fit, "mode", lambda now=None: "night")


@pytest.fixture(autouse=True)
def _no_real_http_get(monkeypatch):
    """``httpx.get`` never reaches the network in tests (outreach team-page guesses
    used to resolve www.acme.com for real). A test that needs a response patches it
    itself, which simply replaces this stub."""
    import httpx

    def _blocked(url, *a, **k):
        raise httpx.ConnectError(f"network blocked in tests: {url}")
    monkeypatch.setattr(httpx, "get", _blocked)
    monkeypatch.setattr(httpx.Client, "stream", _blocked)
