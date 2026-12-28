"""Unit tests for FIX 12 (_driver._wait_for_submission_settle): an ADAPTIVE
poll replacing the old flat `page.wait_for_timeout(1500)` before capturing
page text/URL for `verify_submission`.

Pure -- a small fake Playwright ``page`` stand-in, no browser required.
"""

from careerops.apply import _driver


class _FakeSettlePage:
    """Simulates a page whose confirmation text appears only after
    `ok_after_waits` calls to `wait_for_timeout` have elapsed (i.e. an SPA
    that renders its "Thank you" confirmation a bit slowly)."""

    def __init__(self, ok_after_waits: int, confirms: bool = True):
        self.waits = 0
        self.ok_after_waits = ok_after_waits
        self.confirms = confirms
        self.url = "https://acme.example/apply"

    def wait_for_timeout(self, _ms):
        self.waits += 1

    def inner_text(self, _sel):
        if self.confirms and self.waits >= self.ok_after_waits:
            return "Thank you for applying! We have received your application."
        return "Apply to Acme"


def test_settle_breaks_early_once_confirmation_appears():
    """Confirmation renders after 2 polls (~1s in) -- must NOT burn the full
    ~8s budget once it's seen."""
    page = _FakeSettlePage(ok_after_waits=2)
    _driver._wait_for_submission_settle(page, page.url, "Apply to Acme")
    # 1 (minimum settle) + 1 more poll before the text is checked and found
    # confirmed == 2 total wait_for_timeout calls -- NOT the full ~15+ calls
    # a flat max-budget wait would take.
    assert page.waits == 2


def test_settle_gives_up_after_max_budget_when_never_confirmed():
    """A genuinely unconfirmed submit must still stop -- never hang forever --
    once the ~8s adaptive budget is exhausted."""
    page = _FakeSettlePage(ok_after_waits=10_000, confirms=False)
    _driver._wait_for_submission_settle(page, page.url, "Apply to Acme")
    # _SETTLE_MIN_MS (1) + (_SETTLE_MAX_MS - _SETTLE_MIN_MS) / _SETTLE_POLL_MS
    # polls = 1 + 15 = 16 total wait_for_timeout calls at the default 500ms
    # granularity over an 8000ms budget.
    expected = 1 + (_driver._SETTLE_MAX_MS - _driver._SETTLE_MIN_MS) // _driver._SETTLE_POLL_MS
    assert page.waits == expected


def test_settle_honors_minimum_even_on_immediate_confirmation():
    """Even a confirmation that would already be visible at t=0 must still
    wait the minimum settle once before the first check (never a 0ms read)."""
    page = _FakeSettlePage(ok_after_waits=0)
    _driver._wait_for_submission_settle(page, page.url, "Apply to Acme")
    assert page.waits >= 1
