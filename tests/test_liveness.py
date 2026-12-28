import time

import httpx

from careerops import liveness


class _Row(dict):
    def keys(self):
        return super().keys()


def test_stale_job_is_not_open():
    old = _Row(last_seen=time.time() - 40 * 86400, url="https://x")
    ok, why = liveness.posting_open(old)
    assert not ok and "not seen" in why


def test_404_is_closed(monkeypatch):
    def fake_get(self, url):
        return httpx.Response(404, request=httpx.Request("GET", url))
    monkeypatch.setattr(httpx.Client, "get", fake_get)
    assert liveness.check_url("https://jobs.lever.co/x/1") == "closed"


def test_lever_not_found_text_is_closed(monkeypatch):
    def fake_get(self, url):
        return httpx.Response(200, text="Sorry, we couldn't find anything here",
                              request=httpx.Request("GET", url))
    monkeypatch.setattr(httpx.Client, "get", fake_get)
    assert liveness.check_url("https://jobs.lever.co/x/1") == "closed"


def test_network_error_is_unknown_not_closed(monkeypatch):
    def boom(self, url):
        raise httpx.ConnectError("down")
    monkeypatch.setattr(httpx.Client, "get", boom)
    assert liveness.check_url("https://x") == "unknown"
    fresh = _Row(last_seen=time.time(), url="https://x")
    assert liveness.posting_open(fresh)[0] is True
