"""Web-search company discovery — the pluggable bridge that lets SOURCING span
the whole web instead of a hand-maintained board list.

Design
------
Discovery is a two-step, HTTP-based pipeline:

    role queries + locations  --(SearchProvider)-->  result URLs
    result URLs               --(extract_ats_tokens)-->  (ats, token) pairs

The discovered ATS board tokens are merged into ``config/companies.yaml`` (see
``discover_companies.py``) and thereafter fetched by the *reliable* Greenhouse /
Lever / Ashby JSON clients. So the web-search layer only WIDENS discovery; the
actual job pull and the downstream APPLY path still ride the stable ATS APIs.

Pluggable provider
------------------
``SearchProvider`` is a tiny interface with two implementations:

* ``HttpSearchProvider`` — hits a real search endpoint when ``SEARCH_API_KEY``
  is configured (Serper.dev-style JSON by default; endpoint/result-path are
  overridable via env so Google CSE / Brave / SerpAPI can be dropped in).
* ``NoopSearchProvider`` — the graceful fallback when no key is set. It logs
  ``web search disabled: set SEARCH_API_KEY`` once and returns no results, so a
  keyless run silently falls back to the seeded board list.

``get_provider()`` picks the right one from the environment.

HONEST LIMIT: real web discovery REQUIRES a search API key. Without one the
system still works, but only against the companies already in companies.yaml.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from .base import BROWSER_UA, post_json

log = logging.getLogger("careerops.websearch")

# ATS board hosts we can turn a search hit into a reliable JSON fetch for.
# Each maps a URL host+path to (ats_name, token). Tokens are the board slug.
_ATS_URL_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    # job-boards.greenhouse.io/<tok>  and  boards.greenhouse.io/<tok>
    ("greenhouse", re.compile(r"https?://(?:job-boards|boards)\.greenhouse\.io/([A-Za-z0-9_-]+)")),
    # embedded boards-api form sometimes shows up in results
    ("greenhouse", re.compile(r"https?://boards-api\.greenhouse\.io/v1/boards/([A-Za-z0-9_-]+)")),
    # jobs.lever.co/<tok>
    ("lever", re.compile(r"https?://jobs\.lever\.co/([A-Za-z0-9_-]+)")),
    # jobs.ashbyhq.com/<tok>
    ("ashby", re.compile(r"https?://jobs\.ashbyhq\.com/([A-Za-z0-9_-]+)")),
]

# Slugs that are never a real company board (nav/util paths on those hosts).
_TOKEN_BLOCKLIST = {
    "jobs", "job", "careers", "search", "embed", "v1", "boards", "api",
    "share", "job-boards", "posting-api", "www", "app",
}


def extract_ats_tokens(urls: list[str]) -> list[dict[str, str]]:
    """Parse a list of result URLs into deduped {ats, token} board references.

    This is the core, network-free heuristic that turns arbitrary web-search
    results into fetchable ATS boards. Tested directly against saved fixtures.
    """
    seen: set[tuple[str, str]] = set()
    out: list[dict[str, str]] = []
    for url in urls:
        if not url:
            continue
        for ats, pat in _ATS_URL_PATTERNS:
            for m in pat.finditer(url):
                token = m.group(1).strip().lower()
                if not token or token in _TOKEN_BLOCKLIST:
                    continue
                key = (ats, token)
                if key in seen:
                    continue
                seen.add(key)
                out.append({"ats": ats, "token": token})
    return out


def build_queries(search_cfg: dict[str, Any]) -> list[str]:
    """Build web-search query strings from role families + allowed locations.

    Produces one query per (role family x ATS host) so results surface real ATS
    board URLs we can parse. Locations are folded in as a hint term.
    """
    roles = search_cfg.get("role_families") or search_cfg.get("include_title_keywords") or []
    # Keep the query set small and high-signal.
    roles = [str(r) for r in roles][:8]
    loc = search_cfg.get("location") or {}
    countries = loc.get("countries_allowed") or ["United States"]
    loc_hint = "United States" if any("United States" in str(c) for c in countries) else "remote"

    # Host hints steer the search engine toward parseable ATS result URLs.
    host_hints = [
        "job-boards.greenhouse.io",
        "jobs.lever.co",
        "jobs.ashbyhq.com",
    ]
    queries: list[str] = []
    for role in roles:
        for host in host_hints:
            queries.append(f'"{role}" {loc_hint} site:{host}')
    return queries


class SearchProvider:
    """Pluggable web-search backend. Returns result URLs for a query string."""

    name = "base"

    def search(self, query: str, num_results: int = 10) -> list[str]:  # noqa: ARG002
        raise NotImplementedError

    @property
    def enabled(self) -> bool:
        return True


class NoopSearchProvider(SearchProvider):
    """Graceful fallback used when no SEARCH_API_KEY is configured."""

    name = "noop"
    _warned = False

    def __init__(self) -> None:
        if not NoopSearchProvider._warned:
            log.warning("web search disabled: set SEARCH_API_KEY")
            NoopSearchProvider._warned = True

    @property
    def enabled(self) -> bool:
        return False

    def search(self, query: str, num_results: int = 10) -> list[str]:  # noqa: ARG002
        return []


def extract_result_urls(data: Any, result_path: str = "organic", link_key: str = "link"
                        ) -> list[str]:
    """Pull result URLs out of a search-API JSON response.

    Kept as a pure function (no network) so the parsing is unit-testable against
    saved sample responses. ``result_path`` names the list of results and
    ``link_key`` the field holding each URL — both overridable so the same code
    handles Serper (organic/link), Google CSE (items/link), Brave, etc.
    """
    if not isinstance(data, dict):
        return []
    results = data.get(result_path)
    if not isinstance(results, list):
        return []
    urls: list[str] = []
    for item in results:
        if isinstance(item, dict):
            link = item.get(link_key)
            if isinstance(link, str) and link.startswith("http"):
                urls.append(link)
    return urls


class HttpSearchProvider(SearchProvider):
    """Real HTTP search via a configurable JSON search endpoint.

    Defaults target Serper.dev (POST {q, num} with an ``X-API-KEY`` header,
    responses shaped ``{"organic": [{"link": ...}]}``). Override via env to point
    at another provider:

        SEARCH_API_KEY      required — enables the provider at all
        SEARCH_API_URL      default https://google.serper.dev/search
        SEARCH_API_RESULT_PATH  default "organic"  (e.g. "items" for Google CSE)
        SEARCH_API_LINK_KEY     default "link"
    """

    name = "http"

    def __init__(self, api_key: str, endpoint: str | None = None,
                 result_path: str = "organic", link_key: str = "link") -> None:
        self.api_key = api_key
        self.endpoint = endpoint or "https://google.serper.dev/search"
        self.result_path = result_path
        self.link_key = link_key

    def search(self, query: str, num_results: int = 10) -> list[str]:
        headers = {"X-API-KEY": self.api_key, "User-Agent": BROWSER_UA}
        try:
            data = post_json(self.endpoint, {"q": query, "num": num_results}, headers=headers)
        except Exception as e:  # network / auth / rate-limit — never abort the run
            log.warning("web search error for %r: %s: %s", query, type(e).__name__, e)
            return []
        return extract_result_urls(data, self.result_path, self.link_key)


def get_provider(env: dict[str, str] | None = None) -> SearchProvider:
    """Return the configured provider: HttpSearchProvider if a key is set, else Noop."""
    import os

    src = env if env is not None else os.environ
    key = (src.get("SEARCH_API_KEY") or "").strip()
    if not key or key.upper().startswith("TODO"):
        return NoopSearchProvider()
    endpoint = (src.get("SEARCH_API_URL") or "").strip() or None
    result_path = (src.get("SEARCH_API_RESULT_PATH") or "organic").strip()
    link_key = (src.get("SEARCH_API_LINK_KEY") or "link").strip()
    return HttpSearchProvider(key, endpoint, result_path, link_key)
