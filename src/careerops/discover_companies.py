"""Discover NEW companies + their ATS board tokens from across the web.

This is the discovery half of the "source spans the whole web, apply rides the
reliable ATS APIs" design:

    search.yaml roles/locations
        -> websearch.SearchProvider (real if SEARCH_API_KEY set, else no-op)
        -> result URLs
        -> websearch.extract_ats_tokens  (job-boards.greenhouse.io/<tok>,
                                          jobs.lever.co/<tok>, jobs.ashbyhq.com/<tok>)
        -> NEW {name, ats, token} rows merged into config/companies.yaml (deduped)

Everything merged here is later fetched by the existing greenhouse/lever/ashby
JSON clients, so newly discovered companies flow straight into the same reliable
pull + apply path as the hand-seeded ones.

Graceful by design: with no search key the provider is a no-op and this returns
zero new companies without error, leaving the seeded board list untouched.
"""

from __future__ import annotations

import logging
from typing import Any

from . import config, paths
from .sources import websearch
from .sources.base import polite_sleep

log = logging.getLogger("careerops.discover")


def _existing_tokens(companies: list[dict[str, Any]] | None) -> set[tuple[str, str]]:
    out: set[tuple[str, str]] = set()
    for c in companies or []:
        ats = str(c.get("ats", "")).lower()
        tok = str(c.get("token", "")).lower()
        if ats and tok:
            out.add((ats, tok))
    return out


def discover(provider: websearch.SearchProvider | None = None,
             search_cfg: dict[str, Any] | None = None,
             existing: list[dict[str, Any]] | None = None,
             num_results: int = 10,
             per_query_delay: float = 1.0,
             max_new: int = 50) -> list[dict[str, Any]]:
    """Run web-search discovery and return NEW company dicts (not yet persisted).

    Pure-ish: the only side effect is HTTP through ``provider``. Callers pass an
    explicit provider in tests (a stub) so no live network is touched.
    """
    provider = provider or websearch.get_provider()
    search_cfg = search_cfg if search_cfg is not None else config.search()
    existing = existing if existing is not None else config.companies()

    if not provider.enabled:
        # Noop provider already logged the "web search disabled" hint.
        return []

    have = _existing_tokens(existing)
    queries = websearch.build_queries(search_cfg)
    discovered: list[dict[str, Any]] = []
    seen_new: set[tuple[str, str]] = set()

    for q in queries:
        if len(discovered) >= max_new:
            break
        urls = provider.search(q, num_results=num_results)
        for ref in websearch.extract_ats_tokens(urls):
            key = (ref["ats"], ref["token"])
            if key in have or key in seen_new:
                continue
            seen_new.add(key)
            discovered.append({
                "name": _title_from_token(ref["token"]),
                "ats": ref["ats"],
                "token": ref["token"],
                "tags": ["discovered", "websearch"],
            })
            if len(discovered) >= max_new:
                break
        polite_sleep(per_query_delay)

    return discovered


def _title_from_token(token: str) -> str:
    """Best-effort human name from a board slug (mycompany-ai -> Mycompany Ai)."""
    return " ".join(part.capitalize() for part in token.replace("_", "-").split("-") if part) \
        or token


def _format_company_block(c: dict[str, Any], indent: str = "  ") -> str:
    """One list item, indented like the file's existing items (a mismatch nests
    the new items inside the previous company's last block list)."""
    import json as _json
    tags = c.get("tags") or []
    tags_str = "[" + ", ".join(str(t) for t in tags) + "]"
    return (
        f"{indent}- name: {_json.dumps(str(c['name']))}\n"
        f"{indent}  ats: {c['ats']}\n"
        f"{indent}  token: {c['token']}\n"
        f"{indent}  tags: {tags_str}\n"
    )


def _item_indent(text: str) -> str:
    import re as _re
    m = _re.search(r"(?m)^( *)- name:", text)
    return m.group(1) if m else "  "


def merge_into_companies_yaml(new_companies: list[dict[str, Any]], path=None) -> int:
    """Append newly discovered companies to companies.yaml, deduped.

    Appends list items at end-of-file (companies is the only top-level key, so
    this is valid YAML) to PRESERVE the file's curated comments. Returns the
    count actually written.
    """
    path = path or paths.COMPANIES_YAML
    existing = config.companies()
    have = _existing_tokens(existing)

    to_write = []
    for c in new_companies:
        key = (str(c.get("ats", "")).lower(), str(c.get("token", "")).lower())
        if not key[0] or not key[1] or key in have:
            continue
        have.add(key)
        to_write.append(c)

    if not to_write:
        return 0

    text = path.read_text(encoding="utf-8") if path.exists() else "companies:\n"
    if not text.endswith("\n"):
        text += "\n"
    indent = _item_indent(text)
    block = "\n# ---- Discovered (careerops discovery) ----\n"
    block += "".join(_format_company_block(c, indent) for c in to_write)
    new_text = text + block
    # Refuse to write a file that no longer parses to the expected list.
    import yaml as _yaml
    loaded = (_yaml.safe_load(new_text) or {}).get("companies") or []
    if len(loaded) != len(existing) + len(to_write):
        raise RuntimeError(f"companies.yaml merge would load {len(loaded)} companies, "
                           f"expected {len(existing) + len(to_write)}; not written")
    path.write_text(new_text, encoding="utf-8")
    config.companies.cache_clear()
    log.info("merged %d discovered companies into %s", len(to_write), path)
    return len(to_write)


def run_discovery(provider: websearch.SearchProvider | None = None,
                  persist: bool = True) -> dict[str, int]:
    """Discover + optionally persist. Returns {'found': x, 'added': y}."""
    found = discover(provider)
    added = merge_into_companies_yaml(found) if (persist and found) else 0
    return {"found": len(found), "added": added}
