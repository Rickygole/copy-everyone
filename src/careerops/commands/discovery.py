"""Small helpers used by the Chrome skills.

* ``careerops add-urls``: job-board URLs found by the /find-jobs skill (Google
  results read in the dedicated Chrome profile) -> new ATS boards merged into
  config/companies.yaml; the normal ``source`` run then fetches their postings
  through the public ATS APIs (no scraping of the result pages themselves).
* ``careerops log-nav``: the apply-chrome skill logs every page it opens for a
  job, so the job page shows exactly where the browser went.
"""
from __future__ import annotations

import json
import sys
from urllib.parse import urlparse

import click

from .. import db, pipeline


def register(main: click.Group) -> None:
    @main.command("add-urls")
    @click.argument("urls", nargs=-1)
    @click.option("--stdin", "from_stdin", is_flag=True, help="Read URLs, one per line, from stdin.")
    @click.option("--dry-run", is_flag=True, help="Show what would be added; write nothing.")
    def add_urls_cmd(urls, from_stdin, dry_run):
        """Merge ATS boards found in URLS into config/companies.yaml."""
        from .. import config, discover_companies
        from ..sources import websearch

        items = list(urls)
        if from_stdin:
            items += [ln.strip() for ln in sys.stdin if ln.strip()]
        refs = websearch.extract_ats_tokens(items)
        have = discover_companies._existing_tokens(config.companies())
        new = [{"name": discover_companies._title_from_token(r["token"]), "ats": r["ats"],
                "token": r["token"], "tags": ["discovered", "chrome-search"]}
               for r in refs if (r["ats"], r["token"]) not in have]
        added = 0 if dry_run or not new else discover_companies.merge_into_companies_yaml(new)
        click.echo(json.dumps({"urls": len(items), "boards_found": len(refs),
                               "new": [f"{c['ats']}:{c['token']}" for c in new],
                               "added": added, "dry_run": dry_run}))

    @main.command("add-companies")
    @click.argument("names", nargs=-1)
    @click.option("--stdin", "from_stdin", is_flag=True, help="Read company names, one per line.")
    @click.option("--dry-run", is_flag=True)
    def add_companies_cmd(names, from_stdin, dry_run):
        """Company NAMES (e.g. read off Google Jobs, whose apply links go to
        aggregators) -> the company's own Greenhouse/Ashby/Lever board. A board
        is accepted only when that ATS's public API returns at least one live
        posting for the slug; otherwise the name is reported as not found."""
        from .. import config, discover_companies

        items = list(names)
        if from_stdin:
            items += [ln.strip() for ln in sys.stdin if ln.strip()]
        have = discover_companies._existing_tokens(config.companies())
        found, missing, new = [], [], []
        for name in dict.fromkeys(items):
            ref = resolve_board(name)
            if not ref:
                missing.append(name)
                continue
            found.append(f"{ref[0]}:{ref[1]}")
            if ref not in have:
                new.append({"name": name, "ats": ref[0], "token": ref[1],
                            "tags": ["discovered", "company-name"]})
                have.add(ref)
        added = 0 if dry_run or not new else discover_companies.merge_into_companies_yaml(new)
        click.echo(json.dumps({"names": len(items), "found": found, "not_found": missing,
                               "new": [f"{c['ats']}:{c['token']}" for c in new],
                               "added": added, "dry_run": dry_run}))

    @main.command("add-from-lists")
    @click.option("--dry-run", is_flag=True)
    def add_from_lists_cmd(dry_run):
        """Free, keyless discovery: read public, daily-updated job lists on
        GitHub (search.yaml job_lists) and merge the company job boards they
        link to into config/companies.yaml. Postings are then fetched through
        the public ATS APIs by `careerops source`."""
        import re

        import httpx

        from .. import config, discover_companies
        from ..sources import websearch

        lists = config.search().get("job_lists") or []
        urls: list[str] = []
        errors = []
        for u in lists:
            try:
                r = httpx.get(u, timeout=30, follow_redirects=True)
                r.raise_for_status()
                urls += re.findall(r"https?://[^\s\"'<>()]+", r.text)
            except httpx.HTTPError as e:
                errors.append(f"{u}: {type(e).__name__}")
        refs = websearch.extract_ats_tokens(urls)
        have = discover_companies._existing_tokens(config.companies())
        new = [{"name": discover_companies._title_from_token(r["token"]), "ats": r["ats"],
                "token": r["token"], "tags": ["discovered", "github-list"]}
               for r in refs if (r["ats"], r["token"]) not in have]
        added = 0 if dry_run or not new else discover_companies.merge_into_companies_yaml(new)
        click.echo(json.dumps({"lists": len(lists), "boards_found": len(refs),
                               "new": len(new), "added": added, "errors": errors}))

    @main.command("log-nav")
    @click.argument("job_id", type=int)
    @click.argument("url")
    def log_nav_cmd(job_id, url):
        """Record that the browser opened URL while working on JOB_ID."""
        p = urlparse(url)
        if p.scheme not in ("http", "https") or not p.netloc:
            raise click.UsageError("url must be http(s)")
        with db.connect() as conn:
            pipeline.log_event(conn, job_id, "nav", url[:500])
        click.echo("ok")


def _slugs(name: str) -> list[str]:
    import re
    base = re.sub(r"\b(inc|llc|ltd|corp|corporation|co|company|labs?|technologies|technology|ai)\b\.?",
                  " ", name.lower())
    words = re.findall(r"[a-z0-9]+", base) or re.findall(r"[a-z0-9]+", name.lower())
    full = re.findall(r"[a-z0-9]+", name.lower())
    out = ["".join(words), "-".join(words), "".join(full), "-".join(full)]
    if full and full[-1] == "ai":
        out.append("".join(full[:-1]) + "ai")
    return [s for s in dict.fromkeys(out) if s]


def resolve_board(name: str) -> tuple[str, str] | None:
    """(ats, token) for a company's own public board, verified by a live API
    response with at least one posting; None when nothing answers."""
    import httpx

    apis = [
        ("greenhouse", "https://boards-api.greenhouse.io/v1/boards/{}/jobs",
         lambda j: j.get("jobs")),
        ("ashby", "https://api.ashbyhq.com/posting-api/job-board/{}",
         lambda j: j.get("jobs")),
        ("lever", "https://api.lever.co/v0/postings/{}?mode=json&limit=1",
         lambda j: j if isinstance(j, list) else None),
    ]
    with httpx.Client(timeout=15, follow_redirects=True,
                      headers={"User-Agent": "careerops-board-check"}) as c:
        for slug in _slugs(name):
            for ats, url, jobs in apis:
                try:
                    r = c.get(url.format(slug))
                    if r.status_code == 200 and jobs(r.json()):
                        return ats, slug
                except (httpx.HTTPError, ValueError):
                    continue
    return None
