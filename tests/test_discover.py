"""Company discovery: dedup against existing, merge into companies.yaml.

No live network — a stub SearchProvider returns canned URLs.
"""

from pathlib import Path

from careerops import config, discover_companies
from careerops.sources import websearch

FIX = Path(__file__).parent / "fixtures" / "sources"


class StubProvider(websearch.SearchProvider):
    def __init__(self, urls):
        self._urls = urls

    @property
    def enabled(self):
        return True

    def search(self, query, num_results=10):
        return self._urls


def test_discover_returns_new_companies_excluding_existing():
    provider = StubProvider([
        "https://job-boards.greenhouse.io/newco/jobs/1",
        "https://jobs.lever.co/anotherco/2",
        "https://job-boards.greenhouse.io/anthropic/jobs/9",  # already seeded
    ])
    search_cfg = {"role_families": ["Research Engineer"],
                  "location": {"countries_allowed": ["United States"]}}
    existing = [{"name": "Anthropic", "ats": "greenhouse", "token": "anthropic"}]
    found = discover_companies.discover(provider=provider, search_cfg=search_cfg,
                                        existing=existing, per_query_delay=0)
    tokens = {(c["ats"], c["token"]) for c in found}
    assert ("greenhouse", "newco") in tokens
    assert ("lever", "anotherco") in tokens
    assert ("greenhouse", "anthropic") not in tokens  # dedup vs existing
    # discovered rows carry a marker tag
    assert all("discovered" in c["tags"] for c in found)


def test_discover_noop_provider_returns_empty():
    found = discover_companies.discover(provider=websearch.NoopSearchProvider(),
                                        search_cfg={"role_families": ["X"]},
                                        existing=[], per_query_delay=0)
    assert found == []


def test_title_from_token():
    assert discover_companies._title_from_token("newco-ai") == "Newco Ai"
    assert discover_companies._title_from_token("quantumminds") == "Quantumminds"


def test_merge_into_companies_yaml(tmp_path, monkeypatch):
    yaml_path = tmp_path / "companies.yaml"
    yaml_path.write_text(
        "# curated header comment\n"
        "companies:\n"
        "  - name: Anthropic\n"
        "    ats: greenhouse\n"
        "    token: anthropic\n"
        "    tags: [frontier-lab]\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(config.paths, "COMPANIES_YAML", yaml_path)
    config.companies.cache_clear()

    new = [
        {"name": "Newco", "ats": "greenhouse", "token": "newco", "tags": ["discovered"]},
        {"name": "Anthropic", "ats": "greenhouse", "token": "anthropic",
         "tags": ["discovered"]},  # dup -> skipped
    ]
    added = discover_companies.merge_into_companies_yaml(new, path=yaml_path)
    assert added == 1

    text = yaml_path.read_text()
    assert "# curated header comment" in text  # comments preserved
    assert "token: newco" in text
    # exactly one anthropic entry
    assert text.count("token: anthropic") == 1

    config.companies.cache_clear()
    merged = config.companies()
    tokens = {(c["ats"], c["token"]) for c in merged}
    assert ("greenhouse", "newco") in tokens
    config.companies.cache_clear()


def test_merge_empty_is_noop(tmp_path, monkeypatch):
    yaml_path = tmp_path / "companies.yaml"
    yaml_path.write_text("companies:\n", encoding="utf-8")
    monkeypatch.setattr(config.paths, "COMPANIES_YAML", yaml_path)
    config.companies.cache_clear()
    assert discover_companies.merge_into_companies_yaml([], path=yaml_path) == 0
    config.companies.cache_clear()
