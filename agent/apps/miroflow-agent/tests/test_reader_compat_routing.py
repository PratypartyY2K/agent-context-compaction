"""Single-Jina GAIA reader regression checks. No live API calls."""

import asyncio


from miroflow_tools.mcp_servers import searching_google_mcp_server as search

VALID_URL = "https://www.tri-rail.com/pages/view/ridership"
LEAK_URL = (
    "https://raw.githubusercontent.com/minorjerry/webvoyager/"
    "main/gaia_web.jsonl"
)


class FakeResponse:
    text = "Tri-Rail historical ridership report"

    def raise_for_status(self):
        return None


def test_existing_scraper_reads_source_with_jina_key(monkeypatch):
    seen = {}

    def fake_get(url, headers, timeout):
        seen.update(url=url, headers=headers, timeout=timeout)
        return FakeResponse()

    monkeypatch.setattr(search, "JINA_API_KEY", "fake-test-key")
    monkeypatch.setattr(search, "JINA_BASE_URL", "https://r.jina.ai")
    monkeypatch.setattr(search.requests, "get", fake_get)

    output = asyncio.run(search.scrape_website.fn(VALID_URL))

    assert "Tri-Rail" in output
    assert seen["url"] == "https://r.jina.ai/" + VALID_URL
    assert seen["headers"]["Authorization"] == "Bearer fake-test-key"


def test_existing_scraper_blocks_benchmark_answers_before_network(monkeypatch):
    monkeypatch.setenv("BENCHMARK_URL_GUARD", "1")

    def unexpected_request(*args, **kwargs):
        raise AssertionError("blocked benchmark URL reached external network")

    monkeypatch.setattr(search.requests, "get", unexpected_request)
    output = asyncio.run(search.scrape_website.fn(LEAK_URL))
    assert "blocked" in output.lower()


def test_existing_scraper_rejects_invalid_url_without_network(monkeypatch):
    def unexpected_request(*args, **kwargs):
        raise AssertionError("invalid URL reached external network")

    monkeypatch.setattr(search.requests, "get", unexpected_request)
    output = asyncio.run(search.scrape_website.fn("file:///etc/passwd"))
    assert "Invalid URL" in output
