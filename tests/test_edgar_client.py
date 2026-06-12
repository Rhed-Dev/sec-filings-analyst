"""EDGAR client and service tests: fixtures for parsing, MockTransport for HTTP.

The fixture source and the HTTP client implement the same `FilingSource`
protocol, so `EdgarService` is exercised exactly as it runs in production —
just against committed files instead of sec.gov.
"""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from sec_filings_analyst.edgar.cache import ResponseCache
from sec_filings_analyst.edgar.client import EdgarHttpClient, FixtureFilingSource
from sec_filings_analyst.edgar.ratelimit import RateLimiter
from sec_filings_analyst.edgar.service import (
    EdgarService,
    FilingNotFoundError,
    TickerNotFoundError,
)


@pytest.fixture
def service(fixtures_dir: Path) -> EdgarService:
    return EdgarService(FixtureFilingSource(fixtures_dir))


# -- ticker -> CIK resolution -------------------------------------------------


def test_resolves_ticker_to_padded_cik(service: EdgarService) -> None:
    company = service.resolve_company("mrid")
    assert company.cik == "0000123456"
    assert company.ticker == "MRID"
    assert company.name == "Meridian Industrial Corp"


def test_unknown_ticker_raises(service: EdgarService) -> None:
    with pytest.raises(TickerNotFoundError):
        service.resolve_company("ZZZZ")


# -- submissions index --------------------------------------------------------


def test_lists_only_requested_form(service: EdgarService) -> None:
    company = service.resolve_company("MRID")
    filings = service.list_filings(company, form="10-K")
    assert [f.fiscal_year for f in filings] == [2025, 2024]
    assert all(f.form == "10-K" for f in filings)  # 10-Qs filtered out


def test_document_url_follows_edgar_archive_layout(service: EdgarService) -> None:
    company = service.resolve_company("MRID")
    ref = service.find_filing(company, form="10-K", fiscal_year=2025)
    assert ref.document_url == (
        "https://www.sec.gov/Archives/edgar/data/123456/"
        "000012345626000015/mrid-20251231.htm"
    )


def test_missing_year_raises(service: EdgarService) -> None:
    company = service.resolve_company("MRID")
    with pytest.raises(FilingNotFoundError):
        service.find_filing(company, form="10-K", fiscal_year=2019)


def test_downloads_document_bytes(service: EdgarService) -> None:
    company = service.resolve_company("MRID")
    ref = service.find_filing(company, form="10-K", fiscal_year=2024)
    content = service.download(ref)
    assert b"MERIDIAN INDUSTRIAL CORP" in content


def test_fixture_source_rejects_unmapped_url(fixtures_dir: Path) -> None:
    source = FixtureFilingSource(fixtures_dir)
    with pytest.raises(FileNotFoundError):
        source.fetch("https://www.sec.gov/not-in-manifest.json")


# -- HTTP client behaviour (MockTransport: still fully offline) ---------------


class _NoSleepLimiter(RateLimiter):
    def __init__(self) -> None:
        super().__init__(1000.0, clock=lambda: 0.0, sleep=lambda _s: None)


def _client(tmp_path: Path, transport: httpx.MockTransport) -> EdgarHttpClient:
    return EdgarHttpClient(
        "Test Suite test@example.com",
        ResponseCache(tmp_path / "cache"),
        transport=transport,
        sleep=_NoSleepLimiter(),
    )


def test_sends_declared_user_agent(tmp_path: Path) -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers["User-Agent"])
        return httpx.Response(200, content=b"ok")

    client = _client(tmp_path, httpx.MockTransport(handler))
    client.fetch("https://www.sec.gov/files/company_tickers.json")
    assert seen == ["Test Suite test@example.com"]


def test_second_fetch_served_from_disk_cache(tmp_path: Path) -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, content=b"payload")

    client = _client(tmp_path, httpx.MockTransport(handler))
    url = "https://www.sec.gov/files/company_tickers.json"
    assert client.fetch(url) == b"payload"
    assert client.fetch(url) == b"payload"
    assert calls == 1
    assert client.fetch(url, refresh=True) == b"payload"
    assert calls == 2


def test_retries_on_429_then_succeeds(tmp_path: Path) -> None:
    statuses = iter([429, 503, 200])

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(next(statuses), content=b"done")

    client = _client(tmp_path, httpx.MockTransport(handler))
    assert client.fetch("https://data.sec.gov/submissions/CIK0000123456.json") == b"done"


def test_gives_up_after_max_retries(tmp_path: Path) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    client = _client(tmp_path, httpx.MockTransport(handler))
    with pytest.raises(RuntimeError, match="after retries"):
        client.fetch("https://www.sec.gov/files/company_tickers.json")


def test_does_not_retry_client_errors(tmp_path: Path) -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(404)

    client = _client(tmp_path, httpx.MockTransport(handler))
    with pytest.raises(httpx.HTTPStatusError):
        client.fetch("https://www.sec.gov/files/nope.json")
    assert calls == 1


def test_blank_user_agent_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="User-Agent"):
        EdgarHttpClient("   ", ResponseCache(tmp_path / "cache"))
