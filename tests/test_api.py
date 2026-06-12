"""FastAPI surface: the same offline pipeline behind HTTP endpoints."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from sec_filings_analyst.api import create_app
from sec_filings_analyst.config import Settings

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "edgar"


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    app = create_app(
        data_dir=tmp_path_factory.mktemp("api-ws"),
        source="fixtures",
        fixtures_dir=FIXTURES_DIR,
        settings=Settings.from_env(env={}),  # fully offline defaults
    )
    return TestClient(app)


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_fetch_then_parse_then_diff_then_report(client: TestClient) -> None:
    for year in (2024, 2025):
        fetched = client.post("/filings/fetch", json={"ticker": "MRID", "year": year})
        assert fetched.status_code == 200, fetched.text
        assert fetched.json()["form"] == "10-K"

        parsed = client.post("/filings/parse", json={"ticker": "MRID", "year": year})
        assert parsed.status_code == 200, parsed.text
        items = {row["item"]: row for row in parsed.json()}
        assert set(items) == {"1", "1A", "7", "7A", "8"}
        assert all(row["confidence"] > 0.8 for row in items.values())

    diffed = client.post(
        "/diff", json={"ticker": "MRID", "prior_year": 2024, "current_year": 2025}
    )
    assert diffed.status_code == 200, diffed.text
    statuses = [change["status"] for change in diffed.json()["changes"]]
    assert statuses.count("added") == 1
    assert statuses.count("removed") == 1
    assert statuses.count("modified") == 2
    assert statuses.count("unchanged") == 5

    markdown = client.post(
        "/report", json={"ticker": "MRID", "prior_year": 2024, "current_year": 2025}
    )
    assert markdown.status_code == 200
    assert markdown.headers["content-type"].startswith("text/markdown")
    assert "Meridian Industrial Corp" in markdown.text

    html = client.post(
        "/report?fmt=html",
        json={"ticker": "MRID", "prior_year": 2024, "current_year": 2025},
    )
    assert html.status_code == 200
    assert html.headers["content-type"].startswith("text/html")
    assert 'class="badge added"' in html.text


def test_unknown_ticker_maps_to_404(client: TestClient) -> None:
    response = client.post("/filings/fetch", json={"ticker": "ZZZZ", "year": 2024})
    assert response.status_code == 404
    assert "not in EDGAR company table" in response.json()["detail"]


def test_parse_without_fetch_maps_to_409(client: TestClient) -> None:
    response = client.post("/filings/parse", json={"ticker": "AAPL", "year": 2024})
    assert response.status_code == 409
    assert "sfa fetch" in response.json()["detail"]


def test_extra_fields_are_rejected(client: TestClient) -> None:
    response = client.post(
        "/filings/fetch", json={"ticker": "MRID", "year": 2024, "surprise": True}
    )
    assert response.status_code == 422  # StrictModel: extra="forbid"


def test_invalid_year_is_rejected(client: TestClient) -> None:
    response = client.post("/filings/fetch", json={"ticker": "MRID", "year": 1900})
    assert response.status_code == 422


def test_invalid_report_format_is_rejected(client: TestClient) -> None:
    response = client.post(
        "/report?fmt=pdf", json={"ticker": "MRID", "prior_year": 2024, "current_year": 2025}
    )
    assert response.status_code == 422
