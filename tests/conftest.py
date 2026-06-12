"""Shared fixtures: parsed filings, offline providers, fixture paths.

Everything in this suite runs offline against committed fixtures — no
network, no API keys, no services.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from sec_filings_analyst.config import Settings
from sec_filings_analyst.edgar.client import FixtureFilingSource
from sec_filings_analyst.models import AnalysisReport, Section
from sec_filings_analyst.parsing.sections import parse_sections
from sec_filings_analyst.pipeline import (
    Workspace,
    build_analysis,
    fetch_filing,
    parse_filing,
)
from sec_filings_analyst.providers.embeddings import HashingEmbedding
from sec_filings_analyst.providers.llm import DeterministicLLM

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "edgar"

OFFLINE_SETTINGS = Settings(
    edgar_user_agent=None,
    edgar_rps=8.0,
    llm_base_url=None,
    llm_api_key=None,
    llm_model="offline",
    embeddings_base_url=None,
    embeddings_api_key=None,
    embeddings_model="offline",
)


@pytest.fixture(scope="session")
def fixtures_dir() -> Path:
    return FIXTURES_DIR


@pytest.fixture(scope="session")
def offline_settings() -> Settings:
    return OFFLINE_SETTINGS


@pytest.fixture(scope="session")
def embedder() -> HashingEmbedding:
    return HashingEmbedding()


@pytest.fixture(scope="session")
def fy2024_sections() -> dict[str, Section]:
    return parse_sections((FIXTURES_DIR / "mrid-20241231.htm").read_text())


@pytest.fixture(scope="session")
def fy2025_sections() -> dict[str, Section]:
    return parse_sections((FIXTURES_DIR / "mrid-20251231.htm").read_text())


@pytest.fixture(scope="session")
def analysis_workspace(tmp_path_factory: pytest.TempPathFactory) -> Workspace:
    """A workspace with both fixture 10-Ks fetched and parsed (offline)."""
    workspace = Workspace(tmp_path_factory.mktemp("workspace"))
    source = FixtureFilingSource(FIXTURES_DIR)
    for year in (2024, 2025):
        fetch_filing(workspace, source, "MRID", year)
        parse_filing(workspace, "MRID", year)
    return workspace


@pytest.fixture(scope="session")
def analysis_report(analysis_workspace: Workspace) -> AnalysisReport:
    """The full analyst bundle built end-to-end with offline providers."""
    return build_analysis(
        analysis_workspace, HashingEmbedding(), DeterministicLLM(), "MRID", 2024, 2025
    )
