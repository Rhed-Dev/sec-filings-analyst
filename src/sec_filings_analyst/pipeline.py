"""Pipeline orchestration shared by the CLI and the API.

A `Workspace` owns the on-disk layout (raw filings, cache, SQLite store);
the stage functions are thin compositions of the EDGAR, parsing, diffing,
analysis and reporting layers. Provider selection lives in one place
(`build_*`) so both entry points behave identically.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

from sec_filings_analyst.analysis.sentiment import score_sentiment
from sec_filings_analyst.analysis.summarize import SectionSummarizer, compose_brief
from sec_filings_analyst.config import Settings
from sec_filings_analyst.diffing.differ import diff_risk_factors
from sec_filings_analyst.edgar.cache import ResponseCache
from sec_filings_analyst.edgar.client import (
    EdgarHttpClient,
    FilingSource,
    FixtureFilingSource,
)
from sec_filings_analyst.edgar.service import EdgarService
from sec_filings_analyst.models import (
    AnalysisReport,
    Company,
    FilingRef,
    RiskDiff,
    Section,
    SectionSummary,
)
from sec_filings_analyst.parsing.risk_factors import split_risk_factors
from sec_filings_analyst.parsing.sections import parse_sections
from sec_filings_analyst.providers.embeddings import (
    EmbeddingProvider,
    HashingEmbedding,
    RemoteEmbedding,
)
from sec_filings_analyst.providers.llm import DeterministicLLM, LLMProvider, RemoteLLM
from sec_filings_analyst.store.db import MetadataStore

DEFAULT_FIXTURES_DIR = Path("tests/fixtures/edgar")


class PipelineError(RuntimeError):
    """Raised when a stage's prerequisites are missing."""


@dataclass(frozen=True)
class Workspace:
    data_dir: Path

    @property
    def db_path(self) -> Path:
        return self.data_dir / "sfa.sqlite"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    def store(self) -> MetadataStore:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        return MetadataStore(self.db_path)


def build_source(
    source: str, workspace: Workspace, settings: Settings, fixtures_dir: Path
) -> FilingSource:
    if source == "fixtures":
        return FixtureFilingSource(fixtures_dir)
    if source == "edgar":
        if not settings.edgar_user_agent:
            raise PipelineError(
                "SFA_EDGAR_USER_AGENT must be set for --source edgar "
                "(SEC requires a descriptive User-Agent); or use --source fixtures"
            )
        return EdgarHttpClient(
            settings.edgar_user_agent,
            ResponseCache(workspace.cache_dir),
            max_per_second=settings.edgar_rps,
        )
    raise PipelineError(f"unknown source: {source!r} (expected 'edgar' or 'fixtures')")


def build_embedder(settings: Settings) -> EmbeddingProvider:
    if settings.embeddings_base_url:
        return RemoteEmbedding(
            settings.embeddings_base_url,
            settings.embeddings_model,
            settings.embeddings_api_key,
        )
    return HashingEmbedding()


def build_llm(settings: Settings) -> LLMProvider:
    if settings.llm_base_url:
        return RemoteLLM(settings.llm_base_url, settings.llm_model, settings.llm_api_key)
    return DeterministicLLM()


# -- stages -----------------------------------------------------------------


def fetch_filing(
    workspace: Workspace,
    source: FilingSource,
    ticker: str,
    fiscal_year: int,
    form: str = "10-K",
) -> FilingRef:
    """Resolve ticker -> CIK, locate the filing, download and register it."""
    service = EdgarService(source)
    company = service.resolve_company(ticker)
    ref = service.find_filing(company, form=form, fiscal_year=fiscal_year)
    content = service.download(ref)
    workspace.raw_dir.mkdir(parents=True, exist_ok=True)
    html_path = workspace.raw_dir / f"{company.ticker}_{form}_{fiscal_year}.htm"
    html_path.write_bytes(content)
    with workspace.store() as store:
        store.upsert_company(company)
        store.upsert_filing(ref, html_path)
    return ref


def _require_filing(
    store: MetadataStore, ticker: str, fiscal_year: int, form: str
) -> tuple[int, FilingRef, Path, Company]:
    company = store.get_company(ticker)
    if company is None:
        raise PipelineError(f"unknown ticker {ticker!r}: run `sfa fetch` first")
    found = store.find_filing(company.cik, fiscal_year, form)
    if found is None:
        raise PipelineError(
            f"no fetched {form} for {ticker} FY{fiscal_year}: run `sfa fetch` first"
        )
    return (*found, company)


def parse_filing(
    workspace: Workspace, ticker: str, fiscal_year: int, form: str = "10-K"
) -> dict[str, Section]:
    """Extract target Items from the stored HTML and persist them."""
    with workspace.store() as store:
        filing_id, _ref, html_path, _company = _require_filing(store, ticker, fiscal_year, form)
        sections = parse_sections(html_path.read_text())
        store.save_sections(filing_id, sections)
    return sections


def _load_sections(
    store: MetadataStore, ticker: str, fiscal_year: int, form: str
) -> tuple[dict[str, Section], Company]:
    filing_id, _ref, _path, company = _require_filing(store, ticker, fiscal_year, form)
    sections = store.load_sections(filing_id)
    if not sections:
        raise PipelineError(
            f"no parsed sections for {ticker} FY{fiscal_year}: run `sfa parse` first"
        )
    return sections, company


def diff_years(
    workspace: Workspace,
    embedder: EmbeddingProvider,
    ticker: str,
    prior_year: int,
    current_year: int,
    form: str = "10-K",
) -> RiskDiff:
    """Split both years' Item 1A into factors and semantically diff them."""
    with workspace.store() as store:
        prior_sections, _ = _load_sections(store, ticker, prior_year, form)
        current_sections, company = _load_sections(store, ticker, current_year, form)
    for year, sections in ((prior_year, prior_sections), (current_year, current_sections)):
        if "1A" not in sections:
            raise PipelineError(f"Item 1A missing from parsed FY{year} filing")
    return diff_risk_factors(
        split_risk_factors(prior_sections["1A"]),
        split_risk_factors(current_sections["1A"]),
        embedder,
        ticker=company.ticker,
        prior_year=prior_year,
        current_year=current_year,
    )


def build_analysis(
    workspace: Workspace,
    embedder: EmbeddingProvider,
    llm: LLMProvider,
    ticker: str,
    prior_year: int,
    current_year: int,
    form: str = "10-K",
) -> AnalysisReport:
    """Assemble the full analyst report bundle for a company-year pair."""
    with workspace.store() as store:
        prior_sections, _ = _load_sections(store, ticker, prior_year, form)
        current_sections, company = _load_sections(store, ticker, current_year, form)
    diff = diff_years(workspace, embedder, ticker, prior_year, current_year, form)
    summarizer = SectionSummarizer(llm)
    summaries: dict[str, SectionSummary] = {
        item: summarizer.summarize(section)
        for item, section in sorted(current_sections.items())
        if item != "8"  # financial statements are tables, not prose
    }
    if "7" not in current_sections or "7" not in prior_sections:
        raise PipelineError("Item 7 (MD&A) is required for sentiment scoring")
    return AnalysisReport(
        company=company,
        prior_year=prior_year,
        current_year=current_year,
        form=form,
        generated_on=date.today(),
        executive_brief=compose_brief(llm, diff),
        diff=diff,
        summaries=summaries,
        sentiment=score_sentiment(current_sections["7"]),
        prior_sentiment=score_sentiment(prior_sections["7"]),
        section_meta={
            item: {"confidence": s.confidence, "strategy": s.strategy}
            for item, s in sorted(current_sections.items())
        },
    )
