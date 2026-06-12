"""FastAPI surface mirroring the CLI stages.

`create_app` takes explicit dependencies (workspace dir, source kind,
fixtures dir) so tests can build a fully offline app; the module-level
default reads the same env vars as the CLI.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import Field

from sec_filings_analyst import __version__
from sec_filings_analyst.config import Settings
from sec_filings_analyst.models import RiskDiff, Section, StrictModel
from sec_filings_analyst.pipeline import (
    DEFAULT_FIXTURES_DIR,
    PipelineError,
    Workspace,
    build_analysis,
    build_embedder,
    build_llm,
    build_source,
    diff_years,
    fetch_filing,
    parse_filing,
)
from sec_filings_analyst.reports.render import render_html, render_markdown

Year = Annotated[int, Field(ge=1994, le=2100)]  # EDGAR full-text era


class FetchRequest(StrictModel):
    ticker: str
    year: Year
    form: str = "10-K"


class ParseRequest(StrictModel):
    ticker: str
    year: Year
    form: str = "10-K"


class DiffRequest(StrictModel):
    ticker: str
    prior_year: Year
    current_year: Year
    form: str = "10-K"


class FetchResponse(StrictModel):
    ticker: str
    accession: str
    form: str
    fiscal_year: int


class SectionInfo(StrictModel):
    item: str
    title: str
    paragraphs: int
    confidence: float
    strategy: str

    @classmethod
    def from_section(cls, section: Section) -> SectionInfo:
        return cls(
            item=section.item,
            title=section.title,
            paragraphs=len(section.paragraphs),
            confidence=section.confidence,
            strategy=section.strategy,
        )


def create_app(
    data_dir: Path = Path("artifacts"),
    *,
    source: str = "edgar",
    fixtures_dir: Path = DEFAULT_FIXTURES_DIR,
    settings: Settings | None = None,
) -> FastAPI:
    cfg = settings or Settings.from_env()
    workspace = Workspace(data_dir)
    app = FastAPI(
        title="SEC Filings Analyst",
        version=__version__,
        description="ETL and analysis for 10-K/10-Q filings.",
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.post("/filings/fetch", response_model=FetchResponse)
    def fetch(request: FetchRequest) -> FetchResponse:
        try:
            filing_source = build_source(source, workspace, cfg, fixtures_dir)
            ref = fetch_filing(workspace, filing_source, request.ticker, request.year, request.form)
        except (PipelineError, LookupError, FileNotFoundError) as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        return FetchResponse(
            ticker=request.ticker.upper(),
            accession=ref.accession,
            form=ref.form,
            fiscal_year=ref.fiscal_year,
        )

    @app.post("/filings/parse", response_model=list[SectionInfo])
    def parse(request: ParseRequest) -> list[SectionInfo]:
        try:
            sections = parse_filing(workspace, request.ticker, request.year, request.form)
        except PipelineError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        return [SectionInfo.from_section(s) for _, s in sorted(sections.items())]

    @app.post("/diff", response_model=RiskDiff)
    def diff(request: DiffRequest) -> RiskDiff:
        try:
            return diff_years(
                workspace,
                build_embedder(cfg),
                request.ticker,
                request.prior_year,
                request.current_year,
                request.form,
            )
        except PipelineError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error

    @app.post("/report")
    def report(request: DiffRequest, fmt: str = "markdown") -> Response:
        if fmt not in ("markdown", "html"):
            raise HTTPException(status_code=422, detail="fmt must be 'markdown' or 'html'")
        try:
            analysis = build_analysis(
                workspace,
                build_embedder(cfg),
                build_llm(cfg),
                request.ticker,
                request.prior_year,
                request.current_year,
                request.form,
            )
        except PipelineError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        if fmt == "html":
            return HTMLResponse(render_html(analysis))
        return PlainTextResponse(render_markdown(analysis), media_type="text/markdown")

    return app
