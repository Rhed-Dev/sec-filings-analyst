"""`sfa` command-line interface: fetch -> parse -> diff -> report."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from sec_filings_analyst.config import Settings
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

app = typer.Typer(
    name="sfa",
    help="SEC Filings Analyst: ETL and analysis for 10-K/10-Q filings.",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
)

TickerOpt = Annotated[str, typer.Option("--ticker", help="Company ticker, e.g. MRID")]
DataDirOpt = Annotated[Path, typer.Option("--data-dir", help="Workspace directory")]
FormOpt = Annotated[str, typer.Option("--form", help="Filing form type")]


def _fail(error: Exception) -> typer.Exit:
    typer.secho(f"error: {error}", fg=typer.colors.RED, err=True)
    return typer.Exit(code=1)


@app.command()
def fetch(
    ticker: TickerOpt,
    year: Annotated[int, typer.Option("--year", help="Fiscal year of the filing")],
    source: Annotated[
        str, typer.Option("--source", help="'edgar' (live, rate-limited) or 'fixtures'")
    ] = "edgar",
    form: FormOpt = "10-K",
    data_dir: DataDirOpt = Path("artifacts"),
    fixtures_dir: Annotated[Path, typer.Option("--fixtures-dir")] = DEFAULT_FIXTURES_DIR,
) -> None:
    """Resolve the ticker, download the filing, and register it locally."""
    workspace = Workspace(data_dir)
    settings = Settings.from_env()
    try:
        filing_source = build_source(source, workspace, settings, fixtures_dir)
        ref = fetch_filing(workspace, filing_source, ticker, year, form)
    except (PipelineError, LookupError, FileNotFoundError) as error:
        raise _fail(error) from error
    typer.echo(f"fetched {ref.form} FY{ref.fiscal_year} accession {ref.accession}")


@app.command()
def parse(
    ticker: TickerOpt,
    year: Annotated[int, typer.Option("--year")],
    form: FormOpt = "10-K",
    data_dir: DataDirOpt = Path("artifacts"),
) -> None:
    """Extract Items 1, 1A, 7, 7A, 8 from the stored filing HTML."""
    try:
        sections = parse_filing(Workspace(data_dir), ticker, year, form)
    except PipelineError as error:
        raise _fail(error) from error
    for item, section in sorted(sections.items()):
        typer.echo(
            f"Item {item:<3} {len(section.paragraphs):>3} paragraphs  "
            f"confidence={section.confidence:.3f}  strategy={section.strategy}"
        )


@app.command()
def diff(
    ticker: TickerOpt,
    prior: Annotated[int, typer.Option("--prior", help="Baseline fiscal year")],
    current: Annotated[int, typer.Option("--current", help="Comparison fiscal year")],
    form: FormOpt = "10-K",
    data_dir: DataDirOpt = Path("artifacts"),
) -> None:
    """Diff Item 1A risk factors between two fiscal years."""
    settings = Settings.from_env()
    try:
        result = diff_years(
            Workspace(data_dir), build_embedder(settings), ticker, prior, current, form
        )
    except PipelineError as error:
        raise _fail(error) from error
    for change in result.changes:
        sim = f"{change.similarity:.2f}" if change.similarity is not None else "  — "
        typer.echo(f"{change.status.value.upper():<9} {sim}  {change.title}")
    counts = result.summary_counts
    typer.echo(
        f"totals: {counts['added']} added, {counts['removed']} removed, "
        f"{counts['modified']} modified, {counts['unchanged']} unchanged"
    )


@app.command()
def report(
    ticker: TickerOpt,
    prior: Annotated[int, typer.Option("--prior")],
    current: Annotated[int, typer.Option("--current")],
    form: FormOpt = "10-K",
    data_dir: DataDirOpt = Path("artifacts"),
    out: Annotated[Path, typer.Option("--out", help="Output directory")] = Path(
        "artifacts/reports"
    ),
) -> None:
    """Render the Markdown + HTML analyst report for a company-year pair."""
    settings = Settings.from_env()
    try:
        analysis = build_analysis(
            Workspace(data_dir),
            build_embedder(settings),
            build_llm(settings),
            ticker,
            prior,
            current,
            form,
        )
    except PipelineError as error:
        raise _fail(error) from error
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{ticker.upper()}_FY{current}_vs_FY{prior}"
    md_path = out / f"{stem}.md"
    html_path = out / f"{stem}.html"
    md_path.write_text(render_markdown(analysis))
    html_path.write_text(render_html(analysis))
    typer.echo(f"wrote {md_path}")
    typer.echo(f"wrote {html_path}")


@app.command()
def serve(
    host: Annotated[str, typer.Option("--host")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port")] = 8000,
    data_dir: DataDirOpt = Path("artifacts"),
) -> None:
    """Run the FastAPI server."""
    import uvicorn

    from sec_filings_analyst.api import create_app

    uvicorn.run(create_app(data_dir=data_dir), host=host, port=port)


if __name__ == "__main__":
    app()
