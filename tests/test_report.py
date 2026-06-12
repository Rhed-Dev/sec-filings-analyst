"""Report rendering plus the full CLI pipeline, all offline against fixtures."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from sec_filings_analyst.cli import app
from sec_filings_analyst.models import AnalysisReport
from sec_filings_analyst.reports.render import render_html, render_markdown

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "edgar"

runner = CliRunner()


# -- markdown rendering ---------------------------------------------------------


def test_markdown_report_covers_every_section(analysis_report: AnalysisReport) -> None:
    md = render_markdown(analysis_report)
    assert md.startswith("# Meridian Industrial Corp (MRID)")
    for heading in (
        "## Executive brief",
        "## Risk factor changes (Item 1A)",
        "## Section summaries (FY2025)",
        "## MD&A tone (Item 7)",
        "## Extraction provenance",
    ):
        assert heading in md


def test_markdown_diff_table_shows_real_classifications(
    analysis_report: AnalysisReport,
) -> None:
    md = render_markdown(analysis_report)
    assert "| ADDED |" in md and "| REMOVED |" in md
    assert "1 added · 1 removed · 2 modified · 5 unchanged" in md
    # Modified factors get a sentence-level "what changed" section.
    assert "### What changed:" in md
    assert "ransomware" in md


def test_markdown_bullets_carry_citation_anchors(analysis_report: AnalysisReport) -> None:
    md = render_markdown(analysis_report)
    assert "`[item7-p" in md  # MD&A summary cites its paragraphs


# -- HTML rendering ---------------------------------------------------------------


def test_html_report_is_self_contained_and_color_coded(
    analysis_report: AnalysisReport,
) -> None:
    html = render_html(analysis_report)
    assert html.startswith("<!DOCTYPE html>")
    assert "<style>" in html  # no external assets: opens from disk anywhere
    for status in ("added", "removed", "modified", "unchanged"):
        assert f'class="badge {status}"' in html
    assert 'class="gauge"' in html  # optimism gauge rendered


def test_html_report_escapes_filing_text(analysis_report: AnalysisReport) -> None:
    html = render_html(analysis_report)
    # Filing text flows through autoescape: ampersands never appear raw.
    assert "MD&amp;A" in html


def test_rendering_is_deterministic(analysis_report: AnalysisReport) -> None:
    assert render_markdown(analysis_report) == render_markdown(analysis_report)
    assert render_html(analysis_report) == render_html(analysis_report)


# -- CLI pipeline (fetch -> parse -> diff -> report) ------------------------------


def test_cli_full_pipeline_offline(tmp_path: Path) -> None:
    data = ["--data-dir", str(tmp_path / "ws")]
    fixtures = ["--fixtures-dir", str(FIXTURES_DIR)]
    for year in ("2024", "2025"):
        fetched = runner.invoke(
            app,
            ["fetch", "--ticker", "MRID", "--year", year, "--source", "fixtures", *data, *fixtures],
        )
        assert fetched.exit_code == 0, fetched.output
        assert "accession" in fetched.output
        parsed = runner.invoke(app, ["parse", "--ticker", "MRID", "--year", year, *data])
        assert parsed.exit_code == 0, parsed.output
        assert "confidence=" in parsed.output

    diffed = runner.invoke(
        app, ["diff", "--ticker", "MRID", "--prior", "2024", "--current", "2025", *data]
    )
    assert diffed.exit_code == 0, diffed.output
    assert "totals: 1 added, 1 removed, 2 modified, 5 unchanged" in diffed.output

    out_dir = tmp_path / "reports"
    reported = runner.invoke(
        app,
        [
            "report", "--ticker", "MRID", "--prior", "2024", "--current", "2025",
            *data, "--out", str(out_dir),
        ],
    )
    assert reported.exit_code == 0, reported.output
    md_path = out_dir / "MRID_FY2025_vs_FY2024.md"
    html_path = out_dir / "MRID_FY2025_vs_FY2024.html"
    assert md_path.exists() and html_path.exists()
    assert "Meridian Industrial Corp" in md_path.read_text()


def test_cli_unknown_ticker_fails_with_clear_error(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        [
            "fetch", "--ticker", "ZZZZ", "--year", "2024", "--source", "fixtures",
            "--data-dir", str(tmp_path), "--fixtures-dir", str(FIXTURES_DIR),
        ],
    )
    assert result.exit_code == 1
    assert "not in EDGAR company table" in result.output


def test_cli_parse_before_fetch_explains_prerequisite(tmp_path: Path) -> None:
    result = runner.invoke(
        app, ["parse", "--ticker", "MRID", "--year", "2024", "--data-dir", str(tmp_path)]
    )
    assert result.exit_code == 1
    assert "sfa fetch" in result.output
