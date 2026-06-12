"""Render an `AnalysisReport` to Markdown and styled HTML via Jinja2."""

from __future__ import annotations

from jinja2 import Environment, PackageLoader, select_autoescape

from sec_filings_analyst.models import AnalysisReport

_STATUS_LABELS = {
    "added": "ADDED",
    "removed": "REMOVED",
    "modified": "MODIFIED",
    "unchanged": "UNCHANGED",
}


def _env(autoescape: bool) -> Environment:
    env = Environment(
        loader=PackageLoader("sec_filings_analyst.reports", "templates"),
        autoescape=select_autoescape(default=autoescape, default_for_string=autoescape),
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
    )
    env.filters["status_label"] = lambda value: _STATUS_LABELS.get(str(value), str(value))
    env.filters["pct"] = lambda value: f"{float(value) * 100:.0f}%"
    return env


def render_markdown(report: AnalysisReport) -> str:
    template = _env(autoescape=False).get_template("report.md.j2")
    return template.render(r=report)


def render_html(report: AnalysisReport) -> str:
    template = _env(autoescape=True).get_template("report.html.j2")
    return template.render(r=report)
