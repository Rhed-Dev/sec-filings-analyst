"""Offline analysis layer: anchored summaries, tone scoring, executive brief."""

from __future__ import annotations

import pytest

from sec_filings_analyst.analysis.sentiment import score_sentiment
from sec_filings_analyst.analysis.summarize import SectionSummarizer, compose_brief
from sec_filings_analyst.models import (
    ChangeKind,
    Paragraph,
    RiskDiff,
    RiskFactor,
    RiskFactorChange,
    Section,
)
from sec_filings_analyst.providers.llm import DeterministicLLM


def make_section(item: str, texts: list[str]) -> Section:
    return Section(
        item=item,
        title=f"Item {item}",
        paragraphs=[
            Paragraph(anchor=f"item{item.lower()}-p{i + 1:03d}", text=t)
            for i, t in enumerate(texts)
        ],
        confidence=1.0,
        strategy="emphasized-heading",
    )


# -- section summaries ---------------------------------------------------------


def test_summary_bullets_cite_only_real_anchors(fy2025_sections: dict[str, Section]) -> None:
    section = fy2025_sections["7"]
    summary = SectionSummarizer(DeterministicLLM()).summarize(section)
    valid_anchors = {p.anchor for p in section.paragraphs}
    assert 1 <= len(summary.bullets) <= 4
    cited = [anchor for bullet in summary.bullets for anchor in bullet.anchors]
    assert cited, "every bullet must carry a citation anchor"
    assert set(cited) <= valid_anchors


def test_summary_is_extractive_and_verbatim(fy2025_sections: dict[str, Section]) -> None:
    section = fy2025_sections["7"]
    summary = SectionSummarizer(DeterministicLLM()).summarize(section)
    text_by_anchor = {p.anchor: p.text for p in section.paragraphs}
    for bullet in summary.bullets:
        assert bullet.anchors, "extractive bullets cite their source paragraph"
        assert bullet.text in text_by_anchor[bullet.anchors[0]]


def test_summaries_are_deterministic(fy2025_sections: dict[str, Section]) -> None:
    summarizer = SectionSummarizer(DeterministicLLM())
    first = summarizer.summarize(fy2025_sections["1"])
    second = summarizer.summarize(fy2025_sections["1"])
    assert first.model_dump() == second.model_dump()


def test_max_bullets_is_respected(fy2025_sections: dict[str, Section]) -> None:
    summary = SectionSummarizer(DeterministicLLM(), max_bullets=2).summarize(
        fy2025_sections["7"]
    )
    assert len(summary.bullets) <= 2


def test_deterministic_llm_rejects_unknown_tasks() -> None:
    with pytest.raises(ValueError, match="task header"):
        DeterministicLLM().complete("TASK: write a poem")


# -- sentiment -----------------------------------------------------------------


def test_sentiment_is_deterministic_and_in_range(fy2025_sections: dict[str, Section]) -> None:
    section = fy2025_sections["7"]
    first = score_sentiment(section)
    second = score_sentiment(section)
    assert first == second
    assert 0.0 <= first.optimism_score <= 1.0
    assert first.word_count > 200
    assert first.hedging_density > 0  # MD&A always hedges


def test_sentiment_evidence_quotes_carry_anchors(fy2025_sections: dict[str, Section]) -> None:
    section = fy2025_sections["7"]
    report = score_sentiment(section)
    anchors = {p.anchor for p in section.paragraphs}
    full_text = section.text
    for quote in report.hedging_evidence + report.risk_evidence:
        assert quote.anchor in anchors
        assert quote.quote in full_text  # verbatim, never paraphrased


def test_optimistic_text_scores_higher_than_cautious_text() -> None:
    upbeat = make_section(
        "7",
        [
            "Revenue grew to a record level and margins improved.",
            "We delivered strong results and gained momentum in every segment.",
        ],
    )
    gloomy = make_section(
        "7",
        [
            "Revenue declined amid difficult conditions and weak demand.",
            "We experienced losses, pressure on margins, and a slowdown in orders.",
        ],
    )
    assert score_sentiment(upbeat).optimism_score > score_sentiment(gloomy).optimism_score


def test_hedging_density_reflects_hedged_language() -> None:
    hedged = make_section(
        "7", ["We may experience volatility and could see uncertain demand, possibly soon."]
    )
    direct = make_section("7", ["Revenue was flat in both segments during the period."])
    assert score_sentiment(hedged).hedging_density > score_sentiment(direct).hedging_density


# -- executive brief -------------------------------------------------------------


def _change(status: ChangeKind, title: str) -> RiskFactorChange:
    factor = RiskFactor(factor_id=title[:8], title=title, body="Body.", anchor="p1")
    if status is ChangeKind.REMOVED:
        return RiskFactorChange(status=status, old=factor)
    return RiskFactorChange(status=status, new=factor)


def test_brief_reports_counts_and_names_every_moved_factor() -> None:
    diff = RiskDiff(
        ticker="MRID",
        prior_year=2024,
        current_year=2025,
        changes=[
            _change(ChangeKind.ADDED, "Artificial intelligence adoption risk."),
            _change(ChangeKind.REMOVED, "Semiconductor supply disruption."),
            _change(ChangeKind.MODIFIED, "Customer concentration."),
            _change(ChangeKind.UNCHANGED, "Indebtedness."),
        ],
    )
    brief = compose_brief(DeterministicLLM(), diff)
    assert "1 added, 1 removed, 1 modified" in brief
    assert "Artificial intelligence adoption risk." in brief
    assert "Semiconductor supply disruption." in brief
    assert "Customer concentration." in brief
    assert "Indebtedness." not in brief.replace("4 disclosed", "")  # unchanged not listed


def test_brief_handles_no_changes() -> None:
    diff = RiskDiff(
        ticker="MRID",
        prior_year=2024,
        current_year=2025,
        changes=[_change(ChangeKind.UNCHANGED, "Indebtedness.")],
    )
    brief = compose_brief(DeterministicLLM(), diff)
    assert "effectively unchanged" in brief


def test_brief_handles_empty_diff() -> None:
    diff = RiskDiff(ticker="MRID", prior_year=2024, current_year=2025, changes=[])
    assert "No risk factors" in compose_brief(DeterministicLLM(), diff)
