"""Section extraction on both fixtures: boundaries, confidence, fallbacks."""

from __future__ import annotations

import pytest

from sec_filings_analyst.models import Section
from sec_filings_analyst.parsing.sections import TARGET_ITEMS, parse_sections

EXPECTED_ITEMS = sorted(TARGET_ITEMS)


@pytest.mark.parametrize("year", [2024, 2025])
def test_all_target_items_found(
    year: int,
    fy2024_sections: dict[str, Section],
    fy2025_sections: dict[str, Section],
) -> None:
    sections = fy2024_sections if year == 2024 else fy2025_sections
    assert sorted(sections) == EXPECTED_ITEMS


def test_high_confidence_on_clean_emphasized_headings(
    fy2024_sections: dict[str, Section], fy2025_sections: dict[str, Section]
) -> None:
    for sections in (fy2024_sections, fy2025_sections):
        for section in sections.values():
            assert section.strategy == "emphasized-heading"
            assert section.confidence >= 0.85


def test_item1_boundary_excludes_toc_and_risk_factors(
    fy2024_sections: dict[str, Section],
) -> None:
    text = fy2024_sections["1"].text
    assert "designer and manufacturer of precision motion components" in text
    assert "TABLE OF CONTENTS" not in text
    assert "high degree of risk" not in text  # belongs to Item 1A


def test_item1a_starts_with_intro_and_ends_before_item1b(
    fy2025_sections: dict[str, Section],
) -> None:
    section = fy2025_sections["1A"]
    assert section.paragraphs[0].text.startswith("Investing in our common stock")
    assert "Unresolved Staff Comments" not in section.text
    assert "None." not in section.text


def test_item8_includes_nested_table_rows(fy2025_sections: dict[str, Section]) -> None:
    text = fy2025_sections["8"].text
    assert "Net revenue | $1,985.4 | $1,841.7" in text
    assert "Diluted earnings per share | $5.10 | $4.42" in text


def test_paragraph_anchors_are_stable_and_namespaced(
    fy2024_sections: dict[str, Section],
) -> None:
    anchors = [p.anchor for p in fy2024_sections["1A"].paragraphs]
    assert anchors[0] == "item1a-p001"
    assert len(anchors) == len(set(anchors))
    assert all(a.startswith("item1a-p") for a in anchors)


def test_uppercase_nbsp_headings_are_handled(fy2025_sections: dict[str, Section]) -> None:
    # FY2025 uses 'ITEM 1A.\xa0\xa0RISK FACTORS' in styled divs, not <b> tags.
    assert fy2025_sections["1A"].title == "RISK FACTORS"


def test_plain_heading_fallback_when_nothing_is_bold() -> None:
    business = "We make widgets for industrial customers. " * 10
    risks = "Losing customers would hurt revenue and margins. " * 10
    mdna = "Revenue grew due to strong widget demand this year. " * 10
    html = f"""
    <html><body>
    <p>Item 1. Business</p>
    <p>{business}</p>
    <p>Item 1A. Risk Factors</p>
    <p>{risks}</p>
    <p>Item 7. Management's Discussion and Analysis</p>
    <p>{mdna}</p>
    </body></html>
    """
    sections = parse_sections(html)
    assert {"1", "1A", "7"} <= set(sections)
    assert sections["1A"].strategy == "plain-heading"
    assert sections["1A"].confidence < 0.85  # weaker evidence => lower confidence


def test_flat_text_fallback_on_degenerate_html() -> None:
    body = (
        "Item 1. Business. " + "We manufacture pumps and valves for utilities. " * 12
        + "Item 1A. Risk Factors. " + "Demand may decline and suppliers may fail us. " * 12
        + "Item 7. Management's Discussion. " + "Revenue increased and margins expanded. " * 12
    )
    sections = parse_sections(f"<html><body>{body}</body></html>")
    assert "1A" in sections and "7" in sections
    assert sections["1A"].strategy == "flat-text"
    assert 0.0 < sections["1A"].confidence < 0.6


def test_toc_only_documents_yield_nothing() -> None:
    html = """
    <html><body><table>
    <tr><td><a href="#a">Item 1.</a></td><td>Business</td></tr>
    <tr><td><a href="#b">Item 1A.</a></td><td>Risk Factors</td></tr>
    </table></body></html>
    """
    assert parse_sections(html) == {}
