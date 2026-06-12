"""Risk-factor splitting: counts, titles, anchors, and the no-emphasis fallback."""

from __future__ import annotations

from sec_filings_analyst.models import Paragraph, Section
from sec_filings_analyst.parsing.risk_factors import split_risk_factors


def test_fy2024_splits_into_eight_factors(fy2024_sections: dict[str, Section]) -> None:
    factors = split_risk_factors(fy2024_sections["1A"])
    assert len(factors) == 8
    assert factors[0].title.startswith("Disruptions in the global supply of semiconductors")
    assert factors[-1].title.startswith("We are subject to extensive environmental")


def test_fy2025_splits_into_eight_factors(fy2025_sections: dict[str, Section]) -> None:
    factors = split_risk_factors(fy2025_sections["1A"])
    assert len(factors) == 8
    titles = [f.title for f in factors]
    assert any("artificial intelligence" in t for t in titles)
    assert not any("semiconductors" in t for t in titles)  # dropped in FY2025


def test_intro_paragraph_is_not_a_factor(fy2024_sections: dict[str, Section]) -> None:
    factors = split_risk_factors(fy2024_sections["1A"])
    assert all("Investing in our common stock" not in f.title for f in factors)
    assert all("Investing in our common stock" not in f.body for f in factors)


def test_factor_bodies_attach_to_their_heading(fy2025_sections: dict[str, Section]) -> None:
    factors = split_risk_factors(fy2025_sections["1A"])
    cyber = next(f for f in factors if f.title.startswith("Cybersecurity"))
    assert "ransomware incident" in cyber.body
    assert "artificial intelligence" not in cyber.body.lower()


def test_factor_ids_are_deterministic(fy2024_sections: dict[str, Section]) -> None:
    first = split_risk_factors(fy2024_sections["1A"])
    second = split_risk_factors(fy2024_sections["1A"])
    assert [f.factor_id for f in first] == [f.factor_id for f in second]
    assert len({f.factor_id for f in first}) == len(first)


def test_anchor_points_at_heading_paragraph(fy2024_sections: dict[str, Section]) -> None:
    section = fy2024_sections["1A"]
    factors = split_risk_factors(section)
    by_anchor = {p.anchor: p for p in section.paragraphs}
    for factor in factors:
        assert by_anchor[factor.anchor].text == factor.title


def test_fallback_heuristic_without_emphasis_flags() -> None:
    paragraphs = [
        Paragraph(anchor="p1", text="Competition could reduce our margins"),
        Paragraph(
            anchor="p2",
            text=(
                "We face intense competition from larger rivals with greater scale, "
                "and sustained price pressure could materially reduce our margins."
            ),
        ),
        Paragraph(anchor="p3", text="We depend on a small number of suppliers"),
        Paragraph(
            anchor="p4",
            text=(
                "Several key components are sourced from single suppliers, and any "
                "interruption could delay shipments and increase our costs."
            ),
        ),
    ]
    section = Section(
        item="1A", title="Risk Factors", paragraphs=paragraphs, confidence=0.5, strategy="flat-text"
    )
    factors = split_risk_factors(section)
    assert [f.anchor for f in factors] == ["p1", "p3"]
