"""Pydantic models shared across the pipeline.

Every boundary type is `extra="forbid"` so malformed payloads fail loudly
instead of silently dropping fields.
"""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    """Base model: unknown keys are rejected at every API boundary."""

    model_config = ConfigDict(extra="forbid")


class Company(StrictModel):
    """A registrant resolved from the EDGAR ticker table."""

    cik: str = Field(pattern=r"^\d{10}$", description="Zero-padded 10-digit CIK")
    ticker: str
    name: str


class FilingRef(StrictModel):
    """One filing row from an EDGAR submissions index."""

    cik: str = Field(pattern=r"^\d{10}$")
    accession: str
    form: str
    filing_date: date
    report_date: date
    fiscal_year: int
    primary_document: str
    document_url: str


class Paragraph(StrictModel):
    """A paragraph of section text with a stable citation anchor."""

    anchor: str
    text: str
    emphasis: bool = False


class Section(StrictModel):
    """An extracted filing Item (e.g. 1A) with provenance metadata."""

    item: str
    title: str
    paragraphs: list[Paragraph]
    confidence: float = Field(ge=0.0, le=1.0)
    strategy: str

    @property
    def text(self) -> str:
        return "\n\n".join(p.text for p in self.paragraphs)


class ParsedFiling(StrictModel):
    """All target sections extracted from one filing."""

    company: Company
    fiscal_year: int
    form: str
    sections: dict[str, Section]


class RiskFactor(StrictModel):
    """A single risk factor split out of Item 1A."""

    factor_id: str
    title: str
    body: str
    anchor: str

    @property
    def full_text(self) -> str:
        return f"{self.title}\n{self.body}"


class ChangeKind(StrEnum):
    ADDED = "added"
    REMOVED = "removed"
    MODIFIED = "modified"
    UNCHANGED = "unchanged"


class SentenceChange(StrictModel):
    """One sentence-level edit inside a MODIFIED risk factor."""

    kind: Literal["added", "removed"]
    text: str


class RiskFactorChange(StrictModel):
    """Year-over-year classification for one risk factor (or pair)."""

    status: ChangeKind
    old: RiskFactor | None = None
    new: RiskFactor | None = None
    similarity: float | None = None
    sentence_changes: list[SentenceChange] = Field(default_factory=list)

    @property
    def title(self) -> str:
        factor = self.new or self.old
        return factor.title if factor else ""


class RiskDiff(StrictModel):
    """Full Item 1A diff between two fiscal years."""

    ticker: str
    prior_year: int
    current_year: int
    changes: list[RiskFactorChange]

    def count(self, status: ChangeKind) -> int:
        return sum(1 for c in self.changes if c.status is status)

    @property
    def summary_counts(self) -> dict[str, int]:
        return {kind.value: self.count(kind) for kind in ChangeKind}


class EvidenceQuote(StrictModel):
    """A verbatim quote backing a sentiment signal, with its anchor."""

    term: str
    quote: str
    anchor: str


class SentimentReport(StrictModel):
    """Deterministic tone scoring for a section (typically MD&A)."""

    item: str
    word_count: int
    optimism_score: float = Field(ge=0.0, le=1.0)
    risk_language_density: float = Field(ge=0.0, description="Risk terms per 1,000 words")
    hedging_density: float = Field(ge=0.0, description="Hedging terms per 1,000 words")
    positive_hits: int
    negative_hits: int
    hedging_evidence: list[EvidenceQuote] = Field(default_factory=list)
    risk_evidence: list[EvidenceQuote] = Field(default_factory=list)


class SummaryBullet(StrictModel):
    """One summary bullet with citation anchors back to paragraphs."""

    text: str
    anchors: list[str] = Field(default_factory=list)


class SectionSummary(StrictModel):
    item: str
    bullets: list[SummaryBullet]


class AnalysisReport(StrictModel):
    """Everything the report renderer needs for one company-year pair."""

    company: Company
    prior_year: int
    current_year: int
    form: str
    generated_on: date
    executive_brief: str
    diff: RiskDiff
    summaries: dict[str, SectionSummary]
    sentiment: SentimentReport
    prior_sentiment: SentimentReport
    section_meta: dict[str, dict[str, float | str]] = Field(default_factory=dict)
