"""SQLite metadata store: round trips, upserts, and section payload fidelity."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from sec_filings_analyst.models import Company, FilingRef, Paragraph, Section
from sec_filings_analyst.store.db import MetadataStore

COMPANY = Company(cik="0000123456", ticker="MRID", name="Meridian Industrial Corp")

FILING = FilingRef(
    cik="0000123456",
    accession="0000123456-25-000012",
    form="10-K",
    filing_date=date(2025, 2, 21),
    report_date=date(2024, 12, 31),
    fiscal_year=2024,
    primary_document="mrid-20241231.htm",
    document_url=(
        "https://www.sec.gov/Archives/edgar/data/123456/000012345625000012/mrid-20241231.htm"
    ),
)

SECTION = Section(
    item="1A",
    title="Risk Factors",
    paragraphs=[
        Paragraph(anchor="item1a-p001", text="Investing involves risk.", emphasis=False),
        Paragraph(anchor="item1a-p002", text="Supply could be disrupted.", emphasis=True),
    ],
    confidence=0.93,
    strategy="emphasized-heading",
)


def make_store(tmp_path: Path) -> MetadataStore:
    return MetadataStore(tmp_path / "data" / "sfa.sqlite")


def test_company_round_trip_and_upsert(tmp_path: Path) -> None:
    with make_store(tmp_path) as store:
        store.upsert_company(COMPANY)
        store.upsert_company(COMPANY.model_copy(update={"name": "Meridian Industrial Corp."}))
        loaded = store.get_company("mrid")  # lookup is case-insensitive
        assert loaded is not None
        assert loaded.cik == "0000123456"
        assert loaded.name == "Meridian Industrial Corp."


def test_unknown_company_returns_none(tmp_path: Path) -> None:
    with make_store(tmp_path) as store:
        assert store.get_company("ZZZZ") is None


def test_filing_upsert_is_idempotent(tmp_path: Path) -> None:
    with make_store(tmp_path) as store:
        store.upsert_company(COMPANY)
        first_id = store.upsert_filing(FILING, tmp_path / "a.htm")
        second_id = store.upsert_filing(FILING, tmp_path / "b.htm")
        assert first_id == second_id
        found = store.find_filing("0000123456", 2024, "10-K")
        assert found is not None
        filing_id, ref, html_path = found
        assert filing_id == first_id
        assert ref == FILING  # every field survives the round trip
        assert html_path == tmp_path / "b.htm"  # latest path wins


def test_find_filing_misses_return_none(tmp_path: Path) -> None:
    with make_store(tmp_path) as store:
        store.upsert_company(COMPANY)
        store.upsert_filing(FILING, tmp_path / "a.htm")
        assert store.find_filing("0000123456", 2019, "10-K") is None
        assert store.find_filing("0000123456", 2024, "10-Q") is None


def test_sections_round_trip_preserves_payload(tmp_path: Path) -> None:
    with make_store(tmp_path) as store:
        store.upsert_company(COMPANY)
        filing_id = store.upsert_filing(FILING, tmp_path / "a.htm")
        store.save_sections(filing_id, {"1A": SECTION})
        store.save_sections(filing_id, {"1A": SECTION})  # re-parse is an upsert
        loaded = store.load_sections(filing_id)
        assert loaded == {"1A": SECTION}
        assert loaded["1A"].paragraphs[1].emphasis is True


def test_sections_for_unknown_filing_are_empty(tmp_path: Path) -> None:
    with make_store(tmp_path) as store:
        assert store.load_sections(999) == {}
