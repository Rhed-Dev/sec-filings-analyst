"""High-level EDGAR operations over any `FilingSource`.

Ticker -> CIK resolution, submissions-index parsing, and document download.
All JSON shapes follow the real EDGAR endpoints; the fixtures mirror them.
"""

from __future__ import annotations

import json
from datetime import date

from sec_filings_analyst.config import (
    EDGAR_ARCHIVE_URL,
    EDGAR_SUBMISSIONS_URL,
    EDGAR_TICKERS_URL,
)
from sec_filings_analyst.edgar.client import FilingSource
from sec_filings_analyst.models import Company, FilingRef


class TickerNotFoundError(LookupError):
    pass


class FilingNotFoundError(LookupError):
    pass


class EdgarService:
    def __init__(self, source: FilingSource) -> None:
        self._source = source

    def resolve_company(self, ticker: str) -> Company:
        """Resolve a ticker to a zero-padded CIK via company_tickers.json."""
        raw = json.loads(self._source.fetch(EDGAR_TICKERS_URL).decode("utf-8"))
        wanted = ticker.upper()
        for row in raw.values():
            if str(row.get("ticker", "")).upper() == wanted:
                return Company(
                    cik=f"{int(row['cik_str']):010d}",
                    ticker=wanted,
                    name=str(row["title"]),
                )
        raise TickerNotFoundError(f"ticker not in EDGAR company table: {ticker}")

    def list_filings(self, company: Company, *, form: str = "10-K") -> list[FilingRef]:
        """Parse the submissions index into typed filing references."""
        url = EDGAR_SUBMISSIONS_URL.format(cik=company.cik)
        payload = json.loads(self._source.fetch(url).decode("utf-8"))
        recent = payload["filings"]["recent"]
        refs: list[FilingRef] = []
        for i, form_type in enumerate(recent["form"]):
            if form_type != form:
                continue
            report_date = date.fromisoformat(recent["reportDate"][i])
            accession = str(recent["accessionNumber"][i])
            document = str(recent["primaryDocument"][i])
            refs.append(
                FilingRef(
                    cik=company.cik,
                    accession=accession,
                    form=form_type,
                    filing_date=date.fromisoformat(recent["filingDate"][i]),
                    report_date=report_date,
                    fiscal_year=report_date.year,
                    primary_document=document,
                    document_url=EDGAR_ARCHIVE_URL.format(
                        cik_int=int(company.cik),
                        accession=accession.replace("-", ""),
                        document=document,
                    ),
                )
            )
        return refs

    def find_filing(self, company: Company, *, form: str, fiscal_year: int) -> FilingRef:
        for ref in self.list_filings(company, form=form):
            if ref.fiscal_year == fiscal_year:
                return ref
        raise FilingNotFoundError(
            f"no {form} for {company.ticker} fiscal year {fiscal_year} in submissions index"
        )

    def download(self, ref: FilingRef) -> bytes:
        return self._source.fetch(ref.document_url)
