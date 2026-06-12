"""SQLite metadata store linking companies, filings, and parsed sections.

Each CLI stage (`fetch`, `parse`, `diff`, `report`) is a separate process,
so intermediate state is persisted here: filing provenance in relational
columns, parsed sections as validated pydantic JSON payloads.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from types import TracebackType

from sec_filings_analyst.models import Company, FilingRef, Section

_SCHEMA = """
CREATE TABLE IF NOT EXISTS companies (
    cik    TEXT PRIMARY KEY,
    ticker TEXT NOT NULL UNIQUE,
    name   TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS filings (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    cik              TEXT NOT NULL REFERENCES companies(cik),
    accession        TEXT NOT NULL UNIQUE,
    form             TEXT NOT NULL,
    fiscal_year      INTEGER NOT NULL,
    filing_date      TEXT NOT NULL,
    report_date      TEXT NOT NULL,
    primary_document TEXT NOT NULL,
    document_url     TEXT NOT NULL,
    html_path        TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sections (
    filing_id INTEGER NOT NULL REFERENCES filings(id),
    item      TEXT NOT NULL,
    payload   TEXT NOT NULL,
    PRIMARY KEY (filing_id, item)
);
"""


class MetadataStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)

    # -- companies ----------------------------------------------------------

    def upsert_company(self, company: Company) -> None:
        self._conn.execute(
            "INSERT INTO companies (cik, ticker, name) VALUES (?, ?, ?) "
            "ON CONFLICT(cik) DO UPDATE SET ticker = excluded.ticker, name = excluded.name",
            (company.cik, company.ticker, company.name),
        )
        self._conn.commit()

    def get_company(self, ticker: str) -> Company | None:
        row = self._conn.execute(
            "SELECT cik, ticker, name FROM companies WHERE ticker = ?", (ticker.upper(),)
        ).fetchone()
        return Company(**dict(row)) if row else None

    # -- filings -------------------------------------------------------------

    def upsert_filing(self, ref: FilingRef, html_path: Path) -> int:
        self._conn.execute(
            """
            INSERT INTO filings (cik, accession, form, fiscal_year, filing_date,
                                 report_date, primary_document, document_url, html_path)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(accession) DO UPDATE SET html_path = excluded.html_path
            """,
            (
                ref.cik,
                ref.accession,
                ref.form,
                ref.fiscal_year,
                ref.filing_date.isoformat(),
                ref.report_date.isoformat(),
                ref.primary_document,
                ref.document_url,
                str(html_path),
            ),
        )
        self._conn.commit()
        row = self._conn.execute(
            "SELECT id FROM filings WHERE accession = ?", (ref.accession,)
        ).fetchone()
        assert row is not None  # just inserted or updated
        return int(row["id"])

    def find_filing(
        self, cik: str, fiscal_year: int, form: str = "10-K"
    ) -> tuple[int, FilingRef, Path] | None:
        row = self._conn.execute(
            "SELECT * FROM filings WHERE cik = ? AND fiscal_year = ? AND form = ?",
            (cik, fiscal_year, form),
        ).fetchone()
        if row is None:
            return None
        data = dict(row)
        filing_id = int(data.pop("id"))
        html_path = Path(data.pop("html_path"))
        return filing_id, FilingRef(**data), html_path

    # -- sections -------------------------------------------------------------

    def save_sections(self, filing_id: int, sections: dict[str, Section]) -> None:
        for item, section in sections.items():
            self._conn.execute(
                "INSERT INTO sections (filing_id, item, payload) VALUES (?, ?, ?) "
                "ON CONFLICT(filing_id, item) DO UPDATE SET payload = excluded.payload",
                (filing_id, item, section.model_dump_json()),
            )
        self._conn.commit()

    def load_sections(self, filing_id: int) -> dict[str, Section]:
        rows = self._conn.execute(
            "SELECT item, payload FROM sections WHERE filing_id = ?", (filing_id,)
        ).fetchall()
        return {row["item"]: Section.model_validate_json(row["payload"]) for row in rows}

    # -- lifecycle -------------------------------------------------------------

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> MetadataStore:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
