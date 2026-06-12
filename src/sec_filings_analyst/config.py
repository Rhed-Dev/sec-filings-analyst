"""Environment-driven settings.

All knobs are plain env vars (see `.env.example`); nothing here is required
for the offline fixture pipeline, which is the default test/demo path.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

EDGAR_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
EDGAR_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
EDGAR_ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik_int}/{accession}/{document}"


@dataclass(frozen=True)
class Settings:
    """Resolved runtime configuration."""

    edgar_user_agent: str | None
    edgar_rps: float
    llm_base_url: str | None
    llm_api_key: str | None
    llm_model: str
    embeddings_base_url: str | None
    embeddings_api_key: str | None
    embeddings_model: str

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> Settings:
        e = dict(os.environ) if env is None else env
        return cls(
            edgar_user_agent=e.get("SFA_EDGAR_USER_AGENT"),
            edgar_rps=float(e.get("SFA_EDGAR_RPS", "8")),
            llm_base_url=e.get("SFA_LLM_BASE_URL"),
            llm_api_key=e.get("SFA_LLM_API_KEY"),
            llm_model=e.get("SFA_LLM_MODEL", "gpt-4o-mini"),
            embeddings_base_url=e.get("SFA_EMBEDDINGS_BASE_URL"),
            embeddings_api_key=e.get("SFA_EMBEDDINGS_API_KEY"),
            embeddings_model=e.get("SFA_EMBEDDINGS_MODEL", "text-embedding-3-small"),
        )
