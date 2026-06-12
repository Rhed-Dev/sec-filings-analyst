"""Small text utilities shared by parsing, diffing and analysis."""

from __future__ import annotations

import re

_WS_RE = re.compile(r"\s+")
# Split after terminal punctuation followed by whitespace and an upper-case /
# digit / quote opener. Deliberately simple; filings rarely use exotic prose.
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(])")
_TOKEN_RE = re.compile(r"[a-z][a-z'\-]*")

STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "for", "from", "has",
    "have", "in", "is", "it", "its", "of", "on", "or", "our", "that", "the", "their",
    "these", "this", "to", "was", "we", "were", "which", "will", "with", "would",
})


def collapse_ws(text: str) -> str:
    """Normalise all whitespace (incl. NBSP) runs to single spaces."""
    return _WS_RE.sub(" ", text.replace("\xa0", " ")).strip()


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_RE.split(collapse_ws(text)) if s.strip()]


def tokenize(text: str) -> list[str]:
    """Lower-cased content tokens with stopwords removed."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def normalized(text: str) -> str:
    """Canonical form used for exact-equality checks in the differ."""
    return collapse_ws(text).lower()


def slugify(text: str, max_len: int = 48) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:max_len].rstrip("-") or "untitled"
