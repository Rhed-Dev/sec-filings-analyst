"""Split Item 1A into individual risk factors.

Primary heuristic: filers caption each risk factor with an emphasized
(bold/italic-styled) paragraph, so emphasized paragraphs open a new factor
and the following plain paragraphs are its body.

Fallback (for filings that lost emphasis in conversion): a paragraph is
treated as a caption when it is short, title-shaped (no terminal period or
a high ratio of capitalised words), and followed by longer prose.
"""

from __future__ import annotations

import hashlib

from sec_filings_analyst.models import Paragraph, RiskFactor, Section
from sec_filings_analyst.textutil import slugify

_MAX_HEADING_CHARS = 300
_MIN_FACTORS_FOR_EMPHASIS = 2


def _is_titleish(paragraph: Paragraph) -> bool:
    text = paragraph.text
    if len(text) > _MAX_HEADING_CHARS:
        return False
    words = [w for w in text.split() if any(c.isalpha() for c in w)]
    if not words:
        return False
    capitalised = sum(1 for w in words if w[0].isupper())
    return not text.rstrip().endswith(".") or capitalised / len(words) >= 0.7


def _emphasis_headings(paragraphs: list[Paragraph]) -> list[int]:
    return [
        i
        for i, p in enumerate(paragraphs)
        if p.emphasis and len(p.text) <= _MAX_HEADING_CHARS
    ]


def _fallback_headings(paragraphs: list[Paragraph]) -> list[int]:
    out: list[int] = []
    for i, p in enumerate(paragraphs):
        nxt = paragraphs[i + 1] if i + 1 < len(paragraphs) else None
        if _is_titleish(p) and nxt is not None and len(nxt.text) > len(p.text):
            out.append(i)
    return out


def _factor_id(title: str) -> str:
    digest = hashlib.sha1(title.encode("utf-8")).hexdigest()[:8]
    return f"{slugify(title)}-{digest}"


def split_risk_factors(section: Section) -> list[RiskFactor]:
    """Split an Item 1A section into (title, body) risk factors."""
    paragraphs = section.paragraphs
    headings = _emphasis_headings(paragraphs)
    if len(headings) < _MIN_FACTORS_FOR_EMPHASIS:
        headings = _fallback_headings(paragraphs)
    factors: list[RiskFactor] = []
    for n, start in enumerate(headings):
        end = headings[n + 1] if n + 1 < len(headings) else len(paragraphs)
        title = paragraphs[start].text
        body = "\n\n".join(p.text for p in paragraphs[start + 1 : end])
        factors.append(
            RiskFactor(
                factor_id=_factor_id(title),
                title=title,
                body=body,
                anchor=paragraphs[start].anchor,
            )
        )
    return factors
