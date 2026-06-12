"""Flatten messy filing HTML into an ordered list of text blocks.

EDGAR filings bury text in nested divs, font tags, and layout tables.
This module reduces a document to a flat sequence of `Block`s, each
carrying the two signals the section parser needs:

- `emphasized`: was (essentially all of) the block bold/heading-styled?
  Filings mark Item headings and risk-factor captions this way, but the
  mechanism varies: `<b>`, `<strong>`, `<h1>`-`<h4>`, or inline
  `font-weight` styles on `<p>`/`<span>`/`<font>`.
- `has_internal_link`: does the block link to a same-document anchor?
  That is the signature of a table-of-contents row, which would otherwise
  be mistaken for a section heading.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from bs4 import BeautifulSoup, Tag

from sec_filings_analyst.textutil import collapse_ws

_BOLD_STYLE_RE = re.compile(r"font-weight\s*:\s*(bold|[7-9]00)", re.IGNORECASE)
_BOLD_TAGS = frozenset({"b", "strong", "h1", "h2", "h3", "h4"})
_BLOCK_TAGS = frozenset({"p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "tr", "div"})
_PAGE_NUMBER_RE = re.compile(r"^(page\s+)?\d{1,4}$", re.IGNORECASE)


@dataclass(frozen=True)
class Block:
    text: str
    emphasized: bool
    has_internal_link: bool
    is_table_row: bool


def _styled_bold(tag: Tag) -> bool:
    style = tag.get("style")
    return isinstance(style, str) and bool(_BOLD_STYLE_RE.search(style))


def _bold_span(tag: Tag) -> int:
    """Characters of text inside this tag rendered bold."""
    if tag.name in _BOLD_TAGS or _styled_bold(tag):
        return len(collapse_ws(tag.get_text(" ")))
    return sum(
        _bold_span(child) for child in tag.children if isinstance(child, Tag)
    )


def _is_emphasized(tag: Tag) -> bool:
    text_len = len(collapse_ws(tag.get_text(" ")))
    if text_len == 0:
        return False
    return _bold_span(tag) >= 0.8 * text_len


def _has_internal_link(tag: Tag) -> bool:
    for a in tag.find_all("a"):
        if isinstance(a, Tag):
            href = a.get("href")
            if isinstance(href, str) and href.startswith("#"):
                return True
    return False


def _is_leaf_block(tag: Tag) -> bool:
    """A block element that does not contain further block elements."""
    if tag.name not in _BLOCK_TAGS:
        return False
    if tag.name == "tr":
        # Rows that wrap a nested table are skipped; the inner rows are
        # emitted instead, so cell text is never double-counted.
        return tag.find("table") is None
    # Non-row blocks inside a table are covered by their row's text.
    if tag.find_parent("tr") is not None:
        return False
    return tag.find(list(_BLOCK_TAGS - {"div"})) is None and (
        tag.name != "div" or tag.find("div") is None
    )


def _row_text(tag: Tag) -> str:
    cells = [
        collapse_ws(cell.get_text(" "))
        for cell in tag.find_all(["td", "th"])
        if isinstance(cell, Tag)
    ]
    return " | ".join(c for c in cells if c)


def extract_blocks(html: str) -> list[Block]:
    soup = BeautifulSoup(html, "html.parser")
    body = soup.body or soup
    blocks: list[Block] = []
    for tag in body.find_all(list(_BLOCK_TAGS)):
        if not isinstance(tag, Tag) or not _is_leaf_block(tag):
            continue
        text = _row_text(tag) if tag.name == "tr" else collapse_ws(tag.get_text(" "))
        if not text or _PAGE_NUMBER_RE.match(text):
            continue
        blocks.append(
            Block(
                text=text,
                emphasized=_is_emphasized(tag),
                has_internal_link=_has_internal_link(tag),
                is_table_row=tag.name == "tr",
            )
        )
    return blocks
