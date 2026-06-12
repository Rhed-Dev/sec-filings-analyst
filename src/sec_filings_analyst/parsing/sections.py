"""Section (Item) boundary detection with layered strategies.

EDGAR HTML is adversarially inconsistent: heading markup differs between
filers (and between years of the *same* filer), tables of contents repeat
every Item caption, and some documents are a single flat text wall. Rather
than one clever regex, this parser runs ordered strategies and takes the
first acceptable result:

1. `emphasized-heading` — Item captions rendered bold/heading-styled.
2. `plain-heading`      — any short block that looks like an Item caption.
3. `flat-text`          — regex over the flattened document text.

Every strategy filters TOC noise the same way: candidate headings that
carry same-document links are dropped, and when an Item caption appears
multiple times, the occurrence with real body mass behind it wins (TOC
entries are immediately followed by other captions, so they have none).

Each extraction carries a confidence score derived from the strategy tier,
how well the found title matches the expected one, and body mass — so
downstream consumers can flag low-trust extractions instead of silently
ingesting garbage.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

from sec_filings_analyst.models import Paragraph, Section
from sec_filings_analyst.parsing.blocks import Block, extract_blocks
from sec_filings_analyst.textutil import collapse_ws

TARGET_ITEMS: dict[str, str] = {
    "1": "Business",
    "1A": "Risk Factors",
    "7": "Management's Discussion and Analysis of Financial Condition and Results of Operations",
    "7A": "Quantitative and Qualitative Disclosures About Market Risk",
    "8": "Financial Statements and Supplementary Data",
}

# Caption separators: period, colon, hyphen, en dash (u2013), em dash
# (u2014). Filers use all of them, often interchangeably between years.
_ITEM_RE = re.compile(
    r"^\s*item\s+(?P<num>\d{1,2})\s*(?P<letter>[ab])?\s*[.:\u2013\u2014-]?\s*(?P<title>.*)$",
    re.IGNORECASE,
)
_MIN_BODY_CHARS = 200
_MAX_HEADING_LEN = 160

_STRATEGY_WEIGHTS = {
    "emphasized-heading": 0.95,
    "plain-heading": 0.78,
    "flat-text": 0.55,
}


@dataclass(frozen=True)
class _Candidate:
    item: str
    title: str
    position: int


def _match_item(text: str) -> tuple[str, str] | None:
    match = _ITEM_RE.match(text)
    if not match:
        return None
    item = match.group("num") + (match.group("letter") or "").upper()
    return item, collapse_ws(match.group("title") or "")


def _heading_candidates(blocks: list[Block], *, require_emphasis: bool) -> list[_Candidate]:
    out: list[_Candidate] = []
    for i, block in enumerate(blocks):
        if block.has_internal_link or block.is_table_row:
            continue  # TOC rows and tables never start a section
        if require_emphasis and not block.emphasized:
            continue
        if len(block.text) > _MAX_HEADING_LEN:
            continue
        matched = _match_item(block.text)
        if matched:
            out.append(_Candidate(item=matched[0], title=matched[1], position=i))
    return out


def _body_mass(candidates: list[_Candidate], index: int, blocks: list[Block]) -> int:
    """Characters of text between this heading and the next candidate."""
    start = candidates[index].position + 1
    end = candidates[index + 1].position if index + 1 < len(candidates) else len(blocks)
    return sum(len(blocks[b].text) for b in range(start, end))


def _resolve(candidates: list[_Candidate], blocks: list[Block]) -> dict[str, int]:
    """Pick one heading position per Item, preferring real body mass.

    A TOC that survived the link filter still loses here: its captions sit
    back-to-back, so the body mass between them is ~0 while the real
    section heading has paragraphs behind it.
    """
    best: dict[str, tuple[int, int]] = {}  # item -> (mass, position)
    for i, cand in enumerate(candidates):
        mass = _body_mass(candidates, i, blocks)
        current = best.get(cand.item)
        if current is None or mass > current[0]:
            best[cand.item] = (mass, cand.position)
    return {
        item: pos for item, (mass, pos) in best.items() if mass >= _MIN_BODY_CHARS
    }


def _title_for(candidates: list[_Candidate], position: int) -> str:
    for cand in candidates:
        if cand.position == position:
            return cand.title
    return ""


def _confidence(strategy: str, item: str, found_title: str, body_chars: int) -> float:
    base = _STRATEGY_WEIGHTS[strategy]
    expected = TARGET_ITEMS[item].lower()
    similarity = SequenceMatcher(None, found_title.lower(), expected).ratio()
    title_factor = 0.7 + 0.3 * similarity
    length_factor = min(1.0, body_chars / 600)
    return round(min(1.0, base * title_factor * length_factor), 3)


def _build_sections(
    blocks: list[Block], resolved: dict[str, int], candidates: list[_Candidate], strategy: str
) -> dict[str, Section]:
    # Every candidate heading ends the preceding section, even ones too thin
    # to become sections themselves (e.g. "Item 1B. Unresolved Staff
    # Comments — None."). TOC ghosts sit before the first real heading, so
    # they never bisect a section.
    boundaries = sorted({c.position for c in candidates} | set(resolved.values()))
    sections: dict[str, Section] = {}
    for item, start in resolved.items():
        if item not in TARGET_ITEMS:
            continue
        later = [b for b in boundaries if b > start]
        end = later[0] if later else len(blocks)
        paragraphs: list[Paragraph] = []
        for offset, block in enumerate(blocks[start + 1 : end]):
            paragraphs.append(
                Paragraph(
                    anchor=f"item{item.lower()}-p{offset + 1:03d}",
                    text=block.text,
                    emphasis=block.emphasized,
                )
            )
        body_chars = sum(len(p.text) for p in paragraphs)
        found_title = _title_for(candidates, start) or blocks[start].text
        sections[item] = Section(
            item=item,
            title=found_title or TARGET_ITEMS[item],
            paragraphs=paragraphs,
            confidence=_confidence(strategy, item, found_title, body_chars),
            strategy=strategy,
        )
    return sections


def _flat_text_sections(html_text: str) -> dict[str, Section]:
    """Last-resort: locate Item captions in flattened text and slice."""
    pattern = re.compile(r"item\s+(\d{1,2})\s*([ab])?\s*[.:\u2013\u2014-]", re.IGNORECASE)
    hits: dict[str, list[int]] = {}
    for match in pattern.finditer(html_text):
        item = match.group(1) + (match.group(2) or "").upper()
        hits.setdefault(item, []).append(match.start())
    # Last occurrence per item: earlier ones are the TOC.
    starts = sorted(
        (positions[-1], item) for item, positions in hits.items() if item in TARGET_ITEMS
    )
    sections: dict[str, Section] = {}
    for i, (start, item) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else len(html_text)
        chunk = collapse_ws(html_text[start:end])
        paragraphs = [
            Paragraph(anchor=f"item{item.lower()}-p{j + 1:03d}", text=piece)
            for j, piece in enumerate(_split_flat(chunk))
        ]
        body_chars = sum(len(p.text) for p in paragraphs)
        if body_chars < _MIN_BODY_CHARS:
            continue
        sections[item] = Section(
            item=item,
            title=TARGET_ITEMS[item],
            paragraphs=paragraphs,
            confidence=_confidence("flat-text", item, "", body_chars),
            strategy="flat-text",
        )
    return sections


def _split_flat(chunk: str, width: int = 600) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", chunk)
    pieces: list[str] = []
    current = ""
    for sentence in sentences:
        if current and len(current) + len(sentence) > width:
            pieces.append(current.strip())
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current.strip())
    return pieces


def _acceptable(sections: dict[str, Section]) -> bool:
    """Require the analytically critical sections at minimum."""
    return "1A" in sections and "7" in sections and len(sections) >= 3


def parse_sections(html: str) -> dict[str, Section]:
    """Extract target Items from filing HTML, best strategy first."""
    blocks = extract_blocks(html)
    best: dict[str, Section] = {}
    for strategy, require_emphasis in (("emphasized-heading", True), ("plain-heading", False)):
        candidates = _heading_candidates(blocks, require_emphasis=require_emphasis)
        resolved = _resolve(candidates, blocks)
        sections = _build_sections(blocks, resolved, candidates, strategy)
        if _acceptable(sections):
            return sections
        if len(sections) > len(best):
            best = sections
    text = collapse_ws(re.sub(r"<[^>]+>", " ", html))
    flat = _flat_text_sections(text)
    if _acceptable(flat) or len(flat) > len(best):
        return flat if len(flat) >= len(best) else best
    return best
