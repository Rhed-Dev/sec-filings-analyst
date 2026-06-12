"""LLM-backed section summaries and the year-over-year executive brief.

Prompts embed paragraph anchors inline (`[item7-p004] ...`), and the model
is instructed to cite the anchor after each bullet — so every summary
claim is traceable back to the exact paragraph it came from, whether the
provider is a hosted model or the deterministic offline fake.
"""

from __future__ import annotations

import re

from sec_filings_analyst.models import (
    ChangeKind,
    RiskDiff,
    Section,
    SectionSummary,
    SummaryBullet,
)
from sec_filings_analyst.providers.llm import BRIEF_TASK, SUMMARIZE_TASK, LLMProvider

_BULLET_RE = re.compile(r"^[-*]\s+(?P<text>.*?)(?:\s*\((?P<anchors>[a-z0-9\-,\s]+)\))?$")


def build_summary_prompt(section: Section, max_bullets: int) -> str:
    lines = [
        SUMMARIZE_TASK,
        f"Summarize Item {section.item} of a 10-K in at most {max_bullets} bullet points.",
        "After each bullet, cite the supporting paragraph anchor in parentheses.",
        "SOURCE",
    ]
    lines.extend(f"[{p.anchor}] {p.text}" for p in section.paragraphs)
    return "\n".join(lines)


class SectionSummarizer:
    def __init__(self, llm: LLMProvider, *, max_bullets: int = 4) -> None:
        self._llm = llm
        self._max_bullets = max_bullets

    def summarize(self, section: Section) -> SectionSummary:
        raw = self._llm.complete(build_summary_prompt(section, self._max_bullets))
        bullets: list[SummaryBullet] = []
        for line in raw.splitlines():
            match = _BULLET_RE.match(line.strip())
            if not match or not match.group("text"):
                continue
            anchors_raw = match.group("anchors") or ""
            anchors = [a.strip() for a in anchors_raw.split(",") if a.strip()]
            bullets.append(SummaryBullet(text=match.group("text"), anchors=anchors))
        return SectionSummary(item=section.item, bullets=bullets)


def build_brief_prompt(diff: RiskDiff) -> str:
    lines = [
        BRIEF_TASK,
        (
            f"Write an executive brief of how {diff.ticker}'s risk factors changed "
            f"from FY{diff.prior_year} to FY{diff.current_year}."
        ),
        "CHANGES",
    ]
    for change in diff.changes:
        factor = change.new or change.old
        if factor is not None:
            lines.append(f"{change.status.name} | {factor.title}")
    return "\n".join(lines)


def compose_brief(llm: LLMProvider, diff: RiskDiff) -> str:
    """Compose the 'what changed this year' brief from the structured diff."""
    if not diff.changes:
        return "No risk factors were extracted for either year."
    brief = llm.complete(build_brief_prompt(diff))
    modified = diff.count(ChangeKind.MODIFIED)
    if modified and "diff" not in brief.lower():
        brief += " Sentence-level diffs for modified factors are included in the report."
    return brief
