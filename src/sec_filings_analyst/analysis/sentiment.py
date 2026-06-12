"""Deterministic MD&A tone scoring.

Sentiment here is lexicon-based on purpose: scores must be reproducible
run-to-run to be comparable year-over-year, and every signal must carry a
verbatim evidence quote with a paragraph anchor. The lexicons are small,
domain-tuned subsets in the spirit of the Loughran-McDonald financial
sentiment word lists (generic sentiment lexicons misread filing language —
"liability" is neutral accounting vocabulary, not negativity).
"""

from __future__ import annotations

from sec_filings_analyst.models import EvidenceQuote, Section, SentimentReport
from sec_filings_analyst.textutil import split_sentences, tokenize

POSITIVE_TERMS = frozenset({
    "achieved", "benefited", "delivered", "exceeded", "expanded", "favorable",
    "gained", "grew", "growth", "improved", "improvement", "increased", "momentum",
    "outperformed", "profitable", "record", "strength", "strengthened", "strong",
    "successful",
})

NEGATIVE_TERMS = frozenset({
    "adverse", "adversely", "challenged", "decline", "declined", "decreased",
    "deteriorated", "difficult", "disruption", "headwinds", "impairment", "loss",
    "losses", "pressure", "shortfall", "slowdown", "unfavorable", "weak", "weakened",
    "weakness",
})

RISK_TERMS = frozenset({
    "contingencies", "exposed", "exposure", "fluctuations", "litigation", "risk",
    "risks", "threat", "uncertain", "uncertainties", "uncertainty", "volatile",
    "volatility", "vulnerability",
})

HEDGING_TERMS = frozenset({
    "anticipate", "anticipates", "approximately", "believe", "believes", "could",
    "estimate", "estimates", "expect", "expects", "intend", "intends", "may", "might",
    "plan", "plans", "possibly", "potential", "potentially", "project", "projects",
    "should", "would",
})

_MAX_EVIDENCE = 5


def _evidence(section: Section, terms: frozenset[str]) -> list[EvidenceQuote]:
    quotes: list[EvidenceQuote] = []
    for paragraph in section.paragraphs:
        for sentence in split_sentences(paragraph.text):
            hits = [t for t in tokenize(sentence) if t in terms]
            if hits:
                quotes.append(
                    EvidenceQuote(term=hits[0], quote=sentence, anchor=paragraph.anchor)
                )
                break  # at most one quote per paragraph keeps evidence diverse
        if len(quotes) >= _MAX_EVIDENCE:
            break
    return quotes


def score_sentiment(section: Section) -> SentimentReport:
    """Score a section's tone; deterministic and fully evidence-backed."""
    tokens = tokenize(section.text)
    word_count = len(tokens)
    positive = sum(1 for t in tokens if t in POSITIVE_TERMS)
    negative = sum(1 for t in tokens if t in NEGATIVE_TERMS)
    risk = sum(1 for t in tokens if t in RISK_TERMS)
    hedging = sum(1 for t in tokens if t in HEDGING_TERMS)
    per_kiloword = 1000.0 / word_count if word_count else 0.0
    polar = positive + negative
    return SentimentReport(
        item=section.item,
        word_count=word_count,
        optimism_score=round(positive / polar, 3) if polar else 0.5,
        risk_language_density=round(risk * per_kiloword, 2),
        hedging_density=round(hedging * per_kiloword, 2),
        positive_hits=positive,
        negative_hits=negative,
        hedging_evidence=_evidence(section, HEDGING_TERMS),
        risk_evidence=_evidence(section, RISK_TERMS),
    )
