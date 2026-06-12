"""Semantic year-over-year risk-factor diffing.

Naive text diffing falls apart on Item 1A because filers rename captions,
reorder factors, and reflow paragraphs every year. Instead:

1. embed every factor (title + body) from both years;
2. greedily bipartite-match pairs by cosine similarity, highest first,
   refusing matches below `match_threshold` — a renamed-but-equivalent
   factor still matches because its body dominates the embedding;
3. classify: matched + textually identical -> UNCHANGED, matched but
   different -> MODIFIED (with a sentence-level diff of what changed),
   unmatched current-year -> ADDED, unmatched prior-year -> REMOVED.

Greedy matching is O(n^2 log n) over factor counts (tens, not thousands);
the optimal-assignment upgrade (Hungarian) is deliberately not worth its
dependency here and the threshold dominates behaviour anyway.
"""

from __future__ import annotations

from difflib import SequenceMatcher

from sec_filings_analyst.models import (
    ChangeKind,
    RiskDiff,
    RiskFactor,
    RiskFactorChange,
    SentenceChange,
)
from sec_filings_analyst.providers.embeddings import EmbeddingProvider, cosine
from sec_filings_analyst.textutil import normalized, split_sentences

DEFAULT_MATCH_THRESHOLD = 0.50


def _sentence_diff(old_text: str, new_text: str) -> list[SentenceChange]:
    """Sentence-level opcodes: which sentences were dropped vs introduced."""
    old_sentences = split_sentences(old_text)
    new_sentences = split_sentences(new_text)
    matcher = SequenceMatcher(
        a=[normalized(s) for s in old_sentences],
        b=[normalized(s) for s in new_sentences],
        autojunk=False,
    )
    changes: list[SentenceChange] = []
    for op, a0, a1, b0, b1 in matcher.get_opcodes():
        if op in ("delete", "replace"):
            changes.extend(
                SentenceChange(kind="removed", text=s) for s in old_sentences[a0:a1]
            )
        if op in ("insert", "replace"):
            changes.extend(
                SentenceChange(kind="added", text=s) for s in new_sentences[b0:b1]
            )
    return changes


def _greedy_match(
    similarity: list[list[float]], threshold: float
) -> list[tuple[int, int, float]]:
    """Highest-similarity-first one-to-one assignment above the threshold."""
    pairs = sorted(
        (
            (sim, i, j)
            for i, row in enumerate(similarity)
            for j, sim in enumerate(row)
            if sim >= threshold
        ),
        key=lambda t: (-t[0], t[1], t[2]),
    )
    used_old: set[int] = set()
    used_new: set[int] = set()
    matches: list[tuple[int, int, float]] = []
    for sim, i, j in pairs:
        if i in used_old or j in used_new:
            continue
        used_old.add(i)
        used_new.add(j)
        matches.append((i, j, sim))
    return matches


def diff_risk_factors(
    prior: list[RiskFactor],
    current: list[RiskFactor],
    embedder: EmbeddingProvider,
    *,
    ticker: str,
    prior_year: int,
    current_year: int,
    match_threshold: float = DEFAULT_MATCH_THRESHOLD,
) -> RiskDiff:
    vectors = embedder.embed([f.full_text for f in prior] + [f.full_text for f in current])
    old_vecs, new_vecs = vectors[: len(prior)], vectors[len(prior) :]
    similarity = [[cosine(ov, nv) for nv in new_vecs] for ov in old_vecs]
    matches = _greedy_match(similarity, match_threshold)

    changes: list[RiskFactorChange] = []
    matched_old = {i for i, _, _ in matches}
    matched_new = {j for _, j, _ in matches}

    for i, j, sim in matches:
        old, new = prior[i], current[j]
        if normalized(old.full_text) == normalized(new.full_text):
            changes.append(
                RiskFactorChange(
                    status=ChangeKind.UNCHANGED, old=old, new=new, similarity=round(sim, 4)
                )
            )
        else:
            changes.append(
                RiskFactorChange(
                    status=ChangeKind.MODIFIED,
                    old=old,
                    new=new,
                    similarity=round(sim, 4),
                    sentence_changes=_sentence_diff(old.full_text, new.full_text),
                )
            )
    changes.extend(
        RiskFactorChange(status=ChangeKind.ADDED, new=current[j])
        for j in range(len(current))
        if j not in matched_new
    )
    changes.extend(
        RiskFactorChange(status=ChangeKind.REMOVED, old=prior[i])
        for i in range(len(prior))
        if i not in matched_old
    )
    # Stable presentation order: current-year document order first, then removals.
    order = {f.factor_id: n for n, f in enumerate(current)}
    changes.sort(
        key=lambda c: (c.new is None, order.get(c.new.factor_id, 0) if c.new else 0)
    )
    return RiskDiff(
        ticker=ticker,
        prior_year=prior_year,
        current_year=current_year,
        changes=changes,
    )
