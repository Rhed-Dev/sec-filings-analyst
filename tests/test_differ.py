"""Diff classification: crafted ADDED/REMOVED/MODIFIED/UNCHANGED cases plus
the end-to-end semantic diff over the two committed Meridian fixtures."""

from __future__ import annotations

from sec_filings_analyst.diffing.differ import diff_risk_factors
from sec_filings_analyst.models import ChangeKind, RiskFactor, Section
from sec_filings_analyst.parsing.risk_factors import split_risk_factors
from sec_filings_analyst.providers.embeddings import HashingEmbedding


def rf(factor_id: str, title: str, body: str) -> RiskFactor:
    return RiskFactor(factor_id=factor_id, title=title, body=body, anchor=factor_id)


SUPPLY_BODY = (
    "We rely on a small number of suppliers for semiconductors, castings, and precision "
    "bearings. Allocation constraints at component foundries have periodically forced us to "
    "redesign boards and qualify alternate parts. A prolonged shortage could delay customer "
    "shipments, increase input costs, and oblige us to pay premiums in spot markets."
)

CYBER_BODY = (
    "Our plants, engineering systems, and order management platforms are exposed to phishing "
    "and ransomware attacks. A successful intrusion could halt production at one or more "
    "facilities, expose proprietary designs, and require costly remediation and notification."
)


def run(
    prior: list[RiskFactor], current: list[RiskFactor]
) -> dict[ChangeKind, list[str]]:
    diff = diff_risk_factors(
        prior, current, HashingEmbedding(), ticker="TEST", prior_year=2024, current_year=2025
    )
    grouped: dict[ChangeKind, list[str]] = {kind: [] for kind in ChangeKind}
    for change in diff.changes:
        grouped[change.status].append(change.title)
    return grouped


# -- crafted classification cases ---------------------------------------------


def test_identical_factor_is_unchanged() -> None:
    old = [rf("a", "Supply chain disruption could hurt deliveries.", SUPPLY_BODY)]
    new = [rf("b", "Supply chain disruption could hurt deliveries.", SUPPLY_BODY)]
    grouped = run(old, new)
    assert grouped[ChangeKind.UNCHANGED] == ["Supply chain disruption could hurt deliveries."]
    assert not grouped[ChangeKind.ADDED] and not grouped[ChangeKind.REMOVED]


def test_renamed_but_same_factor_matches_as_modified() -> None:
    # The caption is rewritten entirely; the body barely changes. A naive
    # title-keyed diff would report one REMOVED + one ADDED — the embedding
    # match must recognise the pair and classify it MODIFIED instead.
    old = [rf("a", "We depend on a limited number of suppliers.", SUPPLY_BODY)]
    new = [
        rf(
            "b",
            "Component shortages and supplier concentration could disrupt manufacturing.",
            SUPPLY_BODY.replace("pay premiums in spot markets", "carry elevated buffer stock"),
        )
    ]
    grouped = run(old, new)
    assert len(grouped[ChangeKind.MODIFIED]) == 1
    assert not grouped[ChangeKind.ADDED]
    assert not grouped[ChangeKind.REMOVED]


def test_truly_new_topic_is_added_not_matched() -> None:
    old = [rf("a", "We depend on a limited number of suppliers.", SUPPLY_BODY)]
    new = [
        rf("b", "We depend on a limited number of suppliers.", SUPPLY_BODY),
        rf("c", "Cybersecurity incidents could disrupt operations.", CYBER_BODY),
    ]
    grouped = run(old, new)
    assert grouped[ChangeKind.ADDED] == ["Cybersecurity incidents could disrupt operations."]
    assert len(grouped[ChangeKind.UNCHANGED]) == 1


def test_dropped_factor_is_removed() -> None:
    old = [
        rf("a", "We depend on a limited number of suppliers.", SUPPLY_BODY),
        rf("b", "Cybersecurity incidents could disrupt operations.", CYBER_BODY),
    ]
    new = [rf("c", "We depend on a limited number of suppliers.", SUPPLY_BODY)]
    grouped = run(old, new)
    assert grouped[ChangeKind.REMOVED] == ["Cybersecurity incidents could disrupt operations."]


def test_unrelated_factors_do_not_cross_match() -> None:
    # One factor swapped for an unrelated topic: must be REMOVED + ADDED,
    # never a low-quality MODIFIED pairing.
    old = [rf("a", "We depend on a limited number of suppliers.", SUPPLY_BODY)]
    new = [rf("b", "Cybersecurity incidents could disrupt operations.", CYBER_BODY)]
    grouped = run(old, new)
    assert len(grouped[ChangeKind.REMOVED]) == 1
    assert len(grouped[ChangeKind.ADDED]) == 1
    assert not grouped[ChangeKind.MODIFIED]


def test_greedy_match_prefers_the_most_similar_candidate() -> None:
    near_copy = SUPPLY_BODY + " We have begun qualifying second sources for key parts."
    old = [rf("a", "We depend on a limited number of suppliers.", SUPPLY_BODY)]
    new = [
        rf("b", "Supplier concentration risk.", near_copy),
        rf("c", "Cybersecurity incidents could disrupt operations.", CYBER_BODY),
    ]
    diff = diff_risk_factors(
        old, new, HashingEmbedding(), ticker="TEST", prior_year=2024, current_year=2025
    )
    modified = [c for c in diff.changes if c.status is ChangeKind.MODIFIED]
    assert len(modified) == 1
    assert modified[0].new is not None and modified[0].new.factor_id == "b"


def test_modified_pair_carries_sentence_level_diff() -> None:
    old_body = (
        "Our ten largest customers represented approximately 38% of revenue. "
        "Customers may cancel orders with limited notice."
    )
    new_body = (
        "Our ten largest customers represented approximately 41% of revenue. "
        "Customers may cancel orders with limited notice. "
        "Consolidation among customers has increased their purchasing leverage."
    )
    old = [rf("a", "Customer concentration could reduce revenue.", old_body)]
    new = [rf("b", "Customer concentration could reduce revenue.", new_body)]
    diff = diff_risk_factors(
        old, new, HashingEmbedding(), ticker="TEST", prior_year=2024, current_year=2025
    )
    (change,) = diff.changes
    assert change.status is ChangeKind.MODIFIED
    kinds = {(s.kind, s.text) for s in change.sentence_changes}
    pct = "Our ten largest customers represented approximately {}% of revenue."
    assert ("removed", pct.format(38)) in kinds
    assert ("added", pct.format(41)) in kinds
    assert (
        "added",
        "Consolidation among customers has increased their purchasing leverage.",
    ) in kinds
    # Shared sentences never appear in the diff.
    assert all("limited notice" not in text for _, text in kinds)


# -- end-to-end over the committed fixtures -----------------------------------


def test_fixture_diff_classifies_every_change_correctly(
    fy2024_sections: dict[str, Section],
    fy2025_sections: dict[str, Section],
    embedder: HashingEmbedding,
) -> None:
    diff = diff_risk_factors(
        split_risk_factors(fy2024_sections["1A"]),
        split_risk_factors(fy2025_sections["1A"]),
        embedder,
        ticker="MRID",
        prior_year=2024,
        current_year=2025,
    )
    assert diff.summary_counts == {"added": 1, "removed": 1, "modified": 2, "unchanged": 5}

    by_status = {kind: [c for c in diff.changes if c.status is kind] for kind in ChangeKind}
    assert "artificial intelligence" in by_status[ChangeKind.ADDED][0].title
    assert "semiconductors" in by_status[ChangeKind.REMOVED][0].title

    # The customer-concentration factor was fully recaptioned in FY2025 but
    # kept essentially the same body: it must match as MODIFIED, not as an
    # unrelated REMOVED + ADDED pair.
    recaptioned = next(
        c for c in by_status[ChangeKind.MODIFIED] if "largest customers" in c.title
    )
    assert recaptioned.old is not None
    assert recaptioned.old.title.startswith("A significant portion of our revenue")
    assert recaptioned.similarity is not None and recaptioned.similarity > 0.9

    # The cyber factor kept its caption and gained a ransomware paragraph:
    # the sentence diff must surface only additions.
    cyber = next(c for c in by_status[ChangeKind.MODIFIED] if "Cybersecurity" in c.title)
    assert cyber.sentence_changes
    assert {s.kind for s in cyber.sentence_changes} == {"added"}
    assert any("ransomware" in s.text for s in cyber.sentence_changes)


def test_fixture_diff_is_deterministic(
    fy2024_sections: dict[str, Section],
    fy2025_sections: dict[str, Section],
    embedder: HashingEmbedding,
) -> None:
    def build() -> list[tuple[str, str, float | None]]:
        diff = diff_risk_factors(
            split_risk_factors(fy2024_sections["1A"]),
            split_risk_factors(fy2025_sections["1A"]),
            embedder,
            ticker="MRID",
            prior_year=2024,
            current_year=2025,
        )
        return [(c.status.value, c.title, c.similarity) for c in diff.changes]

    assert build() == build()
