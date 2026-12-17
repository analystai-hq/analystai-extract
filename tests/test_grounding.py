"""Tests for strict verbatim grounding, duplicate disambiguation, and financial sanity checks."""

from __future__ import annotations

from ata_extract import (
    ExtractionDomain,
    FactCategory,
    GroundingMethod,
    RawExtractionCandidate,
    RejectionReason,
    ground_candidates,
    merge_grounded_facts,
)


def test_duplicate_number_requires_context_snippet_and_resolves_exact_position() -> None:
    page_text = (
        "Park Alpha occupancy reached 95% in Q2 2026. "
        "Park Beta occupancy also reached 95% in Q2 2026."
    )
    ambiguous = RawExtractionCandidate(
        category=FactCategory.REAL_ESTATE_METRIC,
        metric_or_field="occupancy_rate",
        verbatim_quote="95%",
        subject="Park Beta",
        value_numeric=95.0,
        unit="%",
    )
    disambiguated = RawExtractionCandidate(
        category=FactCategory.REAL_ESTATE_METRIC,
        metric_or_field="occupancy_rate",
        verbatim_quote="95%",
        context_snippet="Park Beta occupancy also reached 95% in",
        subject="Park Beta",
        value_numeric=95.0,
        unit="%",
    )

    grounded, rejected = ground_candidates(
        [ambiguous, disambiguated],
        domain=ExtractionDomain.REAL_ESTATE,
        page_text=page_text,
        page_number=2,
    )
    assert len(rejected) == 1
    assert rejected[0].reason == RejectionReason.AMBIGUOUS_DUPLICATE_QUOTE

    assert len(grounded) == 1
    fact = grounded[0]
    assert fact.source.grounding_method == GroundingMethod.CONTEXT_DISAMBIGUATED
    assert page_text[fact.source.char_start : fact.source.char_end] == "95%"
    assert fact.source.char_start > page_text.index("Park Beta")


def test_paraphrased_quote_and_impossible_magnitudes_are_rejected() -> None:
    page_text = "Occupancy stood at 94% while EBITDA reached $50M and guidance was $60M-$70M."
    candidates = [
        RawExtractionCandidate(
            category=FactCategory.FINANCIAL_METRIC,
            metric_or_field="ebitda",
            verbatim_quote="$50 million",  # paraphrased: page prints "$50M"
            value_numeric=50.0,
            unit="USD million",
        ),
        RawExtractionCandidate(
            category=FactCategory.REAL_ESTATE_METRIC,
            metric_or_field="occupancy_rate",
            verbatim_quote="94%",
            value_numeric=140.0,  # impossible occupancy > 100%
            unit="%",
        ),
        RawExtractionCandidate(
            category=FactCategory.FINANCIAL_METRIC,
            metric_or_field="revenue",
            verbatim_quote="$60M-$70M",
            value_numeric=65.0,  # illegal midpoint alongside range
            value_min=60.0,
            value_max=70.0,
            unit="USD million",
        ),
    ]

    grounded, rejected = ground_candidates(
        candidates,
        domain=ExtractionDomain.FINANCE,
        page_text=page_text,
        page_number=1,
    )
    assert grounded == []
    reasons = [r.reason for r in rejected]
    assert reasons == [
        RejectionReason.QUOTE_NOT_FOUND,
        RejectionReason.IMPOSSIBLE_MAGNITUDE,
        RejectionReason.RANGE_AVERAGED_OR_INVALID,
    ]


def test_stand_in_requires_verbatim_definition_on_page() -> None:
    page_text = "Acme Holdings Ltd ('the Company') agreed to acquire Beta Corp for USD 200M."
    valid = RawExtractionCandidate(
        category=FactCategory.COUNTERPARTY_ROLE,
        metric_or_field="buyer",
        verbatim_quote="the Company",
        party_name="Acme Holdings Ltd",
        stand_in="the Company",
        stand_in_definition_quote="Acme Holdings Ltd ('the Company')",
    )
    missing_def = RawExtractionCandidate(
        category=FactCategory.COUNTERPARTY_ROLE,
        metric_or_field="buyer",
        verbatim_quote="the Company",
        party_name="Acme Holdings Ltd",
        stand_in="the Company",
    )

    grounded, rejected = ground_candidates(
        [valid, missing_def],
        domain=ExtractionDomain.MA,
        page_text=page_text,
        page_number=1,
    )
    assert len(grounded) == 1
    assert len(rejected) == 1
    assert rejected[0].reason == RejectionReason.MISSING_STAND_IN_DEFINITION


def test_merge_grounded_facts_deduplicates_across_passes() -> None:
    page_text = "Fund IV closed at EUR 3.0 billion with a 15.2% Net IRR."
    c1 = RawExtractionCandidate(
        category=FactCategory.PE_FUND_OR_LP,
        metric_or_field="fund_size",
        verbatim_quote="EUR 3.0 billion",
        value_numeric=3.0,
        unit="EUR billion",
    )
    c2 = RawExtractionCandidate(
        category=FactCategory.PE_FUND_OR_LP,
        metric_or_field="net_irr",
        verbatim_quote="15.2%",
        value_numeric=15.2,
        unit="%",
    )
    pass1, _ = ground_candidates([c1], domain=ExtractionDomain.PRIVATE_EQUITY, page_text=page_text, page_number=1)
    pass2, _ = ground_candidates([c1, c2], domain=ExtractionDomain.PRIVATE_EQUITY, page_text=page_text, page_number=1)

    merged = merge_grounded_facts([pass1, pass2])
    assert [f.metric_or_field for f in merged] == ["fund_size", "net_irr"]
