"""Verify all five built-in domain packs and assert every few-shot example grounds strictly."""

from __future__ import annotations

from ata_extract import (
    ExtractionDomain,
    get_domain_packs,
    ground_candidates,
    list_domains,
)


def test_all_five_domains_registered() -> None:
    assert set(list_domains()) == {
        ExtractionDomain.FINANCE,
        ExtractionDomain.PRIVATE_EQUITY,
        ExtractionDomain.MA,
        ExtractionDomain.REAL_ASSETS,
        ExtractionDomain.REAL_ESTATE,
    }


def test_every_builtin_few_shot_example_passes_strict_verbatim_grounding() -> None:
    packs = get_domain_packs()
    assert len(packs) == 5
    for pack in packs:
        assert len(pack.canonical_metrics) >= 10
        assert len(pack.examples) >= 1
        for example in pack.examples:
            grounded, rejected = ground_candidates(
                list(example.extractions),
                domain=pack.domain,
                page_text=example.text,
                page_number=1,
            )
            assert rejected == [], f"{pack.domain.value} example had rejected items: {rejected}"
            assert len(grounded) == len(example.extractions)
            for fact in grounded:
                assert example.text[fact.source.char_start : fact.source.char_end] == fact.source.verbatim_quote
