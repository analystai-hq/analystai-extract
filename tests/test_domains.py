"""Verify all six built-in domain packs, custom DomainPacks, and strict verbatim grounding."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from ata_extract import (
    DomainPack,
    ExtractionDomain,
    FactCategory,
    FewShotExample,
    PageInput,
    RawExtractionBatch,
    RawExtractionCandidate,
    RejectionReason,
    build_system_prompt,
    extract_pages,
    get_domain_packs,
    ground_candidates,
    list_domains,
    render_audit_html,
)


def test_all_six_domains_registered() -> None:
    assert set(list_domains()) >= {
        ExtractionDomain.FINANCE,
        ExtractionDomain.PRIVATE_EQUITY,
        ExtractionDomain.INSTITUTIONAL_LP,
        ExtractionDomain.MA,
        ExtractionDomain.REAL_ASSETS,
        ExtractionDomain.REAL_ESTATE,
    }


def test_every_builtin_few_shot_example_passes_strict_verbatim_grounding() -> None:
    packs = get_domain_packs()
    assert len(packs) >= 6
    for pack in packs:
        assert pack.canonical_metrics
        assert len(pack.examples) >= 1
        for example in pack.examples:
            grounded, rejected = ground_candidates(
                list(example.extractions),
                domain=pack.domain,
                page_text=example.text,
                page_number=1,
            )
            assert rejected == [], f"{pack.domain!s} example had rejected items: {rejected}"
            assert len(grounded) == len(example.extractions)
            for fact in grounded:
                assert example.text[fact.source.char_start : fact.source.char_end] == fact.source.verbatim_quote


def test_non_numeric_lp_prose_and_attributes_ground_strictly() -> None:
    page_text = (
        "Effective 1 April 2026, Meridian Pension Board appointed Elena Vance as Head of Infrastructure "
        "and confirmed its Real Assets Sleeve prohibits leveraged buyouts above 60% debt."
    )
    candidates = [
        RawExtractionCandidate(
            category=FactCategory.PERSON_LEADERSHIP,
            metric_or_field="person",
            verbatim_quote="Elena Vance as Head of Infrastructure",
            context_snippet="appointed Elena Vance as Head of Infrastructure",
            subject="Meridian Pension Board",
            party_name="Elena Vance",
            role_as_published="Head of Infrastructure",
            value_numeric=None,
            attributes={
                "owner": "Meridian Pension Board",
                "date": "1 April 2026",
                "reader_scope": "whole",
            },
        ),
        RawExtractionCandidate(
            category=FactCategory.STRATEGY_MANDATE,
            metric_or_field="mandate",
            verbatim_quote="prohibits leveraged buyouts above 60% debt",
            context_snippet="Real Assets Sleeve prohibits leveraged buyouts above 60% debt",
            subject="Meridian Pension Board",
            value_numeric=None,
            attributes={
                "owner": "Meridian Pension Board",
                "date": "1 April 2026",
                "reader_scope": "part",
                "scope_subject": "Real Assets Sleeve",
            },
        ),
        RawExtractionCandidate(
            category=FactCategory.STRATEGY_MANDATE,
            metric_or_field="strategy",
            verbatim_quote="paraphrased quote not printed verbatim",
            value_numeric=None,
        ),
    ]
    grounded, rejected = ground_candidates(
        candidates,
        domain=ExtractionDomain.INSTITUTIONAL_LP,
        page_text=page_text,
        page_number=1,
    )
    assert len(grounded) == 2
    assert all(f.domain == ExtractionDomain.INSTITUTIONAL_LP for f in grounded)
    assert all(f.value_numeric is None for f in grounded)
    assert grounded[0].attributes["reader_scope"] == "whole"
    assert grounded[1].attributes["reader_scope"] == "part"
    assert grounded[1].attributes["scope_subject"] == "Real Assets Sleeve"
    assert len(rejected) == 1
    assert rejected[0].reason == RejectionReason.QUOTE_NOT_FOUND


@pytest.mark.asyncio
async def test_custom_domain_pack_works_without_modifying_core_enums() -> None:
    custom_pack = DomainPack(
        domain="custom_lp_governance",
        title="Custom LP Governance",
        instructions="Extract verbatim governance mandates with owner and reader_scope.",
        canonical_metrics=("mandate", "person"),
        examples=(
            FewShotExample(
                text="Board Chair Anna Lind confirmed a zero-coal policy in 2026.",
                extractions=(
                    RawExtractionCandidate(
                        category=FactCategory.STRATEGY_MANDATE,
                        metric_or_field="mandate",
                        verbatim_quote="zero-coal policy",
                        attributes={"owner": "Board", "reader_scope": "whole"},
                    ),
                ),
            ),
        ),
    )
    prompt = build_system_prompt([custom_pack])
    assert "Custom LP Governance (custom_lp_governance)" in prompt

    class _FakeClient:
        model_id = "fake-custom-model"

        async def extract_structured(self, *, system_prompt: str, user_prompt: str, schema: type[RawExtractionBatch]) -> RawExtractionBatch:
            return RawExtractionBatch(
                extractions=[
                    RawExtractionCandidate(
                        category=FactCategory.STRATEGY_MANDATE,
                        metric_or_field="mandate",
                        verbatim_quote="zero-coal policy",
                        attributes={"owner": "Board", "reader_scope": "whole"},
                    )
                ]
            )

    pages = [PageInput(page_number=1, text="Board Chair Anna Lind confirmed a zero-coal policy in 2026.")]
    run = await extract_pages(
        pages,
        client=_FakeClient(),
        packs=[custom_pack],
        min_page_chars=10,
    )
    assert run.domains == ("custom_lp_governance",)
    assert len(run.facts) == 1
    assert run.facts[0].domain == "custom_lp_governance"
    assert run.facts[0].source.verbatim_quote == "zero-coal policy"
    audit_html = render_audit_html(run, pages)
    assert "Domains: custom_lp_governance" in audit_html

    with pytest.raises(ValidationError):
        DomainPack(
            domain="   ",
            title="Blank",
            instructions="Bad",
            canonical_metrics=("mandate",),
            examples=(),
        )


def test_both_import_names_offer_the_same_things() -> None:
    import analystai_extract
    import ata_extract

    assert set(analystai_extract.__all__) == set(ata_extract.__all__)
    assert all(getattr(analystai_extract, name) is getattr(ata_extract, name) for name in ata_extract.__all__)
