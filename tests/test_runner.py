"""Fake-provider async tests for runner parallelism, retries, partial failures, and HTML viewer."""

from __future__ import annotations

import json
from typing import TypeVar

import pytest
from pydantic import BaseModel

from ata_extract import (
    ExtractionClientError,
    ExtractionDomain,
    FactCategory,
    PageInput,
    PartyRole,
    RawExtractionBatch,
    RawExtractionCandidate,
    extract_pages,
    get_domain_packs,
    render_audit_html,
)

T = TypeVar("T", bound=BaseModel)


class FakeStructuredClient:
    """Deterministic fake provider for contract testing without live network calls."""

    def __init__(self, responses: list[RawExtractionBatch | Exception]) -> None:
        self.model_id = "fake-structured-v1"
        self._responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    async def extract_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
    ) -> T:
        self.calls.append((system_prompt, user_prompt))
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return schema.model_validate(item.model_dump())


@pytest.mark.asyncio
async def test_extract_pages_retries_validation_error_and_renders_audit_html() -> None:
    page = PageInput(
        page_number=1,
        source_label="Deal Press Release p.1",
        text=(
            "On 10 June 2026, Apex Capital agreed to acquire Delta Cold Storage from VendorCo for USD 320 million "
            "at 12.0x EBITDA. The facility provides 45,000 pallet positions in Singapore."
        ),
    )
    good_batch = RawExtractionBatch(
        extractions=[
            RawExtractionCandidate(
                category=FactCategory.COUNTERPARTY_ROLE,
                metric_or_field="buyer",
                verbatim_quote="Apex Capital",
                party_name="Apex Capital",
                party_role=PartyRole.BUYER,
            ),
            RawExtractionCandidate(
                category=FactCategory.DEAL_TRANSACTION,
                metric_or_field="purchase_price",
                verbatim_quote="USD 320 million",
                subject="Delta Cold Storage",
                value_numeric=320.0,
                unit="USD million",
                currency="USD",
            ),
        ]
    )

    client = FakeStructuredClient([json.JSONDecodeError("bad json", "{", 1), good_batch])
    run = await extract_pages(
        [page],
        client=client,
        packs=get_domain_packs([ExtractionDomain.MA, ExtractionDomain.REAL_ASSETS]),
        document_id="deal-001",
        max_validation_retries=1,
    )

    assert not run.is_partial
    assert run.retries_used == 1
    assert run.pages_read == 1
    assert len(run.facts) == 2
    assert "failed schema validation" in client.calls[1][1]

    html_doc = render_audit_html(run, [page])
    assert "Apex Capital" in html_doc
    assert "USD 320 million" in html_doc
    assert "Grounded: 2" in html_doc


@pytest.mark.asyncio
async def test_chunk_failure_is_explicit_and_marks_run_partial() -> None:
    pages = [
        PageInput(
            page_number=1,
            text="Nordic Pension committed EUR 150 million to Meridian Infrastructure Fund IV in Q1 2026 (2025 vintage).",
        ),
        PageInput(
            page_number=2,
            text="Short",  # skipped (< min_page_chars)
        ),
    ]
    client = FakeStructuredClient([ExtractionClientError("HTTP 429 rate limited")])
    run = await extract_pages(
        pages,
        client=client,
        packs=get_domain_packs([ExtractionDomain.PRIVATE_EQUITY]),
        document_id="lp-doc-002",
        min_page_chars=40,
    )

    assert run.is_partial is True
    assert run.pages_skipped == 1
    assert run.pages_read == 0
    assert len(run.chunk_failures) == 1
    assert run.chunk_failures[0].error_type == "ExtractionClientError"
