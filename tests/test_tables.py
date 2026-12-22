"""Unit and fake-provider tests for header-spec + deterministic cell-copy table extraction."""

from __future__ import annotations

import json
from typing import TypeVar

import pytest
from pydantic import BaseModel

from ata_extract import (
    ExtractionDomain,
    FactCategory,
    PartyRole,
    TableColumnSpec,
    TableInput,
    TableSemanticSpec,
    apply_table_spec,
    apply_table_spec_detailed,
    extract_tables,
    get_domain_packs,
    parse_table_cell_number,
)

T = TypeVar("T", bound=BaseModel)


def test_parse_table_cell_number_handles_parens_commas_and_ranges() -> None:
    assert parse_table_cell_number("$1,245.50") == (1245.5, None, None)
    assert parse_table_cell_number("(14.2)") == (-14.2, None, None)
    assert parse_table_cell_number("$(9.8) million") == (-9.8, None, None)
    assert parse_table_cell_number("$85.1 million") == (85.1, None, None)
    assert parse_table_cell_number("$480 million") == (480.0, None, None)
    assert parse_table_cell_number("$1,200 (1)") == (1200.0, None, None)
    assert parse_table_cell_number("1,200*") == (1200.0, None, None)
    assert parse_table_cell_number("95.2%†") == (95.2, None, None)
    assert parse_table_cell_number("USD 142/sqm/mo") == (142.0, None, None)
    assert parse_table_cell_number("95%") == (95.0, None, None)
    assert parse_table_cell_number("60-65%") == (None, 60.0, 65.0)
    assert parse_table_cell_number("N/A") == (None, None, None)
    assert parse_table_cell_number("—") == (None, None, None)


def test_row_is_metric_financial_statement_copies_every_row_deterministically() -> None:
    table = TableInput(
        page_number=4,
        table_index=0,
        title="Consolidated Statements of Operations",
        unit_banner="USD millions",
        headers=("Line Item", "FY2025", "FY2024"),
        rows=(
            ("Total Revenue", "1,420.5", "1,280.0"),
            ("Operating Loss", "(18.4)", "(25.0)"),
            ("Adjusted EBITDA", "310.2", "N/A"),
        ),
    )
    spec = TableSemanticSpec(
        row_is_metric=True,
        table_subject="Apex Logistics Corp",
        subject_column_index=0,
        scale_note="USD millions",
        columns=[
            TableColumnSpec(
                column_index=1,
                category=FactCategory.FINANCIAL_METRIC,
                metric_or_field="from_row_label",
                currency="USD",
                period="FY2025",
            ),
            TableColumnSpec(
                column_index=2,
                category=FactCategory.FINANCIAL_METRIC,
                metric_or_field="from_row_label",
                currency="USD",
                period="FY2024",
            ),
        ],
    )

    facts = apply_table_spec(table, spec, domain=ExtractionDomain.FINANCE, document_id="10k-2025")
    assert len(facts) == 5  # N/A skipped
    by_key = {(f.metric_or_field, f.period): f for f in facts}
    assert by_key[("total_revenue", "FY2025")].value_numeric == 1420.5
    assert by_key[("operating_loss", "FY2025")].value_numeric == -18.4
    assert by_key[("operating_loss", "FY2025")].cell.row_index == 1
    assert by_key[("operating_loss", "FY2025")].cell.col_index == 1
    assert by_key[("operating_loss", "FY2025")].cell.cell_text == "(18.4)"


@pytest.mark.asyncio
async def test_extract_tables_row_is_subject_sends_only_sample_rows_but_extracts_all_rows() -> None:
    rows = tuple(
        (f"Park {i:02d}", "Bac Ninh", "95%", f"USD 5.{i}", f"Tenant {i}")
        for i in range(1, 11)
    )
    table = TableInput(
        page_number=7,
        title="Northern Vietnam Industrial Parks",
        headers=("Park", "Province", "Occupancy", "Asking Rent (USD/sqm/mo)", "Anchor Tenant"),
        rows=rows,
    )
    spec = TableSemanticSpec(
        row_is_metric=False,
        subject_column_index=0,
        geography_column_index=1,
        columns=[
            TableColumnSpec(column_index=2, category=FactCategory.REAL_ESTATE_METRIC, metric_or_field="occupancy_rate", unit="%"),
            TableColumnSpec(column_index=3, category=FactCategory.REAL_ESTATE_METRIC, metric_or_field="rent", unit="USD/sqm/month", currency="USD"),
            TableColumnSpec(column_index=4, category=FactCategory.COUNTERPARTY_ROLE, metric_or_field="tenant", party_role=PartyRole.TENANT, is_numeric=False),
        ],
    )

    class _FakeClient:
        model_id = "fake-table-v1"

        def __init__(self) -> None:
            self.seen_prompt = ""

        async def extract_structured(self, *, system_prompt: str, user_prompt: str, schema: type[T]) -> T:
            self.seen_prompt = user_prompt
            return schema.model_validate(spec.model_dump())

    client = _FakeClient()
    run = await extract_tables(
        [table],
        client=client,
        packs=get_domain_packs([ExtractionDomain.REAL_ESTATE]),
        sample_rows=3,
    )

    assert not run.is_partial
    assert "Park 03" in client.seen_prompt
    assert "Park 09" not in client.seen_prompt  # LLM only saw first 3 sample rows!
    assert run.rows_processed == 10
    assert len(run.facts) == 30  # All 10 rows x 3 columns deterministically extracted!
    assert any(f.subject == "Park 10" and f.party_name == "Tenant 10" and f.cell.row_index == 9 for f in run.facts)


@pytest.mark.asyncio
async def test_extract_tables_retries_validation_error_and_records_retry_count() -> None:
    table = TableInput(
        page_number=2,
        title="Multi-Horizon Performance (%)",
        headers=("Portfolio", "2024 Q1", "1 Year"),
        rows=(("WRS Total Fund", "4.45", "14.26"),),
    )
    good_spec = TableSemanticSpec(
        row_is_metric=False,
        subject_column_index=0,
        columns=[
            TableColumnSpec(column_index=1, category=FactCategory.PE_FUND_OR_LP, metric_or_field="investment_return", unit="%", period="2024 Q1"),
            TableColumnSpec(column_index=2, category=FactCategory.PE_FUND_OR_LP, metric_or_field="investment_return", unit="%", period="1 Year"),
        ],
    )

    class _FlakyClient:
        model_id = "fake-flaky-table"

        def __init__(self) -> None:
            self.calls = 0

        async def extract_structured(self, *, system_prompt: str, user_prompt: str, schema: type[T]) -> T:
            self.calls += 1
            if self.calls == 1:
                raise json.JSONDecodeError("bad json", "{", 1)
            assert "failed TableSemanticSpec schema validation" in user_prompt
            return schema.model_validate(good_spec.model_dump())

    client = _FlakyClient()
    run = await extract_tables(
        [table],
        client=client,
        packs=get_domain_packs([ExtractionDomain.PRIVATE_EQUITY]),
        max_validation_retries=1,
    )
    assert not run.is_partial
    assert run.retries_used == 1
    assert len(run.facts) == 2


def test_unlabelled_total_row_is_recorded_in_rejected_cells_not_dropped() -> None:
    table = TableInput(
        page_number=1,
        headers=("Item", "2025", "2024"),
        rows=(("Products", "$900.0", "$800.0"), ("", "$1,452.4", "—"), ("", "", "")),
    )
    spec = TableSemanticSpec(
        row_is_metric=True,
        subject_column_index=0,
        columns=[
            TableColumnSpec(column_index=i, category=FactCategory.FINANCIAL_METRIC, metric_or_field="from_row_label")
            for i in (1, 2)
        ],
    )
    facts, rejected = apply_table_spec_detailed(table, spec, domain=ExtractionDomain.FINANCE)
    assert [f.value_numeric for f in facts] == [900.0, 800.0]
    assert [(r.row_index, r.col_index, r.cell_text) for r in rejected] == [(1, 1, "$1,452.4")]


def test_basic_diluted_and_share_count_rows_never_inherit_table_wide_millions() -> None:
    labels = (
        "Net income", "Diluted", "Earnings per share:", "Basic", "Diluted",
        "Weighted average shares outstanding:", "Basic", "Diluted", "Diluted weighted average shares",
        "Repurchase of shares", "Diluted EPS",
    )  # fmt: skip
    table = TableInput(
        page_number=1,
        headers=("Item", "2025"),
        rows=tuple((label, "" if label.endswith(":") else "2.45") for label in labels),
    )
    spec = TableSemanticSpec(
        row_is_metric=True,
        subject_column_index=0,
        scale_note="USD millions",
        columns=[
            TableColumnSpec(
                column_index=1,
                category=FactCategory.FINANCIAL_METRIC,
                metric_or_field="from_row_label",
                unit="USD millions",
                currency="USD",
            )
        ],
    )
    facts = apply_table_spec(table, spec, domain=ExtractionDomain.FINANCE)
    assert [(f.cell.row_index, f.unit) for f in facts] == [
        (0, "USD millions"), (1, None), (3, "USD/share"), (4, "USD/share"),
        (6, None), (7, None), (8, None), (9, "USD millions"), (10, "USD/share"),
    ]  # fmt: skip


def test_label_column_is_not_copied_as_data_and_text_cells_get_no_banner_unit() -> None:
    table = TableInput(page_number=1, headers=("Deal", "Market", "Value"), rows=(("Alpha", "Japan", "120"),))
    spec = TableSemanticSpec(
        subject_column_index=0,
        scale_note="USD millions",
        columns=[
            TableColumnSpec(column_index=i, category=FactCategory.FINANCIAL_METRIC, metric_or_field=name, is_numeric=numeric)
            for i, name, numeric in ((0, "deal", True), (1, "market", False), (2, "deal_value", True))
        ],
    )
    facts, rejected = apply_table_spec_detailed(table, spec, domain=ExtractionDomain.MA)
    assert [(f.metric_or_field, f.value_text, f.value_numeric, f.unit) for f in facts] == [
        ("market", "Japan", None, None),
        ("deal_value", None, 120.0, "USD millions"),
    ]
    assert rejected == []
