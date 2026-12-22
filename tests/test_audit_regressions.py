"""Regression tests for every P0, P1, and P2 finding from the independent audit."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path
from unittest.mock import patch

import pytest

from analystai_extract import (
    AnthropicStructuredClient,
    ExtractionClientError,
    ExtractionDomain,
    FactCategory,
    GeminiStructuredClient,
    OpenAICompatibleStructuredClient,
    PageInput,
    RawExtractionBatch,
    RawExtractionCandidate,
    RejectionReason,
    TableColumnSpec,
    TableInput,
    TableSemanticSpec,
    apply_table_spec_detailed,
    extract_pages,
    extract_tables,
    get_domain_packs,
    ground_candidates,
    parse_table_cell_number,
)
from ata_extract.clients import _parse_retry_after_seconds


def test_p1_4_rejects_fabricated_value_currency_and_scale_against_quote() -> None:
    """Reproduces the exact audit counterexample: quote 'USD 10 million' with value=999, currency=EUR, unit=billion."""
    page_text = "Net income USD 10 million in 2025."
    bad_value = RawExtractionCandidate(
        category=FactCategory.FINANCIAL_METRIC,
        metric_or_field="net_income",
        verbatim_quote="USD 10 million",
        value_numeric=999.0,
        currency="USD",
        unit="USD million",
        period="2025",
    )
    bad_sign = RawExtractionCandidate(
        category=FactCategory.FINANCIAL_METRIC,
        metric_or_field="net_income",
        verbatim_quote="USD 10 million",
        value_numeric=-10.0,
        currency="USD",
        unit="USD million",
        period="2025",
    )
    bad_currency = RawExtractionCandidate(
        category=FactCategory.FINANCIAL_METRIC,
        metric_or_field="net_income",
        verbatim_quote="USD 10 million",
        value_numeric=10.0,
        currency="EUR",
        unit="EUR million",
        period="2025",
    )
    bad_scale = RawExtractionCandidate(
        category=FactCategory.FINANCIAL_METRIC,
        metric_or_field="net_income",
        verbatim_quote="USD 10 million",
        value_numeric=10.0,
        currency="USD",
        unit="USD billion",
        period="2025",
    )
    good = RawExtractionCandidate(
        category=FactCategory.FINANCIAL_METRIC,
        metric_or_field="net_income",
        verbatim_quote="USD 10 million",
        value_numeric=10.0,
        currency="USD",
        unit="USD million",
        period="2025",
    )

    facts, rejected = ground_candidates(
        [bad_value, bad_sign, bad_currency, bad_scale, good],
        domain=ExtractionDomain.FINANCE,
        page_text=page_text,
        page_number=1,
    )
    assert len(facts) == 1
    assert facts[0].value_numeric == 10.0
    assert facts[0].currency == "USD"
    assert len(rejected) == 4
    assert all(r.reason == RejectionReason.VALUE_QUOTE_MISMATCH for r in rejected)


def test_p1_4_allows_negative_value_for_unicode_minus_or_explicit_loss_cue() -> None:
    page_text = "Operating margin was −12.5% and net loss of USD 10 million in FY2025."
    c_unicode = RawExtractionCandidate(
        category=FactCategory.FINANCIAL_METRIC,
        metric_or_field="operating_margin",
        verbatim_quote="−12.5%",
        value_numeric=-12.5,
        unit="%",
    )
    c_loss = RawExtractionCandidate(
        category=FactCategory.FINANCIAL_METRIC,
        metric_or_field="net_income",
        verbatim_quote="net loss of USD 10 million",
        value_numeric=-10.0,
        currency="USD",
        unit="USD million",
    )
    facts, rejected = ground_candidates([c_unicode, c_loss], domain=ExtractionDomain.FINANCE, page_text=page_text, page_number=1)
    assert len(rejected) == 0
    assert len(facts) == 2
    assert facts[0].value_numeric == -12.5
    assert facts[1].value_numeric == -10.0


def test_p1_5_table_parser_edge_cases_and_rejected_cells() -> None:
    # Unicode minus must parse as negative
    assert parse_table_cell_number("−12.5") == (-12.5, None, None)
    assert parse_table_cell_number("−1,250.5") == (-1250.5, None, None)
    # Malformed comma grouping must be rejected
    assert parse_table_cell_number("1,2,3") == (None, None, None)
    # Incompatible range scales must be rejected
    assert parse_table_cell_number("1m-2bn") == (None, None, None)
    # Compatible range scales still parse cleanly
    assert parse_table_cell_number("1m-2m") == (None, 1.0, 2.0)
    assert parse_table_cell_number("60-65%") == (None, 60.0, 65.0)

    table = TableInput(
        page_number=1,
        title="Portfolio",
        headers=("Asset", "Value"),
        rows=(
            ("Good Asset", "−12.5"),
            ("Malformed Group", "1,2,3"),
            ("Mixed Range", "1m-2bn"),
            ("Wrong Currency", "EUR 50m"),
        ),
    )
    spec = TableSemanticSpec(
        row_is_metric=False,
        subject_column_index=0,
        columns=[
            TableColumnSpec(
                column_index=1,
                category=FactCategory.FINANCIAL_METRIC,
                metric_or_field="ebitda",
                currency="USD",
                unit="USD million",
                is_numeric=True,
            )
        ],
    )
    facts, rejected_cells = apply_table_spec_detailed(table, spec, domain=ExtractionDomain.FINANCE)
    assert len(facts) == 1
    assert facts[0].value_numeric == -12.5
    assert len(rejected_cells) == 3
    assert {c.row_label for c in rejected_cells} == {"Malformed Group", "Mixed Range", "Wrong Currency"}


@pytest.mark.asyncio
async def test_p1_10_rejects_truncated_valid_json_across_providers() -> None:
    valid_batch_json = '{"extractions": []}'

    oa_client = OpenAICompatibleStructuredClient(api_key="test-key", model_id="test-model")
    with (
        patch(
            "ata_extract.clients._post_json_sync",
            return_value={"choices": [{"finish_reason": "length", "message": {"content": valid_batch_json}}]},
        ),
        pytest.raises(ExtractionClientError, match="truncated"),
    ):
        await oa_client.extract_structured(system_prompt="sys", user_prompt="usr", schema=RawExtractionBatch)

    gem_client = GeminiStructuredClient(api_key="test-key", model_id="gemini-3.1-flash-lite")
    with (
        patch(
            "ata_extract.clients._post_json_sync",
            return_value={"candidates": [{"finishReason": "MAX_TOKENS", "content": {"parts": [{"text": valid_batch_json}]}}]},
        ),
        pytest.raises(ExtractionClientError, match="truncated"),
    ):
        await gem_client.extract_structured(system_prompt="sys", user_prompt="usr", schema=RawExtractionBatch)

    anth_client = AnthropicStructuredClient(api_key="test-key", model_id="claude-haiku-5-5")
    with (
        patch(
            "ata_extract.clients._post_json_sync",
            return_value={"stop_reason": "refusal", "content": [{"type": "tool_use", "name": "emit_extractions", "input": {"extractions": []}}]},
        ),
        pytest.raises(ExtractionClientError, match="stop_reason"),
    ):
        await anth_client.extract_structured(system_prompt="sys", user_prompt="usr", schema=RawExtractionBatch)


def test_p1_11_retry_after_parses_seconds_and_http_date() -> None:
    assert _parse_retry_after_seconds("25") == 25.0
    assert _parse_retry_after_seconds("1.5") == 1.5
    future_dt = datetime.now(UTC) + timedelta(seconds=30)
    parsed = _parse_retry_after_seconds(format_datetime(future_dt, usegmt=True))
    assert parsed is not None
    assert 25.0 <= parsed <= 35.0
    assert _parse_retry_after_seconds("not-a-date") is None


def test_p1_12_duplicate_value_in_same_sentence_disambiguates_with_context() -> None:
    page_text = "Gamma occupancy was 95% in 2024 and 95% in 2025."
    without_ctx = [
        RawExtractionCandidate(category=FactCategory.REAL_ESTATE_METRIC, metric_or_field="occupancy_rate", verbatim_quote="95%", value_numeric=95.0, unit="%", period="2024"),
        RawExtractionCandidate(category=FactCategory.REAL_ESTATE_METRIC, metric_or_field="occupancy_rate", verbatim_quote="95%", value_numeric=95.0, unit="%", period="2025"),
    ]
    facts_no_ctx, rej_no_ctx = ground_candidates(without_ctx, domain=ExtractionDomain.REAL_ESTATE, page_text=page_text, page_number=1)
    assert len(facts_no_ctx) == 0
    assert len(rej_no_ctx) == 2
    assert all(r.reason == RejectionReason.AMBIGUOUS_DUPLICATE_QUOTE for r in rej_no_ctx)

    with_ctx = [
        RawExtractionCandidate(category=FactCategory.REAL_ESTATE_METRIC, metric_or_field="occupancy_rate", verbatim_quote="95%", context_snippet="95% in 2024", value_numeric=95.0, unit="%", period="2024"),
        RawExtractionCandidate(category=FactCategory.REAL_ESTATE_METRIC, metric_or_field="occupancy_rate", verbatim_quote="95%", context_snippet="95% in 2025", value_numeric=95.0, unit="%", period="2025"),
    ]
    facts_ctx, rej_ctx = ground_candidates(with_ctx, domain=ExtractionDomain.REAL_ESTATE, page_text=page_text, page_number=1)
    assert len(rej_ctx) == 0
    assert len(facts_ctx) == 2
    assert facts_ctx[0].source.char_start < facts_ctx[1].source.char_start
    assert page_text[facts_ctx[0].source.char_start : facts_ctx[0].source.char_end] == "95%"
    assert page_text[facts_ctx[1].source.char_start : facts_ctx[1].source.char_end] == "95%"


@pytest.mark.asyncio
async def test_p2_empty_packs_raises_value_error_not_index_error() -> None:
    class _DummyClient:
        model_id = "dummy"

        async def extract_structured(self, *, system_prompt: str, user_prompt: str, schema: type):
            return schema()

    with pytest.raises(ValueError, match="At least one DomainPack"):
        await extract_pages([PageInput(page_number=1, text="A" * 200)], client=_DummyClient(), packs=[])


@pytest.mark.asyncio
async def test_p0_2_shared_semaphore_caps_combined_prose_and_table_concurrency() -> None:
    active = 0
    max_observed = 0

    class _CountingClient:
        model_id = "counting"

        async def extract_structured(self, *, system_prompt: str, user_prompt: str, schema: type):
            nonlocal active, max_observed
            active += 1
            max_observed = max(max_observed, active)
            await asyncio.sleep(0.03)
            active -= 1
            return schema()

    shared_sem = asyncio.Semaphore(3)
    client = _CountingClient()
    packs = get_domain_packs([ExtractionDomain.FINANCE])
    pages = [PageInput(page_number=i, text=f"Revenue was USD {i}00 million in FY2025. " * 6) for i in range(1, 7)]
    tables = [TableInput(page_number=i, title=f"T{i}", headers=("Item", "2025"), rows=(("Revenue", "100"),)) for i in range(1, 7)]

    await asyncio.gather(
        extract_pages(pages, client=client, packs=packs, semaphore=shared_sem),
        extract_tables(tables, client=client, packs=packs, semaphore=shared_sem),
    )
    assert max_observed <= 3


def test_p0_3_and_p2_hf_demo_strict_byok_and_fictional_samples() -> None:
    app_src = Path(__file__).resolve().parents[1] / "hf_space" / "app.py"
    text = app_src.read_text(encoding="utf-8")
    assert "os.environ" not in text
    assert "ANTHROPIC_API_KEY" not in text
    assert "OPENROUTER_API_KEY" not in text
    assert "Meridian Infrastructure Trust" in text


def test_p0_1_strict_benchmark_scorer_rejects_partial_substrings_wrong_signs_and_missing_years() -> None:
    from benchmarks.scoring import (
        strict_keywords_match,
        strict_value_matches,
        strict_year_matches,
    )

    assert strict_value_matches("120", "12") is False
    assert strict_value_matches("12", "120") is False
    assert strict_value_matches("-100", "wrong", 100.0) is False
    assert strict_value_matches("-100", "100") is False
    assert strict_value_matches("(100)", "-100") is True
    assert strict_value_matches("−12.5%", "-12.5%") is True
    assert strict_year_matches("2019", "1919") is False
    assert strict_year_matches("2019", "FY2019") is True
    assert strict_year_matches("", "2019") is False
    assert strict_keywords_match((), "anything") is False
    assert strict_keywords_match(("net", "income"), "net revenue") is False
    assert strict_keywords_match(("net", "income"), "net income") is True


def test_audit2_grounding_rejects_partial_number_and_dropped_sign_substrings() -> None:
    """'5%' must never ground inside '15%'; '15%' must never ground inside '-15%' or '(15%)'."""
    page_text = "Operating margin was -15% while loss was (1,890.4) on 120 units and yield 25%."
    traps = [
        RawExtractionCandidate(category=FactCategory.FINANCIAL_METRIC, metric_or_field="yield", verbatim_quote="5%", value_numeric=5.0, unit="%"),
        RawExtractionCandidate(category=FactCategory.FINANCIAL_METRIC, metric_or_field="operating_margin", verbatim_quote="15%", context_snippet="margin was -15%", value_numeric=15.0, unit="%"),
        RawExtractionCandidate(category=FactCategory.FINANCIAL_METRIC, metric_or_field="net_income", verbatim_quote="1,890.4", value_numeric=1890.4),
        RawExtractionCandidate(category=FactCategory.FINANCIAL_METRIC, metric_or_field="units", verbatim_quote="12", value_numeric=12.0),
    ]
    facts, rejected = ground_candidates(traps, domain=ExtractionDomain.FINANCE, page_text=page_text, page_number=1)
    assert len(facts) == 0
    assert len(rejected) == 4


def test_audit2_table_cell_explicit_scale_percent_and_per_share_override_money_banner() -> None:
    """'1.2bn', '15.4%', and per-share rows must not inherit 'USD millions' blindly."""
    table = TableInput(
        page_number=1,
        title="Consolidated Operations",
        unit_banner="USD in millions",
        headers=("Line Item", "FY2025"),
        rows=(
            ("Revenue", "1.2bn"),
            ("Operating Margin", "15.4%"),
            ("Diluted EPS (per share)", "2.45"),
            ("EBITDA", "320.0"),
        ),
    )
    spec = TableSemanticSpec(
        row_is_metric=True,
        table_subject="Acme Corp",
        subject_column_index=0,
        scale_note="USD millions",
        columns=[
            TableColumnSpec(
                column_index=1,
                category=FactCategory.FINANCIAL_METRIC,
                metric_or_field="from_row_label",
                unit="USD millions",
                currency="USD",
                period="FY2025",
                is_numeric=True,
            )
        ],
    )
    facts, rejected = apply_table_spec_detailed(table, spec, domain=ExtractionDomain.FINANCE)
    assert len(rejected) == 0
    by_metric = {f.metric_or_field: f for f in facts}
    assert by_metric["revenue"].value_numeric == 1.2
    assert by_metric["revenue"].unit == "USD billion"
    assert by_metric["operating_margin"].value_numeric == 15.4
    assert by_metric["operating_margin"].unit == "%"
    assert by_metric["operating_margin"].currency is None
    assert by_metric["diluted_eps_per_share"].value_numeric == 2.45
    assert by_metric["diluted_eps_per_share"].unit == "USD/share"
    assert by_metric["ebitda"].unit == "USD millions"


@pytest.mark.asyncio
async def test_audit2_http_exception_on_one_page_does_not_kill_whole_document() -> None:
    import http.client

    oa_client = OpenAICompatibleStructuredClient(api_key="test-key", model_id="test-model")
    call_num = 0

    def _flaky_urlopen(*args, **kwargs):
        nonlocal call_num
        call_num += 1
        if call_num <= 3:
            raise http.client.RemoteDisconnected("Remote end closed connection without response")

        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return (
                    b'{"choices": [{"finish_reason": "stop", "message": {"content": '
                    b'"{\\"extractions\\": [{\\"category\\": \\"financial_metric\\", \\"metric_or_field\\": \\"revenue\\", '
                    b'\\"verbatim_quote\\": \\"USD 500 million\\", \\"value_numeric\\": 500.0, \\"currency\\": \\"USD\\", \\"unit\\": \\"USD million\\"}]}"}}]}'
                )

        return _Resp()

    pages = [
        PageInput(page_number=1, text="Page 1 reported annual revenue of USD 100 million in FY2025 with strong operating cash flow across all regions."),
        PageInput(page_number=2, text="Page 2 reported annual revenue of USD 500 million in FY2025 with strong operating cash flow across all regions."),
    ]
    with patch("ata_extract.clients._NO_REDIRECT_OPENER.open", side_effect=_flaky_urlopen), patch("ata_extract.clients.time.sleep"):
        run = await extract_pages(
            pages,
            client=oa_client,
            packs=get_domain_packs([ExtractionDomain.FINANCE]),
            max_concurrency=1,
        )
    assert run.is_partial is True
    assert len(run.chunk_failures) == 1
    assert run.chunk_failures[0].page_number == 1
    assert len(run.facts) == 1
    assert run.facts[0].source.page_number == 2
    assert run.facts[0].value_numeric == 500.0


def test_audit2_public_api_license_and_hf_space_config() -> None:
    import analystai_extract

    assert not hasattr(analystai_extract, "AtaAIRouterClient")
    root = Path(__file__).resolve().parents[1]
    license_text = (root / "LICENSE").read_text(encoding="utf-8")
    assert "TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION" in license_text
    space_readme = (root / "hf_space" / "README.md").read_text(encoding="utf-8")
    assert "python_version: 3.11" in space_readme
    assert "sdk: gradio" in space_readme


def test_audit3_empty_json_object_fails_validation_and_usd_parens_and_dedup() -> None:
    from pydantic import ValidationError

    from analystai_extract import merge_grounded_facts

    # Empty {} must NOT silently validate as empty extractions or empty columns
    with pytest.raises(ValidationError):
        RawExtractionBatch.model_validate({})
    with pytest.raises(ValidationError):
        TableSemanticSpec.model_validate({})

    # Explicit empty arrays remain valid
    assert RawExtractionBatch.model_validate({"extractions": []}).extractions == []
    assert TableSemanticSpec.model_validate({"columns": []}).columns == []

    # 'USD (12)' must parse as -12.0 (footnote stripper must NOT eat '(12)')
    assert parse_table_cell_number("USD (12)") == (-12.0, None, None)
    assert parse_table_cell_number("1,200 (1)") == (1200.0, None, None)

    # Duplicate TableColumnSpec entries must NOT emit duplicate facts
    tbl = TableInput(page_number=1, title="T", headers=("Asset", "Value"), rows=(("Alpha", "100"),))
    col = TableColumnSpec(column_index=1, category=FactCategory.FINANCIAL_METRIC, metric_or_field="revenue", is_numeric=True)
    spec = TableSemanticSpec(columns=[col, col])
    facts, _ = apply_table_spec_detailed(tbl, spec, domain=ExtractionDomain.FINANCE)
    assert len(facts) == 1

    # merge_grounded_facts must NOT collapse facts from two distinct document_ids
    cand = RawExtractionCandidate(category=FactCategory.FINANCIAL_METRIC, metric_or_field="revenue", verbatim_quote="USD 10 million", value_numeric=10.0, currency="USD", unit="USD million")
    f1, _ = ground_candidates([cand], domain=ExtractionDomain.FINANCE, page_text="Revenue USD 10 million.", page_number=1, document_id="doc-a")
    f2, _ = ground_candidates([cand], domain=ExtractionDomain.FINANCE, page_text="Revenue USD 10 million.", page_number=1, document_id="doc-b")
    merged = merge_grounded_facts([f1, f2])
    assert len(merged) == 2


def test_audit4_chunk_boundary_scale_currency_year_hyphen_and_per_share_hyphen() -> None:
    from analystai_extract import TextChunk

    # 1. Chunk boundary must validate against full page_text, not just chunk.text
    page_text = "Revenue grew 15% and margin was -15%."
    chunk_at_5 = TextChunk(page_number=1, chunk_index=1, char_start=14, char_end=len(page_text), text=page_text[14:])
    c_5 = RawExtractionCandidate(category=FactCategory.FINANCIAL_METRIC, metric_or_field="growth", verbatim_quote="5%", value_numeric=5.0, unit="%")
    facts, rejected = ground_candidates([c_5], domain=ExtractionDomain.FINANCE, page_text=page_text, page_number=1, chunk=chunk_at_5)
    assert len(facts) == 0 and len(rejected) == 1

    chunk_at_15 = TextChunk(page_number=1, chunk_index=1, char_start=33, char_end=len(page_text), text=page_text[33:])
    c_15 = RawExtractionCandidate(category=FactCategory.FINANCIAL_METRIC, metric_or_field="margin", verbatim_quote="15%", value_numeric=15.0, unit="%")
    facts, rejected = ground_candidates([c_15], domain=ExtractionDomain.FINANCE, page_text=page_text, page_number=1, chunk=chunk_at_15)
    assert len(facts) == 0 and len(rejected) == 1

    # 2. Value consistency: USD 1.2bn as millions, US$10 million as SGD, FY2025 -15% as +15%
    c_bn = RawExtractionCandidate(category=FactCategory.FINANCIAL_METRIC, metric_or_field="rev", verbatim_quote="USD 1.2bn", value_numeric=1.2, currency="USD", unit="USD million")
    c_us = RawExtractionCandidate(category=FactCategory.FINANCIAL_METRIC, metric_or_field="rev", verbatim_quote="US$10 million", value_numeric=10.0, currency="SGD", unit="SGD million")
    c_fy = RawExtractionCandidate(category=FactCategory.FINANCIAL_METRIC, metric_or_field="margin", verbatim_quote="FY2025 -15%", value_numeric=15.0, unit="%")
    p2 = "Revenue USD 1.2bn, profit US$10 million, margin FY2025 -15%."
    facts, rejected = ground_candidates([c_bn, c_us, c_fy], domain=ExtractionDomain.FINANCE, page_text=p2, page_number=1)
    assert len(facts) == 0
    assert len(rejected) == 3
    assert all(r.reason == RejectionReason.VALUE_QUOTE_MISMATCH for r in rejected)

    # 3. Table correctness: hyphenated 'Per-share earnings' and repeated column_index in row_is_metric=True mode
    tbl = TableInput(page_number=1, title="IS", headers=("Line Item", "FY2025"), rows=(("Per-share earnings", "2.10"),))
    spec = TableSemanticSpec(
        row_is_metric=True,
        table_subject="Acme",
        subject_column_index=0,
        scale_note="USD millions",
        columns=[
            TableColumnSpec(column_index=1, category=FactCategory.FINANCIAL_METRIC, metric_or_field="from_row_label", unit="USD millions", currency="USD", period="FY2025"),
            TableColumnSpec(column_index=1, category=FactCategory.FINANCIAL_METRIC, metric_or_field="duplicate_alias", unit="USD millions", currency="USD", period="FY2025"),
        ],
    )
    t_facts, _ = apply_table_spec_detailed(tbl, spec, domain=ExtractionDomain.FINANCE)
    assert len(t_facts) == 1
    assert t_facts[0].unit == "USD/share"


def test_audit5_fable_sign_paren_scale_and_asymmetric_range_regressions() -> None:
    # 1. Dropped accounting parens / unary minus across currency symbol: ($14.2), -$15 million, (15%)
    page = "Loss was ($14.2) million, cash flow was -$15 million, and margin was (15%)."
    traps = [
        RawExtractionCandidate(category=FactCategory.FINANCIAL_METRIC, metric_or_field="loss", verbatim_quote="14.2", value_numeric=14.2),
        RawExtractionCandidate(category=FactCategory.FINANCIAL_METRIC, metric_or_field="cf", verbatim_quote="$15 million", value_numeric=15.0, currency="USD", unit="USD million"),
        RawExtractionCandidate(category=FactCategory.FINANCIAL_METRIC, metric_or_field="margin", verbatim_quote="15", value_numeric=15.0, unit="%"),
    ]
    facts, rejected = ground_candidates(traps, domain=ExtractionDomain.FINANCE, page_text=page, page_number=1)
    assert len(facts) == 0 and len(rejected) == 3

    # 2. Asymmetric spacing 'Revenue 120 -15% YoY': +15 rejected, -15 accepted
    page_yoy = "Revenue 120 -15% YoY."
    bad_pos = RawExtractionCandidate(category=FactCategory.FINANCIAL_METRIC, metric_or_field="yoy", verbatim_quote="Revenue 120 -15% YoY", value_numeric=15.0, unit="%")
    good_neg = RawExtractionCandidate(category=FactCategory.FINANCIAL_METRIC, metric_or_field="yoy", verbatim_quote="Revenue 120 -15% YoY", value_numeric=-15.0, unit="%")
    f_yoy, r_yoy = ground_candidates([bad_pos, good_neg], domain=ExtractionDomain.FINANCE, page_text=page_yoy, page_number=1)
    assert len(f_yoy) == 1 and f_yoy[0].value_numeric == -15.0
    assert len(r_yoy) == 1 and r_yoy[0].reason == RejectionReason.VALUE_QUOTE_MISMATCH

    # 3. 'SGD 950 billion' with unit='SGD m' must be rejected as scale contradiction
    bad_scale = RawExtractionCandidate(category=FactCategory.DEAL_TRANSACTION, metric_or_field="ev", verbatim_quote="SGD 950 billion", value_numeric=950.0, currency="SGD", unit="SGD m")
    f_sc, r_sc = ground_candidates([bad_scale], domain=ExtractionDomain.MA, page_text="EV of SGD 950 billion.", page_number=1)
    assert len(f_sc) == 0 and len(r_sc) == 1 and r_sc[0].reason == RejectionReason.VALUE_QUOTE_MISMATCH

    # 4. Gemini client must send x-goog-api-key header, never ?key= in URL
    root = Path(__file__).resolve().parents[1]
    clients_src = (root / "src" / "ata_extract" / "clients.py").read_text(encoding="utf-8")
    assert "?key=" not in clients_src
    assert '"x-goog-api-key"' in clients_src

    # 5. HF Space config uses allowed colorTo: gray, gradio 5.50.0, and iframe isolation
    space_readme = (root / "hf_space" / "README.md").read_text(encoding="utf-8")
    assert "colorTo: gray" in space_readme
    assert "sdk_version: 5.50.0" in space_readme
    app_src = (root / "hf_space" / "app.py").read_text(encoding="utf-8")
    assert "<iframe srcdoc=" in app_src
    assert "MAX_INPUT_CHARS" in app_src


def test_audit6_security_redos_redirect_key_newline_ssrf_and_model_path() -> None:
    import time

    from analystai_extract import strip_json_fence

    # 1. ReDoS immunity on all previously vulnerable inputs (must finish in < 0.1s total)
    t0 = time.perf_counter()
    assert parse_table_cell_number("$" + " " * 500 + "x") == (None, None, None)
    assert parse_table_cell_number("1" + " " * 500 + "-" + " " * 500 + "!") == (None, None, None)
    assert parse_table_cell_number("*" * 50_000 + "a") == (None, None, None)
    assert strip_json_fence("```" + "\n" * 50_000 + "x").startswith("```")
    bad_quote = "x" + " " * 2_000 + "x"
    c = RawExtractionCandidate(category=FactCategory.FINANCIAL_METRIC, metric_or_field="rev", verbatim_quote=bad_quote, value_numeric=1.0)
    ground_candidates([c], domain=ExtractionDomain.FINANCE, page_text=bad_quote, page_number=1)
    assert time.perf_counter() - t0 < 0.25

    # 2. Control characters / newlines in API key rejected WITHOUT echoing the key
    with pytest.raises(ValueError) as exc_info:
        OpenAICompatibleStructuredClient(api_key="sk-SE\nCRET-123", model_id="gpt-4.1-mini")
    assert "sk-SE" not in str(exc_info.value)
    assert "CRET-123" not in str(exc_info.value)

    # 3. file:// and non-localhost http:// base_url rejected
    with pytest.raises(ValueError, match="https://"):
        OpenAICompatibleStructuredClient(api_key="sk-valid", model_id="m", base_url="file:///etc/passwd")
    with pytest.raises(ValueError, match="https://"):
        OpenAICompatibleStructuredClient(api_key="sk-valid", model_id="m", base_url="http://example.com/v1")

    # 4. Gemini model_id path traversal rejected
    with pytest.raises(ValueError, match="model_id"):
        GeminiStructuredClient(api_key="gk-valid", model_id="../../v1beta/files?x=")
