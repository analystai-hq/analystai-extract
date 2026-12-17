"""Hardcore adversarial edge-case stress tests for analystai-extract."""

from __future__ import annotations

from ata_extract import (
    ExtractionDomain,
    ExtractionRun,
    FactCategory,
    PageInput,
    RawExtractionCandidate,
    TableColumnSpec,
    TableInput,
    TableSemanticSpec,
    apply_table_spec,
    chunk_page_text,
    ground_candidates,
    parse_table_cell_number,
    render_audit_html,
)


def test_huge_25k_char_page_preserves_every_character_and_exact_offsets() -> None:
    header = "CONSOLIDATED SCHEDULE OF INVESTMENTS (USD thousands)\n"
    body = "".join(
        f"Fund Vehicle #{i:03d}: commitment USD {100 + i}.5 million, Net IRR {10 + (i % 12)}.4%, TVPI 1.{20 + (i % 60)}x.\n"
        for i in range(1, 360)
    )
    page_text = header + body
    assert len(page_text) > 25_000

    chunks = chunk_page_text(page_text, page_number=1, max_char_buffer=1_200, page_head_chars=len(header))
    assert len(chunks) >= 20
    # Verify contiguous exact reconstruction with zero lost characters
    reconstructed = "".join(c.text for c in chunks)
    assert reconstructed == page_text
    for c in chunks:
        assert page_text[c.char_start : c.char_end] == c.text


def test_uneven_table_rows_and_zero_values_do_not_crash_or_drop_zero() -> None:
    table = TableInput(
        page_number=1,
        title="Messy PDF Table with Uneven Rows & Zeroes",
        headers=("Asset", "Occupancy", "Debt", "Note"),
        rows=(
            ("Park A", "0%", "$0"),  # shorter than headers!
            ("Park B", "100%", "(0.0)", "fully leased", "extra stray col"),  # longer than headers!
            ("", "", "", ""),  # blank row
            ("Park C", "95.2%†", "$1,200 (1)", "estimated*"),
        ),
    )
    spec = TableSemanticSpec(
        row_is_metric=False,
        subject_column_index=0,
        columns=[
            TableColumnSpec(column_index=1, category=FactCategory.REAL_ESTATE_METRIC, metric_or_field="occupancy_rate", unit="%"),
            TableColumnSpec(column_index=2, category=FactCategory.FINANCIAL_METRIC, metric_or_field="total_debt", unit="USD"),
        ],
    )
    facts = apply_table_spec(table, spec, domain=ExtractionDomain.REAL_ESTATE)
    assert len(facts) == 6
    by_subj_metric = {(f.subject, f.metric_or_field): f.value_numeric for f in facts}
    assert by_subj_metric[("Park A", "occupancy_rate")] == 0.0
    assert by_subj_metric[("Park A", "total_debt")] == 0.0
    assert by_subj_metric[("Park B", "total_debt")] == 0.0
    assert by_subj_metric[("Park C", "occupancy_rate")] == 95.2
    assert by_subj_metric[("Park C", "total_debt")] == 1200.0


def test_unicode_currencies_and_smart_quotes_parse_and_ground_strictly() -> None:
    assert parse_table_cell_number("€ 944 billion") == (944.0, None, None)
    assert parse_table_cell_number("£3.9 billion") == (3.9, None, None)
    assert parse_table_cell_number("S$1.2bn") == (1.2, None, None)
    assert parse_table_cell_number("¥500M") == (500.0, None, None)
    assert parse_table_cell_number("₫1,200") == (1200.0, None, None)

    page_text = "Group’s total AUM reached € 944 billion — up 5.8% YoY."
    grounded, rejected = ground_candidates(
        [
            RawExtractionCandidate(
                category=FactCategory.PE_FUND_OR_LP,
                metric_or_field="aum",
                verbatim_quote="€ 944 billion",
                context_snippet="total AUM reached € 944 billion",
                value_numeric=944.0,
                unit="EUR billion",
                currency="EUR",
            )
        ],
        domain=ExtractionDomain.PRIVATE_EQUITY,
        page_text=page_text,
        page_number=1,
    )
    assert rejected == []
    assert len(grounded) == 1
    f = grounded[0]
    assert page_text[f.source.char_start : f.source.char_end] == "€ 944 billion"


def test_audit_html_escapes_script_injection_in_document_text() -> None:
    malicious = "Revenue reached <script>alert(1)</script> $500M in FY2025."
    grounded, _ = ground_candidates(
        [
            RawExtractionCandidate(
                category=FactCategory.FINANCIAL_METRIC,
                metric_or_field="revenue",
                verbatim_quote="$500M",
                value_numeric=500.0,
            )
        ],
        domain=ExtractionDomain.FINANCE,
        page_text=malicious,
        page_number=1,
    )
    run = ExtractionRun(
        document_id="<img src=x onerror=alert(1)>",
        domains=(ExtractionDomain.FINANCE,),
        facts=tuple(grounded),
    )
    rendered = render_audit_html(run, [PageInput(page_number=1, text=malicious)])
    assert "<script>" not in rendered
    assert "<img src=x" not in rendered
    assert "&lt;script&gt;" in rendered
