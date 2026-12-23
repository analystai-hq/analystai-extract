"""Corporate finance and valuation domain pack."""

from __future__ import annotations

from ..contracts import (
    DomainPack,
    ExtractionDomain,
    FactCategory,
    FewShotExample,
    RawExtractionCandidate,
    ValueQualifier,
)

FINANCE_PACK = DomainPack(
    domain=ExtractionDomain.FINANCE,
    title="Corporate Finance & Valuation",
    instructions=(
        "Extract corporate financial metrics, margins, cash flows, balance-sheet items, leverage, and guidance "
        "from earnings decks, financial statements, and research reports. Always preserve scale headers such as "
        "'USD millions' or 'S$m' in unit, keep GAAP vs Adjusted/Pro Forma in qualifier, and keep "
        "parenthesized negative numbers (e.g. '(14.2)') negative in value_numeric."
    ),
    canonical_metrics=(
        "revenue",
        "gross_profit",
        "gross_margin_pct",
        "ebitda",
        "adjusted_ebitda",
        "ebitda_margin_pct",
        "ebit",
        "net_income",
        "noi",
        "ffo",
        "affo",
        "free_cash_flow",
        "capex",
        "total_debt",
        "net_debt",
        "cash_and_equivalents",
        "net_debt_to_ebitda",
        "interest_coverage",
        "eps",
        "dividend_per_share",
        "revenue_growth_yoy",
        "ev_to_ebitda",
        "ev_to_revenue",
        "pe_ratio",
        "p_to_nav",
    ),
    fields=("qualifier", "geography"),
    categories=("financial_metric", "deal_transaction", "timeline_milestone"),
    party_roles=(),
    qualifiers=(
        "actual",
        "ltm",
        "ntm",
        "forecast",
        "guidance",
        "pro_forma",
        "adjusted",
        "effective",
        "average",
        "target",
        "committed",
        "drawn",
        "yoy",
        "qoq",
    ),
    examples=(
        FewShotExample(
            text=(
                "Apex Logistics Corp (USD millions). FY2025 revenue reached $412.5M, up 14.2% YoY, while "
                "Adjusted EBITDA was $98.4M (23.9% margin). Net debt stood at $215.0M (2.2x Net Debt/EBITDA). "
                "Management guided FY2026 revenue of $450M-$475M."
            ),
            extractions=(
                RawExtractionCandidate(
                    category=FactCategory.FINANCIAL_METRIC,
                    metric_or_field="revenue",
                    verbatim_quote="$412.5M",
                    subject="Apex Logistics Corp",
                    value_numeric=412.5,
                    unit="USD million",
                    currency="USD",
                    period="FY2025",
                    qualifier=ValueQualifier.ACTUAL,
                ),
                RawExtractionCandidate(
                    category=FactCategory.FINANCIAL_METRIC,
                    metric_or_field="adjusted_ebitda",
                    verbatim_quote="$98.4M",
                    subject="Apex Logistics Corp",
                    value_numeric=98.4,
                    unit="USD million",
                    currency="USD",
                    period="FY2025",
                    qualifier=ValueQualifier.ADJUSTED,
                ),
                RawExtractionCandidate(
                    category=FactCategory.FINANCIAL_METRIC,
                    metric_or_field="net_debt_to_ebitda",
                    verbatim_quote="2.2x",
                    subject="Apex Logistics Corp",
                    value_numeric=2.2,
                    unit="x",
                    period="FY2025",
                    qualifier=ValueQualifier.ACTUAL,
                ),
                RawExtractionCandidate(
                    category=FactCategory.FINANCIAL_METRIC,
                    metric_or_field="revenue",
                    verbatim_quote="$450M-$475M",
                    subject="Apex Logistics Corp",
                    value_min=450.0,
                    value_max=475.0,
                    unit="USD million",
                    currency="USD",
                    period="FY2026",
                    qualifier=ValueQualifier.GUIDANCE,
                ),
            ),
        ),
    ),
)
