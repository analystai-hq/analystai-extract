"""Commercial and industrial real-estate extraction domain pack."""

from __future__ import annotations

from ..contracts import (
    DomainPack,
    ExtractionDomain,
    FactCategory,
    FewShotExample,
    PartyRole,
    RawExtractionCandidate,
    ValueQualifier,
)

REAL_ESTATE_PACK = DomainPack(
    domain=ExtractionDomain.REAL_ESTATE,
    title="Real Estate (Industrial, Logistics, Commercial)",
    instructions=(
        "Extract market and property-level real estate facts: asking vs effective rents (USD/sqm/month or "
        "USD/sqm/lease term), occupancy and vacancy rates, cap rates and NPI yields, WALE, land area (ha), "
        "GFA/NLA (sqm), new/future supply, net absorption, remaining land lease tenure, and named tenants, "
        "developers, and operators. In row-per-asset tables, tie each number to its own row's asset name."
    ),
    canonical_metrics=(
        "rent",
        "land_lease_rate",
        "rent_growth_yoy",
        "occupancy_rate",
        "vacancy_rate",
        "cap_rate",
        "npi_yield",
        "wale_years",
        "land_area",
        "gfa",
        "nla",
        "new_supply",
        "future_supply",
        "net_absorption",
        "remaining_lease_years",
        "clear_height_m",
    ),
    fields=("qualifier", "geography", "party_name", "party_role", "role_as_published", "attributes"),
    categories=(
        "real_estate_metric",
        "financial_metric",
        "deal_transaction",
        "counterparty_role",
        "timeline_milestone",
        "tenure_regulatory",
    ),
    party_roles=(
        "tenant",
        "landlord",
        "developer",
        "operator",
        "buyer",
        "seller",
        "jv_partner",
        "lender",
        "financial_advisor",
    ),
    qualifiers=("actual", "forecast", "asking", "effective", "prime", "average", "median", "target", "yoy", "qoq"),
    examples=(
        FewShotExample(
            text=(
                "Northern Vietnam industrial land occupancy reached 64% in Q2 2026, with average asking land rent "
                "at USD 142/sqm/lease term. Harborline Logistics Park Phase 3 in Binh Duong has a GFA of 122,000 sqm, "
                "a remaining land lease of 38 years, an initial NPI yield of 7.6%, and is 98% occupied with Nordic Freight "
                "as anchor tenant."
            ),
            extractions=(
                RawExtractionCandidate(
                    category=FactCategory.REAL_ESTATE_METRIC,
                    metric_or_field="occupancy_rate",
                    verbatim_quote="64%",
                    value_numeric=64.0,
                    unit="%",
                    period="Q2 2026",
                    geography="Northern Vietnam",
                    qualifier=ValueQualifier.ACTUAL,
                    attributes={"asset_type": "industrial_park"},
                ),
                RawExtractionCandidate(
                    category=FactCategory.REAL_ESTATE_METRIC,
                    metric_or_field="land_lease_rate",
                    verbatim_quote="USD 142/sqm/lease term",
                    value_numeric=142.0,
                    unit="USD/sqm/lease term",
                    currency="USD",
                    period="Q2 2026",
                    geography="Northern Vietnam",
                    qualifier=ValueQualifier.ASKING,
                    attributes={"asset_type": "industrial_park"},
                ),
                RawExtractionCandidate(
                    category=FactCategory.REAL_ESTATE_METRIC,
                    metric_or_field="gfa",
                    verbatim_quote="122,000 sqm",
                    subject="Harborline Logistics Park Phase 3",
                    value_numeric=122000.0,
                    unit="sqm",
                    geography="Binh Duong",
                    attributes={"asset_type": "logistics_center"},
                ),
                RawExtractionCandidate(
                    category=FactCategory.TENURE_REGULATORY,
                    metric_or_field="remaining_lease_years",
                    verbatim_quote="38 years",
                    subject="Harborline Logistics Park Phase 3",
                    value_numeric=38.0,
                    unit="years",
                    geography="Binh Duong",
                ),
                RawExtractionCandidate(
                    category=FactCategory.REAL_ESTATE_METRIC,
                    metric_or_field="npi_yield",
                    verbatim_quote="7.6%",
                    subject="Harborline Logistics Park Phase 3",
                    value_numeric=7.6,
                    unit="%",
                    geography="Binh Duong",
                ),
                RawExtractionCandidate(
                    category=FactCategory.COUNTERPARTY_ROLE,
                    metric_or_field="tenant",
                    verbatim_quote="Nordic Freight",
                    subject="Harborline Logistics Park Phase 3",
                    party_name="Nordic Freight",
                    party_role=PartyRole.TENANT,
                    role_as_published="anchor tenant",
                ),
            ),
        ),
    ),
)
