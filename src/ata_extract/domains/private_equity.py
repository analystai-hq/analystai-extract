"""Private equity, LP/GP, and institutional fund extraction domain pack."""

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

PRIVATE_EQUITY_PACK = DomainPack(
    domain=ExtractionDomain.PRIVATE_EQUITY,
    title="Private Equity & Institutional LP/GP",
    instructions=(
        "Extract AUM, fee-earning AUM, dry powder, fund sizes (target, hard cap, final close), vintage years, "
        "LP commitments, asset-class target vs actual allocations, and fund performance (Net IRR, Gross IRR, "
        "TVPI, DPI, RVPI, MOIC). Distinguish clearly between investor_lp and sponsor_gp roles, and never confuse "
        "total institution AUM with a single sleeve or fund size."
    ),
    canonical_metrics=(
        "aum",
        "fee_earning_aum",
        "dry_powder",
        "fund_size",
        "target_fund_size",
        "hard_cap",
        "commitment_amount",
        "allocation_actual_pct",
        "allocation_target_pct",
        "net_irr",
        "gross_irr",
        "tvpi",
        "dpi",
        "rvpi",
        "moic",
        "management_fee_pct",
        "carried_interest_pct",
        "preferred_return_pct",
        "vintage_year",
    ),
    fields=("qualifier", "geography", "party_name", "party_role", "role_as_published", "attributes"),
    categories=(
        "pe_fund_or_lp",
        "financial_metric",
        "deal_transaction",
        "counterparty_role",
        "strategy_mandate",
        "timeline_milestone",
    ),
    party_roles=(
        "investor_lp",
        "sponsor_gp",
        "co_investor",
        "buyer",
        "seller",
        "target",
        "lender",
        "financial_advisor",
        "legal_advisor",
    ),
    qualifiers=(
        "actual",
        "ltm",
        "forecast",
        "target",
        "hard_cap",
        "committed",
        "drawn",
        "average",
        "median",
        "pro_forma",
    ),
    examples=(
        FewShotExample(
            text=(
                "Nordic Pension Board (total AUM EUR 84.5 billion as of 31 Dec 2025) holds an actual real assets "
                "allocation of 11.4% against a 14.0% target. In Q1 2026 it committed EUR 150 million to "
                "Meridian Infrastructure Fund IV (target EUR 3.0 billion, hard cap EUR 3.5 billion), managed by "
                "Meridian Capital Partners. Fund III (2021 vintage) reported a 14.8% Net IRR and 1.45x TVPI."
            ),
            extractions=(
                RawExtractionCandidate(
                    category=FactCategory.PE_FUND_OR_LP,
                    metric_or_field="aum",
                    verbatim_quote="EUR 84.5 billion",
                    subject="Nordic Pension Board",
                    value_numeric=84.5,
                    unit="EUR billion",
                    currency="EUR",
                    period="31 Dec 2025",
                    qualifier=ValueQualifier.ACTUAL,
                    party_name="Nordic Pension Board",
                    party_role=PartyRole.INVESTOR_LP,
                ),
                RawExtractionCandidate(
                    category=FactCategory.PE_FUND_OR_LP,
                    metric_or_field="allocation_actual_pct",
                    verbatim_quote="11.4%",
                    subject="Nordic Pension Board",
                    value_numeric=11.4,
                    unit="%",
                    qualifier=ValueQualifier.ACTUAL,
                    attributes={"sleeve": "real assets"},
                ),
                RawExtractionCandidate(
                    category=FactCategory.PE_FUND_OR_LP,
                    metric_or_field="commitment_amount",
                    verbatim_quote="EUR 150 million",
                    subject="Meridian Infrastructure Fund IV",
                    value_numeric=150.0,
                    unit="EUR million",
                    currency="EUR",
                    period="Q1 2026",
                    qualifier=ValueQualifier.COMMITTED,
                    party_name="Nordic Pension Board",
                    party_role=PartyRole.INVESTOR_LP,
                ),
                RawExtractionCandidate(
                    category=FactCategory.COUNTERPARTY_ROLE,
                    metric_or_field="sponsor_gp",
                    verbatim_quote="Meridian Capital Partners",
                    subject="Meridian Infrastructure Fund IV",
                    party_name="Meridian Capital Partners",
                    party_role=PartyRole.SPONSOR_GP,
                    role_as_published="managed by",
                ),
                RawExtractionCandidate(
                    category=FactCategory.PE_FUND_OR_LP,
                    metric_or_field="net_irr",
                    verbatim_quote="14.8%",
                    subject="Fund III",
                    value_numeric=14.8,
                    unit="%",
                    period="2021 vintage",
                    qualifier=ValueQualifier.ACTUAL,
                ),
                RawExtractionCandidate(
                    category=FactCategory.PE_FUND_OR_LP,
                    metric_or_field="tvpi",
                    verbatim_quote="1.45x",
                    subject="Fund III",
                    value_numeric=1.45,
                    unit="x",
                    period="2021 vintage",
                    qualifier=ValueQualifier.ACTUAL,
                ),
            ),
        ),
    ),
)
