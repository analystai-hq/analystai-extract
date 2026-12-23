"""M&A and corporate transaction extraction domain pack."""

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

MA_PACK = DomainPack(
    domain=ExtractionDomain.MA,
    title="M&A & Corporate Transactions",
    instructions=(
        "Extract buyer, seller, target, financial/legal advisors, deal type (acquisition, divestiture, merger, "
        "joint_venture, financing), deal status (rumored, announced, completed, terminated), purchase price, "
        "enterprise value, equity value, stake percentage, valuation multiples (EV/EBITDA, EV/Revenue, P/NAV), "
        "earn-outs, break fees, and announced/closing dates. Never swap buyer and seller roles."
    ),
    canonical_metrics=(
        "purchase_price",
        "enterprise_value",
        "equity_value",
        "stake_pct",
        "ev_to_ebitda",
        "ev_to_revenue",
        "offer_price_per_share",
        "premium_pct",
        "break_fee",
        "earnout_max",
        "buyer",
        "seller",
        "target",
        "financial_advisor",
        "announced_date",
        "expected_close_date",
    ),
    fields=(
        "qualifier",
        "geography",
        "party_name",
        "party_role",
        "role_as_published",
        "stand_in",
        "stand_in_definition_quote",
        "attributes",
    ),
    categories=(
        "deal_transaction",
        "counterparty_role",
        "financial_metric",
        "timeline_milestone",
        "tenure_regulatory",
    ),
    party_roles=(
        "buyer",
        "seller",
        "target",
        "sponsor_gp",
        "co_investor",
        "jv_partner",
        "lender",
        "borrower",
        "financial_advisor",
        "legal_advisor",
    ),
    qualifiers=(
        "actual",
        "ltm",
        "ntm",
        "forecast",
        "guidance",
        "pro_forma",
        "adjusted",
        "asking",
        "average",
        "median",
        "target",
        "committed",
    ),
    examples=(
        FewShotExample(
            text=(
                "On 14 May 2026, Crestview Infrastructure agreed to acquire a 60% stake in Pacific Fiber Networks "
                "from TelcoHoldings Ltd for an enterprise value of USD 1.8 billion (14.5x LTM EBITDA). "
                "Northstar Advisory advised the seller. Closing is expected in Q4 2026."
            ),
            extractions=(
                RawExtractionCandidate(
                    category=FactCategory.COUNTERPARTY_ROLE,
                    metric_or_field="buyer",
                    verbatim_quote="Crestview Infrastructure",
                    subject="Pacific Fiber Networks",
                    party_name="Crestview Infrastructure",
                    party_role=PartyRole.BUYER,
                    attributes={"deal_type": "acquisition", "deal_status": "announced"},
                ),
                RawExtractionCandidate(
                    category=FactCategory.COUNTERPARTY_ROLE,
                    metric_or_field="seller",
                    verbatim_quote="TelcoHoldings Ltd",
                    subject="Pacific Fiber Networks",
                    party_name="TelcoHoldings Ltd",
                    party_role=PartyRole.SELLER,
                    role_as_published="from",
                ),
                RawExtractionCandidate(
                    category=FactCategory.COUNTERPARTY_ROLE,
                    metric_or_field="target",
                    verbatim_quote="Pacific Fiber Networks",
                    subject="Pacific Fiber Networks",
                    party_name="Pacific Fiber Networks",
                    party_role=PartyRole.TARGET,
                ),
                RawExtractionCandidate(
                    category=FactCategory.DEAL_TRANSACTION,
                    metric_or_field="stake_pct",
                    verbatim_quote="60%",
                    subject="Pacific Fiber Networks",
                    value_numeric=60.0,
                    unit="%",
                    qualifier=ValueQualifier.ACTUAL,
                ),
                RawExtractionCandidate(
                    category=FactCategory.DEAL_TRANSACTION,
                    metric_or_field="enterprise_value",
                    verbatim_quote="USD 1.8 billion",
                    subject="Pacific Fiber Networks",
                    value_numeric=1.8,
                    unit="USD billion",
                    currency="USD",
                    qualifier=ValueQualifier.ACTUAL,
                ),
                RawExtractionCandidate(
                    category=FactCategory.DEAL_TRANSACTION,
                    metric_or_field="ev_to_ebitda",
                    verbatim_quote="14.5x",
                    subject="Pacific Fiber Networks",
                    value_numeric=14.5,
                    unit="x",
                    qualifier=ValueQualifier.LTM,
                ),
                RawExtractionCandidate(
                    category=FactCategory.COUNTERPARTY_ROLE,
                    metric_or_field="financial_advisor",
                    verbatim_quote="Northstar Advisory",
                    subject="Pacific Fiber Networks",
                    party_name="Northstar Advisory",
                    party_role=PartyRole.FINANCIAL_ADVISOR,
                    role_as_published="advised the seller",
                ),
            ),
        ),
    ),
)
