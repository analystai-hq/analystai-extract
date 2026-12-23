"""Real assets and infrastructure extraction domain pack."""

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

REAL_ASSETS_PACK = DomainPack(
    domain=ExtractionDomain.REAL_ASSETS,
    title="Real Assets & Infrastructure",
    instructions=(
        "Extract physical and commercial infrastructure metrics across data centers (IT load MW, utility power MW, "
        "colocation rent $/kW/mo, PUE), energy/renewables (capacity MW/GW, PPA term, tariff), ports (TEU throughput, "
        "berth length), cold storage (pallet positions), and industrial infrastructure (concession term, capex). "
        "Keep operational vs under-construction vs planned capacity separated via qualifier/attributes."
    ),
    canonical_metrics=(
        "it_load_mw",
        "power_capacity_mw",
        "colocation_rent_kw",
        "pue",
        "generation_capacity_mw",
        "ppa_term_years",
        "tariff_rate",
        "port_throughput_teu",
        "pallet_capacity",
        "concession_term_years",
        "development_capex",
        "utilization_pct",
    ),
    fields=("qualifier", "geography", "party_name", "party_role", "role_as_published", "attributes"),
    categories=(
        "real_asset_metric",
        "financial_metric",
        "deal_transaction",
        "counterparty_role",
        "timeline_milestone",
        "tenure_regulatory",
    ),
    party_roles=(
        "developer",
        "operator",
        "tenant",
        "landlord",
        "buyer",
        "seller",
        "jv_partner",
        "lender",
        "sponsor_gp",
    ),
    qualifiers=(
        "actual",
        "forecast",
        "guidance",
        "asking",
        "effective",
        "average",
        "median",
        "target",
        "committed",
        "yoy",
    ),
    examples=(
        FewShotExample(
            text=(
                "Johor Hyperscale Campus Phase 1 delivers 48 MW of critical IT load with a design PUE of 1.28. "
                "Wholesale colocation pricing averages USD 145/kW/month under a 10-year contract with CloudCo. "
                "Total development capex is estimated at USD 420 million."
            ),
            extractions=(
                RawExtractionCandidate(
                    category=FactCategory.REAL_ASSET_METRIC,
                    metric_or_field="it_load_mw",
                    verbatim_quote="48 MW",
                    subject="Johor Hyperscale Campus Phase 1",
                    value_numeric=48.0,
                    unit="MW",
                    geography="Johor",
                    qualifier=ValueQualifier.ACTUAL,
                    attributes={"asset_type": "data_center"},
                ),
                RawExtractionCandidate(
                    category=FactCategory.REAL_ASSET_METRIC,
                    metric_or_field="pue",
                    verbatim_quote="1.28",
                    subject="Johor Hyperscale Campus Phase 1",
                    value_numeric=1.28,
                    unit="ratio",
                    attributes={"asset_type": "data_center"},
                ),
                RawExtractionCandidate(
                    category=FactCategory.REAL_ASSET_METRIC,
                    metric_or_field="colocation_rent_kw",
                    verbatim_quote="USD 145/kW/month",
                    subject="Johor Hyperscale Campus Phase 1",
                    value_numeric=145.0,
                    unit="USD/kW/month",
                    currency="USD",
                    qualifier=ValueQualifier.AVERAGE,
                    attributes={"asset_type": "data_center"},
                ),
                RawExtractionCandidate(
                    category=FactCategory.COUNTERPARTY_ROLE,
                    metric_or_field="tenant",
                    verbatim_quote="CloudCo",
                    subject="Johor Hyperscale Campus Phase 1",
                    party_name="CloudCo",
                    party_role=PartyRole.TENANT,
                ),
                RawExtractionCandidate(
                    category=FactCategory.REAL_ASSET_METRIC,
                    metric_or_field="development_capex",
                    verbatim_quote="USD 420 million",
                    subject="Johor Hyperscale Campus Phase 1",
                    value_numeric=420.0,
                    unit="USD million",
                    currency="USD",
                    qualifier=ValueQualifier.FORECAST,
                ),
            ),
        ),
    ),
)
