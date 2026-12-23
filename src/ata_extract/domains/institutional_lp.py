"""Institutional LP prose & governance extraction domain pack.

Covers qualitative and quantitative LP intelligence with strict verbatim character-offset
grounding: named leadership/people, verbatim investment strategy and beliefs, formal
mandates/exclusions/ESG limits, standing investment features (co-investment, secondaries,
emerging managers), news events & fund families, plus AUM, commitments, asset allocations,
and performance.
"""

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

INSTITUTIONAL_LP_PACK = DomainPack(
    domain=ExtractionDomain.INSTITUTIONAL_LP,
    title="Institutional LP Intelligence (Statements, Governance & Portfolio)",
    instructions=(
        "Extract both qualitative institutional statements and quantitative LP metrics with strict verbatim grounding:\n"
        "- `person` (category=person_leadership): named individual plus exact printed role/title (`role_as_published`, `party_name`, `value_numeric=None`).\n"
        "- `strategy` (category=strategy_mandate): verbatim investment objective, belief, or pacing stance (`value_numeric=None`).\n"
        "- `mandate` (category=strategy_mandate): verbatim policy, exclusion, concentration/leverage cap, or ESG rule (`value_numeric=None` unless a specific numeric limit is the extracted metric).\n"
        "- `investment_feature` (category=investment_feature): standing LP program such as co-investment, secondaries, direct investing, or emerging managers (`value_numeric=None`).\n"
        "- `news_event` / `fund_family` (category=news_event): leadership hires/departures, board changes, rebrands/renames, or named fund families (`value_numeric=None`).\n"
        "- Quantitative LP metrics (category=pe_fund_or_lp): `aum`, `commitment`, `asset_allocation`, `performance` (Net IRR, TVPI, DPI, time-weighted return).\n"
        "For EVERY statement, person, feature, event, or portfolio metric, populate `attributes` with:\n"
        "- `owner`: printed institution or investor name the fact belongs to.\n"
        "- `date`: printed as-of or effective date when stated.\n"
        "- `reader_scope`: `'whole'` (applies to the entire institution), `'part'` (applies to a specific sleeve, program, or sub-fund), or `'unclear'`.\n"
        "- `scope_subject`: exact printed sleeve/program/sub-fund name whenever `reader_scope == 'part'`.\n"
        "Leave `value_numeric=None` for qualitative prose statements and people; still copy `verbatim_quote` character-for-character from the PASSAGE."
    ),
    canonical_metrics=(
        "person",
        "strategy",
        "mandate",
        "investment_feature",
        "news_event",
        "fund_family",
        "aum",
        "commitment",
        "asset_allocation",
        "performance",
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
        "pe_fund_or_lp",
        "person_leadership",
        "strategy_mandate",
        "investment_feature",
        "news_event",
        "financial_metric",
        "counterparty_role",
        "timeline_milestone",
    ),
    party_roles=("investor_lp", "sponsor_gp", "co_investor", "jv_partner", "financial_advisor", "legal_advisor"),
    qualifiers=("actual", "forecast", "target", "hard_cap", "committed", "drawn", "average", "median", "yoy"),
    examples=(
        FewShotExample(
            text=(
                "Effective 1 March 2026, Nordic Teachers Pension Fund appointed Ingrid Lindholm as Chief Investment Officer "
                "and Head of Private Markets, succeeding Lars Ekstrom, who retired after 14 years."
            ),
            extractions=(
                RawExtractionCandidate(
                    category=FactCategory.PERSON_LEADERSHIP,
                    metric_or_field="person",
                    verbatim_quote="Ingrid Lindholm as Chief Investment Officer and Head of Private Markets",
                    context_snippet="appointed Ingrid Lindholm as Chief Investment Officer and Head of Private Markets",
                    subject="Nordic Teachers Pension Fund",
                    party_name="Ingrid Lindholm",
                    party_role=PartyRole.INVESTOR_LP,
                    role_as_published="Chief Investment Officer and Head of Private Markets",
                    period="1 March 2026",
                    attributes={
                        "owner": "Nordic Teachers Pension Fund",
                        "date": "1 March 2026",
                        "reader_scope": "whole",
                    },
                ),
                RawExtractionCandidate(
                    category=FactCategory.NEWS_EVENT,
                    metric_or_field="news_event",
                    verbatim_quote="succeeding Lars Ekstrom, who retired after 14 years",
                    context_snippet="Head of Private Markets, succeeding Lars Ekstrom, who retired after 14 years",
                    subject="Nordic Teachers Pension Fund",
                    party_name="Lars Ekstrom",
                    party_role=PartyRole.INVESTOR_LP,
                    period="1 March 2026",
                    attributes={
                        "owner": "Nordic Teachers Pension Fund",
                        "date": "1 March 2026",
                        "reader_scope": "whole",
                    },
                ),
            ),
        ),
        FewShotExample(
            text=(
                "Within its Real Assets Sleeve, Pacific Maritime Sovereign Fund targets long-duration inflation-linked cash flows "
                "across core-plus energy transition and digital infrastructure in OECD Asia-Pacific."
            ),
            extractions=(
                RawExtractionCandidate(
                    category=FactCategory.STRATEGY_MANDATE,
                    metric_or_field="strategy",
                    verbatim_quote="targets long-duration inflation-linked cash flows across core-plus energy transition and digital infrastructure in OECD Asia-Pacific",
                    context_snippet="Pacific Maritime Sovereign Fund targets long-duration inflation-linked cash flows across core-plus energy transition",
                    subject="Pacific Maritime Sovereign Fund",
                    geography="OECD Asia-Pacific",
                    attributes={
                        "owner": "Pacific Maritime Sovereign Fund",
                        "reader_scope": "part",
                        "scope_subject": "Real Assets Sleeve",
                    },
                ),
            ),
        ),
        FewShotExample(
            text=(
                "Under the 2026 Responsible Investment Policy, Alpine Municipal Retirement System prohibits direct investments "
                "in thermal coal mining companies deriving more than 10% of revenue from coal and caps single-manager exposure at 15% of the private credit portfolio."
            ),
            extractions=(
                RawExtractionCandidate(
                    category=FactCategory.STRATEGY_MANDATE,
                    metric_or_field="mandate",
                    verbatim_quote="prohibits direct investments in thermal coal mining companies deriving more than 10% of revenue from coal",
                    context_snippet="Alpine Municipal Retirement System prohibits direct investments in thermal coal mining companies deriving more than 10%",
                    subject="Alpine Municipal Retirement System",
                    period="2026",
                    attributes={
                        "owner": "Alpine Municipal Retirement System",
                        "date": "2026",
                        "reader_scope": "whole",
                    },
                ),
                RawExtractionCandidate(
                    category=FactCategory.STRATEGY_MANDATE,
                    metric_or_field="mandate",
                    verbatim_quote="caps single-manager exposure at 15% of the private credit portfolio",
                    context_snippet="revenue from coal and caps single-manager exposure at 15% of the private credit portfolio",
                    subject="Alpine Municipal Retirement System",
                    period="2026",
                    attributes={
                        "owner": "Alpine Municipal Retirement System",
                        "date": "2026",
                        "reader_scope": "part",
                        "scope_subject": "private credit portfolio",
                    },
                ),
            ),
        ),
        FewShotExample(
            text=(
                "Harbor State Endowment operates a dedicated fee-free co-investment program alongside existing GPs and "
                "maintains a USD 500 million Emerging Managers Mandate focused on Fund I and Fund II sponsors."
            ),
            extractions=(
                RawExtractionCandidate(
                    category=FactCategory.INVESTMENT_FEATURE,
                    metric_or_field="investment_feature",
                    verbatim_quote="dedicated fee-free co-investment program alongside existing GPs",
                    context_snippet="operates a dedicated fee-free co-investment program alongside existing GPs",
                    subject="Harbor State Endowment",
                    attributes={
                        "owner": "Harbor State Endowment",
                        "reader_scope": "part",
                        "scope_subject": "co-investment program",
                    },
                ),
                RawExtractionCandidate(
                    category=FactCategory.INVESTMENT_FEATURE,
                    metric_or_field="investment_feature",
                    verbatim_quote="USD 500 million Emerging Managers Mandate focused on Fund I and Fund II sponsors",
                    context_snippet="maintains a USD 500 million Emerging Managers Mandate focused on Fund I and Fund II sponsors",
                    subject="Harbor State Endowment",
                    value_numeric=500.0,
                    unit="USD million",
                    currency="USD",
                    attributes={
                        "owner": "Harbor State Endowment",
                        "reader_scope": "part",
                        "scope_subject": "Emerging Managers Mandate",
                    },
                ),
            ),
        ),
        FewShotExample(
            text=(
                "As of 31 December 2025, Baltic Sovereign Reserve managed EUR 62.4 billion in total AUM, with a 12.5% "
                "actual infrastructure allocation. In Q1 2026 it committed EUR 200 million to Kestrel Transition Fund IV "
                "(part of the Kestrel Energy Transition fund family), after Fund III delivered a 15.2% Net IRR."
            ),
            extractions=(
                RawExtractionCandidate(
                    category=FactCategory.PE_FUND_OR_LP,
                    metric_or_field="aum",
                    verbatim_quote="EUR 62.4 billion",
                    context_snippet="Baltic Sovereign Reserve managed EUR 62.4 billion in total AUM",
                    subject="Baltic Sovereign Reserve",
                    value_numeric=62.4,
                    unit="EUR billion",
                    currency="EUR",
                    period="31 December 2025",
                    qualifier=ValueQualifier.ACTUAL,
                    party_name="Baltic Sovereign Reserve",
                    party_role=PartyRole.INVESTOR_LP,
                    attributes={
                        "owner": "Baltic Sovereign Reserve",
                        "date": "31 December 2025",
                        "reader_scope": "whole",
                    },
                ),
                RawExtractionCandidate(
                    category=FactCategory.PE_FUND_OR_LP,
                    metric_or_field="asset_allocation",
                    verbatim_quote="12.5%",
                    context_snippet="with a 12.5% actual infrastructure allocation",
                    subject="Baltic Sovereign Reserve",
                    value_numeric=12.5,
                    unit="%",
                    period="31 December 2025",
                    qualifier=ValueQualifier.ACTUAL,
                    attributes={
                        "owner": "Baltic Sovereign Reserve",
                        "date": "31 December 2025",
                        "reader_scope": "part",
                        "scope_subject": "infrastructure",
                    },
                ),
                RawExtractionCandidate(
                    category=FactCategory.PE_FUND_OR_LP,
                    metric_or_field="commitment",
                    verbatim_quote="EUR 200 million",
                    context_snippet="committed EUR 200 million to Kestrel Transition Fund IV",
                    subject="Kestrel Transition Fund IV",
                    value_numeric=200.0,
                    unit="EUR million",
                    currency="EUR",
                    period="Q1 2026",
                    qualifier=ValueQualifier.COMMITTED,
                    party_name="Baltic Sovereign Reserve",
                    party_role=PartyRole.INVESTOR_LP,
                    attributes={
                        "owner": "Baltic Sovereign Reserve",
                        "date": "Q1 2026",
                        "reader_scope": "part",
                        "scope_subject": "Kestrel Transition Fund IV",
                    },
                ),
                RawExtractionCandidate(
                    category=FactCategory.NEWS_EVENT,
                    metric_or_field="fund_family",
                    verbatim_quote="Kestrel Energy Transition fund family",
                    context_snippet="part of the Kestrel Energy Transition fund family",
                    subject="Kestrel Transition Fund IV",
                    attributes={
                        "owner": "Kestrel Transition Fund IV",
                        "reader_scope": "part",
                        "scope_subject": "Kestrel Energy Transition fund family",
                    },
                ),
                RawExtractionCandidate(
                    category=FactCategory.PE_FUND_OR_LP,
                    metric_or_field="performance",
                    verbatim_quote="15.2%",
                    context_snippet="Fund III delivered a 15.2% Net IRR",
                    subject="Fund III",
                    value_numeric=15.2,
                    unit="%",
                    qualifier=ValueQualifier.ACTUAL,
                    attributes={
                        "owner": "Kestrel Transition Fund III",
                        "reader_scope": "part",
                        "scope_subject": "Fund III",
                    },
                ),
            ),
        ),
    ),
)
