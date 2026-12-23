"""Typed contracts for strict, source-grounded financial and real-asset extraction."""

from __future__ import annotations

import re
from collections.abc import Iterable
from enum import StrEnum
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ExtractionDomain(StrEnum):
    """Canonical domain packs supported natively by ata-extract."""

    FINANCE = "finance"
    PRIVATE_EQUITY = "private_equity"
    INSTITUTIONAL_LP = "institutional_lp"
    MA = "ma"
    REAL_ASSETS = "real_assets"
    REAL_ESTATE = "real_estate"


class FactCategory(StrEnum):
    """High-level fact family across finance, PE, LP intelligence, M&A, real assets, and real estate."""

    FINANCIAL_METRIC = "financial_metric"
    DEAL_TRANSACTION = "deal_transaction"
    PE_FUND_OR_LP = "pe_fund_or_lp"
    REAL_ASSET_METRIC = "real_asset_metric"
    REAL_ESTATE_METRIC = "real_estate_metric"
    COUNTERPARTY_ROLE = "counterparty_role"
    PERSON_LEADERSHIP = "person_leadership"
    STRATEGY_MANDATE = "strategy_mandate"
    INVESTMENT_FEATURE = "investment_feature"
    NEWS_EVENT = "news_event"
    TIMELINE_MILESTONE = "timeline_milestone"
    TENURE_REGULATORY = "tenure_regulatory"


class PartyRole(StrEnum):
    """Canonical counterparty roles across M&A, PE, credit, and real assets."""

    BUYER = "buyer"
    SELLER = "seller"
    TARGET = "target"
    INVESTOR_LP = "investor_lp"
    SPONSOR_GP = "sponsor_gp"
    CO_INVESTOR = "co_investor"
    DEVELOPER = "developer"
    OPERATOR = "operator"
    TENANT = "tenant"
    LANDLORD = "landlord"
    JV_PARTNER = "jv_partner"
    LENDER = "lender"
    BORROWER = "borrower"
    FINANCIAL_ADVISOR = "financial_advisor"
    LEGAL_ADVISOR = "legal_advisor"
    UNKNOWN = "unknown"


class ValueQualifier(StrEnum):
    """Canonical qualifier describing what kind of figure is printed."""

    ACTUAL = "actual"
    LTM = "ltm"
    NTM = "ntm"
    FORECAST = "forecast"
    GUIDANCE = "guidance"
    PRO_FORMA = "pro_forma"
    ADJUSTED = "adjusted"
    ASKING = "asking"
    EFFECTIVE = "effective"
    PRIME = "prime"
    AVERAGE = "average"
    MEDIAN = "median"
    TARGET = "target"
    HARD_CAP = "hard_cap"
    COMMITTED = "committed"
    DRAWN = "drawn"
    YOY = "yoy"
    QOQ = "qoq"
    UNSPECIFIED = "unspecified"


class Precision(StrEnum):
    """What a printed word or sign says about how exact a figure is. Empty means nothing was printed."""

    APPROXIMATE = "approximate"
    ABOVE = "above"
    BELOW = "below"
    AT_LEAST = "at_least"
    AT_MOST = "at_most"


class Change(StrEnum):
    """Direction, when the figure is the size of a change ('fell $5 million') and not a level ('fell to $5 million')."""

    INCREASE = "increase"
    DECREASE = "decrease"


# Built-in values parse to their enum member. Values a domain pack adds of its own stay plain strings.
Category = Annotated[FactCategory | str, Field(union_mode="left_to_right")]
Role = Annotated[PartyRole | str, Field(union_mode="left_to_right")]
Qualifier = Annotated[ValueQualifier | str, Field(union_mode="left_to_right")]

PrecisionValue = Annotated[Precision | str, Field(union_mode="left_to_right")]
ChangeValue = Annotated[Change | str, Field(union_mode="left_to_right")]

OPTIONAL_FIELDS = (
    "qualifier",
    "precision",
    "change",
    "geography",
    "party_name",
    "party_role",
    "role_as_published",
    "stand_in",
    "stand_in_definition_quote",
    "attributes",
)
"""Fields a domain pack may leave out. The rest are always asked for, because grounding and value checks need them."""

_VALUE_NAME_RE = re.compile(r"[a-z][a-z0-9_]*")


class GroundingMethod(StrEnum):
    """How a verbatim quote was anchored to exact character offsets on the page."""

    UNIQUE_EXACT = "unique_exact"
    CONTEXT_DISAMBIGUATED = "context_disambiguated"
    CHUNK_EXACT = "chunk_exact"
    TABLE_CELL = "table_cell"
    UNRESOLVED = "unresolved"


class RejectionReason(StrEnum):
    """Explicit, typed reason why a raw model extraction was rejected."""

    EMPTY_QUOTE = "empty_quote"
    QUOTE_NOT_FOUND = "quote_not_found"
    AMBIGUOUS_DUPLICATE_QUOTE = "ambiguous_duplicate_quote"
    RANGE_AVERAGED_OR_INVALID = "range_averaged_or_invalid"
    IMPOSSIBLE_MAGNITUDE = "impossible_magnitude"
    VALUE_QUOTE_MISMATCH = "value_quote_mismatch"
    MISSING_STAND_IN_DEFINITION = "missing_stand_in_definition"
    INVALID_CHAR_INTERVAL = "invalid_char_interval"
    VALUE_NOT_IN_PACK = "value_not_in_pack"


class ReviewReason(StrEnum):
    """Why a figure that is on the page still needs a person to look at it."""

    LOCATION_UNCLEAR = "location_unclear"
    SIGN_UNCLEAR = "sign_unclear"


class RawExtractionCandidate(BaseModel):
    """Structured item returned by the LLM before strict verbatim grounding."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    category: Category
    metric_or_field: str = Field(min_length=1, description="Canonical metric/field key, e.g. 'ebitda', 'purchase_price', 'occupancy_rate', 'net_irr', 'it_load_mw'.")
    verbatim_quote: str = Field(min_length=1, description="Exact character-for-character span copied from the passage.")
    context_snippet: str | None = Field(
        default=None,
        description="ALWAYS provide 5 to 10 verbatim surrounding words containing verbatim_quote for every numeric or repeated extraction so exact char offsets resolve unambiguously.",
    )
    subject: str | None = Field(default=None, description="Company, fund, asset, deal, or market the fact belongs to, as printed.")
    value_numeric: float | None = Field(default=None, description="Single numeric value without thousands separators. Leave null for ranges.")
    value_min: float | None = Field(default=None, description="Lower bound for a printed range (never average a range).")
    value_max: float | None = Field(default=None, description="Upper bound for a printed range (never average a range).")
    unit: str | None = Field(default=None, description="Unit exactly as printed, including currency (e.g. 'USD million', '%', 'USD/sqm/month', 'MW', 'x').")
    currency: str | None = Field(default=None, description="3-letter ISO currency code when printed or stated in header (e.g. 'USD', 'EUR', 'SGD', 'VND').")
    period: str | None = Field(default=None, description="Fiscal or calendar period as printed (e.g. 'FY2025', 'Q2 2026', 'LTM Q3 2026', 'Vintage 2024').")
    qualifier: Qualifier = ValueQualifier.UNSPECIFIED
    precision: PrecisionValue | None = Field(
        default=None,
        description="Only when printed: approximate (about, nearly, ~), above (over, more than), below (under, less than), at_least (or more, minimum), at_most (up to, maximum).",
    )
    change: ChangeValue | None = Field(
        default=None,
        description="Only when the number is the size of a change ('fell $5 million', 'up 3%'). Leave out for a level reached ('fell to $5 million').",
    )
    geography: str | None = Field(default=None, description="Country, region, province, or city when printed.")
    party_name: str | None = Field(default=None, description="Named buyer, seller, target, LP, GP, tenant, or advisor as printed.")
    party_role: Role | None = None
    role_as_published: str | None = Field(default=None, description="Exact role wording printed on the page (e.g. 'vendor', 'lessee', 'lead sponsor').")
    stand_in: str | None = Field(default=None, description="When the text says 'we' or 'the Company', the stand-in term used.")
    stand_in_definition_quote: str | None = Field(default=None, description="Exact quote on the page defining who the stand-in refers to.")
    attributes: dict[str, str] = Field(default_factory=dict, description="Additional short key-value metadata printed on the page (e.g. deal_type, deal_status, asset_type, scale_header).")


class RawExtractionBatch(BaseModel):
    """Top-level Pydantic schema enforced on every structured LLM extraction call."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    extractions: list[RawExtractionCandidate] = Field(
        ...,
        description="Explicit list of extracted candidates (return [] when no verifiable facts appear).",
    )


class SourceSpan(BaseModel):
    """Verified, character-exact location of a quote on a specific document page."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    page_number: int = Field(gt=0)
    char_start: int = Field(ge=0)
    char_end: int = Field(gt=0)
    verbatim_quote: str = Field(min_length=1)
    grounding_method: GroundingMethod
    document_id: str | None = None
    source_label: str | None = None

    @model_validator(mode="after")
    def _valid_bounds(self) -> SourceSpan:
        if self.char_end <= self.char_start:
            raise ValueError("char_end must be greater than char_start")
        return self


class GroundedFact(BaseModel):
    """A verified, source-grounded fact ready for downstream SQL promotion or audit."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    domain: ExtractionDomain | str
    category: Category
    metric_or_field: str = Field(min_length=1)
    source: SourceSpan
    subject: str | None = None
    value_numeric: float | None = None
    value_min: float | None = None
    value_max: float | None = None
    unit: str | None = None
    currency: str | None = None
    period: str | None = None
    qualifier: Qualifier = ValueQualifier.UNSPECIFIED
    precision: PrecisionValue | None = None
    change: ChangeValue | None = None
    geography: str | None = None
    party_name: str | None = None
    party_role: Role | None = None
    role_as_published: str | None = None
    stand_in: str | None = None
    stand_in_definition_quote: str | None = None
    attributes: dict[str, str] = Field(default_factory=dict)


class ReviewItem(BaseModel):
    """A figure that is printed on the page, but where or with which sign is unclear. Never mixed into `run.facts`.

    `fact.source` is the first of `possible_sources` and is marked `grounding_method="unresolved"`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    fact: GroundedFact
    reason: ReviewReason
    detail: str
    possible_sources: tuple[SourceSpan, ...] = Field(min_length=1)


class RejectedCandidate(BaseModel):
    """A candidate explicitly discarded during grounding or sanity checks."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    page_number: int = Field(gt=0)
    metric_or_field: str
    verbatim_quote: str
    reason: RejectionReason
    detail: str | None = None


class PageInput(BaseModel):
    """Normalized page text supplied by the caller (from PyMuPDF, Docling, or OCR)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    page_number: int = Field(gt=0)
    text: str
    source_label: str | None = None


class FewShotExample(BaseModel):
    """Auditable few-shot example whose extractions can be strictly verified against its text."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str = Field(min_length=1)
    extractions: tuple[RawExtractionCandidate, ...]


class DomainPack(BaseModel):
    """Self-contained domain specification: instructions, canonical metrics, and verified examples.

    `domain` is a built-in `ExtractionDomain` or any name of your own, such as "healthcare_trials".

    `fields`, `categories`, `party_roles` and `qualifiers` decide what the model is asked. Only these are sent, so a
    revenue page is not asked about landlords. Leave one as None to send every built-in option. Values may be new ones
    of your own. An answer outside the lists is recorded in `run.rejected`, never dropped quietly.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    domain: ExtractionDomain | str = Field(union_mode="left_to_right")
    title: str
    instructions: str
    canonical_metrics: tuple[str, ...]
    examples: tuple[FewShotExample, ...]
    fields: tuple[str, ...] | None = None
    categories: tuple[str, ...] | None = None
    party_roles: tuple[str, ...] | None = None
    qualifiers: tuple[str, ...] | None = None

    @model_validator(mode="after")
    def _consistent(self) -> DomainPack:
        if not str(self.domain).strip():
            raise ValueError("DomainPack.domain must be a non-empty string.")
        unknown = set(self.fields or ()) - set(OPTIONAL_FIELDS)
        if unknown:
            raise ValueError(f"Unknown fields {sorted(unknown)}. Choose from {list(OPTIONAL_FIELDS)}.")
        if self.categories == ():
            raise ValueError("categories cannot be empty; leave it as None to allow every built-in category.")
        for name in (*(self.categories or ()), *(self.party_roles or ()), *(self.qualifiers or ())):
            if not _VALUE_NAME_RE.fullmatch(name):
                raise ValueError(f"Value {name!r} must be lower case letters, digits and underscores, starting with a letter.")
        self._check_examples()
        return self

    def _check_examples(self) -> None:
        """An example must never teach the model a field or value the pack does not ask for."""
        allowed: dict[str, set[str]] = {
            "category": set(FactCategory if self.categories is None else self.categories),
            "party_role": {PartyRole.UNKNOWN, *(PartyRole if self.party_roles is None else self.party_roles)},
            "qualifier": {ValueQualifier.UNSPECIFIED, *(ValueQualifier if self.qualifiers is None else self.qualifiers)},
        }
        for shot in self.examples:
            for item in shot.extractions:
                used = item.model_dump(mode="json", exclude_defaults=True)
                for field in OPTIONAL_FIELDS:
                    if field in used and self.fields is not None and field not in self.fields:
                        raise ValueError(f"An example fills {field!r}, which is not in this pack's fields.")
                for field, names in allowed.items():
                    if field in used and used[field] not in names:
                        raise ValueError(f"An example uses {field}={used[field]!r}, which this pack does not list.")

    def extend(
        self,
        *,
        canonical_metrics: Iterable[str] = (),
        fields: Iterable[str] = (),
        categories: Iterable[str] = (),
        party_roles: Iterable[str] = (),
        qualifiers: Iterable[str] = (),
        examples: Iterable[FewShotExample] = (),
    ) -> DomainPack:
        """Return a copy with your own metrics, fields, allowed values or examples added to this pack's."""
        roles, quals, extra_fields = tuple(party_roles), tuple(qualifiers), [*fields]
        extra_fields += ["party_role"] * bool(roles) + ["qualifier"] * bool(quals)

        def _add(current: tuple[str, ...] | None, extra: Iterable[str], everything: Iterable[str]) -> tuple[str, ...] | None:
            added = tuple(extra)
            if not added:
                return current
            return tuple(dict.fromkeys((*(everything if current is None else current), *added)))

        return DomainPack(
            domain=self.domain,
            title=self.title,
            instructions=self.instructions,
            canonical_metrics=tuple(dict.fromkeys((*self.canonical_metrics, *canonical_metrics))),
            examples=(*self.examples, *examples),
            fields=_add(self.fields, extra_fields, OPTIONAL_FIELDS),
            categories=_add(self.categories, categories, FactCategory),
            party_roles=_add(self.party_roles, roles, PartyRole),
            qualifiers=_add(self.qualifiers, quals, ValueQualifier),
        )

    def without(
        self,
        *,
        canonical_metrics: Iterable[str] = (),
        fields: Iterable[str] = (),
        categories: Iterable[str] = (),
        party_roles: Iterable[str] = (),
        qualifiers: Iterable[str] = (),
    ) -> DomainPack:
        """Return a copy without these metrics, fields or allowed values. Examples that use them are left out too."""

        def _drop(name: str, current: Iterable[str], extra: Iterable[str]) -> tuple[str, ...]:
            have, gone = tuple(str(v) for v in current), {str(v) for v in extra}
            if gone - set(have):
                raise ValueError(f"{sorted(gone - set(have))} not in this pack's {name}.")
            return tuple(v for v in have if v not in gone)

        lists: dict[str, tuple[Iterable[str], Iterable[str]]] = {
            "fields": (fields, OPTIONAL_FIELDS),
            "categories": (categories, FactCategory),
            "party_roles": (party_roles, PartyRole),
            "qualifiers": (qualifiers, ValueQualifier),
        }
        changes: dict[str, Any] = {}
        gone_values: dict[str, set[str]] = {}
        for name, (extra, everything) in lists.items():
            removed = tuple(extra)
            if removed:
                current = getattr(self, name)
                changes[name] = _drop(name, everything if current is None else current, removed)
                gone_values[name] = {str(v) for v in removed}

        def _still_fits(item: RawExtractionCandidate) -> bool:
            used = item.model_dump(mode="json", exclude_defaults=True)
            return not (
                gone_values.get("fields", set()) & set(used)
                or used["category"] in gone_values.get("categories", set())
                or used.get("party_role") in gone_values.get("party_roles", set())
                or used.get("qualifier") in gone_values.get("qualifiers", set())
            )

        return DomainPack(
            **{
                **{name: getattr(self, name) for name in type(self).model_fields},
                "canonical_metrics": _drop("canonical_metrics", self.canonical_metrics, canonical_metrics),
                "examples": tuple(s for s in self.examples if all(map(_still_fits, s.extractions))),
                **changes,
            }
        )


class SkippedFigure(BaseModel):
    """A figure printed on the page that no fact or review item reports. Found by code, so it has no metric name."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    page_number: int = Field(gt=0)
    char_start: int = Field(ge=0)
    char_end: int = Field(gt=0)
    text: str = Field(min_length=1)
    value: float
    surrounding_text: str


class ChunkFailure(BaseModel):
    """Explicit record of a failed chunk call; never silently swallowed."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    page_number: int = Field(gt=0)
    chunk_index: int = Field(ge=0)
    error_type: str
    message: str


class ExtractionRun(BaseModel):
    """Complete, auditable result of running ata-extract over a document's pages."""

    model_config = ConfigDict(frozen=True, extra="forbid", protected_namespaces=())

    document_id: str | None = None
    domains: tuple[ExtractionDomain | str, ...]
    facts: tuple[GroundedFact, ...] = ()
    needs_review: tuple[ReviewItem, ...] = ()
    rejected: tuple[RejectedCandidate, ...] = ()
    skipped_figures: tuple[SkippedFigure, ...] = ()
    chunk_failures: tuple[ChunkFailure, ...] = ()
    pages_total: int = 0
    pages_read: int = 0
    pages_skipped: int = 0
    chunks_processed: int = 0
    retries_used: int = 0
    model_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def is_partial(self) -> bool:
        """True when at least one chunk failed, so callers never mistake partial output for complete."""
        return len(self.chunk_failures) > 0
