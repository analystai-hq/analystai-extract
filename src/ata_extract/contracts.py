"""Typed contracts for strict, source-grounded financial and real-asset extraction."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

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


class GroundingMethod(StrEnum):
    """How a verbatim quote was anchored to exact character offsets on the page."""

    UNIQUE_EXACT = "unique_exact"
    CONTEXT_DISAMBIGUATED = "context_disambiguated"
    CHUNK_EXACT = "chunk_exact"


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


class RawExtractionCandidate(BaseModel):
    """Structured item returned by the LLM before strict verbatim grounding."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    category: FactCategory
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
    qualifier: ValueQualifier = ValueQualifier.UNSPECIFIED
    geography: str | None = Field(default=None, description="Country, region, province, or city when printed.")
    party_name: str | None = Field(default=None, description="Named buyer, seller, target, LP, GP, tenant, or advisor as printed.")
    party_role: PartyRole | None = None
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
    category: FactCategory
    metric_or_field: str = Field(min_length=1)
    source: SourceSpan
    subject: str | None = None
    value_numeric: float | None = None
    value_min: float | None = None
    value_max: float | None = None
    unit: str | None = None
    currency: str | None = None
    period: str | None = None
    qualifier: ValueQualifier = ValueQualifier.UNSPECIFIED
    geography: str | None = None
    party_name: str | None = None
    party_role: PartyRole | None = None
    role_as_published: str | None = None
    stand_in: str | None = None
    stand_in_definition_quote: str | None = None
    attributes: dict[str, str] = Field(default_factory=dict)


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

    Callers may pass either a built-in `ExtractionDomain` or any non-empty custom domain string
    (e.g. `domain="legal_dd"` or `domain="healthcare_trials"`) without modifying core enums.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    domain: ExtractionDomain | str = Field(min_length=1)
    title: str
    instructions: str
    canonical_metrics: tuple[str, ...]
    examples: tuple[FewShotExample, ...]

    @model_validator(mode="after")
    def _non_blank_domain(self) -> DomainPack:
        if not str(self.domain).strip():
            raise ValueError("DomainPack.domain must be a non-empty string.")
        return self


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
    rejected: tuple[RejectedCandidate, ...] = ()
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
