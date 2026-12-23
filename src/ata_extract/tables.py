"""Header-spec + deterministic cell-copy table extraction for finance, PE, M&A, and real assets.

Architecture:
1. Caller supplies parsed table grids (`TableInput`: title, headers, rows) from any layout parser
   (SuryaTable, pdfplumber ParsedTable, SEC 10-K/10-Q HTML <table>, or Docling).
2. The LLM sees ONLY the table title, unit banner, column headers, and first N sample rows (default 3)
   and emits a typed `TableSemanticSpec` mapping columns to canonical metrics/units/periods/roles.
3. Pure Python deterministically iterates over EVERY row (10 or 500 rows) at $0 LLM cost per row,
   parsing values (including accounting parens like '(14.2)' and ranges like '60-65%') and grounding
   each fact to its exact `(page_number, table_index, row_index, col_index, cell_text)` coordinate.
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Protocol, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .contracts import (
    Category,
    DomainPack,
    ExtractionDomain,
    Precision,
    Qualifier,
    Role,
    ValueQualifier,
)
from .errors import ExtractionClientError
from .schema import PackForm, build_table_schema, pack_form

T = TypeVar("T", bound=BaseModel)

_EMPTY_CELL_VALUES = frozenset({"", "-", "--", "—", "–", "n/a", "na", "n.a.", "tbd", "nm", "n.m.", "nil"})
_MAX_NUMERIC_CELL_CHARS = 128
_FOOTNOTE_PAREN_SUFFIX_RE = re.compile(r"(?<=\d) ?\(\d{1,2}\)$")
_STRICT_NUM = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_SCALE_TOKEN = r"(?:%|x|millions?|billions?|thousands?|mn|mm|bn|m|b|k)"
_CURRENCY_PREFIX = r"(?:(?:USD|EUR|GBP|SGD|VND|US\$|S\$|[$€£¥₫]) ?)"
_RANGE_RE = re.compile(
    rf"^(?:{_CURRENCY_PREFIX})?(?P<low>-?{_STRICT_NUM}) ?(?P<low_scale>{_SCALE_TOKEN})?"
    rf" ?(?:-|to|–|—) ?"
    rf"(?:{_CURRENCY_PREFIX})?(?P<high>-?{_STRICT_NUM}) ?(?P<high_scale>{_SCALE_TOKEN})?$",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(
    rf"^(?:{_CURRENCY_PREFIX})?(\()? ?([-+])? ?"
    rf"(?:{_CURRENCY_PREFIX})?({_STRICT_NUM}) ?"
    r"(\))? ?(?:%|x|million|millions|billion|billions|thousand|thousands|mn|mm|bn|m|b|k|ha|sqm|mw|gw|years?|yrs?|"
    r"(?:/(?:sqm|sq\.? ?ft|sf|kw|mw|ha|mo|month|yr|year|lease ?term))+)? ?(\))?$",
    re.IGNORECASE,
)
_CELL_CURRENCY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("USD", re.compile(r"\bUSD\b|US\$", re.IGNORECASE)),
    ("SGD", re.compile(r"\bSGD\b|S\$", re.IGNORECASE)),
    ("EUR", re.compile(r"\bEUR\b|€", re.IGNORECASE)),
    ("GBP", re.compile(r"\bGBP\b|£", re.IGNORECASE)),
    ("VND", re.compile(r"\bVND\b|₫", re.IGNORECASE)),
    ("JPY", re.compile(r"\bJPY\b|¥", re.IGNORECASE)),
)


def _normalize_scale_token(token: str | None) -> str | None:
    if not token:
        return None
    low = token.strip().lower()
    if low in {"m", "mn", "mm", "million", "millions"}:
        return "million"
    if low in {"b", "bn", "billion", "billions"}:
        return "billion"
    if low in {"k", "thousand", "thousands"}:
        return "thousand"
    return low


_CELL_EXPLICIT_SCALE_RE = re.compile(
    r"(?:%|(?<=\d)\s*x\b|(?<=\d)\s*(?:millions?|billions?|thousands?|mn|mm|bn|[mbk])\b|\b(?:millions?|billions?|thousands?|mn|mm|bn)\b)",
    re.IGNORECASE,
)
_PER_SHARE_ROW_RE = re.compile(r"\b(?:per[\s-]+(?:common[\s-]+)?(?:share|unit)|eps)\b", re.IGNORECASE)
_SHARE_COUNT_ROW_RE = re.compile(
    r"\b(?:weighted[\s-]+average\b.*\bshares|(?:number|count)\s+of\s+(?:\w+\s+){0,2}shares|"
    r"shares\s+(?:issued\s+and\s+)?outstanding|(?:basic|diluted)\s+(?:\w+\s+){0,2}shares)\b",
    re.IGNORECASE,
)
_BASIC_OR_DILUTED_ROW_RE = re.compile(r"^\W*(?:basic|diluted)\b", re.IGNORECASE)
_UNIT_EXCEPTION_RE = re.compile(r"[\s,;(]*\bexcept\b.*$", re.IGNORECASE)
_SMALL_DECIMAL_CELL_RE = re.compile(r"\D*\d{1,3}\.\d+\D*")
_RATIO_OR_PCT_ROW_RE = re.compile(r"(?:%|\b(?:margin|ratio|multiple|rate|yield|irr|tvpi|dpi|rvpi|pue)\b)", re.IGNORECASE)


def _detect_cell_currency(raw_cell: str) -> str | None:
    for code, pattern in _CELL_CURRENCY_PATTERNS:
        if pattern.search(raw_cell):
            return code
    return None


def _resolve_cell_unit_and_currency(
    raw_cell: str,
    *,
    row_label: str,
    row_is_metric: bool,
    section_label: str,
    col_unit: str | None,
    scale_note: str | None,
    resolved_currency: str | None,
) -> tuple[str | None, str | None]:
    """Resolve final (unit, currency) without stamping table-wide 'USD millions' onto %, x, per-share, or '1.2bn' cells."""
    scale_match = _CELL_EXPLICIT_SCALE_RE.search(raw_cell)
    if scale_match:
        tok = _normalize_scale_token(scale_match.group(0))
        if tok == "%":
            return "%", None
        if tok == "x":
            return "x", None
        if tok in {"thousand", "million", "billion"}:
            return (f"{resolved_currency} {tok}" if resolved_currency else tok), resolved_currency

    base_unit = _UNIT_EXCEPTION_RE.sub("", col_unit or scale_note or "").strip() or None  # 'USD millions, except per share data'
    if row_is_metric and row_label:
        if _PER_SHARE_ROW_RE.search(row_label):
            return (f"{resolved_currency}/share" if resolved_currency else "per_share"), resolved_currency
        has_scaled_unit = bool(base_unit) and any(s in str(base_unit).lower() for s in ("million", "billion", "thousand"))
        if has_scaled_unit and _SHARE_COUNT_ROW_RE.search(row_label):
            return None, None
        if has_scaled_unit and _PER_SHARE_ROW_RE.search(section_label) and _SMALL_DECIMAL_CELL_RE.fullmatch(raw_cell):
            # 'Net income  6.96' under the heading 'Basic earnings per share'
            return (f"{resolved_currency}/share" if resolved_currency else "per_share"), resolved_currency
        if has_scaled_unit and _BASIC_OR_DILUTED_ROW_RE.match(row_label):
            # A bare 'Basic' / 'Diluted' row is per-share only if its section heading says so; otherwise leave the unit unset
            if _PER_SHARE_ROW_RE.search(section_label):
                return (f"{resolved_currency}/share" if resolved_currency else "per_share"), resolved_currency
            return None, None
        if _RATIO_OR_PCT_ROW_RE.search(row_label) and has_scaled_unit:
            return None, None

    return base_unit, resolved_currency


_PRECISION_SIGNS = {
    "~": Precision.APPROXIMATE,
    "≈": Precision.APPROXIMATE,
    ">=": Precision.AT_LEAST,
    "≥": Precision.AT_LEAST,
    "<=": Precision.AT_MOST,
    "≤": Precision.AT_MOST,
    ">": Precision.ABOVE,
    "<": Precision.BELOW,
}


def _split_precision_sign(cell: str) -> tuple[str, Precision | None]:
    """Separate a printed sign from its number: '>60%' is 60% and above, '10+' is 10 and at_least."""
    for sign, meaning in _PRECISION_SIGNS.items():
        if cell.startswith(sign):
            return cell[len(sign) :].strip(), meaning
    if cell.endswith("+") and cell[:-1].strip():
        return cell[:-1].strip(), Precision.AT_LEAST
    return cell, None


class _StructuredClient(Protocol):
    model_id: str

    async def extract_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
    ) -> T: ...


class TableInput(BaseModel):
    """One parsed table grid supplied by Surya, pdfplumber, SEC HTML, or Docling."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    page_number: int = Field(gt=0)
    table_index: int = Field(ge=0, default=0)
    title: str = ""
    unit_banner: str | None = None
    headers: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    source_label: str | None = None


class TableColumnSpec(BaseModel):
    """Semantic mapping for one data column returned by the LLM."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    column_index: int = Field(ge=0)
    category: Category
    metric_or_field: str = Field(
        min_length=1,
        description="Canonical metric key (e.g. 'occupancy_rate', 'commitment_amount', 'ev_to_ebitda'), or 'from_row_label' when row_is_metric=True.",
    )
    unit: str | None = None
    currency: str | None = None
    period: str | None = None
    qualifier: Qualifier = ValueQualifier.UNSPECIFIED
    party_role: Role | None = None
    is_numeric: bool = True


class TableSemanticSpec(BaseModel):
    """Structured column/row mapping returned by the LLM from headers + 3 sample rows."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    row_is_metric: bool = Field(
        default=False,
        description="True for financial statements (10-K/10-Q) where each row is a line-item metric and columns are periods. False when each row is an asset, fund, or deal and columns are metrics.",
    )
    table_subject: str | None = Field(
        default=None,
        description="Entity/company/market the whole table describes (especially when row_is_metric=True).",
    )
    subject_column_index: int | None = Field(
        default=None,
        description="Column index containing the row's subject name (or row line-item label when row_is_metric=True).",
    )
    geography_column_index: int | None = None
    period_column_index: int | None = None
    scale_note: str | None = Field(
        default=None,
        description="Table-wide scale/unit banner if printed (e.g. 'USD millions', 'SGD thousands').",
    )
    columns: list[TableColumnSpec] = Field(
        ...,
        description="Explicit list of mapped data columns (return [] if no extractable columns exist).",
    )


class TableCellRef(BaseModel):
    """Exact deterministic cell coordinate inside a parsed table."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    page_number: int = Field(gt=0)
    table_index: int = Field(ge=0)
    row_index: int = Field(ge=0)
    col_index: int = Field(ge=0)
    row_label: str
    column_header: str
    cell_text: str
    document_id: str | None = None
    source_label: str | None = None


class TableGroundedFact(BaseModel):
    """One fact deterministically copied from a verified table cell."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    domain: ExtractionDomain | str
    category: Category
    metric_or_field: str
    cell: TableCellRef
    subject: str | None = None
    value_numeric: float | None = None
    value_min: float | None = None
    value_max: float | None = None
    value_text: str | None = None
    unit: str | None = None
    currency: str | None = None
    period: str | None = None
    qualifier: Qualifier = ValueQualifier.UNSPECIFIED
    precision: Precision | None = None
    geography: str | None = None
    party_name: str | None = None
    party_role: Role | None = None


class TableFailure(BaseModel):
    """Explicit failure record when a table spec could not be produced."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    page_number: int = Field(gt=0)
    table_index: int = Field(ge=0)
    error_type: str
    message: str


class TableRejectedCell(BaseModel):
    """Explicit record of a non-empty mapped cell that failed parsing or metadata checks, or whose row has no label."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    page_number: int = Field(gt=0)
    table_index: int = Field(ge=0)
    row_index: int = Field(ge=0)
    col_index: int = Field(ge=0)
    row_label: str
    column_header: str
    cell_text: str
    reason: str


class TableExtractionRun(BaseModel):
    """Complete auditable result of extracting facts from one or more parsed tables."""

    model_config = ConfigDict(frozen=True, extra="forbid", protected_namespaces=())

    document_id: str | None = None
    domains: tuple[ExtractionDomain | str, ...]
    facts: tuple[TableGroundedFact, ...] = ()
    rejected_cells: tuple[TableRejectedCell, ...] = ()
    specs: tuple[TableSemanticSpec, ...] = ()
    failures: tuple[TableFailure, ...] = ()
    tables_total: int = 0
    tables_parsed: int = 0
    rows_processed: int = 0
    retries_used: int = 0
    model_id: str | None = None

    @property
    def is_partial(self) -> bool:
        return len(self.failures) > 0


def parse_table_cell_number(raw_cell: str) -> tuple[float | None, float | None, float | None]:
    """Parse a printed table cell into (value_numeric, value_min, value_max).

    Handles accounting parentheses '(14.2)' -> -14.2, Unicode minus '−12.5' -> -12.5,
    strict thousands commas '1,200.5' (rejecting malformed '1,2,3'), suffixes ('%', 'x', 'M', 'ha', 'MW'),
    and compatible-scale ranges ('60-65%'). Rejects incompatible range scales ('1m-2bn'). Never guesses.
    """
    cleaned = " ".join(raw_cell.replace("\u2212", "-").split())
    if not cleaned or len(cleaned) > _MAX_NUMERIC_CELL_CHARS or cleaned.lower() in _EMPTY_CELL_VALUES:
        return None, None, None
    # Strip trailing symbol footnotes ('*', '†') in O(n) and numeric footnotes like '1,200 (1)' without stripping 'USD (12)'
    cleaned = cleaned.rstrip(" \t*†‡§#")
    cleaned = _FOOTNOTE_PAREN_SUFFIX_RE.sub("", cleaned).strip()

    range_match = _RANGE_RE.match(cleaned)
    if range_match:
        low_scale = _normalize_scale_token(range_match.group("low_scale"))
        high_scale = _normalize_scale_token(range_match.group("high_scale"))
        if low_scale is not None and high_scale is not None and low_scale != high_scale:
            return None, None, None
        low = float(range_match.group("low").replace(",", ""))
        high = float(range_match.group("high").replace(",", ""))
        if low <= high:
            return None, low, high
        return None, None, None

    num_match = _NUMBER_RE.match(cleaned)
    if not num_match:
        return None, None, None

    open_paren, sign, digits, close_paren_inner, close_paren_outer = num_match.groups()
    if open_paren and not (close_paren_inner or close_paren_outer):
        return None, None, None
    if (close_paren_inner or close_paren_outer) and not open_paren:
        return None, None, None
    val = float(digits.replace(",", ""))
    if (open_paren and (close_paren_inner or close_paren_outer)) or sign == "-":
        val = -abs(val)
    return val, None, None


def _normalize_row_metric_key(label: str) -> str:
    """Turn a printed financial line-item row label into a clean snake_case metric key."""
    key = re.sub(r"[^a-zA-Z0-9]+", "_", label.strip().lower()).strip("_")
    return key or "line_item"


def apply_table_spec_detailed(
    table: TableInput,
    spec: TableSemanticSpec,
    *,
    domain: ExtractionDomain | str,
    document_id: str | None = None,
) -> tuple[list[TableGroundedFact], list[TableRejectedCell]]:
    """Deterministically copy every row/cell from `table` using `spec` and record rejected cells."""
    facts: list[TableGroundedFact] = []
    rejected_cells: list[TableRejectedCell] = []
    num_headers = len(table.headers)
    section_label = ""

    for row_idx, row in enumerate(table.rows):
        if not any(cell.strip() for cell in row):
            continue

        subj_idx = spec.subject_column_index if spec.subject_column_index is not None else 0
        row_label = row[subj_idx].strip() if 0 <= subj_idx < len(row) else ""
        if not row_label:
            # Unlabelled rows (often printed totals) have no metric name or subject to copy: record every mapped cell
            for c_idx in sorted({col.column_index for col in spec.columns if col.column_index < len(row)}):
                raw_cell = row[c_idx].strip()
                if raw_cell.lower() in _EMPTY_CELL_VALUES:
                    continue
                rejected_cells.append(
                    TableRejectedCell(
                        page_number=table.page_number,
                        table_index=table.table_index,
                        row_index=row_idx,
                        col_index=c_idx,
                        row_label="",
                        column_header=table.headers[c_idx].strip() if c_idx < num_headers else f"col_{c_idx}",
                        cell_text=raw_cell,
                        reason="Row has no label in the subject column, so the value cannot be named.",
                    )
                )
            continue
        if all(cell.strip().lower() in _EMPTY_CELL_VALUES for i, cell in enumerate(row) if i != subj_idx):
            section_label = row_label

        row_geo = (
            row[spec.geography_column_index].strip()
            if spec.geography_column_index is not None and 0 <= spec.geography_column_index < len(row)
            else None
        ) or None
        row_period = (
            row[spec.period_column_index].strip()
            if (not spec.row_is_metric)
            and spec.period_column_index is not None
            and 0 <= spec.period_column_index < len(row)
            else None
        ) or None

        seen_cols: set[tuple[int, str, str | None]] = set()
        for col in spec.columns:
            c_idx = col.column_index
            if c_idx == subj_idx and col.party_role is None and (spec.row_is_metric or spec.subject_column_index is not None):
                continue  # The label column is already on every fact as cell.row_label; it is not a data column
            col_dedup_key = (
                (c_idx, "__row_metric__", None)
                if spec.row_is_metric
                else (c_idx, col.metric_or_field.strip().lower(), str(col.party_role) if col.party_role else None)
            )
            if col_dedup_key in seen_cols:
                continue
            seen_cols.add(col_dedup_key)
            if c_idx < 0 or c_idx >= len(row):
                continue
            raw_cell = row[c_idx].strip()
            if raw_cell.lower() in _EMPTY_CELL_VALUES:
                continue

            col_header = table.headers[c_idx].strip() if c_idx < num_headers else f"col_{c_idx}"
            metric_key = _normalize_row_metric_key(row_label) if spec.row_is_metric else col.metric_or_field
            subject = spec.table_subject if spec.row_is_metric else row_label

            val_num: float | None = None
            val_min: float | None = None
            val_max: float | None = None
            val_text: str | None = None
            precision: Precision | None = None
            party_name: str | None = None
            cell_currency = _detect_cell_currency(raw_cell)
            resolved_currency = col.currency or cell_currency

            if col.party_role is not None:
                party_name = raw_cell
                val_text = raw_cell
            elif col.is_numeric:
                if col.currency and cell_currency and col.currency.strip().upper() != cell_currency:
                    rejected_cells.append(
                        TableRejectedCell(
                            page_number=table.page_number,
                            table_index=table.table_index,
                            row_index=row_idx,
                            col_index=c_idx,
                            row_label=row_label,
                            column_header=col_header,
                            cell_text=raw_cell,
                            reason=f"Cell currency {cell_currency!r} conflicts with column currency {col.currency!r}.",
                        )
                    )
                    continue
                number_text, precision = _split_precision_sign(raw_cell)
                val_num, val_min, val_max = parse_table_cell_number(number_text)
                if val_num is None and val_min is None and val_max is None:
                    rejected_cells.append(
                        TableRejectedCell(
                            page_number=table.page_number,
                            table_index=table.table_index,
                            row_index=row_idx,
                            col_index=c_idx,
                            row_label=row_label,
                            column_header=col_header,
                            cell_text=raw_cell,
                            reason="Numeric cell could not be parsed cleanly (malformed number, incompatible range scales, or non-numeric text).",
                        )
                    )
                    continue
            else:
                val_text = raw_cell

            unit, final_currency = _resolve_cell_unit_and_currency(
                raw_cell,
                row_label=row_label,
                row_is_metric=spec.row_is_metric,
                section_label=section_label,
                col_unit=col.unit,
                scale_note=spec.scale_note,
                resolved_currency=resolved_currency,
            )
            if val_text is not None:
                unit = None if col.party_role is not None else col.unit  # A table-wide unit banner never applies to text
                final_currency = None if col.party_role is not None else col.currency
            period = col.period or row_period

            facts.append(
                TableGroundedFact(
                    domain=domain,
                    category=col.category,
                    metric_or_field=metric_key,
                    cell=TableCellRef(
                        page_number=table.page_number,
                        table_index=table.table_index,
                        row_index=row_idx,
                        col_index=c_idx,
                        row_label=row_label,
                        column_header=col_header,
                        cell_text=raw_cell,
                        document_id=document_id,
                        source_label=table.source_label,
                    ),
                    subject=subject,
                    value_numeric=val_num,
                    value_min=val_min,
                    value_max=val_max,
                    value_text=val_text,
                    unit=unit,
                    currency=final_currency,
                    period=period,
                    qualifier=col.qualifier,
                    precision=precision,
                    geography=row_geo,
                    party_name=party_name,
                    party_role=col.party_role,
                )
            )

    return facts, rejected_cells


def apply_table_spec(
    table: TableInput,
    spec: TableSemanticSpec,
    *,
    domain: ExtractionDomain | str,
    document_id: str | None = None,
) -> list[TableGroundedFact]:
    """Deterministically copy every row/cell from `table` using `spec` ($0 LLM cost per row)."""
    facts, _ = apply_table_spec_detailed(table, spec, domain=domain, document_id=document_id)
    return facts


def build_table_spec_prompts(
    table: TableInput,
    packs: list[DomainPack],
    *,
    sample_rows: int = 3,
) -> tuple[str, str]:
    """Build compact prompts showing ONLY table title, headers, and up to `sample_rows` sample rows."""
    canonical = sorted({m for p in packs for m in p.canonical_metrics})
    system_prompt = (
        "You are an institutional financial, private equity, M&A, real-asset, and real-estate table schema mapper.\n"
        "Given ONLY a table's title, unit banner, indexed column headers, and a few sample rows, return a "
        "TableSemanticSpec mapping each relevant column index to its canonical metric, unit, currency, period, or party role.\n"
        "Rules:\n"
        "1. Set row_is_metric=True for financial statements (10-K/10-Q Income Statement, Balance Sheet, Cash Flow) "
        "where each row is a line-item metric and columns are fiscal periods (set metric_or_field='from_row_label' "
        "and category='financial_metric' on period columns — NEVER use 'timeline_milestone' just because a header is a year, "
        "and set period_column_index=None because periods are in column headers, not a cell column).\n"
        "2. Set row_is_metric=False for asset/park tables, LP commitment schedules, or M&A comp tables where each row "
        "is an entity/deal and columns are metrics or counterparties (buyer, seller, target, sponsor_gp, tenant).\n"
        "3. Always capture table-wide scale banners (e.g. 'USD millions', 'SGD thousands') in scale_note and column unit/currency.\n"
        "4. Do NOT include the subject_column_index itself in `columns` unless it also carries a party_role.\n"
        f"Canonical metrics reference: {', '.join(canonical)}"
    )

    header_lines = [f"  [{i}] {h}" for i, h in enumerate(table.headers)]
    preview_rows = [r for r in table.rows if any(c.strip() for c in r)][:sample_rows]  # truncation-ok: header-spec mode intentionally sends only sample_rows to LLM; Python processes all rows
    row_lines = [f"  Row {i}: " + " | ".join(f"[{j}] {c}" for j, c in enumerate(r)) for i, r in enumerate(preview_rows)]

    user_parts = [
        f"Page {table.page_number}, Table {table.table_index} (total rows: {len(table.rows)}):",
        f"Title: {table.title or '(none)'}",
    ]
    if table.unit_banner:
        user_parts.append(f"Unit banner: {table.unit_banner}")
    user_parts.append("Indexed Headers:\n" + "\n".join(header_lines))
    user_parts.append(f"First {len(preview_rows)} Sample Rows:\n" + "\n".join(row_lines))

    return system_prompt, "\n\n".join(user_parts)


class ValueNotInPackError(ValueError):
    """The model mapped a column to a value the selected packs do not list."""


async def _run_table_spec_with_retry(
    client: _StructuredClient,
    *,
    system_prompt: str,
    user_prompt: str,
    max_validation_retries: int,
    schema: type[TableSemanticSpec] = TableSemanticSpec,
    form: PackForm | None = None,
) -> tuple[TableSemanticSpec, int]:
    """Call structured client for TableSemanticSpec with bounded Pydantic validation retry."""
    prompt = user_prompt
    retries = 0
    for attempt in range(max_validation_retries + 1):
        try:
            spec = await client.extract_structured(
                system_prompt=system_prompt,
                user_prompt=prompt,
                schema=schema,
            )
            problems = sorted({p for col in spec.columns if (p := form.out_of_list(col))}) if form else []
            if problems:
                raise ValueNotInPackError("; ".join(problems))
            return spec, retries
        except (ValidationError, json.JSONDecodeError, ValueNotInPackError) as exc:
            if attempt >= max_validation_retries:
                raise
            retries += 1
            prompt = (
                f"{user_prompt}\n\n"
                f"Your previous JSON failed TableSemanticSpec schema validation with error:\n{exc}\n"
                "Return valid JSON matching TableSemanticSpec strictly."
            )
    raise RuntimeError("Unreachable table retry loop exit")


async def extract_tables(
    tables: list[TableInput],
    *,
    client: _StructuredClient,
    packs: list[DomainPack],
    document_id: str | None = None,
    sample_rows: int = 3,
    max_concurrency: int = 6,
    max_validation_retries: int = 1,
    semaphore: asyncio.Semaphore | None = None,
) -> TableExtractionRun:
    """Extract facts from parsed tables using 1 tiny LLM spec call per table + deterministic Python cell copy."""
    if not packs:
        raise ValueError("At least one DomainPack is required.")
    if max_concurrency < 1:
        raise ValueError("max_concurrency must be >= 1")
    primary_domain = packs[0].domain
    form = pack_form(packs, for_tables=True)
    schema = build_table_schema(TableSemanticSpec, TableColumnSpec, form)
    sem = semaphore if semaphore is not None else asyncio.Semaphore(max_concurrency)

    async def _process_table(
        table: TableInput,
    ) -> tuple[list[TableGroundedFact], list[TableRejectedCell], TableSemanticSpec | None, TableFailure | None, int]:
        sys_prompt, user_prompt = build_table_spec_prompts(table, packs, sample_rows=sample_rows)
        async with sem:
            try:
                spec, retries = await _run_table_spec_with_retry(
                    client,
                    system_prompt=sys_prompt,
                    user_prompt=user_prompt,
                    max_validation_retries=max_validation_retries,
                    schema=schema,
                    form=form,
                )
            except (ExtractionClientError, ValueNotInPackError, ValidationError, json.JSONDecodeError, KeyError, TimeoutError, OSError) as exc:
                return (
                    [],
                    [],
                    None,
                    TableFailure(
                        page_number=table.page_number,
                        table_index=table.table_index,
                        error_type=type(exc).__name__,
                        message=str(exc),
                    ),
                    0,
                )

        facts, rejected = apply_table_spec_detailed(table, spec, domain=primary_domain, document_id=document_id)
        return facts, rejected, spec, None, retries

    results = await asyncio.gather(*(_process_table(t) for t in tables))

    all_facts: list[TableGroundedFact] = []
    all_rejected_cells: list[TableRejectedCell] = []
    all_specs: list[TableSemanticSpec] = []
    all_failures: list[TableFailure] = []
    rows_processed = 0
    retries_used = 0

    for table, (facts, rejected, spec, failure, retries) in zip(tables, results, strict=True):
        all_facts.extend(facts)
        all_rejected_cells.extend(rejected)
        retries_used += retries
        if spec is not None:
            all_specs.append(spec)
            rows_processed += len(table.rows)
        if failure is not None:
            all_failures.append(failure)

    return TableExtractionRun(
        document_id=document_id,
        domains=tuple(p.domain for p in packs),
        facts=tuple(all_facts),
        rejected_cells=tuple(all_rejected_cells),
        specs=tuple(all_specs),
        failures=tuple(all_failures),
        tables_total=len(tables),
        tables_parsed=len(all_specs),
        rows_processed=rows_processed,
        retries_used=retries_used,
        model_id=getattr(client, "model_id", None),
    )
