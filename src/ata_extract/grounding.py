"""Strict verbatim source grounding, financial sanity checks, and multi-pass span merging."""

from __future__ import annotations

import math
import re
from bisect import bisect_left

from .chunking import TextChunk
from .contracts import (
    Change,
    ExtractionDomain,
    FactCategory,
    GroundedFact,
    GroundingMethod,
    RawExtractionCandidate,
    RejectedCandidate,
    RejectionReason,
    ReviewItem,
    ReviewReason,
    SourceSpan,
)

_CATEGORY_TO_DOMAIN: dict[str, ExtractionDomain] = {
    FactCategory.FINANCIAL_METRIC: ExtractionDomain.FINANCE,
    FactCategory.DEAL_TRANSACTION: ExtractionDomain.MA,
    FactCategory.PE_FUND_OR_LP: ExtractionDomain.PRIVATE_EQUITY,
    FactCategory.REAL_ASSET_METRIC: ExtractionDomain.REAL_ASSETS,
    FactCategory.REAL_ESTATE_METRIC: ExtractionDomain.REAL_ESTATE,
}

_PERCENT_UNITS = frozenset({"%", "pct", "percent", "percentage"})
_BOUNDED_ZERO_TO_HUNDRED_METRICS = frozenset(
    {
        "occupancy_rate",
        "vacancy_rate",
        "stake_pct",
        "allocation_actual_pct",
        "allocation_target_pct",
        "ownership_pct",
        "ltv_ratio",
    }
)
_NON_NEGATIVE_METRICS = frozenset(
    {
        "aum",
        "dry_powder",
        "fund_size",
        "target_fund_size",
        "hard_cap",
        "commitment_amount",
        "purchase_price",
        "enterprise_value",
        "equity_value",
        "land_area",
        "gfa",
        "nla",
        "it_load_mw",
        "power_capacity_mw",
        "rent",
        "land_lease_rate",
        "colocation_rent_kw",
        "revenue",
        "wale_years",
        "remaining_lease_years",
    }
)


_CURRENCY_CODES = "USD|EUR|GBP|SGD|VND|AUD|CAD|CHF|JPY|CNY|HKD"
_CODE_FIRST_RE = re.compile(rf"(?:{_CURRENCY_CODES})\b|(?:US|HK|A|C|S)\$")
_CODE_LAST_RE = re.compile(rf"\b(?:(?:{_CURRENCY_CODES})|(?:US|HK|A|C|S)(?=\$|$))[$€£¥₫\s]*$")


_CURRENCY_NAMES = {"$": "USD", "US$": "USD", "€": "EUR", "EURO": "EUR", "EUROS": "EUR", "£": "GBP", "¥": "JPY", "₫": "VND"}
_CURRENCY = rf"(?:US\$|[$€£¥₫]|\b(?:{_CURRENCY_CODES}|SEK|NOK|DKK|INR|TRY|THB|euros?)\b)"
_AMOUNT = r"\d[\d,]*(?:\.\d+)?(?:\s?(?:thousand|million|billion|trillion|bn|mn|m|k)\b)?"
_MONEY = rf"(?:(?P<before>{_CURRENCY})\s?{_AMOUNT}|{_AMOUNT}\s?(?P<after>{_CURRENCY}))"
_MONEY_THEN_BRACKET_RE = re.compile(rf"(?<![-\u2212(\d.,]){_MONEY}\s?$", re.IGNORECASE)
_MONEY_ONLY_RE = re.compile(rf"\s*{_MONEY}\s*$", re.IGNORECASE)


def _is_conversion(text: str, bracket: int) -> bool:
    """True for 'SEK 6.50 ($0.62)': an amount, then the same amount in brackets in another currency. Not a minus."""
    close = text.find(")", bracket)
    first = _MONEY_THEN_BRACKET_RE.search(text[max(0, bracket - 40) : bracket])
    second = _MONEY_ONLY_RE.match(text[bracket + 1 : close]) if close > 0 else None
    if not first or not second:
        return False
    names = [(m["before"] or m["after"]).upper() for m in (first, second)]
    one, two = (_CURRENCY_NAMES.get(name, name) for name in names)
    return one != two


def _is_valid_match_boundary(haystack: str, needle: str, start: int, end: int, *, allow_brackets: bool = False) -> bool:
    """Reject partial-token, partial-number, and dropped-sign/paren matches (e.g. '14.2' in '($14.2)', '$15' in '-$15', '15' in '(15%)')."""
    first_ch = needle[0]
    last_ch = needle[-1]
    needle_has_sign_or_paren = needle.lstrip().startswith(("-", "\u2212", "("))

    if start > 0:
        prev_ch = haystack[start - 1]
        if first_ch.isdigit():
            # Never match inside a larger number ('5%' in '15%', '5' in '1.5', '15%' in '-15%', '500' in '1,500')
            if prev_ch.isdigit() or prev_ch in {"-", "\u2212", ",", "."}:
                return False
        elif first_ch.isalnum() and prev_ch.isalnum():
            return False

        # Walk back over immediate currency symbols / spaces to catch '($14.2)' -> '14.2' or '-$15 million' -> '$15 million'
        if not needle_has_sign_or_paren and (first_ch.isdigit() or first_ch in "$€£¥₫" or _CODE_FIRST_RE.match(needle)):
            code = _CODE_LAST_RE.search(haystack, max(0, start - 8), start)
            scan = (code.start() if code else start) - 1
            while scan >= 0 and haystack[scan] in "$€£¥₫ \t":
                scan -= 1
            if scan >= 0 and haystack[scan] in {"-", "\u2212"} and (scan == 0 or not haystack[scan - 1].isalnum()):
                # Reject dropped unary minus (but allow range separator like '$450M-$475M' where a digit/unit precedes '-')
                return False
            if scan >= 0 and haystack[scan] == "(" and not allow_brackets and not _is_conversion(haystack, scan):
                # Check if a matching ')' closes right after this number/unit (e.g. '($14.2)' or '(15%)')
                rscan = end
                while rscan < len(haystack) and haystack[rscan] in "%x \t":
                    rscan += 1
                if rscan < len(haystack) and haystack[rscan] == ")":
                    return False

    if end < len(haystack):
        next_ch = haystack[end]
        if last_ch.isdigit():
            # Never truncate a larger number ('12' in '120', '12' in '12.5', '12' in '12,000')
            if next_ch.isdigit():
                return False
            if next_ch in {".", ","} and end + 1 < len(haystack) and haystack[end + 1].isdigit():
                return False
        elif last_ch.isalnum() and next_ch.isalnum():
            return False

    return True


def _find_all_occurrences(haystack: str, needle: str) -> list[int]:
    """Return every token-boundary-valid start index where `needle` appears verbatim in `haystack`."""
    if not needle:
        return []
    positions: list[int] = []
    start = 0
    n_len = len(needle)
    while True:
        idx = haystack.find(needle, start)
        if idx == -1:
            break
        if _is_valid_match_boundary(haystack, needle, idx, idx + n_len):
            positions.append(idx)
        start = idx + 1
    return positions


_QUOTE_NUMBER_RE = re.compile(
    r"(?P<paren_open>\()?"
    r"(?P<sign>[-+\u2212])?"
    r"(?:(?:USD|EUR|GBP|SGD|VND|AUD|CAD|CHF|JPY|CNY|HKD|US\$|S\$|[$€£¥₫]) ?)?"
    r"(?P<digits>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"(?: ?(?:%|x|million|millions|billion|billions|thousand|thousands|mn|mm|bn|m|b|k))?"
    r"(?P<paren_close>\))?",
    re.IGNORECASE,
)
_NEGATIVE_CUE_RE = re.compile(
    r"\b(?:loss|losses|deficit|deficits|negative|decrease|decreased|declined|decline|down|fell|drop|dropped|outflow|outflows)\b",
    re.IGNORECASE,
)
_EXPLICIT_CURRENCY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("USD", re.compile(r"\bUSD\b|(?<![A-Z])US\$", re.IGNORECASE)),
    ("SGD", re.compile(r"\bSGD\b|(?<![A-Z])S\$", re.IGNORECASE)),
    ("EUR", re.compile(r"\bEUR\b|€", re.IGNORECASE)),
    ("GBP", re.compile(r"\bGBP\b|£", re.IGNORECASE)),
    ("VND", re.compile(r"\bVND\b|₫", re.IGNORECASE)),
    ("JPY", re.compile(r"\bJPY\b|¥", re.IGNORECASE)),
    ("AUD", re.compile(r"\bAUD\b|(?<![A-Z])A\$", re.IGNORECASE)),
    ("CAD", re.compile(r"\bCAD\b|(?<![A-Z])C\$", re.IGNORECASE)),
    ("HKD", re.compile(r"\bHKD\b|(?<![A-Z])HK\$", re.IGNORECASE)),
    ("CHF", re.compile(r"\bCHF\b", re.IGNORECASE)),
)
_SCALE_WORD_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("thousand", re.compile(r"\b(?:thousands?)\b|(?<=\d)\s*(?:thousands?|k)\b", re.IGNORECASE)),
    ("million", re.compile(r"\b(?:millions?|mn|mm)\b|(?<=\d)\s*(?:millions?|mn|mm|m)\b", re.IGNORECASE)),
    ("billion", re.compile(r"\b(?:billions?|bn)\b|(?<=\d)\s*(?:billions?|bn|b)\b", re.IGNORECASE)),
)
_UNIT_SCALE_WORD_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("thousand", re.compile(r"\b(?:thousands?|k)\b", re.IGNORECASE)),
    ("million", re.compile(r"\b(?:millions?|mn|mm|m)\b", re.IGNORECASE)),
    ("billion", re.compile(r"\b(?:billions?|bn|b)\b", re.IGNORECASE)),
)


_RANGE_HYPHEN_RE = re.compile(
    r"(?P<lhs>(?:FY)?\d{1,15}(?:,\d{3}){0,5}(?:\.\d{1,6})?(?: ?(?:%|x|mn|mm|bn|millions?|billions?|thousands?|k|m|b))?)"
    r"(?P<pre_sp> ?)[-–—](?P<post_sp> ?)"
    r"(?P<rhs>(?:(?:USD|EUR|GBP|SGD|VND|US\$|S\$|[$€£¥₫]) ?)?\d)",
    re.IGNORECASE,
)
_YEAR_PREFIX_RE = re.compile(r"^(?:FY)?(?:19|20)\d{2}$", re.IGNORECASE)


def _replace_range_hyphen(match: re.Match[str]) -> str:
    lhs = match.group("lhs")
    # Never treat 'FY2025 -15%' or '2025 -15%' as a numeric range
    if _YEAR_PREFIX_RE.fullmatch(lhs.strip()):
        return match.group(0)
    # Asymmetric spacing ('Revenue 120 -15% YoY'): space before '-' and NO space after '-' is a unary minus sign, not a range
    if match.group("pre_sp") and not match.group("post_sp"):
        return match.group(0)
    return f"{lhs} to {match.group('rhs')}"


_NUMBER_WORDS = {
    word: value
    for value, words in enumerate(
        ["zero nil", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]
    )
    for word in words.split()
} | {word: 10 * tens for tens, word in enumerate(["thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"], start=3)}
_NUMBER_WORDS |= {
    f"{ten}-{unit}": _NUMBER_WORDS[ten] + _NUMBER_WORDS[unit]
    for ten in ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
    for unit in ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
}
_NUMBER_WORD_RE = re.compile(rf"(?<![a-z])(?:{'|'.join(sorted(_NUMBER_WORDS, key=len, reverse=True))})(?![a-z])", re.IGNORECASE)


def _extract_quote_numbers(quote: str) -> tuple[list[float], bool]:
    """Return signed numbers printed in `quote` plus whether a negative cue word is present."""
    # Collapse whitespace runs in O(n) to guarantee linear-time regex evaluation on arbitrary inputs
    normalized = " ".join(quote.replace("\u2212", "-").split())
    normalized = _RANGE_HYPHEN_RE.sub(_replace_range_hyphen, normalized)
    has_negative_cue = bool(_NEGATIVE_CUE_RE.search(normalized))
    numbers: list[float] = []
    for match in _QUOTE_NUMBER_RE.finditer(normalized):
        digits = match.group("digits")
        val = float(digits.replace(",", ""))
        is_paren_neg = bool(match.group("paren_open") and match.group("paren_close"))
        is_sign_neg = match.group("sign") == "-"
        if is_paren_neg or is_sign_neg:
            val = -abs(val)
        numbers.append(val)
    if not numbers:  # 'three to four weeks', '£nil': only when no digits are printed
        numbers = [float(_NUMBER_WORDS[w.lower()]) for w in _NUMBER_WORD_RE.findall(normalized)]
    return numbers, has_negative_cue


def _detect_explicit_currencies(text: str) -> set[str]:
    return {code for code, pattern in _EXPLICIT_CURRENCY_PATTERNS if pattern.search(text)}


def _detect_explicit_scales(text: str) -> set[str]:
    return {scale for scale, pattern in _SCALE_WORD_PATTERNS if pattern.search(text)}


def _number_matches_quote(value: float, quote_numbers: list[float], *, has_negative_cue: bool) -> bool:
    for qnum in quote_numbers:
        if math.isclose(value, qnum, rel_tol=1e-6, abs_tol=1e-9):
            return True
        # Allow negative value when the quote prints a positive magnitude paired with an explicit negative cue (e.g. "net loss of USD 10 million").
        if has_negative_cue and qnum > 0 and value < 0 and math.isclose(abs(value), qnum, rel_tol=1e-6, abs_tol=1e-9):
            return True
    return False


def _change_as_printed(candidate: RawExtractionCandidate) -> RawExtractionCandidate:
    """'decreased $352 million' is 352 with change=decrease, whether the model answered 352 or -352."""
    value = candidate.value_numeric
    if candidate.change != Change.DECREASE or value is None or value >= 0:
        return candidate
    printed, _ = _extract_quote_numbers(candidate.verbatim_quote)
    if value in printed or -value not in printed:
        return candidate
    return candidate.model_copy(update={"value_numeric": -value})


def _validate_value_against_quote(candidate: RawExtractionCandidate) -> tuple[RejectionReason, str] | None:
    """Ensure structured numeric fields, sign, currency, and scale do not contradict `verbatim_quote`."""
    quote = candidate.verbatim_quote
    values = [v for v in (candidate.value_numeric, candidate.value_min, candidate.value_max) if v is not None]
    if values:
        quote_numbers, has_negative_cue = _extract_quote_numbers(quote)
        if not quote_numbers:
            return (
                RejectionReason.VALUE_QUOTE_MISMATCH,
                f"Candidate supplied numeric value(s) {values} but verbatim_quote {quote!r} contains no parsed number.",
            )
        for val in values:
            if not _number_matches_quote(val, quote_numbers, has_negative_cue=has_negative_cue):
                return (
                    RejectionReason.VALUE_QUOTE_MISMATCH,
                    f"Candidate value {val} does not match signed number(s) {quote_numbers} in verbatim_quote {quote!r}.",
                )

    if candidate.currency:
        cand_curr = candidate.currency.strip().upper()
        quote_currs = _detect_explicit_currencies(quote)
        if quote_currs and cand_curr not in quote_currs:
            return (
                RejectionReason.VALUE_QUOTE_MISMATCH,
                f"Candidate currency {cand_curr!r} conflicts with explicit currency {sorted(quote_currs)} in verbatim_quote {quote!r}.",
            )

    if candidate.unit:
        quote_scales = _detect_explicit_scales(quote)
        unit_scales = {scale for scale, pattern in _UNIT_SCALE_WORD_PATTERNS if pattern.search(candidate.unit)}
        if quote_scales and unit_scales and quote_scales.isdisjoint(unit_scales):
            return (
                RejectionReason.VALUE_QUOTE_MISMATCH,
                f"Candidate unit scale {sorted(unit_scales)} conflicts with quote scale {sorted(quote_scales)} in {quote!r}.",
            )

    return None


def _sanity_check_candidate(candidate: RawExtractionCandidate) -> tuple[RejectionReason, str] | None:
    """Catch impossible financial magnitudes, invalid ranges, and undefined stand-ins."""
    if (candidate.stand_in is not None) != (candidate.stand_in_definition_quote is not None):
        return (
            RejectionReason.MISSING_STAND_IN_DEFINITION,
            "stand_in and stand_in_definition_quote must be provided together.",
        )

    if candidate.value_min is not None and candidate.value_max is not None:
        if candidate.value_min > candidate.value_max:
            return (
                RejectionReason.RANGE_AVERAGED_OR_INVALID,
                f"value_min ({candidate.value_min}) exceeds value_max ({candidate.value_max}).",
            )
        if candidate.value_numeric is not None:
            return (
                RejectionReason.RANGE_AVERAGED_OR_INVALID,
                "Range extraction must not also set value_numeric (never average a range).",
            )

    metric_key = candidate.metric_or_field.strip().lower()
    unit_key = (candidate.unit or "").strip().lower()
    values = [v for v in (candidate.value_numeric, candidate.value_min, candidate.value_max) if v is not None]

    for val in values:
        if metric_key in _NON_NEGATIVE_METRICS and val < 0:
            return (
                RejectionReason.IMPOSSIBLE_MAGNITUDE,
                f"Metric {metric_key!r} cannot be negative ({val}).",
            )
        if (
            metric_key in _BOUNDED_ZERO_TO_HUNDRED_METRICS
            and (unit_key in _PERCENT_UNITS or unit_key == "")
            and (val < 0 or val > 100)
        ):
            return (
                RejectionReason.IMPOSSIBLE_MAGNITUDE,
                f"Share/rate metric {metric_key!r} out of [0, 100] bounds ({val}).",
            )

    return _validate_value_against_quote(candidate)


def _collapse_spaces(text: str) -> tuple[str, list[int]]:
    """Turn every run of white space into one space, and keep where each remaining character came from."""
    kept = [i for i, ch in enumerate(text) if not ch.isspace() or i == 0 or not text[i - 1].isspace()]
    return "".join(" " if text[i].isspace() else text[i] for i in kept), kept


def locate_verbatim_span(
    candidate: RawExtractionCandidate,
    *,
    page_text: str,
    page_number: int,
    chunk: TextChunk | None = None,
    document_id: str | None = None,
    source_label: str | None = None,
) -> tuple[SourceSpan | None, RejectionReason | None, str | None]:
    """Locate `candidate.verbatim_quote` strictly character-for-character inside `page_text`.

    Resolution order (strict verbatim only, zero fuzzy guessing):
    1. If `context_snippet` is provided, occurs verbatim once in the search scope, and contains
       `verbatim_quote` once, anchor to that exact position (handles duplicate numbers like '64%').
    2. If `chunk` is provided and `verbatim_quote` appears exactly once inside the chunk, anchor there.
    3. If `verbatim_quote` appears exactly once on the full page, anchor there.
    4. Otherwise reject explicitly as QUOTE_NOT_FOUND or AMBIGUOUS_DUPLICATE_QUOTE.

    Any run of white space counts as one space, because PDFs and web filings put line breaks and non-breaking spaces
    inside figures ('$794\\u00a0million') and models answer with a plain space. The span returned is always the
    page's own characters: `page_text[char_start:char_end] == verbatim_quote`.
    """
    page, origin = _collapse_spaces(page_text)
    if chunk is not None:
        first = bisect_left(origin, chunk.char_start)
        last = bisect_left(origin, chunk.char_end)
        chunk = chunk.model_copy(update={"text": page[first:last], "char_start": first, "char_end": last})
    snippet = candidate.context_snippet
    span, reason, detail = _locate_in_collapsed(
        candidate.model_copy(
            update={
                "verbatim_quote": _collapse_spaces(candidate.verbatim_quote)[0].strip(),
                "context_snippet": _collapse_spaces(snippet)[0].strip() if snippet else None,
            }
        ),
        page_text=page,
        page_number=page_number,
        chunk=chunk,
        document_id=document_id,
        source_label=source_label,
    )
    if span is None:
        return None, reason, detail
    start, end = origin[span.char_start], origin[span.char_end - 1] + 1
    return span.model_copy(update={"char_start": start, "char_end": end, "verbatim_quote": page_text[start:end]}), None, None


def _locate_in_collapsed(
    candidate: RawExtractionCandidate,
    *,
    page_text: str,
    page_number: int,
    chunk: TextChunk | None = None,
    document_id: str | None = None,
    source_label: str | None = None,
) -> tuple[SourceSpan | None, RejectionReason | None, str | None]:
    """The resolution steps of `locate_verbatim_span`, on text whose white space is already collapsed."""
    quote = candidate.verbatim_quote
    if not quote or not quote.strip():
        return None, RejectionReason.EMPTY_QUOTE, "verbatim_quote is empty."

    # 1. Context-snippet disambiguation (first inside chunk, then full page)
    if candidate.context_snippet and quote in candidate.context_snippet:
        snippet = candidate.context_snippet
        if chunk is not None:
            chunk_snippet_hits = _find_all_occurrences(chunk.text, snippet)
            if len(chunk_snippet_hits) == 1 and snippet.count(quote) == 1:
                rel_start = chunk_snippet_hits[0] + snippet.index(quote)
                abs_start = chunk.char_start + rel_start
                abs_end = abs_start + len(quote)
                if page_text[abs_start:abs_end] == quote and _is_valid_match_boundary(page_text, quote, abs_start, abs_end):
                    return (
                        SourceSpan(
                            page_number=page_number,
                            char_start=abs_start,
                            char_end=abs_end,
                            verbatim_quote=quote,
                            grounding_method=GroundingMethod.CONTEXT_DISAMBIGUATED,
                            document_id=document_id,
                            source_label=source_label,
                        ),
                        None,
                        None,
                    )

        page_snippet_hits = _find_all_occurrences(page_text, snippet)
        if len(page_snippet_hits) == 1 and snippet.count(quote) == 1:
            abs_start = page_snippet_hits[0] + snippet.index(quote)
            abs_end = abs_start + len(quote)
            if page_text[abs_start:abs_end] == quote and _is_valid_match_boundary(page_text, quote, abs_start, abs_end):
                return (
                    SourceSpan(
                        page_number=page_number,
                        char_start=abs_start,
                        char_end=abs_end,
                        verbatim_quote=quote,
                        grounding_method=GroundingMethod.CONTEXT_DISAMBIGUATED,
                        document_id=document_id,
                        source_label=source_label,
                    ),
                    None,
                    None,
                )

    # 2. Unique exact match within the chunk that was actually read (never fall back outside chunk)
    if chunk is not None:
        chunk_hits = [
            pos
            for pos in _find_all_occurrences(chunk.text, quote)
            if _is_valid_match_boundary(page_text, quote, chunk.char_start + pos, chunk.char_start + pos + len(quote))
        ]
        if len(chunk_hits) == 1:
            abs_start = chunk.char_start + chunk_hits[0]
            abs_end = abs_start + len(quote)
            if page_text[abs_start:abs_end] == quote:
                return (
                    SourceSpan(
                        page_number=page_number,
                        char_start=abs_start,
                        char_end=abs_end,
                        verbatim_quote=quote,
                        grounding_method=GroundingMethod.CHUNK_EXACT,
                        document_id=document_id,
                        source_label=source_label,
                    ),
                    None,
                    None,
                )
        if len(chunk_hits) == 0:
            return None, RejectionReason.QUOTE_NOT_FOUND, f"Quote not found verbatim inside chunk on page {page_number}."
        return (
            None,
            RejectionReason.AMBIGUOUS_DUPLICATE_QUOTE,
            f"Quote appeared {len(chunk_hits)} times inside chunk on page {page_number} without a unique context_snippet.",
        )

    # 3. Unique exact match on the full page
    page_hits = _find_all_occurrences(page_text, quote)
    if len(page_hits) == 1:
        abs_start = page_hits[0]
        abs_end = abs_start + len(quote)
        return (
            SourceSpan(
                page_number=page_number,
                char_start=abs_start,
                char_end=abs_end,
                verbatim_quote=quote,
                grounding_method=GroundingMethod.UNIQUE_EXACT,
                document_id=document_id,
                source_label=source_label,
            ),
            None,
            None,
        )

    if len(page_hits) == 0:
        return None, RejectionReason.QUOTE_NOT_FOUND, f"Quote not found verbatim on page {page_number}."

    return (
        None,
        RejectionReason.AMBIGUOUS_DUPLICATE_QUOTE,
        f"Quote appeared {len(page_hits)} times on page {page_number} without a unique context_snippet.",
    )


_WORD_IN_BRACKETS_RE = re.compile(rf"(?!(?:{_CURRENCY_CODES})\b)[a-z]{{3,}}", re.IGNORECASE)


def _without_worded_brackets(candidate: RawExtractionCandidate) -> RawExtractionCandidate:
    """Read '($3.4 million)' answered as +3.4 without its brackets. The sign is then reported as unclear."""
    quote, value = candidate.verbatim_quote.strip(), candidate.value_numeric
    if value is None or value <= 0 or not (quote.startswith("(") and quote.endswith(")")) or not _WORD_IN_BRACKETS_RE.search(quote):
        return candidate
    return candidate.model_copy(update={"verbatim_quote": quote[1:-1].strip()})


def _unclear_spots(
    candidate: RawExtractionCandidate, *, page_text: str, chunk: TextChunk | None, in_brackets: bool
) -> list[tuple[int, int]]:
    """Every place on the page this quote could mean, narrowed by the context snippet when that helps."""
    page, origin = _collapse_spaces(page_text)
    quote = _collapse_spaces(candidate.verbatim_quote)[0].strip()
    snippet = _collapse_spaces(candidate.context_snippet or "")[0].strip()
    first, last = (0, len(page)) if chunk is None else (bisect_left(origin, chunk.char_start), bisect_left(origin, chunk.char_end))
    spots = [
        m.start()
        for m in re.finditer(f"(?={re.escape(quote)})", page)
        if first <= m.start() and m.start() + len(quote) <= last and _is_valid_match_boundary(page, quote, m.start(), m.start() + len(quote), allow_brackets=in_brackets)
    ]
    if in_brackets:
        spots = [s for s in spots if page[s - 1 : s] == "(" and _WORD_IN_BRACKETS_RE.search(quote)]
    if snippet:
        areas = [m.start() for m in re.finditer(f"(?={re.escape(snippet)})", page)]
        near = [s for s in spots if any(a <= s and s + len(quote) <= a + len(snippet) for a in areas)]
        spots = near or spots
    return [(origin[s], origin[s + len(quote) - 1] + 1) for s in spots]


def ground_candidates(
    candidates: list[RawExtractionCandidate],
    *,
    domain: ExtractionDomain | str,
    page_text: str,
    page_number: int,
    chunk: TextChunk | None = None,
    document_id: str | None = None,
    source_label: str | None = None,
) -> tuple[list[GroundedFact], list[RejectedCandidate]]:
    """Strict two-way split. Anything unclear counts as rejected; use `ground_candidates_detailed` to keep it apart."""
    grounded, review, rejected = ground_candidates_detailed(
        candidates,
        domain=domain,
        page_text=page_text,
        page_number=page_number,
        chunk=chunk,
        document_id=document_id,
        source_label=source_label,
    )
    rejected.extend(
        RejectedCandidate(
            page_number=page_number,
            metric_or_field=item.fact.metric_or_field,
            verbatim_quote=item.fact.source.verbatim_quote,
            reason=RejectionReason.AMBIGUOUS_DUPLICATE_QUOTE if item.reason == ReviewReason.LOCATION_UNCLEAR else RejectionReason.QUOTE_NOT_FOUND,
            detail=item.detail,
        )
        for item in review
    )
    return grounded, rejected


def ground_candidates_detailed(
    candidates: list[RawExtractionCandidate],
    *,
    domain: ExtractionDomain | str,
    page_text: str,
    page_number: int,
    chunk: TextChunk | None = None,
    document_id: str | None = None,
    source_label: str | None = None,
) -> tuple[list[GroundedFact], list[ReviewItem], list[RejectedCandidate]]:
    """Split raw answers into facts, figures that need review, and rejections."""
    grounded: list[GroundedFact] = []
    review: list[ReviewItem] = []
    rejected: list[RejectedCandidate] = []

    for raw in candidates:
        candidate = _without_worded_brackets(_change_as_printed(raw))
        sanity_error = _sanity_check_candidate(candidate)
        if sanity_error is not None:
            reason, detail = sanity_error
            rejected.append(
                RejectedCandidate(
                    page_number=page_number,
                    metric_or_field=candidate.metric_or_field,
                    verbatim_quote=candidate.verbatim_quote,
                    reason=reason,
                    detail=detail,
                )
            )
            continue

        # Also verify stand_in_definition_quote exists verbatim on the page if provided
        definition = candidate.stand_in_definition_quote
        if definition and _collapse_spaces(definition)[0].strip() not in _collapse_spaces(page_text)[0]:
            rejected.append(
                RejectedCandidate(
                    page_number=page_number,
                    metric_or_field=candidate.metric_or_field,
                    verbatim_quote=candidate.verbatim_quote,
                    reason=RejectionReason.QUOTE_NOT_FOUND,
                    detail="stand_in_definition_quote not found verbatim on page.",
                )
            )
            continue

        span, locate_reason, locate_detail = locate_verbatim_span(
            candidate,
            page_text=page_text,
            page_number=page_number,
            chunk=chunk,
            document_id=document_id,
            source_label=source_label,
        )
        possible: tuple[SourceSpan, ...] = ()
        if span is None:
            repeated = locate_reason == RejectionReason.AMBIGUOUS_DUPLICATE_QUOTE
            possible = tuple(
                SourceSpan(
                    page_number=page_number,
                    char_start=start,
                    char_end=end,
                    verbatim_quote=page_text[start:end],
                    grounding_method=GroundingMethod.UNRESOLVED,
                    document_id=document_id,
                    source_label=source_label,
                )
                for start, end in _unclear_spots(candidate, page_text=page_text, chunk=chunk, in_brackets=not repeated)
            )
            span = possible[0] if possible else None
            if span and repeated and len(possible) == 1:  # The context leaves one place, so nothing is unclear
                span, possible = span.model_copy(update={"grounding_method": GroundingMethod.CONTEXT_DISAMBIGUATED}), ()
        if span is None:
            rejected.append(
                RejectedCandidate(
                    page_number=page_number,
                    metric_or_field=candidate.metric_or_field,
                    verbatim_quote=candidate.verbatim_quote,
                    reason=locate_reason or RejectionReason.QUOTE_NOT_FOUND,
                    detail=locate_detail,
                )
            )
            continue

        resolved_domain: ExtractionDomain | str = (
            _CATEGORY_TO_DOMAIN.get(candidate.category, domain)
            if isinstance(domain, ExtractionDomain) and domain != ExtractionDomain.INSTITUTIONAL_LP
            else domain
        )
        fact = GroundedFact(
            domain=resolved_domain,
            category=candidate.category,
            metric_or_field=candidate.metric_or_field,
            source=span,
            subject=candidate.subject,
            value_numeric=candidate.value_numeric,
            value_min=candidate.value_min,
            value_max=candidate.value_max,
            unit=candidate.unit,
            currency=candidate.currency,
            period=candidate.period,
            qualifier=candidate.qualifier,
            precision=candidate.precision,
            change=candidate.change,
            geography=candidate.geography,
            party_name=candidate.party_name,
            party_role=candidate.party_role,
            role_as_published=candidate.role_as_published,
            stand_in=candidate.stand_in,
            stand_in_definition_quote=candidate.stand_in_definition_quote,
            attributes=dict(candidate.attributes),
        )
        if not possible:
            grounded.append(fact)
        elif repeated:
            detail = f"{span.verbatim_quote!r} is printed in {len(possible)} places on page {page_number} and the answer does not say which one."
            review.append(ReviewItem(fact=fact, reason=ReviewReason.LOCATION_UNCLEAR, detail=detail, possible_sources=possible))
        else:
            detail = f"({span.verbatim_quote}) is in brackets on page {page_number}, which can mean a negative figure."
            review.append(ReviewItem(fact=fact, reason=ReviewReason.SIGN_UNCLEAR, detail=detail, possible_sources=possible))

    return grounded, review, rejected


def merge_grounded_facts(passes: list[list[GroundedFact]]) -> list[GroundedFact]:
    """Merge multi-pass grounded facts: keep earlier passes on duplicate (doc, page, span, metric) hits."""
    merged: list[GroundedFact] = []
    seen_keys: set[tuple[str | None, int, int, int, str, str | None]] = set()
    for pass_facts in passes:
        for fact in pass_facts:
            key = (
                fact.source.document_id,
                fact.source.page_number,
                fact.source.char_start,
                fact.source.char_end,
                fact.metric_or_field.lower(),
                (fact.party_name or "").lower() or None,
            )
            if key in seen_keys:
                continue
            seen_keys.add(key)
            merged.append(fact)
    merged.sort(key=lambda f: (f.source.page_number, f.source.char_start, f.source.char_end))
    return merged


def merge_review_items(items: list[ReviewItem], facts: list[GroundedFact]) -> list[ReviewItem]:
    """Drop repeats, and items another pass has already placed exactly."""
    placed = {(f.metric_or_field.lower(), f.period, f.source.page_number, f.source.char_start) for f in facts}
    kept: dict[str, ReviewItem] = {}
    for item in items:
        f = item.fact
        if any((f.metric_or_field.lower(), f.period, s.page_number, s.char_start) in placed for s in item.possible_sources):
            continue
        kept.setdefault(item.model_dump_json(), item)
    return sorted(kept.values(), key=lambda i: (i.fact.source.page_number, i.fact.source.char_start))
