"""Find the figures printed on a page that no extracted fact covers. Plain code, no model call."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable

from .contracts import GroundedFact, ReviewItem, SkippedFigure

_CURRENCY = r"(?:US\$|HK\$|A\$|C\$|S\$|[$€£¥₫]|\b(?:USD|EUR|GBP|SGD|VND|AUD|CAD|CHF|JPY|CNY|HKD|SEK|NOK|DKK|INR|TRY|THB|RMB)\b)"
_SCALE = r"(?:thousands?|millions?|billions?|trillions?|bn|mn|mm|m|k|b)\b"
_UNIT = (
    r"(?:%|percent\b|percentage points?\b|per cent\b|pence\b|cents?\b|euros?\b|dollars?\b|basis points?\b|bps\b|x\b|times\b|"
    r"(?:years?|months?|weeks?|days?|hours?|shares?|units?|options?|employees|customers|stores|properties|tenants|sites|"
    r"sqm|sq\.? ?(?:ft|m)|square (?:feet|met(?:er|re)s)|acres|hectares|MW|kW|MWh|GWh|tonnes|tons|barrels)\b)"
)
_FIGURE_RE = re.compile(
    rf"(?P<currency>{_CURRENCY}\s?)?(?<![\w.,/])(?P<digits>\d{{1,3}}(?:,\d{{3}})+(?:\.\d+)?|\d+(?:\.\d+)?)(?![\d/])"
    rf"(?P<scale>[\s-]?{_SCALE})?(?P<unit>[\s-]?{_UNIT})?",
    re.IGNORECASE,
)
# A number right after one of these names a place in a document or a standard, not a figure.
_REFERENCE_RE = re.compile(
    r"\b(?:notes?|items?|sections?|articles?|exhibits?|schedules?|appendix|pages?|figures?|tables?|parts?|chapters?|rules?|"
    r"levels?|tiers?|phases?|forms?|topics?|subtopics?|asc|asu|sfas|fas|ifrs|ias|ifric|no\.?|nos\.?|number)\s*$",
    re.IGNORECASE,
)
_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
_AFTER_MONTH_RE = re.compile(rf"\b{_MONTH}\s*$", re.IGNORECASE)
_BEFORE_MONTH_RE = re.compile(rf"\s*(?:st|nd|rd|th)?\s*{_MONTH}(?![a-z])", re.IGNORECASE)
_YEAR_THEN_WORD_RE = re.compile(r"(?:19|20)\d{2}[\s-](?:years?|months?|weeks?|days?|hours?)", re.IGNORECASE)  # '2017 year-end'
_SURROUNDING = 45


def _surrounding_words(text: str, start: int, end: int) -> str:
    """Whole words around a figure, as printed, so that two equal figures can be told apart."""
    left, right = max(0, start - _SURROUNDING), min(len(text), end + _SURROUNDING)
    while 0 < left < start and not text[left - 1].isspace():
        left += 1
    while end < right < len(text) and not text[right].isspace():
        right -= 1
    return text[left:right].strip()


def find_figures(page_text: str, *, page_number: int = 1, start: int = 0, end: int | None = None) -> list[SkippedFigure]:
    """List every amount, percentage, ratio and counted quantity printed between `start` and `end`.

    Dates, years, note and section numbers, and bare whole numbers with no unit are left out: they are
    usually not figures. This errs on the side of leaving out, so treat an empty list as a good sign, not as proof.
    """
    figures: list[SkippedFigure] = []
    for match in _FIGURE_RE.finditer(page_text, start, len(page_text) if end is None else end):
        digits = match["digits"]
        before = page_text[max(0, match.start() - 24) : match.start()]
        marked = any(match[name] for name in ("currency", "scale", "unit"))
        if not marked and "." not in digits and "," not in digits:
            continue
        if not match["currency"] and (
            _YEAR_THEN_WORD_RE.fullmatch(match.group())
            or _REFERENCE_RE.search(before)
            or (not marked and (_AFTER_MONTH_RE.search(before) or _BEFORE_MONTH_RE.match(page_text, match.end())))
        ):
            continue
        figures.append(
            SkippedFigure(
                page_number=page_number,
                char_start=match.start(),
                char_end=match.end(),
                text=match.group(),
                value=float(digits.replace(",", "")),
                surrounding_text=_surrounding_words(page_text, match.start(), match.end()),
            )
        )
    return figures


def _covers(fact: GroundedFact, figure: SkippedFigure, char_start: int, char_end: int) -> bool:
    if char_start >= figure.char_end or char_end <= figure.char_start:
        return False
    values = [v for v in (fact.value_numeric, fact.value_min, fact.value_max) if v is not None]
    # A quote may hold several numbers. Only the ones the fact reports count as covered.
    return not values or any(math.isclose(abs(v), figure.value, rel_tol=1e-6, abs_tol=1e-9) for v in values)


def find_skipped_figures(
    page_text: str,
    *,
    page_number: int,
    facts: Iterable[GroundedFact] = (),
    needs_review: Iterable[ReviewItem] = (),
    start: int = 0,
    end: int | None = None,
) -> list[SkippedFigure]:
    """Return the figures from `find_figures` that no fact or review item on this page reports."""
    taken = [(f, f.source.char_start, f.source.char_end) for f in facts if f.source.page_number == page_number]
    taken += [
        (item.fact, spot.char_start, spot.char_end)
        for item in needs_review
        for spot in item.possible_sources
        if spot.page_number == page_number
    ]
    return [
        figure
        for figure in find_figures(page_text, page_number=page_number, start=start, end=end)
        if not any(_covers(fact, figure, s, e) for fact, s, e in taken)
    ]
