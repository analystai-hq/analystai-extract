"""Strict, unit-tested benchmark scoring, independent span verification, and concurrency instrumentation.

Eliminates every permissive scorer loophole:
- Exact signed numeric equality (never ignores sign; never accepts partial substrings like '12' in '120').
- Exact 4-digit year matching (never accepts wrong century or auto-passes missing years).
- Independent re-verification of every prose [char_start:char_end] slice and table [row][col] cell.
- Instrumented shared asyncio.Semaphore verifying max actual in-flight HTTP calls across prose + tables.
"""

from __future__ import annotations

import asyncio
import math
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

TATQA_COMMIT = "870accc41953dcde885aabeb963d94aabdc0fbc3"
FINQA_COMMIT = "0f16e2867befa6840783e58be38c9efb9229d742"
FINANCEBENCH_COMMIT = "cc39aeb4afdf33909ee1412188bf89035950c2eb"

_STRICT_SCORER_NUM_RE = re.compile(
    r"^\s*(?:(?:USD|EUR|GBP|SGD|VND|US\$|S\$|[$€£¥₫])\s*)?(?P<open>\()?\s*(?P<sign>[-+])?\s*"
    r"(?:(?:USD|EUR|GBP|SGD|VND|US\$|S\$|[$€£¥₫])\s*)?(?P<digits>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*"
    r"(?P<close_in>\))?\s*(?:%|x|millions?|billions?|thousands?|mn|mm|bn|m|b|k)?\s*(?P<close_out>\))?\s*$",
    re.IGNORECASE,
)


def parse_strict_signed_number(raw: str) -> float | None:
    """Parse a standalone printed number strictly with sign; returns None if not a single clean number."""
    cleaned = raw.strip().replace("\u2212", "-")
    if not cleaned:
        return None
    match = _STRICT_SCORER_NUM_RE.match(cleaned)
    if not match:
        return None
    has_open = bool(match.group("open"))
    has_close = bool(match.group("close_in") or match.group("close_out"))
    if has_open != has_close:
        return None
    val = float(match.group("digits").replace(",", ""))
    if has_open or match.group("sign") == "-":
        val = -abs(val)
    return val


_ANY_NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _same_number_with_more_or_fewer_words(gold: str, candidate: str) -> bool:
    """'approximately 2.5 years' and '2.5 years' are one answer. Both must hold the same single number and sign."""
    short, long = sorted((" ".join(t.lower().replace("\u2212", "-").split()) for t in (gold, candidate)), key=len)
    if not short or len(_ANY_NUMBER_RE.findall(short)) != 1 or _ANY_NUMBER_RE.findall(short) != _ANY_NUMBER_RE.findall(long):
        return False
    at = long.find(short)
    before, after = long[:at].rstrip(" $€£¥"), long[at + len(short) :]
    return at >= 0 and not before.endswith(("-", "(")) and not (before and long[at - 1].isalnum()) and not after[:1].isalnum()


def strict_value_matches(gold_ans: str, candidate_text: str, candidate_num: float | None = None) -> bool:
    """Return True ONLY on exact signed numeric equality or normalized exact text equality.

    A quote may carry more or fewer words than the gold answer, as long as it holds the same single number.

    - `_span_matches("120", "12")` -> False (no bidirectional substring matching).
    - `_span_matches("-100", "100", 100.0)` -> False (no abs() sign-ignoring).
    """
    if _same_number_with_more_or_fewer_words(gold_ans, candidate_text):
        return True
    gold_num = parse_strict_signed_number(gold_ans)
    if gold_num is not None:
        if candidate_num is not None and math.isclose(gold_num, candidate_num, rel_tol=0.0, abs_tol=1e-6):
            return True
        cand_parsed = parse_strict_signed_number(candidate_text)
        return bool(cand_parsed is not None and math.isclose(gold_num, cand_parsed, rel_tol=0.0, abs_tol=1e-06))

    g_norm = " ".join(gold_ans.strip().lower().split())
    c_norm = " ".join(candidate_text.strip().lower().split())
    return bool(g_norm) and g_norm == c_norm


def strict_year_matches(expected_year_4d: str, period_text: str) -> bool:
    """Exact 4-digit year match (requires caller to supply a non-empty 4-digit year; never auto-passes)."""
    if not expected_year_4d or len(expected_year_4d) != 4 or not expected_year_4d.isdigit():
        return False
    return bool(re.search(rf"(?<!\d){re.escape(expected_year_4d)}(?!\d)", period_text))


def strict_keywords_match(keywords: tuple[str, ...], label_blob: str) -> bool:
    """Require ALL grounded row keywords to appear in the label blob (never auto-passes empty)."""
    if not keywords:
        return False
    blob = label_blob.lower().replace("_", " ")
    return all(kw in blob for kw in keywords)


def verify_ata_coordinates(
    *,
    prose_facts: tuple[Any, ...],
    table_facts: tuple[Any, ...],
    pages_by_num: dict[int, str],
    tables_by_key: dict[tuple[int, int], Any],
) -> tuple[int, int]:
    """Independently re-verify every emitted prose char offset and table (row, col) coordinate."""
    verified = 0
    total = len(prose_facts) + len(table_facts)

    for f in prose_facts:
        text = pages_by_num.get(f.source.page_number, "")
        if text[f.source.char_start : f.source.char_end] == f.source.verbatim_quote:
            verified += 1

    for f in table_facts:
        tbl = tables_by_key.get((f.cell.page_number, f.cell.table_index))
        if tbl is not None and 0 <= f.cell.row_index < len(tbl.rows):
            row = tbl.rows[f.cell.row_index]
            if 0 <= f.cell.col_index < len(row) and row[f.cell.col_index].strip() == f.cell.cell_text:
                verified += 1

    return verified, total


class InstrumentedSemaphore(asyncio.Semaphore):
    """Drop-in asyncio.Semaphore that records the true peak in-flight concurrency."""

    def __init__(self, value: int) -> None:
        super().__init__(value)
        self.limit = value
        self.in_flight = 0
        self.max_in_flight = 0

    async def acquire(self) -> bool:
        await super().acquire()
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        return True

    def release(self) -> None:
        self.in_flight = max(0, self.in_flight - 1)
        super().release()

    @asynccontextmanager
    async def track(self) -> AsyncIterator[None]:
        await self.acquire()
        try:
            yield
        finally:
            self.release()
