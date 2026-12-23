"""Turn FinanceBench's full SEC statement pages into scored tables, with plain rules and no model.

The page text prints one cell per line: a label, then one number per year column. A page is used only when its year
columns are clear, and a row only when it holds exactly one number per year. Everything else is left out of the score.
"""

from __future__ import annotations

import json
import re
from collections import Counter

from ata_extract import TableInput
from benchmarks.run_financebench_public_bench import FB_CACHE, _load_financebench_cases
from benchmarks.run_tatqa_public_bench import TatqaCase
from benchmarks.scoring import parse_strict_signed_number

_YEAR_LINE_RE = re.compile(r"(?:(?:fiscal|december|september|june|march|january|february|may|july|august|october|november)\D{0,12}(?:\d{1,2},?)?\s*)?((?:19|20)\d{2})", re.IGNORECASE)
_CELL_RE = re.compile(r"\(?\s*-?\$?\s*\(?\d[\d,]*(?:\.\d+)?\s*%?\s*\)?")
_NOTHING = {"", "$", ")", "%", ")%", "€", "£"}


def _lines(text: str) -> list[str]:
    return [" ".join(line.replace("\u2212", "-").split()) for line in text.splitlines()]


def parse_statement(text: str) -> tuple[tuple[str, ...], list[tuple[str, ...]]] | None:
    """Return the year headers and the clean rows of one statement page, or None when the page is not clear."""
    lines = _lines(text)
    years: list[str] = []
    start = 0
    for i, line in enumerate(lines[:140]):
        match = _YEAR_LINE_RE.fullmatch(line)
        if match:
            years.append(match[1])
            start = i + 1
        elif years and line not in _NOTHING:
            if len(years) >= 2:
                break
            years = []
    if not 2 <= len(years) <= 5 or len(set(years)) != len(years):
        return None

    rows: list[tuple[str, ...]] = []
    label, cells = "", list[str]()

    def _close() -> None:
        if label and len(cells) == len(years):
            rows.append((label, *cells))

    for line in lines[start:]:
        if line in _NOTHING:
            continue
        if _CELL_RE.fullmatch(line) or line in {"-", "\u2014", "\u2013"}:
            cells.append(line + ")" if line.startswith("(") and ")" not in line else line)
            continue
        if cells:
            _close()
            label, cells = line, []
        else:
            label = f"{label} {line}".strip()
    _close()
    return tuple(years), rows


def load_sec_pages(limit: int = 40) -> list[TatqaCase]:
    """Unique FinanceBench evidence pages with two or more clear year columns and at least eight clean rows."""
    if not FB_CACHE.exists():
        _load_financebench_cases(limit=1)
    cases: list[TatqaCase] = []
    seen: set[tuple[str, int]] = set()
    for line in FB_CACHE.read_text(encoding="utf-8").splitlines():
        for evidence in json.loads(line).get("evidence") or []:
            name = str(evidence.get("doc_name") or evidence.get("evidence_doc_name") or json.loads(line).get("doc_name"))
            key = (name, int(evidence.get("evidence_page_num") or 0))
            text = str(evidence.get("evidence_text_full_page") or "").strip()
            parsed = parse_statement(text) if text and key not in seen else None
            if parsed is None or len(parsed[1]) < 8 or len(cases) >= limit:
                continue
            seen.add(key)
            years, rows = parsed
            number = len(cases) + 1
            table = TableInput(page_number=number, table_index=0, title=f"{key[0]} page {key[1]}", headers=("", *years), rows=tuple(rows))
            grid = "\n".join(" | ".join(r) for r in (table.headers, *table.rows))
            cases.append(TatqaCase(number, f"{key[0]}:{key[1]}", text, table, grid, ()))
    return cases


def truth(cases: list[TatqaCase]) -> dict[tuple[int, float], tuple[float, str, str]]:
    """Every number printed once on its page: (page, size) -> (signed value, year, row label)."""
    result: dict[tuple[int, float], tuple[float, str, str]] = {}
    for c in cases:
        printed = Counter(float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", c.prose_text))
        for row in c.table.rows:
            for year, cell in zip(c.table.headers[1:], row[1:], strict=True):
                value = parse_strict_signed_number(cell)
                if value is not None and printed[abs(value)] == 1:
                    result[c.case_index, abs(value)] = (value, year, row[0])
    return result
