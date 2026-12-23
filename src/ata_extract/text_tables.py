"""Rebuild financial tables from plain page text, so code can copy the numbers instead of a model writing them out.

PDF text loses the columns of a table. Two layouts are common and both are handled here:

- one line per row:  `Net income  $ 5,363  $ 4,869  $ 5,058`
- one line per cell: `Net income`, then `5,363`, then `4,869`, then `5,058`

Only tables with clear, different years as column headers are rebuilt, and only rows with exactly one number per
column. Blank cells leave no trace in the text, so a row with fewer numbers cannot be placed and is left alone. When
the numbers do not fit the headers, for example because of a notes or change column, the whole table is left alone.
Everything left alone is read by the model as before.
"""

from __future__ import annotations

import re
from itertools import pairwise
from typing import NamedTuple

from .chunking import TextChunk
from .coverage import find_figures
from .tables import TableInput

_MONTH = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?"
_PERIOD_WORDS = (
    rf"(?:as of|as at|at|for the|for|the|fiscal|full|years?|quarters?|months?|weeks?|periods?|ended|ending|end|three|six|nine|twelve|"
    rf"first|second|third|fourth|q[1-4]|fy|{_MONTH}(?:\s*\d{{1,2}}(?!\d))?|,|\s)*"
)
_PERIOD_RE = re.compile(rf"{_PERIOD_WORDS}(?P<year>(?:19|20)\d{{2}})(?!\d)(?:\s?\(\w\)|\s?\*)?", re.IGNORECASE)
_PERIOD_WORDS_RE = re.compile(_PERIOD_WORDS, re.IGNORECASE)
_MONEY = r"(?:US\$|[$€£¥])"
_NUMBER_CELL = rf"(?:{_MONEY}\s*)?\(?\s*(?:{_MONEY}\s*)?[-\u2212]?(?:\d{{1,3}}(?:,\d{{3}})+|\d+)(?:\.\d+)?\s*%?\s*\)?(?:\s?%)?"
_DASH_CELL = rf"(?:{_MONEY}\s*)?[-\u2013\u2014](?=\s|$)"
_CELL_RE = re.compile(rf"(?:{_NUMBER_CELL}|{_DASH_CELL})")
# One cell on its own line. The next column's currency sign may follow it, and its closing bracket may be a line lower.
_CELL_LINE_RE = re.compile(rf"(?P<cell>{_NUMBER_CELL}|{_DASH_CELL}|\(\s*[\d,.]+)\s*{_MONEY}?")
_TAIL_RE = re.compile(rf"(?<!\S)(?:(?:{_NUMBER_CELL}|{_DASH_CELL})(?:\s+|$))+$")
_GLUE = frozenset({"", "$", "€", "£", "¥", "US$", ")", "%", ")%", "% )", "(", "|"})
_PART_OF_LABEL_RE = re.compile(r"(?P<footnote>\(\d{1,2}\))|(?P<year>(?:19|20)\d{2})|(?P<day>\d{1,2}),?")
_ENDS_WITH_MONTH_RE = re.compile(rf"\b{_MONTH}$", re.IGNORECASE)
_MIN_ROWS = 4
_MAX_LABEL = 300
_MAX_LINES_WITHOUT_NUMBERS = 8


class TextTable(NamedTuple):
    """A rebuilt table, where each cell sits on the page, and the stretches of text its rows cover."""

    table: TableInput
    cells: dict[tuple[int, int], tuple[int, int]]  # (row, column) -> characters on the page
    row_spans: tuple[tuple[int, int], ...]


class _Line(NamedTuple):
    start: int
    text: str


class _Row(NamedTuple):
    heading: str
    label: str
    start: int
    cells: list[tuple[int, int]]


def _lines(page_text: str) -> list[_Line]:
    lines = []
    for match in re.finditer(r"[^\n]+", page_text):
        text = match.group()
        stripped = text.strip()
        if stripped:
            lines.append(_Line(match.start() + text.index(stripped[0]), stripped))
    return lines


def _header(lines: list[_Line], at: int) -> tuple[list[str], int, bool] | None:
    """Years of a header starting at line `at`, the first line after it, and whether each cell has its own line."""
    found = list(_PERIOD_RE.finditer(lines[at].text))
    if len(found) >= 2:
        text = lines[at].text
        between = [text[a.end() : b.start()] for a, b in pairwise(found)]
        if any(_strip_glue(gap) for gap in between) or _strip_glue(text[found[-1].end() :]) or found[0].start() > 80:
            return None
        return [m["year"] for m in found], at + 1, False
    years: list[str] = []
    i = at
    while i < len(lines):
        match = _PERIOD_RE.fullmatch(lines[i].text)
        if match:
            years.append(match["year"])
        elif lines[i].text not in _GLUE and not (years and _PERIOD_WORDS_RE.fullmatch(lines[i].text)):
            break
        i += 1
    return (years, i, True) if len(years) >= 2 else None


def _strip_glue(text: str) -> str:
    return re.sub(r"[\s$€£¥|,]", "", text)


def _names(parts: list[_Line]) -> tuple[str, str]:
    """The section heading above a row, if any, and the row's own name. Wrapped lines are joined."""
    words = [p.text for p in parts if p.text not in _GLUE]
    if not words:
        return "", ""
    label = words.pop()
    while words:
        previous = words[-1]
        joined = label[:1].islower() or label[:1] == "(" or previous.endswith((",", "-", " and", " of", " to", " in", " from", " for"))
        if previous.endswith(":") or not joined:
            break
        label = f"{words.pop()} {label}"
    return " ".join(words[-1].split()) if words else "", " ".join(label.split())


def _belongs_to_label(name: str, first: str) -> bool:
    """True for the 1 in 'January 1', the (2) in 'Tax fees (2)' and the 2025 in 'Notes due 2025'."""
    match = _PART_OF_LABEL_RE.fullmatch(first)
    return bool(name and match and (not match["day"] or _ENDS_WITH_MONTH_RE.search(name)))


def _rows_by_line(lines: list[_Line], at: int, width: int) -> tuple[list[_Row], int]:
    """Rows printed on one line each: a label, then its numbers."""
    rows: list[_Row] = []
    waiting: list[_Line] = []
    i, last = at, at
    while i < len(lines) and len(waiting) <= _MAX_LINES_WITHOUT_NUMBERS:
        again = _header(lines, i)
        if again and len(set(again[0])) == len(again[0]):
            break
        line = lines[i]
        tail = _TAIL_RE.search(line.text)
        cells = [(line.start + m.end() - len(m.group().lstrip()), line.start + m.start() + len(m.group().rstrip())) for m in _CELL_RE.finditer(line.text, tail.start())] if tail else []
        name = line.text[: tail.start()].strip(" .$") if tail else line.text
        if len(cells) == width + 1:
            first = line.text[cells[0][0] - line.start : cells[0][1] - line.start].strip()
            if _belongs_to_label(name, first):
                name, cells = f"{name} {first}", cells[1:]
        if cells:
            parts = [*waiting, _Line(line.start, name)] if name else []
            rows.append(_Row(*_names(parts), line.start, cells))
            waiting = []
            last = i + 1
        else:
            waiting.append(line)
        i += 1
    return rows, last


def _rows_by_cell(lines: list[_Line], at: int) -> tuple[list[_Row], int]:
    """Rows printed with every cell on its own line."""
    rows: list[_Row] = []
    label: list[_Line] = []
    cells: list[tuple[int, int]] = []
    i, last = at, at

    def _close() -> None:
        if cells:
            rows.append(_Row(*_names(label), label[0].start if label else cells[0][0], cells))

    while i < len(lines):
        line = lines[i]
        number = _CELL_LINE_RE.fullmatch(line.text)
        if number:
            end = line.start + len(number["cell"].rstrip())
            if "(" in number["cell"] and ")" not in number["cell"] and i + 1 < len(lines) and lines[i + 1].text.startswith(")"):
                end = lines[i + 1].start + 1
            cells = [*cells, (line.start, end)]
            last = i + 1
        elif line.text in _GLUE:
            pass
        else:
            if _header(lines, i):
                break
            if cells:
                _close()
                label, cells = [], []
            label = [*label, line]
            if len(label) > _MAX_LINES_WITHOUT_NUMBERS or sum(len(p.text) for p in label) > _MAX_LABEL:
                break
        i += 1
    _close()
    return rows, last


def find_text_tables(page_text: str, *, page_number: int = 1, source_label: str | None = None) -> list[TextTable]:
    """Rebuild the tables on a page that can be read with certainty. Returns [] when there are none."""
    lines = _lines(page_text)
    tables: list[TextTable] = []
    i = 0
    while i < len(lines):
        header = _header(lines, i)
        if header is None:
            i += 1
            continue
        years, after, one_cell_per_line = header
        if one_cell_per_line and i and re.search(r"\d[.,]\d|^\W*[$€£¥(]", lines[i - 1].text) and _CELL_RE.fullmatch(lines[i - 1].text):
            i += 1  # A year right after an amount is a row name, as in a table of payments due by year
            continue
        width = len(years)
        rows, end = _rows_by_cell(lines, after) if one_cell_per_line else _rows_by_line(lines, after, width)
        good = [r for r in rows if len(r.cells) == width and re.search(r"[A-Za-z]", r.label)]
        too_wide = sum(len(r.cells) > width for r in rows[:-1])  # the last row may run into a total with no label
        clear = len(set(years)) == width and len(good) >= _MIN_ROWS and too_wide <= len(rows) * 0.1 and len(good) >= len(rows) * 0.6
        if clear:
            before = page_text[max(0, lines[i].start - 300) : lines[i].start]
            grid: list[tuple[str, ...]] = []
            cells: dict[tuple[int, int], tuple[int, int]] = {}
            for row in rows:
                if row.heading:
                    grid.append((row.heading, *[""] * width))
                if row in good:
                    cells |= {(len(grid), c + 1): span for c, span in enumerate(row.cells)}
                    grid.append((row.label, *(" ".join(page_text[s:e].split()) for s, e in row.cells)))
            table = TableInput(
                page_number=page_number,
                table_index=len(tables),
                title=" ".join(before.split()),
                headers=("", *years),
                rows=tuple(grid),
                source_label=source_label,
            )
            spans = tuple((r.cells[0][0] if find_figures(r.label) else r.start, r.cells[-1][1]) for r in good)
            tables.append(TextTable(table, cells, spans))
        i = max(end, after) if clear else after
    return tables


_LONE_NUMBER_LINE_RE = re.compile(r"\A\s*\d{1,4}\s*\n|\n\s*\d{1,4}\s*\Z")
_ROWS_REMOVED = "\n[table rows already read]\n"


def _worth_reading(text: str) -> bool:
    """False for leftovers with nothing to extract: headings, a table title, its dates and a page number."""
    if len(" ".join(text.replace(_ROWS_REMOVED, " ").split())) >= 400:
        return True
    rest = _LONE_NUMBER_LINE_RE.sub("\n", text)
    rest = _PERIOD_RE.sub(" ", rest)
    rest = re.sub(rf"\b{_MONTH}\s*\d{{1,2}}\b|\(\d{{1,2}}\)", " ", rest, flags=re.IGNORECASE)
    return bool(re.search(r"\d", rest))


def leftover_chunks(page_text: str, tables: list[TextTable], *, page_number: int, max_char_buffer: int, page_head_chars: int) -> list[TextChunk]:
    """The text around rebuilt rows, as passages for the model. Offsets still point at the full page."""
    rows = sorted(span for t in tables for span in t.row_spans)
    gaps: list[tuple[int, int]] = []
    cursor = 0
    for start, end in [*rows, (len(page_text), len(page_text))]:
        while cursor < start:
            stop = min(start, cursor + max_char_buffer)
            if stop < start:  # break long text at a line end, or at a space
                cut = max(page_text.rfind("\n", cursor + 1, stop), page_text.rfind(" ", cursor + 1, stop))
                stop = cut + 1 if cut > cursor else stop
            if page_text[cursor:stop].strip(" \n\t$€£%)\u00a0"):
                gaps.append((cursor, stop))
            cursor = stop
        cursor = max(cursor, end)

    groups: list[list[tuple[int, int]]] = []
    for gap in gaps:
        size = sum(e - s for s, e in groups[-1]) if groups else 0
        if groups and size + gap[1] - gap[0] <= max_char_buffer:
            groups[-1].append(gap)
        else:
            groups.append([gap])

    columns = "; ".join(" | ".join(t.table.headers[1:]) for t in tables)
    chunks: list[TextChunk] = []
    for group in groups:
        text = page_text[group[0][0] : group[0][1]]
        for (_, before), (start, end) in pairwise(group):
            text += ("" if start == before else _ROWS_REMOVED) + page_text[start:end]
        if not _worth_reading(text):
            continue
        head = page_text[:page_head_chars].strip() if group[0][0] > 0 else ""
        chunks.append(
            TextChunk(
                page_number=page_number,
                chunk_index=len(chunks),
                char_start=group[0][0],
                char_end=group[-1][1],
                text=text,
                page_head_context=f"{head}\nTable columns, left to right: {columns}".strip(),
            )
        )
    return chunks
