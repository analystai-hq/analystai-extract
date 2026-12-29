"""Real 10-K web pages into scored tables. Standard library only, no model.

US filings carry hidden inline XBRL tags: each tagged number names its reporting date. That gives the right year for every
printed number without reading the headers. A table is used when it prints at least two of its tagged years near the top and has
eight or more tagged numbers that appear only once in it. Amounts only: a number must fill its cell, and
rates are left out because they often sit in columns without a year. The expected sign is the printed one, brackets meaning minus.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path

_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_CONTEXT = re.compile(r'<xbrli:context[^>]*?\bid="([^"]+)".*?</xbrli:context>', re.DOTALL)
_DATE = re.compile(r"<xbrli:(?:endDate|instant)>\s*(\d{4})-(\d\d)-(\d\d)")
_WHOLE_CELL = re.compile(r"[\s$(\u2212-]*\d[\d,]*(?:\.\d+)?[\s)]*")

_RATE = re.compile(r"pure|number|percent|rate", re.IGNORECASE)


class _Tables(HTMLParser):
    """Collect innermost tables: rows of (text, colspan, [(number text, context id)]) plus the raw HTML."""

    def __init__(self, source: str) -> None:
        super().__init__(convert_charrefs=True)
        self.source, self.stack, self.done = source, [], []
        self.fact: list[str] | None = None
        self.starts = [0]
        for line in source.split("\n"):
            self.starts.append(self.starts[-1] + len(line) + 1)

    def _at(self) -> int:
        line, col = self.getpos()
        return self.starts[line - 1] + col

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = dict(attrs)
        if tag == "table":
            for outer in self.stack:
                outer["nested"] = True
            self.stack.append({"start": self._at(), "rows": [], "nested": False})
        elif not self.stack:
            return
        elif tag == "tr":
            self.stack[-1]["rows"].append([])
        elif tag in ("td", "th") and self.stack[-1]["rows"]:
            span = a.get("colspan") or "1"
            self.stack[-1]["rows"][-1].append(["", int(span) if span.isdigit() else 1, []])
        elif tag == "ix:nonfraction":
            self.fact = [a.get("contextref") or "", "", a.get("unitref") or ""]
        elif tag in ("br", "p", "div"):
            self._text(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag == "table" and self.stack:
            table = self.stack.pop()
            if not table["nested"]:
                self.done.append((self.source[table["start"] : self._at() + 8], table["rows"]))
        elif tag == "ix:nonfraction" and self.fact:
            if self.stack and self.stack[-1]["rows"] and self.stack[-1]["rows"][-1]:
                self.stack[-1]["rows"][-1][-1][2].append((self.fact[1].strip(), self.fact[0], self.fact[2]))
            self.fact = None

    def _text(self, data: str) -> None:
        if self.stack and self.stack[-1]["rows"] and self.stack[-1]["rows"][-1]:
            self.stack[-1]["rows"][-1][-1][0] += data

    def handle_data(self, data: str) -> None:
        self._text(data)
        if self.fact:
            self.fact[1] += data


def simple_grid(rows: list) -> tuple[list[str], list[list[str]]]:
    """Our plain adapter: spread wide cells, join the header rows, glue '$', ')' and '%' to their number, drop empty columns."""
    wide = []
    for row in rows:
        cells: list[str] = []
        for text, span, _ in row:
            clean = " ".join(text.split())
            is_number = bool(_NUM.search(clean)) and not _YEAR.search(clean)
            cells += [clean] + [clean if not is_number and clean not in ("", "$", ")", "%", ")%") else ""] * (span - 1)
        if any(cells):
            wide.append(cells)
    width = max((len(r) for r in wide), default=0)
    wide = [r + [""] * (width - len(r)) for r in wide]
    first = next((i for i, r in enumerate(wide) if r[0] and any(_NUM.search(c) and not _YEAR.search(c) for c in r[1:])), 0)
    heads = [" ".join(dict.fromkeys(r[j] for r in wide[:first] if r[j])) for j in range(width)]
    body = []
    for r in wide[first:]:
        out: list[str] = []
        for j, cell in enumerate(r):
            if cell in (")", "%", ")%"):
                back = next((k for k in range(j - 1, 0, -1) if _NUM.search(out[k])), None)
                if back is not None:
                    out[back] += cell
                cell = ""
            repeated = j and cell and cell == r[j - 1] and not _NUM.search(cell)
            out.append("" if cell == "$" or repeated else cell)
        body.append(out)
    keep = [j for j in range(width) if j == 0 or any(r[j] for r in body)]
    return [heads[j] for j in keep], [[r[j] for j in keep] for r in body]



def _fiscal(year: str, month: str, day: str) -> str:
    """A year that closes in the first week of January is named after the year before, as J&J does for 1 January 2023."""
    return str(int(year) - 1) if month == "01" and int(day) <= 7 else year


def load(folder: Path) -> list[dict]:
    tables = []
    for path in sorted(folder.glob("*/10k/*.html")):
        if path.stat().st_size >= 7_000_000:
            continue
        source = path.read_text(encoding="utf-8", errors="replace")
        years = {m[1]: _fiscal(*d[-1]) for m in _CONTEXT.finditer(source) if (d := _DATE.findall(m[0]))}
        parser = _Tables(source)
        parser.feed(source)
        for index, (raw, rows) in enumerate(parser.done):
            texts = [" ".join(c[0].split()) for r in rows for c in r]
            printed = Counter(n for t in texts for n in _NUM.findall(t))
            want = {}
            for row in rows:
                for text, _, facts in row:
                    for number, context, unit in facts:
                        if _NUM.fullmatch(number) and printed[number] == 1 and context in years and _WHOLE_CELL.fullmatch(text) and not _RATE.search(unit):
                            minus = bool(re.search(r"[(\-\u2212]\s*\$?\s*" + re.escape(number), text))
                            want[number] = [minus, years[context]]
            top = " ".join(texts[: max(40, len(texts) // 5)])
            named = {y for _, y in want.values()}
            if len(want) < 8 or len(named) < 2 or not named <= set(_YEAR.findall(top)):
                continue
            heads, body = simple_grid(rows)
            tables.append({"id": f"{path.parts[-3]}-{index}", "html": raw, "want": want, "headers": heads, "rows": body})
    return tables


if __name__ == "__main__":
    found = load(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(found), encoding="utf-8")
    print(len(found), "tables,", len({t["id"].rsplit("-", 1)[0] for t in found}), "companies,", sum(len(t["want"]) for t in found), "numbers")
    print("with merged cells:", sum("colspan" in t["html"] for t in found))
