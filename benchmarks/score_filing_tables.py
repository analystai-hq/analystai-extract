"""Score filing tables: is each printed number returned with its sign and its year?

Input: tables.json from filing_tables.py and, per engine, {table id: [[number text, year text, label text], ...]}.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
RANKS = ("not_returned", "sign_lost", "wrong_year", "no_year", "right")


def from_tablextract(result: dict) -> list[list[str]]:
    items = []
    for table in result["tables"]:
        stub = set(table.get("stub") or [])
        for record in table.get("records") or []:
            path = " ".join(map(str, record.get("path") or []))
            label = " ".join(str(v) for k, v in record["cells"].items() if k in stub)
            for key, value in record["cells"].items():
                if key not in stub:
                    items.append([str(value), key if YEAR.search(key) else f"{path} {label}", f"{path} {label}"])
    return items


def from_grid(table: dict) -> list[list[str]]:
    items, section = [], ""
    for row in table["rows"]:
        if row and row[0] and not any(row[1:]):
            section = row[0]
        for head, cell in list(zip(table["headers"], row, strict=True))[1:]:
            if cell:
                items.append([cell, head if YEAR.search(head) else f"{section} {row[0]}", row[0]])
    return items


def ranks(table: dict, items: list[list[str]]) -> dict[str, int]:
    best = dict.fromkeys(table["want"], 0)
    for text, period, _ in items:
        found = NUM.findall(text)
        if len(found) != 1 or found[0] not in best:
            continue
        minus, year = table["want"][found[0]]
        got_minus = bool(re.search(r"[(\-\u2212]\s*\$?\s*" + re.escape(found[0]), text))
        years = set(YEAR.findall(period))
        rank = 1 if got_minus != minus else 4 if year in years and len(years) == 1 else 2 if years else 3
        best[found[0]] = max(best[found[0]], rank)
    return best


def summary(tables: list[dict], items: dict[str, list[list[str]]]) -> dict:
    tally, perfect, empty = Counter(), 0, 0
    for t in tables:
        r = ranks(t, items.get(t["id"], []))
        tally.update(r.values())
        perfect += all(v == 4 for v in r.values())
        empty += not any(r.values())
    total = sum(tally.values())
    return {"tables": len(tables), "numbers": total, **{RANKS[k]: tally[k] for k in (4, 3, 2, 1, 0)}, "right_pct": round(100 * tally[4] / total, 1), "perfect_tables": perfect, "empty_tables": empty}


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    tables = json.loads((folder / "tables.json").read_text(encoding="utf-8"))
    out = json.loads((folder / "out2.json").read_text(encoding="utf-8"))
    got = {"tablextract": {k: from_tablextract(v) for k, v in out.items()}, "simple adapter": {t["id"]: from_grid(t) for t in tables}}
    for name, items in got.items():
        print(name, json.dumps(summary(tables, items)))
    if len(sys.argv) > 2:
        for t in tables:
            r = ranks(t, got["tablextract"][t["id"]])
            bad = [RANKS[v] for v in r.values() if v < 4]
            if bad:
                print(len(bad), "of", len(r), t["id"], Counter(bad).most_common(2))
