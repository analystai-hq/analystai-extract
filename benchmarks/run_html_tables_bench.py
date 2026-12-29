"""Score `read_html_tables` on real filing tables: python benchmarks/run_html_tables_bench.py TABLES_JSON NODE_FOLDER

TABLES_JSON comes from `filing_tables.py`. Each company's tables go in as one page. Passed and doubtful tables are scored apart.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ata_extract import TableInput, read_html_tables
from benchmarks.score_filing_tables import RANKS, YEAR, ranks


def items(table: TableInput) -> list[list[str]]:
    out, section = [], ""
    for row in table.rows:
        filled = [c for c in row if c]
        if len(filled) == 1:
            section = filled[0]
        for head, cell in zip(table.headers, row, strict=True):
            out.append([cell, head if YEAR.search(head) else f"{section} {row[0]}", row[0]])
    return out


def main() -> None:
    pages: dict[str, list[dict]] = defaultdict(list)
    for t in json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")):
        pages[t["id"].rsplit("-", 1)[0]].append(t)
    start = time.perf_counter()
    with ThreadPoolExecutor(4) as pool:
        runs = list(pool.map(lambda p: read_html_tables("".join(t["html"] for t in p), node_folder=sys.argv[2]), pages.values()))
    seconds = time.perf_counter() - start
    tally: dict[str, Counter[str]] = {"passed": Counter(), "doubtful": Counter()}
    reasons: Counter[str] = Counter()
    slipped, layout = [], 0
    for tables, run in zip(pages.values(), runs, strict=True):
        assert len(run.tables) + len(run.doubtful) + len(run.layout_table_indexes) == len(tables)
        layout += len(run.layout_table_indexes)
        found = [(t.table_index, t, None) for t in run.tables] + [(d.table_index, d.table, d) for d in run.doubtful]
        for index, table, doubt in found:
            result = ranks(tables[index], items(table) if table else [])
            wrong = [n for n, r in result.items() if r < 4]
            box = tally["doubtful" if doubt else "passed"]
            box.update(tables=1, numbers=len(result), right=len(result) - len(wrong), wrong_year=sum(RANKS[r] == "wrong_year" for r in result.values()), tables_with_a_miss=bool(wrong))
            if doubt:
                reasons.update(doubt.reasons)
                if "-v" in sys.argv:
                    print("DOUBT", tables[index]["id"], len(wrong), "of", len(result), doubt.reasons, doubt.detail[:150])
            elif wrong:
                slipped.append(f"{tables[index]['id']}: {Counter(RANKS[result[n]] for n in wrong)}")
    print(json.dumps({"passed": tally["passed"], "doubtful": tally["doubtful"], "reasons": reasons, "layout": layout, "seconds": round(seconds, 1)}))
    print("misses among the passed:", *slipped, sep="\n  ")


if __name__ == "__main__":
    main()
