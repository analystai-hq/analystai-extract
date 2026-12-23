"""Income statements, balance sheets and cash flows from real company filings, both libraries, every number scored.

Pages come from FinanceBench at a pinned commit; `sec_pages.py` works out the right answers with plain rules.

- `raw`: both libraries read the same page text, where the PDF put one table cell on each line.
- `grid`: both get the same table with its columns intact. Ours takes it as a TableInput, `langextract` as text with | between cells.

Instructions, model and 5 workers are the same as in `run_equal_prompt_bench.py`. On raw pages ours runs at its default
1,200-character chunks: at 2,500 the answers for these dense pages pass the 8,192-token output limit and the calls fail.
`langextract` runs at both sizes, and once more with the whole page in one call and a 32,000-token output limit, so that no
part of a page loses its year headers.
A number counts as right when its size, sign and year are right. The year must be in the period field that came back.
Whether the row label is right is not scored.
`ours` runs with `rebuild_tables=False`. `ours+rebuilt-tables` is the library default: it finds tables with its own code, not with `sec_pages.py`, but both rely on clear year columns.

Run:
    PYTHONPATH=.:src uv run --with pydantic --with "langextract[openai]==1.7.2" python benchmarks/run_sec_pages_bench.py --input raw
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

from benchmarks.run_equal_prompt_bench import (
    INPUT_PRICE,
    OUTPUT_PRICE,
    Item,
    _run_langextract,
    _run_ours,
)
from benchmarks.sec_pages import load_sec_pages, truth

_SIGNED_RE = re.compile(r"(?P<minus>[(\-\u2212]\s*\$?\s*)?(?P<digits>\d[\d,]*(?:\.\d+)?)")
_YEAR_RE = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")


def _signed_values(item: Item) -> list[float]:
    if item.number is not None:
        return [item.number]
    return [
        (-1 if m["minus"] else 1) * float(m["digits"].replace(",", "").rstrip(".")) for m in _SIGNED_RE.finditer(item.text)
    ]


def score(right: dict[tuple[int, float], tuple[float, str, str]], items: list[Item]) -> dict[str, int]:
    """Give each printed number the best answer returned for it."""
    ranks = ("not_returned", "sign_lost", "wrong_year", "no_year", "right")
    best = dict.fromkeys(right, 0)
    for item in items:
        if item.review:
            continue
        years = set(_YEAR_RE.findall(item.period))
        for value in _signed_values(item):
            key = (item.case, abs(value))
            if key not in right:
                continue
            want, year, _ = right[key]
            rank = 1 if value != want else 4 if year in years else 2 if years else 3
            best[key] = max(best[key], rank)
    tally = Counter(ranks[r] for r in best.values())
    return {name: tally[name] for name in reversed(ranks)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", choices=("raw", "grid"), required=True)
    parser.add_argument("--every", type=int, default=2, help="use every Nth page")
    parser.add_argument("--start", type=int, default=0, help="first page to use")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--only", nargs="+", choices=("ours", "ours+second-look", "ours+rebuilt-tables", "langextract", "langextract-1200", "langextract-whole-page"))
    parser.add_argument("--model", default="openai/gpt-6-luna")
    parser.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    parser.add_argument("--our-chunk-chars", type=int, default=1_200)
    parser.add_argument("--no-reasoning", action="store_true")
    parser.add_argument("--reasoning-effort", help="how much the model thinks first, e.g. low; sent for both libraries")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    key = os.environ["OPENROUTER_API_KEY"]

    cases = load_sec_pages(500)[args.start :: args.every][: args.limit]
    right = truth(cases)
    if args.input == "raw":
        cases = [replace(c, plain_combined=c.prose_text) for c in cases]
    else:
        cases = [replace(c, prose_text="") for c in cases]
    engines: dict[str, Any] = {"ours": (_run_ours, {}), "langextract": (_run_langextract, {})}
    engines["langextract-whole-page"] = (_run_langextract, {"chunk_chars": 20_000, "max_output": 32_000})
    if args.input == "raw":
        engines["ours+second-look"] = (_run_ours, {"second_look": True})
        engines["ours+rebuilt-tables"] = (_run_ours, {"rebuild": True})
        engines["langextract-1200"] = (_run_langextract, {"chunk_chars": 1_200})
    runs = []
    for repeat in range(1, args.repeats + 1):
        for name, (run, extra) in list(engines.items())[:: 1 if repeat % 2 else -1]:
            if args.only and name not in args.only:
                continue
            # langextract keeps its table example in both cases; ours reads a raw page as plain text
            args.mode = "text" if args.input == "raw" and name.startswith("ours") else "mixed"
            items, usage, failures, elapsed = run(cases, args, key, **extra)
            row = {
                "engine": name,
                "repeat": repeat,
                "seconds": round(elapsed, 1),
                "calls": usage.calls,
                "input_tokens": usage.input,
                "output_tokens": usage.output,
                "cost_usd_at_luna_prices": round((usage.input * INPUT_PRICE + usage.output * OUTPUT_PRICE) / 1e6, 5),
                "failures": failures,
                "numbers_scored": len(right),
                **score(right, items),
                "figures_returned": sum(not i.review for i in items),
                "needs_review": sum(i.review for i in items),
            }
            runs.append(row)
            print(json.dumps(row), flush=True)
            report = {"input": args.input, "reasoning_effort": args.reasoning_effort or "model default", "model": args.model, "pages": [c.uid for c in cases], "runs": runs}
            args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
            if failures > max(3, len(cases) // 5):
                raise SystemExit(f"Stopping: {failures} failures in one run.")


if __name__ == "__main__":
    main()
