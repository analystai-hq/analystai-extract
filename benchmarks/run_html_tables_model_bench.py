"""The full path on 40 real filing tables: `read_html_tables`, then `extract_tables` with Claude Haiku 5.5 from Anthropic.

`read` needs Node and Tablextract, `extract` needs ANTHROPIC_API_KEY, so the two can run on different machines.

    python benchmarks/run_html_tables_model_bench.py read TABLES_JSON NODE_FOLDER READ_JSON
    python benchmarks/run_html_tables_model_bench.py extract TABLES_JSON READ_JSON OUT_JSON
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any
from unittest.mock import patch

from ata_extract import (
    AnthropicStructuredClient,
    ExtractionDomain,
    TableInput,
    clients,
    extract_tables,
    get_domain_packs,
    read_html_tables,
)
from benchmarks.score_filing_tables import RANKS, YEAR, ranks, summary

MODEL = "claude-haiku-5-5"
# USD per million tokens: input, output, cache write, cache read.
PRICES = {"input_tokens": 0.10, "output_tokens": 0.50, "cache_creation_input_tokens": 0.125, "cache_read_input_tokens": 0.01}


def sample(path: str) -> list[dict]:
    return random.Random(29).sample(json.loads(Path(path).read_text(encoding="utf-8")), 40)


def read(tables_json: str, node_folder: str, read_json: str) -> None:
    passed, doubtful = [], {}
    for page, table in enumerate(sample(tables_json), 1):
        run = read_html_tables(table["html"], page_number=page, node_folder=node_folder)
        passed += [t.model_dump() for t in run.tables]
        for doubt in run.doubtful:
            doubtful[table["id"]] = doubt.reasons
    Path(read_json).write_text(json.dumps({"passed": passed, "doubtful": doubtful}), encoding="utf-8")
    print(json.dumps({"passed": len(passed), "doubtful": doubtful}))


def extract(tables_json: str, read_json: str, out_json: str) -> None:
    wanted = sample(tables_json)
    grids = [TableInput(**t) for t in json.loads(Path(read_json).read_text(encoding="utf-8"))["passed"]]
    usage: Counter[str] = Counter()
    original = clients._post_json_sync

    def counted(*args: Any, **kwargs: Any) -> dict[str, Any]:
        reply = original(*args, **kwargs)
        usage.update({k: (reply.get("usage") or {}).get(k) or 0 for k in PRICES}, calls=1)
        return reply

    client = AnthropicStructuredClient(api_key=os.environ["ANTHROPIC_API_KEY"], model_id=MODEL)
    start = time.perf_counter()
    with patch("ata_extract.clients._post_json_sync", counted):
        run = asyncio.run(extract_tables(grids, client=client, packs=get_domain_packs([ExtractionDomain.FINANCE]), max_concurrency=10))
    seconds = time.perf_counter() - start
    got: dict[str, list[list[str]]] = {}
    for fact in run.facts:
        period = fact.period or fact.cell.column_header
        label = f"{fact.metric_or_field} {fact.cell.row_label}"
        got.setdefault(wanted[fact.cell.page_number - 1]["id"], []).append([fact.cell.cell_text, period if YEAR.search(period) else label, label])
    row = {
        "model": MODEL, **summary(wanted, got), "facts": len(run.facts), "rejected_cells": len(run.rejected_cells),
        "failures": len(run.failures), "retries": run.retries_used, "seconds": round(seconds, 1), "calls": usage["calls"],
        "cost_usd": round(sum(usage[k] * price for k, price in PRICES.items()) / 1e6, 4),
    }
    misses = {
        t["id"]: {n: RANKS[r] for n, r in ranks(t, got.get(t["id"], [])).items() if r < 4} for t in wanted
    }
    detail = {
        "row": row, "misses": {k: v for k, v in misses.items() if v}, "items": got, "failures": [f.model_dump() for f in run.failures],
        "rejected": [{"table": wanted[c.page_number - 1]["id"], **c.model_dump()} for c in run.rejected_cells],
    }
    Path(out_json).write_text(json.dumps(detail, default=str), encoding="utf-8")
    print(json.dumps(row))


if __name__ == "__main__":
    {"read": read, "extract": extract}[sys.argv[1]](*sys.argv[2:])
