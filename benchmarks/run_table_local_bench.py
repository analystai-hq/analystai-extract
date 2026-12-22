"""One invented income statement, both libraries, same local model in Ollama. Free, checks every cell.

A cell is right when its row label, year and signed value all match. `langextract` runs at its default
1,000-character chunks unless --buffer is given. This is a small check on one table, not a full benchmark.

Run (needs Ollama with the model pulled):
    PYTHONPATH=.:src uv run --with pydantic --with "langextract[openai]==1.7.2" \
        python benchmarks/run_table_local_bench.py --rows 30
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import json
import random
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import langextract as lx
from openai.resources.chat.completions import Completions

from ata_extract import (
    ExtractionDomain,
    OpenAICompatibleStructuredClient,
    TableInput,
    create_client,
    extract_tables,
    get_domain_packs,
)

YEARS = ("2025", "2024", "2023")
_BASE = (
    "Product revenue", "Service revenue", "Total revenue", "Cost of product", "Cost of service", "Gross profit",
    "Research and development", "Sales and marketing", "General and administrative", "Restructuring", "Operating loss",
    "Interest income", "Interest expense", "Other income", "Loss before tax", "Income tax benefit", "Net loss",
    "Foreign currency translation", "Unrealized loss on securities", "Comprehensive loss",
)  # fmt: skip
_NEGATIVE = {
    "Operating loss", "Interest expense", "Loss before tax", "Net loss", "Foreign currency translation",
    "Unrealized loss on securities", "Comprehensive loss",
}  # fmt: skip
LABELS = (*_BASE, *(f"{name}, discontinued" for name in _BASE))


def _table(rows: int) -> tuple[tuple[tuple[str, ...], ...], dict[tuple[str, str], tuple[str, float]]]:
    rng = random.Random(7)  # noqa: S311 - test data
    truth: dict[tuple[str, str], tuple[str, float]] = {}
    body: list[tuple[str, ...]] = []
    for label in LABELS[:rows]:
        cells: list[str] = []
        for year in YEARS:
            value = round(rng.uniform(11, 1999), 1)
            negative = label.removesuffix(", discontinued") in _NEGATIVE
            text = f"({value:,.1f})" if negative else f"{value:,.1f}"
            truth[label, year] = (text, -value if negative else value)
            cells.append(text)
        body.append((label, *cells))
    return tuple(body), truth


def _run_ours(model: str, body: tuple[tuple[str, ...], ...], truth: dict[tuple[str, str], tuple[str, float]]) -> dict[str, Any]:
    client = create_client("ollama", model, disable_reasoning=True, timeout_seconds=300)
    assert isinstance(client, OpenAICompatibleStructuredClient)
    table = TableInput(
        page_number=1,
        title="Consolidated Statements of Operations",
        unit_banner="USD in millions",
        headers=("Line item", *YEARS),
        rows=body,
    )
    start = time.perf_counter()
    run = asyncio.run(extract_tables([table], client=client, packs=get_domain_packs([ExtractionDomain.FINANCE])))
    got = {(f.cell.row_label, f.cell.column_header): f.value_numeric for f in run.facts}
    return {
        "right": sum(got.get(key) == value for key, (_, value) in truth.items()),
        "cells": len(truth),
        "input_tokens": client.input_tokens_total,
        "output_tokens": client.output_tokens_total,
        "seconds": round(time.perf_counter() - start, 1),
    }


def _run_langextract(
    model: str, body: tuple[tuple[str, ...], ...], truth: dict[tuple[str, str], tuple[str, float]], buffer: int
) -> dict[str, Any]:
    usage = [0, 0]
    original = Completions.create

    def _counted(self: Any, **kwargs: Any) -> Any:
        reply = original(self, **kwargs, extra_body={"reasoning_effort": "none"})
        usage[0] += reply.usage.prompt_tokens
        usage[1] += reply.usage.completion_tokens
        return reply

    def _extraction(value: str, metric: str, period: str) -> Any:
        return lx.data.Extraction("financial_metric", value, attributes={"metric": metric, "period": period})

    example = lx.data.ExampleData(
        text="Years Ended September 30 | 2019 | 2018\nFixed Price | 1,452.4 | 1,146.2\nOther loss | (14.2) | (3.1)",
        extractions=[
            _extraction("1,452.4", "Fixed Price", "2019"),
            _extraction("1,146.2", "Fixed Price", "2018"),
            _extraction("(14.2)", "Other loss", "2019"),
            _extraction("(3.1)", "Other loss", "2018"),
        ],
    )
    config = lx.factory.ModelConfig(
        model_id=model,
        provider="OpenAILanguageModel",
        provider_kwargs={"api_key": "ollama", "base_url": "http://localhost:11434/v1", "max_output_tokens": 8192},
    )
    header = f"Consolidated Statements of Operations, USD in millions\nLine item | {' | '.join(YEARS)}\n"
    start = time.perf_counter()
    with patch.object(Completions, "create", _counted):
        result = lx.extract(
            text_or_documents=header + "\n".join(" | ".join(row) for row in body),
            prompt_description=(
                "Extract every financial figure verbatim. Copy extraction_text character-for-character, including "
                "parentheses, and set attributes: metric (exact line item) and period (exact column year)."
            ),
            examples=[example],
            model=lx.factory.create_model(config),
            fence_output=True,
            use_schema_constraints=False,
            max_char_buffer=buffer,
            show_progress=False,
        )
    found = result.extractions or []
    got = {(str((e.attributes or {}).get("metric")), str((e.attributes or {}).get("period"))): e.extraction_text for e in found}
    texts = {e.extraction_text for e in found}
    return {
        "right": sum(got.get(key) == text for key, (text, _) in truth.items()),
        "cells": len(truth),
        "numbers_found_ignoring_label_and_year": sum(text in texts for text, _ in truth.values()),
        "years_returned": dict(collections.Counter(str((e.attributes or {}).get("period")) for e in found)),
        "input_tokens": usage[0],
        "output_tokens": usage[1],
        "seconds": round(time.perf_counter() - start, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", type=int, default=30, choices=range(1, len(LABELS) + 1), metavar=f"1-{len(LABELS)}")
    parser.add_argument("--model", default="qwen3:14b")
    parser.add_argument("--buffer", type=int, default=1_000)
    args = parser.parse_args()
    body, truth = _table(args.rows)
    report = {"model": args.model, "rows": args.rows, "langextract_max_char_buffer": args.buffer}
    report["analystai-extract"] = _run_ours(args.model, body, truth)
    print(json.dumps(report), flush=True)
    report["langextract"] = _run_langextract(args.model, body, truth, args.buffer)
    print(json.dumps(report["langextract"]), flush=True)
    out = Path(__file__).resolve().parent / "results" / f"table_local_{args.rows}_rows.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
