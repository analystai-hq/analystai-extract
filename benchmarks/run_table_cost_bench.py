"""How model cost grows with table size: `analystai-extract` vs `google/langextract`. Free, no API key.

Both libraries run their real code on the same invented income statement. The network call is replaced by a
stand-in model that always gives a complete, correct answer in the format each library asks for. Every prompt and
answer is counted with the same tokenizer, so the only thing compared is how much text each design sends and
asks the model to write. It does NOT measure accuracy, speed, retries or hidden reasoning tokens.

Choices that favor `langextract`: its answers carry only two attributes (metric and period), and the stand-in
answers correctly even for a chunk that does not contain the column headers.

Run:
    PYTHONPATH=.:src uv run --with pydantic --with tiktoken --with "langextract[openai]==1.7.2" \
        python benchmarks/run_table_cost_bench.py
"""

from __future__ import annotations

import asyncio
import importlib.metadata
import json
import os.path
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import langextract as lx
import tiktoken

import ata_extract
from ata_extract import (
    ExtractionDomain,
    TableInput,
    create_client,
    extract_tables,
    get_domain_packs,
)

ROW_COUNTS = (5, 10, 20, 50, 100, 200, 500)
YEARS = ("2025", "2024", "2023")
LANGEXTRACT_BUFFERS = (1_000, 2_500)  # 1,000 is its default; 2,500 is what the 50-excerpt benchmark uses.
# USD per million tokens for openai/gpt-6-luna, the same prices as run_tatqa_50_tuple_bench.py.
INPUT_PRICE, OUTPUT_PRICE = 0.10, 0.50
_NUMBER_RE = re.compile(r"\(?\d{1,3}(?:,\d{3})*\.\d\)?")
_ENCODING = tiktoken.get_encoding("o200k_base")

_PROMPT = (
    "Extract every financial figure verbatim. Copy extraction_text character-for-character, including parentheses, "
    "and set attributes: metric (exact line item) and period (exact column year)."
)
_EXAMPLE_ROWS = (("1,452.4", "Fixed Price", "2019"), ("1,146.2", "Fixed Price", "2018"), ("(14.2)", "Other loss", "2019"))


def _tokens(text: str) -> int:
    return len(_ENCODING.encode(text))


def _table(rows: int) -> tuple[TableInput, dict[str, tuple[str, str]]]:
    """Build a table of unique values, every fifth row negative, plus a lookup from cell text to (row label, year)."""
    lookup: dict[str, tuple[str, str]] = {}
    body: list[tuple[str, ...]] = []
    for i in range(rows):
        label = f"Operating line item {i + 1}"
        cells: list[str] = []
        for j, year in enumerate(YEARS):
            text = f"{1_000 + i * len(YEARS) + j:,}.{(i + j) % 10}"
            text = f"({text})" if i % 5 == 4 else text
            lookup[text] = (label, year)
            cells.append(text)
        body.append((label, *cells))
    table = TableInput(
        page_number=1,
        title="Consolidated Statements of Operations",
        unit_banner="USD in millions",
        headers=("Line item", *YEARS),
        rows=tuple(body),
    )
    return table, lookup


def _summary(calls: list[tuple[str, str]], cells: int, found: int) -> dict[str, Any]:
    prompts = [p for p, _ in calls]
    tokens_in, tokens_out = sum(map(_tokens, prompts)), sum(_tokens(a) for _, a in calls)
    return {
        "calls": len(calls),
        "input_tokens": tokens_in,
        "output_tokens": tokens_out,
        "output_tokens_per_cell": round(tokens_out / cells, 1),
        "cost_usd": round((tokens_in * INPUT_PRICE + tokens_out * OUTPUT_PRICE) / 1_000_000, 6),
        "cells_returned": f"{found}/{cells}",
    }


def _run_ours(table: TableInput, cells: int) -> tuple[dict[str, Any], list[str]]:
    calls: list[tuple[str, str]] = []
    spec = {
        "row_is_metric": True,
        "table_subject": None,
        "subject_column_index": 0,
        "geography_column_index": None,
        "period_column_index": None,
        "scale_note": "USD millions",
        "columns": [
            {
                "column_index": i,
                "category": "financial_metric",
                "metric_or_field": "from_row_label",
                "unit": "USD millions",
                "currency": "USD",
                "period": year,
                "qualifier": "unspecified",
                "party_role": None,
                "is_numeric": True,
            }
            for i, year in enumerate(YEARS, start=1)
        ],
    }
    answer = json.dumps(spec, indent=2)

    def _fake_post(_url: str, payload: dict[str, Any], *_: Any) -> dict[str, Any]:
        calls.append(("\n".join(m["content"] for m in payload["messages"]), answer))
        return {"choices": [{"finish_reason": "stop", "message": {"content": answer}}]}

    client = create_client("openrouter", "openai/gpt-6-luna", api_key="not-used")
    with patch("ata_extract.clients._post_json_sync", _fake_post):
        run = asyncio.run(extract_tables([table], client=client, packs=get_domain_packs([ExtractionDomain.FINANCE])))
    return _summary(calls, cells, len(run.facts)), [p for p, _ in calls]


def _run_langextract(
    table: TableInput, lookup: dict[str, tuple[str, str]], cells: int, buffer: int
) -> tuple[dict[str, Any], list[str]]:
    calls: list[tuple[str, str]] = []
    without_headers = 0
    header_line = " | ".join(table.headers)
    text = f"{table.title}, {table.unit_banner}\n{header_line}\n" + "\n".join(" | ".join(r) for r in table.rows)

    def _extraction(value: str, metric: str, period: str) -> Any:
        return lx.data.Extraction("financial_metric", value, attributes={"metric": metric, "period": period})

    example = lx.data.ExampleData(
        text="Years Ended September 30 | 2019 | 2018\nFixed Price | 1,452.4 | 1,146.2\nOther loss | (14.2)",
        extractions=[_extraction(*row) for row in _EXAMPLE_ROWS],
    )

    def _fake_create(_self: Any, **kwargs: Any) -> Any:
        nonlocal without_headers
        prompt = "\n".join(m["content"] for m in kwargs["messages"])
        chunk = prompt.rsplit("\nQ: ", 1)[1]
        without_headers += header_line not in " ".join(chunk.split())
        items = [
            {"financial_metric": v, "financial_metric_attributes": dict(zip(("metric", "period"), lookup[v], strict=True))}
            for v in _NUMBER_RE.findall(chunk)
        ]
        answer = "```json\n" + json.dumps({"extractions": items}, indent=2) + "\n```"
        calls.append((prompt, answer))
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=answer, refusal=None), finish_reason="stop")], usage=None
        )

    model = lx.factory.create_model(
        lx.factory.ModelConfig(
            model_id="openai/gpt-6-luna",
            provider="OpenAILanguageModel",
            provider_kwargs={"api_key": "not-used", "base_url": "https://openrouter.ai/api/v1"},
        )
    )
    with patch("openai.resources.chat.completions.Completions.create", _fake_create):
        result = lx.extract(
            text_or_documents=text,
            prompt_description=_PROMPT,
            examples=[example],
            model=model,
            fence_output=True,
            use_schema_constraints=False,
            max_char_buffer=buffer,
            max_workers=1,
            show_progress=False,
        )
    summary = _summary(calls, cells, len(result.extractions or []))
    summary["calls_without_column_headers"] = without_headers
    chunks = [p.rsplit("\nQ: ", 1)[1] for p, _ in calls]
    whole = {v for chunk in chunks for v in _NUMBER_RE.findall(chunk)}
    summary["numbers_cut_in_half_by_chunking"] = len(lookup.keys() - whole)
    return summary, [p for p, _ in calls]


def _repeated_prefix(first: list[str], second: list[str]) -> dict[str, int]:
    """Tokens at the start of the prompt that stay identical between two tables: the part a prompt cache can reuse."""
    return {"prompt_tokens": _tokens(first[0]), "identical_prefix_tokens": _tokens(os.path.commonprefix([first[0], second[0]]))}


def main() -> None:
    sizes: list[dict[str, Any]] = []
    for rows in ROW_COUNTS:
        table, lookup = _table(rows)
        cells = rows * len(YEARS)
        entry: dict[str, Any] = {"rows": rows, "cells": cells, "analystai-extract": _run_ours(table, cells)[0]}
        for buffer in LANGEXTRACT_BUFFERS:
            entry[f"langextract, {buffer}-character chunks"] = _run_langextract(table, lookup, cells, buffer)[0]
        sizes.append(entry)
        for name, r in entry.items():
            if isinstance(r, dict):
                print(f"{rows:>4} rows  {name:<38} {json.dumps(r)}")

    (small, small_lookup), (large, large_lookup) = _table(10), _table(20)
    other = large.model_copy(update={"title": "Segment Results"})
    prefix = {
        "analystai-extract": _repeated_prefix(_run_ours(small, 30)[1], _run_ours(other, 60)[1]),
        "langextract": _repeated_prefix(
            _run_langextract(small, small_lookup, 30, 1_000)[1], _run_langextract(other, large_lookup, 60, 1_000)[1]
        ),
    }
    print("repeated prompt prefix", json.dumps(prefix))
    report = {
        "method": "stand-in model that always answers correctly; tokens counted with tiktoken o200k_base",
        "prices_usd_per_million": {"model": "openai/gpt-6-luna", "input": INPUT_PRICE, "output": OUTPUT_PRICE},
        "versions": {"analystai-extract": ata_extract.__version__, "langextract": importlib.metadata.version("langextract")},
        "sizes": sizes,
        "repeated_prompt_prefix": prefix,
    }
    out = Path(__file__).resolve().parent / "results" / "table_cost.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
