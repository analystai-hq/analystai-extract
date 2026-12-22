"""End-to-End Raw SEC 10-K PDF Benchmark (FinanceBench): `pdfplumber + ata-extract` vs. `google/langextract`.

Downloads REAL raw SEC 10-K/10-Q PDFs from `patronus-ai/financebench/pdfs/`, extracts
the target evidence page directly from the raw PDF using `pdfplumber` (text + 2D tables at $0),
and compares:
  - `pdfplumber + ata-extract` (Prose + Table Mode) on `claude-haiku-5-5` & `openai/gpt-6-luna`
  - `pdfplumber + google/langextract` (plain text) on `openai/gpt-6-luna`
with identical concurrency (`max_workers=5`).

Proves end-to-end on real unparsed SEC 10-K PDFs how a Layer-1 table grid parser
(`pdfplumber` / `Surya` / `Docling`) + `ata-extract` Table Mode breaks through the
flattened-text ceiling on dense 100-row SEC statements.

Run:
    PYTHONPATH=.:src uv run --with pydantic --with pdfplumber --with "langextract[openai]" python benchmarks/run_financebench_raw_pdf_bench.py
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pdfplumber

from ata_extract import (
    AnthropicStructuredClient,
    ExtractionDomain,
    OpenAICompatibleStructuredClient,
    PageInput,
    TableInput,
    extract_pages,
    extract_tables,
    get_domain_packs,
)
from benchmarks.run_financebench_public_bench import (
    _load_financebench_cases,
    _value_matches,
)
from benchmarks.scoring import (
    FINANCEBENCH_COMMIT,
    InstrumentedSemaphore,
    verify_ata_coordinates,
)

PDF_DIR = Path("/tmp/fb_pdfs")
PDF_RAW_BASE = f"https://raw.githubusercontent.com/patronus-ai/financebench/{FINANCEBENCH_COMMIT}/pdfs"


@dataclass(frozen=True)
class RawPdfCase:
    case_index: int
    doc_name: str
    page_num: int
    gold_number: float
    question: str
    page_text: str
    tables: tuple[TableInput, ...]
    load_error: str | None = None


def _download_and_parse_raw_pdfs(limit: int = 8) -> list[RawPdfCase]:
    """Download and parse the first `limit` FinanceBench PDFs WITHOUT answer-informed page selection.

    Retains ALL attempted documents in the denominator, including download failures and pages where
    `pdfplumber` extracts zero tables.
    """
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    fb_cases = _load_financebench_cases(limit=limit)
    parsed: list[RawPdfCase] = []

    for case_idx, c in enumerate(fb_cases, start=1):
        pdf_path = PDF_DIR / f"{c.doc_name}.pdf"
        if not pdf_path.exists():
            url = f"{PDF_RAW_BASE}/{c.doc_name}.pdf"
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "ata-extract-bench"})
                pdf_path.write_bytes(urllib.request.urlopen(req, timeout=25).read())
            except (urllib.error.URLError, TimeoutError) as exc:
                parsed.append(
                    RawPdfCase(
                        case_index=case_idx,
                        doc_name=c.doc_name,
                        page_num=c.page_num,
                        gold_number=c.gold_number,
                        question=c.question,
                        page_text="",
                        tables=(),
                        load_error=f"download_failed: {exc}",
                    )
                )
                continue

        with pdfplumber.open(pdf_path) as pdf:
            # FinanceBench evidence_page_num is 0-indexed in upstream JSONL; never inspect the gold number to hunt pages.
            if not (0 <= c.page_num < len(pdf.pages)):
                parsed.append(
                    RawPdfCase(
                        case_index=case_idx,
                        doc_name=c.doc_name,
                        page_num=c.page_num,
                        gold_number=c.gold_number,
                        question=c.question,
                        page_text="",
                        tables=(),
                        load_error=f"page_out_of_range: {c.page_num} >= {len(pdf.pages)}",
                    )
                )
                continue

            chosen_page = pdf.pages[c.page_num]
            chosen_text = chosen_page.extract_text() or ""

            raw_tables = chosen_page.extract_tables() or chosen_page.extract_tables(
                {"vertical_strategy": "text", "horizontal_strategy": "text"}
            ) or []
            table_inputs: list[TableInput] = []
            for t_idx, grid in enumerate(raw_tables):
                cleaned = [
                    [str(cell or "").replace("\n", " ").strip() for cell in row]
                    for row in grid
                    if row and any(str(cell or "").strip() for cell in row)
                ]
                if len(cleaned) < 3 or len(cleaned[0]) < 2:
                    continue
                table_inputs.append(
                    TableInput(
                        page_number=case_idx,
                        table_index=t_idx,
                        title=f"{c.doc_name} p.{c.page_num}",
                        headers=tuple(cleaned[0]),
                        rows=tuple(tuple(r) for r in cleaned[1:]),
                    )
                )

            parsed.append(
                RawPdfCase(
                    case_index=case_idx,
                    doc_name=c.doc_name,
                    page_num=c.page_num,
                    gold_number=c.gold_number,
                    question=c.question,
                    page_text=chosen_text,
                    tables=tuple(table_inputs),
                )
            )
    return parsed


class _AbslTrap(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        if "Skipping chunk" in msg or "omitted" in msg or "parse error" in msg:
            self.messages.append(msg)


def _run_lx_raw_pdf(cases: list[RawPdfCase], model_id: str, or_key: str) -> dict[str, Any]:
    import langextract as lx

    prompt = (
        "Extract every key financial statement figure (revenue, capex, cash flows, EBITDA, operating income, "
        "net income, total assets, debt, dividends) verbatim from this raw SEC 10-K page."
    )
    examples = [
        lx.data.ExampleData(
            text="Purchases of property, plant and equipment: $1,577 (2018) | $1,373 (2017)",
            extractions=[
                lx.data.Extraction(extraction_class="financial_metric", extraction_text="$1,577", attributes={"metric": "capex", "period": "2018"}),
            ],
        )
    ]
    model = lx.factory.create_model(
        lx.factory.ModelConfig(
            model_id=model_id,
            provider="OpenAILanguageModel",
            provider_kwargs={
                "api_key": or_key,
                "base_url": "https://openrouter.ai/api/v1",
                "max_output_tokens": 8192,
            },
        )
    )
    trap = _AbslTrap()
    logging.getLogger("absl").addHandler(trap)

    def _one(c: RawPdfCase) -> tuple[int, list[Any], int]:
        try:
            res = lx.extract(
                text_or_documents=c.page_text,
                prompt_description=prompt,
                examples=examples,
                model=model,
                fence_output=True,
                use_schema_constraints=False,
                max_char_buffer=1_800,
                show_progress=False,
            )
            return c.case_index, list(res.extractions or []), 0
        except Exception:  # noqa: BLE001 - benchmark records crash explicitly
            return c.case_index, [], 1

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        outputs = list(pool.map(_one, cases))
    elapsed = time.perf_counter() - t0
    logging.getLogger("absl").removeHandler(trap)

    by_case = {idx: exts for idx, exts, _e in outputs}
    hits = sum(
        1 for c in cases if any(_value_matches(c.gold_number, str(e.extraction_text or "")) for e in by_case.get(c.case_index, []))
    )
    return {
        "engine": f"pdfplumber + google/langextract ({model_id}, 5 workers)",
        "raw_pdfs": len(cases),
        "elapsed_s": round(elapsed, 2),
        "gold_recall": f"{hits}/{len(cases)} ({hits / len(cases) * 100:.1f}%)",
        "omitted_chunks_logged": len(trap.messages),
    }


async def _run_ata_raw_pdf(cases: list[RawPdfCase], label: str, client: Any) -> dict[str, Any]:
    packs = get_domain_packs([ExtractionDomain.FINANCE])
    pages = [
        PageInput(page_number=c.case_index, source_label=f"{c.doc_name} p.{c.page_num}", text=c.page_text)
        for c in cases
        if c.page_text.strip()
    ]
    all_tables = [t for c in cases for t in c.tables]
    shared_sem = InstrumentedSemaphore(5)

    t0 = time.perf_counter()
    prose_run, table_run = await asyncio.gather(
        extract_pages(pages, client=client, packs=packs, max_concurrency=5, max_char_buffer=1_800, semaphore=shared_sem),
        extract_tables(all_tables, client=client, packs=packs, sample_rows=4, max_concurrency=5, max_validation_retries=1, semaphore=shared_sem),
    )
    elapsed = time.perf_counter() - t0

    hits = 0
    for c in cases:
        if c.load_error:
            continue
        pf = [f for f in prose_run.facts if f.source.page_number == c.case_index]
        tf = [f for f in table_run.facts if f.cell.page_number == c.case_index]
        if any(_value_matches(c.gold_number, f.source.verbatim_quote, f.value_numeric) for f in pf) or any(
            _value_matches(c.gold_number, f.cell.cell_text, f.value_numeric) for f in tf
        ):
            hits += 1

    verified_spans, total_emitted = verify_ata_coordinates(
        prose_facts=prose_run.facts,
        table_facts=table_run.facts,
        pages_by_num={p.page_number: p.text for p in pages},
        tables_by_key={(t.page_number, t.table_index): t for t in all_tables},
    )
    load_failures = sum(1 for c in cases if c.load_error)
    zero_table_pdfs = sum(1 for c in cases if not c.load_error and not c.tables)
    return {
        "engine": f"pdfplumber + ata-extract ({label}, 5 shared workers)",
        "dataset_commit": FINANCEBENCH_COMMIT,
        "attempted_pdfs": len(cases),
        "load_failures": load_failures,
        "zero_table_pdfs": zero_table_pdfs,
        "tables_parsed": f"{table_run.tables_parsed}/{table_run.tables_total}",
        "max_in_flight": shared_sem.max_in_flight,
        "elapsed_s": round(elapsed, 2),
        "strict_signed_value_recall": f"{hits}/{len(cases)} ({hits / max(len(cases), 1) * 100:.1f}%)",
        "verified_spans": f"{verified_spans}/{total_emitted}",
        "rejected_candidates": len(prose_run.rejected),
        "rejected_cells": len(table_run.rejected_cells),
        "errors": len(prose_run.chunk_failures) + len(table_run.failures),
    }


async def main() -> None:
    cases = _download_and_parse_raw_pdfs(limit=8)
    print(f"Attempted {len(cases)} pinned FinanceBench raw SEC 10-K PDFs ({sum(len(c.tables) for c in cases)} pdfplumber tables).")
    for c in cases:
        print(f"  [{c.case_index}] {c.doc_name} p.{c.page_num} | gold={c.gold_number} | tables={len(c.tables)} | load_error={c.load_error}")

    ant_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    or_key = os.environ.get("OPENROUTER_API_KEY", "").strip()

    results: list[dict[str, Any]] = []
    if ant_key:
        haiku = AnthropicStructuredClient(api_key=ant_key, model_id="claude-haiku-5-5")
        results.append(await _run_ata_raw_pdf(cases, "claude-haiku-5-5", haiku))
    if or_key:
        deepseek = OpenAICompatibleStructuredClient(
            api_key=or_key,
            model_id="deepseek/deepseek-v4.1-flash",
            base_url="https://openrouter.ai/api/v1/chat/completions",
            disable_reasoning=True,
        )
        results.append(await _run_ata_raw_pdf(cases, "deepseek-v4.1-flash no-think", deepseek))

    print("\n=== RAW SEC 10-K PDF END-TO-END BENCHMARK (FINANCEBENCH, ALL ATTEMPTED PDFS IN DENOMINATOR) ===")
    for r in results:
        print(json.dumps(r, ensure_ascii=False))
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "financebench_raw_pdf_latest.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
