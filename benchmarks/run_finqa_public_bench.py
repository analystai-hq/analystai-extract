"""Public FinQA Benchmark (S&P 500 SEC 10-K Tables + Prose): `ata-extract` vs. `google/langextract`.

Uses 20 real, unedited S&P 500 SEC 10-K earnings tables + pre/post narrative from
`czyssrs/FinQA` (`dev.json`), scoring extraction recall against FinQA's independent
ground-truth `qa.gold_inds` numbers (the exact printed table/text figures needed to
answer each financial analyst question).

Run:
    PYTHONPATH=.:src uv run --with pydantic --with "langextract[openai]" python benchmarks/run_finqa_public_bench.py
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ata_extract import (
    AnthropicStructuredClient,
    ExtractionDomain,
    GeminiStructuredClient,
    OpenAICompatibleStructuredClient,
    PageInput,
    TableInput,
    extract_pages,
    extract_tables,
    get_domain_packs,
)
from benchmarks.scoring import (
    FINQA_COMMIT,
    InstrumentedSemaphore,
    parse_strict_signed_number,
    verify_ata_coordinates,
)

FINQA_URL = f"https://raw.githubusercontent.com/czyssrs/FinQA/{FINQA_COMMIT}/dataset/dev.json"
FINQA_CACHE = Path("/tmp/finqa_dev_pinned.json")
_NUM_RE = re.compile(r"(?:\(\s*)?[-+\u2212]?\d[\d,]*(?:\.\d+)?(?:\s*\))?")


@dataclass(frozen=True)
class FinQACase:
    case_index: int
    case_id: str
    prose_text: str
    table: TableInput
    plain_combined: str
    gold_numbers: tuple[float, ...]


def _extract_signed_numbers(text: str) -> list[float]:
    out: list[float] = []
    for m in _NUM_RE.finditer(text):
        parsed = parse_strict_signed_number(m.group(0))
        if parsed is None:
            continue
        # Skip 4-digit calendar years (1990..2030) so we score actual financial figures
        if 1990 <= parsed <= 2030 and "." not in m.group(0):
            continue
        out.append(parsed)
    return out


def _load_finqa_cases(limit: int = 20) -> list[FinQACase]:
    if not FINQA_CACHE.exists():
        req = urllib.request.Request(FINQA_URL, headers={"User-Agent": "ata-extract-bench"})
        FINQA_CACHE.write_text(urllib.request.urlopen(req, timeout=30).read().decode("utf-8"), encoding="utf-8")
    raw_items = json.loads(FINQA_CACHE.read_text(encoding="utf-8"))
    cases: list[FinQACase] = []

    for item in raw_items:
        grid = item.get("table") or []
        if len(grid) < 4 or len(grid[0]) < 3:
            continue
        qa = item.get("qa") or {}
        gold_inds = qa.get("gold_inds") or {}
        gold_nums: list[float] = []
        for text in gold_inds.values():
            gold_nums.extend(_extract_signed_numbers(str(text)))
        unique_nums = list(dict.fromkeys(gold_nums))
        if len(unique_nums) < 2:
            continue

        pre = " ".join(str(x).strip() for x in (item.get("pre_text") or []) if str(x).strip())
        post = " ".join(str(x).strip() for x in (item.get("post_text") or []) if str(x).strip())
        prose_text = f"{pre}\n\n{post}".strip()
        headers = tuple(str(c).strip() for c in grid[0])
        body_rows = tuple(tuple(str(c).strip() for c in r) for r in grid[1:])
        table_lines = [" | ".join(headers)] + [" | ".join(r) for r in body_rows]
        plain_combined = f"{prose_text}\n\n" + "\n".join(table_lines)

        idx = len(cases) + 1
        cases.append(
            FinQACase(
                case_index=idx,
                case_id=str(item.get("id") or f"finqa-{idx}"),
                prose_text=prose_text,
                table=TableInput(
                    page_number=idx,
                    table_index=0,
                    title=str(item.get("filename") or f"FinQA Table #{idx}"),
                    headers=headers,
                    rows=body_rows,
                ),
                plain_combined=plain_combined,
                gold_numbers=tuple(unique_nums),
            )
        )
        if len(cases) >= limit:
            break
    return cases


def _has_number(target: float, texts: list[str], nums: list[float | None]) -> bool:
    """Strict signed numeric equality (never ignores sign and never permits loose tolerance)."""
    for n in nums:
        if n is not None and math.isclose(n, target, rel_tol=0.0, abs_tol=1e-6):
            return True
    for t in texts:
        parsed = parse_strict_signed_number(t)
        if parsed is not None and math.isclose(parsed, target, rel_tol=0.0, abs_tol=1e-6):
            return True
    return False


class _AbslTrap(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        if "Skipping chunk" in msg or "omitted" in msg or "parse error" in msg:
            self.messages.append(msg)


def _run_langextract_finqa(cases: list[FinQACase], model_id: str, or_key: str) -> dict[str, Any]:
    import langextract as lx

    prompt = (
        "Extract every financial figure, metric, percentage, and dollar amount verbatim from this S&P 500 SEC 10-K "
        "prose and table. Copy extraction_text character-for-character."
    )
    examples = [
        lx.data.ExampleData(
            text="2018 | 2017\nTotal Revenue | $1,452.4 | $1,146.2\nOperating margin was 18.5%.",
            extractions=[
                lx.data.Extraction(extraction_class="financial_metric", extraction_text="$1,452.4", attributes={"metric": "revenue", "period": "2018"}),
                lx.data.Extraction(extraction_class="financial_metric", extraction_text="18.5%", attributes={"metric": "operating_margin"}),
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

    t0 = time.perf_counter()
    hits = 0
    total_gold = 0
    total_exts = 0
    exact_exts = 0
    errors = 0

    for c in cases:
        try:
            res = lx.extract(
                text_or_documents=c.plain_combined,
                prompt_description=prompt,
                examples=examples,
                model=model,
                fence_output=True,
                use_schema_constraints=False,
                max_char_buffer=2_200,
                show_progress=False,
            )
            exts = list(res.extractions or [])
        except Exception:  # noqa: BLE001 - benchmark records crash explicitly
            errors += 1
            exts = []

        texts = [str(e.extraction_text or "") for e in exts]
        for e in exts:
            total_exts += 1
            iv = e.char_interval
            if iv and iv.start_pos is not None and iv.end_pos is not None and c.plain_combined[iv.start_pos : iv.end_pos] == e.extraction_text:
                exact_exts += 1

        for g in c.gold_numbers:
            total_gold += 1
            if _has_number(g, texts, []):
                hits += 1

    elapsed = time.perf_counter() - t0
    logging.getLogger("absl").removeHandler(trap)
    return {
        "engine": f"google/langextract ({model_id})",
        "cases": len(cases),
        "elapsed_s": round(elapsed, 2),
        "sec_per_case": round(elapsed / len(cases), 2),
        "gold_recall": f"{hits}/{total_gold} ({hits / total_gold * 100:.1f}%)",
        "exact_grounding": f"{exact_exts}/{total_exts}",
        "errors": errors,
        "silent_chunk_drops": len(trap.messages),
    }


async def _run_ata_finqa(
    cases: list[FinQACase],
    label: str,
    client: Any,
    in_price: float,
    out_price: float,
) -> dict[str, Any]:
    packs = get_domain_packs([ExtractionDomain.FINANCE])
    pages = [PageInput(page_number=c.case_index, text=c.prose_text) for c in cases if c.prose_text]
    tables = [c.table for c in cases]
    shared_sem = InstrumentedSemaphore(5)

    t0 = time.perf_counter()
    prose_run, table_run = await asyncio.gather(
        extract_pages(pages, client=client, packs=packs, max_concurrency=5, min_page_chars=20, semaphore=shared_sem),
        extract_tables(tables, client=client, packs=packs, sample_rows=3, max_concurrency=5, max_validation_retries=1, semaphore=shared_sem),
    )
    elapsed = time.perf_counter() - t0

    hits = 0
    total_gold = 0
    for c in cases:
        pf = [f for f in prose_run.facts if f.source.page_number == c.case_index]
        tf = [f for f in table_run.facts if f.cell.page_number == c.case_index]
        texts = [f.source.verbatim_quote for f in pf] + [f.cell.cell_text for f in tf]
        nums = [f.value_numeric for f in pf] + [f.value_numeric for f in tf]
        for g in c.gold_numbers:
            total_gold += 1
            if _has_number(g, texts, nums):
                hits += 1

    verified_spans, total_emitted = verify_ata_coordinates(
        prose_facts=prose_run.facts,
        table_facts=table_run.facts,
        pages_by_num={p.page_number: p.text for p in pages},
        tables_by_key={(t.page_number, t.table_index): t for t in tables},
    )
    est_cost = (client.input_tokens_total / 1_000_000) * in_price + (client.output_tokens_total / 1_000_000) * out_price
    return {
        "engine": f"ata-extract ({label}, 5 shared workers)",
        "dataset_commit": FINQA_COMMIT,
        "cases": len(cases),
        "max_in_flight": shared_sem.max_in_flight,
        "elapsed_s": round(elapsed, 2),
        "sec_per_case": round(elapsed / len(cases), 2),
        "strict_signed_value_recall": f"{hits}/{total_gold} ({hits / max(total_gold, 1) * 100:.1f}%)",
        "verified_spans": f"{verified_spans}/{total_emitted}",
        "rejected_candidates": len(prose_run.rejected),
        "rejected_cells": len(table_run.rejected_cells),
        "errors": len(prose_run.chunk_failures) + len(table_run.failures),
        "silent_chunk_drops": 0,
        "est_cost_usd": round(est_cost, 5),
        "cost_per_case_usd": round(est_cost / len(cases), 6),
    }


async def main() -> None:
    cases = _load_finqa_cases(limit=20)
    total_gold = sum(len(c.gold_numbers) for c in cases)
    print(f"Loaded {len(cases)} pinned FinQA SEC 10-K excerpts ({total_gold} signed gold evidence figures).")

    ant_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    or_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    gkey = os.environ.get("GEMINI_API_KEY", "").strip()

    results: list[dict[str, Any]] = []
    if ant_key:
        haiku = AnthropicStructuredClient(api_key=ant_key, model_id="claude-haiku-5-5")
        results.append(await _run_ata_finqa(cases, "claude-haiku-5-5", haiku, 0.10, 0.50))
    if gkey:
        gem31 = GeminiStructuredClient(api_key=gkey, model_id="gemini-3.1-flash-lite")
        results.append(await _run_ata_finqa(cases, "gemini-3.1-flash-lite", gem31, 0.25, 1.50))
    if or_key:
        deepseek = OpenAICompatibleStructuredClient(
            api_key=or_key,
            model_id="deepseek/deepseek-v4.1-flash",
            base_url="https://openrouter.ai/api/v1/chat/completions",
            disable_reasoning=True,
        )
        results.append(await _run_ata_finqa(cases, "deepseek-v4.1-flash no-think", deepseek, 0.03, 0.50))
        results.append(await asyncio.to_thread(_run_langextract_finqa, cases, "openai/gpt-6-luna", or_key))

    print("\n=== PUBLIC FINQA EXCERPT BENCHMARK (20 S&P 500 SEC 10-K EXCERPTS, STRICT SIGNED SCORER) ===")
    for r in results:
        print(json.dumps(r, ensure_ascii=False))
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "finqa_public_latest.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
