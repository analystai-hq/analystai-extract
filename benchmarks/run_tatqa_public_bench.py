"""Public TAT-QA Head-to-Head Benchmark: `ata-extract` vs. `google/langextract`.

Uses the real, unedited public TAT-QA dev dataset (NExTplusplus/TAT-QA) containing
actual corporate annual report financial tables + accompanying prose paragraphs, scored
against TAT-QA's own independent `span` ground-truth answers containing numeric facts.

Runs BOTH libraries LIVE on the exact same model (`openai/gpt-6-luna` via OpenRouter),
plus `ata-extract` on `claude-haiku-5-5` (direct Anthropic).

Run:
    PYTHONPATH=src uv run --with pydantic --with "langextract[openai]" python benchmarks/run_tatqa_public_bench.py
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import os
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
from benchmarks.scoring import (
    TATQA_COMMIT,
    InstrumentedSemaphore,
    strict_value_matches,
    verify_ata_coordinates,
)

TATQA_URL = f"https://raw.githubusercontent.com/NExTplusplus/TAT-QA/{TATQA_COMMIT}/dataset_raw/tatqa_dataset_dev.json"
TATQA_CACHE = Path("/tmp/tatqa_dev_pinned.json")


@dataclass(frozen=True)
class TatqaCase:
    case_index: int
    uid: str
    prose_text: str
    table: TableInput
    plain_combined: str
    gold_spans: tuple[tuple[str, str, str], ...]  # (answer_from, answer_text, question)


def _load_key(key: str) -> str:
    val = (os.environ.get(key) or "").strip()
    if val:
        return val
    raise RuntimeError(f"Set environment variable {key} to run this benchmark.")


def _load_tatqa_cases(limit: int = 10) -> list[TatqaCase]:
    if not TATQA_CACHE.exists():
        req = urllib.request.Request(TATQA_URL, headers={"User-Agent": "ata-extract-bench"})
        TATQA_CACHE.write_text(urllib.request.urlopen(req, timeout=20).read().decode("utf-8"), encoding="utf-8")
    raw_items = json.loads(TATQA_CACHE.read_text(encoding="utf-8"))

    cases: list[TatqaCase] = []
    for item in raw_items:
        grid = item["table"]["table"]
        if len(grid) < 4 or len(grid[0]) < 3:
            continue
        gold_spans: list[tuple[str, str, str]] = []
        for q in item.get("questions") or []:
            if q.get("answer_type") != "span":
                continue
            ans_list = q.get("answer") or []
            if not isinstance(ans_list, list) or len(ans_list) != 1:
                continue
            ans_text = str(ans_list[0]).strip()
            if not ans_text or not any(ch.isdigit() for ch in ans_text) or len(ans_text) > 40:
                continue
            gold_spans.append((str(q.get("answer_from") or "unknown"), ans_text, str(q.get("question") or "")))

        if len(gold_spans) < 2:
            continue

        row0 = [str(c).strip() for c in grid[0]]
        row1 = [str(c).strip() for c in grid[1]]
        if sum(1 for c in row0 if c) <= 2 and sum(1 for c in row1 if c) >= 2:
            title = " ".join(c for c in row0 if c)
            headers = tuple(row1)
            body_rows = tuple(tuple(str(c).strip() for c in r) for r in grid[2:])
        else:
            title = ""
            headers = tuple(row0)
            body_rows = tuple(tuple(str(c).strip() for c in r) for r in grid[1:])

        prose_text = "\n\n".join(
            str(p.get("text") or "").strip()
            for p in item.get("paragraphs") or []
            if str(p.get("text") or "").strip()
        )
        table_lines = [title] if title else []
        table_lines.append(" | ".join(headers))
        table_lines.extend(" | ".join(r) for r in body_rows)
        plain_combined = f"{prose_text}\n\n" + "\n".join(table_lines)

        idx = len(cases) + 1
        cases.append(
            TatqaCase(
                case_index=idx,
                uid=str(item["table"].get("uid") or f"tatqa-{idx}"),
                prose_text=prose_text,
                table=TableInput(
                    page_number=idx,
                    table_index=0,
                    title=title or f"TAT-QA Financial Table #{idx}",
                    headers=headers,
                    rows=body_rows,
                ),
                plain_combined=plain_combined,
                gold_spans=tuple(gold_spans),
            )
        )
        if len(cases) >= limit:
            break
    return cases


def _span_matches(gold_ans: str, candidate_text: str, candidate_num: float | None = None) -> bool:
    return strict_value_matches(gold_ans, candidate_text, candidate_num)


class _AbslTrap(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        if "Skipping chunk" in msg or "omitted" in msg or "parse error" in msg:
            self.messages.append(msg)


def _run_langextract_tatqa(cases: list[TatqaCase], model_id: str, or_key: str) -> dict[str, Any]:
    import langextract as lx

    prompt = (
        "Extract every financial figure, metric, date, percentage, and dollar/currency amount verbatim from the "
        "financial report text and table. Copy extraction_text character-for-character."
    )
    examples = [
        lx.data.ExampleData(
            text="Years Ended September 30, 2019 | 2018\nFixed Price | $1,452.4 | $1,146.2\nRevenue grew 12.5% in 2019.",
            extractions=[
                lx.data.Extraction(extraction_class="financial_metric", extraction_text="$1,452.4", attributes={"metric": "fixed_price", "period": "2019"}),
                lx.data.Extraction(extraction_class="financial_metric", extraction_text="$1,146.2", attributes={"metric": "fixed_price", "period": "2018"}),
                lx.data.Extraction(extraction_class="financial_metric", extraction_text="12.5%", attributes={"metric": "revenue_growth", "period": "2019"}),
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

    def _one(c: TatqaCase) -> tuple[TatqaCase, list[Any], str | None]:
        try:
            res = lx.extract(
                text_or_documents=c.plain_combined,
                prompt_description=prompt,
                examples=examples,
                model=model,
                fence_output=True,
                use_schema_constraints=False,
                max_char_buffer=2_500,
                show_progress=False,
            )
            return c, list(res.extractions or []), None
        except Exception as exc:  # noqa: BLE001 - benchmark records crash explicitly
            return c, [], f"{type(exc).__name__}: {exc}"

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        outputs = list(pool.map(_one, cases))
    elapsed = time.perf_counter() - t0
    logging.getLogger("absl").removeHandler(trap)

    hits = table_hits = table_total = text_hits = text_total = total_gold = total_exts = exact_exts = 0
    error_details: list[str] = []

    for c, exts, err in outputs:
        if err is not None:
            error_details.append(f"case {c.case_index}: {err}")
        for e in exts:
            total_exts += 1
            iv = e.char_interval
            if iv and iv.start_pos is not None and iv.end_pos is not None and c.plain_combined[iv.start_pos : iv.end_pos] == e.extraction_text:
                exact_exts += 1

        for src_kind, ans_text, _q in c.gold_spans:
            total_gold += 1
            if "table" in src_kind:
                table_total += 1
            else:
                text_total += 1
            matched = any(_span_matches(ans_text, str(e.extraction_text or "")) for e in exts)
            if matched:
                hits += 1
                if "table" in src_kind:
                    table_hits += 1
                else:
                    text_hits += 1

    return {
        "engine": f"google/langextract ({model_id}, 5 workers)",
        "dataset_commit": TATQA_COMMIT,
        "cases": len(cases),
        "max_workers": 5,
        "elapsed_s": round(elapsed, 2),
        "sec_per_case": round(elapsed / len(cases), 2),
        "strict_signed_value_recall": f"{hits}/{total_gold} ({hits / max(total_gold, 1) * 100:.1f}%)",
        "table_recall": f"{table_hits}/{table_total}",
        "text_recall": f"{text_hits}/{text_total}",
        "verified_spans": f"{exact_exts}/{total_exts}",
        "errors": len(error_details),
        "error_details": error_details,
        "silent_chunk_drops": len(trap.messages),
    }


async def _run_ata_extract_tatqa(cases: list[TatqaCase], label: str, client: Any) -> dict[str, Any]:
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
    table_hits = 0
    table_total = 0
    text_hits = 0
    text_total = 0
    total_gold = 0

    for c in cases:
        p_facts = [f for f in prose_run.facts if f.source.page_number == c.case_index]
        t_facts = [f for f in table_run.facts if f.cell.page_number == c.case_index]
        for src_kind, ans_text, _q in c.gold_spans:
            total_gold += 1
            if "table" in src_kind:
                table_total += 1
            else:
                text_total += 1
            matched = any(
                _span_matches(ans_text, f.source.verbatim_quote, f.value_numeric) for f in p_facts
            ) or any(
                _span_matches(ans_text, f.cell.cell_text, f.value_numeric) for f in t_facts
            )
            if matched:
                hits += 1
                if "table" in src_kind:
                    table_hits += 1
                else:
                    text_hits += 1

    verified_spans, total_emitted = verify_ata_coordinates(
        prose_facts=prose_run.facts,
        table_facts=table_run.facts,
        pages_by_num={p.page_number: p.text for p in pages},
        tables_by_key={(t.page_number, t.table_index): t for t in tables},
    )
    error_details = [f"prose p.{f.page_number}: {f.error_type}: {f.message}" for f in prose_run.chunk_failures] + [
        f"table p.{f.page_number}: {f.error_type}: {f.message}" for f in table_run.failures
    ]
    return {
        "engine": f"ata-extract ({label}, 5 shared workers)",
        "dataset_commit": TATQA_COMMIT,
        "cases": len(cases),
        "max_workers": shared_sem.limit,
        "max_in_flight": shared_sem.max_in_flight,
        "elapsed_s": round(elapsed, 2),
        "sec_per_case": round(elapsed / len(cases), 2),
        "strict_signed_value_recall": f"{hits}/{total_gold} ({hits / max(total_gold, 1) * 100:.1f}%)",
        "table_recall": f"{table_hits}/{table_total}",
        "text_recall": f"{text_hits}/{text_total}",
        "verified_spans": f"{verified_spans}/{total_emitted}",
        "rejected_candidates": len(prose_run.rejected),
        "rejected_cells": len(table_run.rejected_cells),
        "errors": len(error_details),
        "error_details": error_details,
        "silent_chunk_drops": 0,
    }


async def main() -> None:
    cases = _load_tatqa_cases(limit=10)
    total_gold = sum(len(c.gold_spans) for c in cases)
    print(f"Loaded {len(cases)} pinned TAT-QA excerpts (commit {TATQA_COMMIT[:8]}) with {total_gold} numeric span answers.")

    ant_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    or_key = os.environ.get("OPENROUTER_API_KEY", "").strip()

    rows: list[dict[str, Any]] = []
    if ant_key:
        haiku_client = AnthropicStructuredClient(api_key=ant_key, model_id="claude-haiku-5-5")
        rows.append(await _run_ata_extract_tatqa(cases, "claude-haiku-5-5", haiku_client))
    if or_key:
        luna_client = OpenAICompatibleStructuredClient(
            api_key=or_key,
            model_id="openai/gpt-6-luna",
            base_url="https://openrouter.ai/api/v1/chat/completions",
            extra_headers={"HTTP-Referer": "https://analystai.ai", "X-Title": "ata-extract-tatqa"},
        )
        # Sequential execution prevents shared OpenRouter 429 contamination across competitors
        rows.append(await _run_ata_extract_tatqa(cases, "openai/gpt-6-luna", luna_client))
        rows.append(await asyncio.to_thread(_run_langextract_tatqa, cases, "openai/gpt-6-luna", or_key))

    print("\n=== PUBLIC TAT-QA EXCERPT BENCHMARK (10 EXCERPTS, STRICT SIGNED SCORER, 5 SHARED WORKERS) ===")
    for r in rows:
        print(json.dumps(r, ensure_ascii=False))
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tatqa_public_latest.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
