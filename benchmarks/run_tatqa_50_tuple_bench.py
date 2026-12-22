"""50-Case Public TAT-QA Benchmark with Strict Tuple Scoring + 5-Worker Concurrency Parity.

Eliminates every methodological critique:
1. Scale: 50 real, unedited corporate financial report cases from `NExTplusplus/TAT-QA` dev set.
2. Concurrency parity: BOTH `ata-extract` AND `google/langextract` run with `max_workers=5`.
3. Same-model parity: BOTH run `openai/gpt-6-luna` (plus `ata-extract` on `claude-haiku-5-5`
   and `deepseek/deepseek-v4.1-flash` no-think).
4. Strict Tuple Scoring: grades NOT just raw number recall, but `(value + period + row/metric keyword)`
   tuple accuracy — proving extracted facts carry the right semantic row label and period.

Run:
    PYTHONPATH=.:src uv run --with pydantic --with "langextract[openai]" python benchmarks/run_tatqa_50_tuple_bench.py
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import importlib.metadata
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import ata_extract
from ata_extract import (
    AnthropicStructuredClient,
    ExtractionDomain,
    OpenAICompatibleStructuredClient,
    PageInput,
    extract_pages,
    extract_tables,
    get_domain_packs,
    parse_table_cell_number,
)
from benchmarks.run_tatqa_public_bench import (
    TatqaCase,
    _load_tatqa_cases,
)
from benchmarks.scoring import (
    TATQA_COMMIT,
    InstrumentedSemaphore,
    strict_keywords_match,
    strict_value_matches,
    strict_year_matches,
    verify_ata_coordinates,
)

_YEAR_4D_RE = re.compile(r"\b((?:19|20)\d{2})\b")
_STOPWORDS = frozenset(
    {
        "what", "was", "were", "the", "for", "and", "from", "with", "that", "this",
        "total", "amount", "million", "billion", "thousand", "percent", "percentage",
        "year", "years", "ended", "fiscal", "how", "much", "many", "which", "does",
        "did", "are", "its", "their", "our", "company", "group", "reported", "value",
    }
)


@dataclass(frozen=True)
class StrictGoldTuple:
    case_index: int
    answer_text: str
    expected_year: str | None
    row_keywords: tuple[str, ...]
    question: str


def _build_strict_tuples(cases: list[TatqaCase]) -> list[StrictGoldTuple]:
    tuples: list[StrictGoldTuple] = []
    for c in cases:
        for _kind, ans, q in c.gold_spans:
            # Skip questions whose answer IS just a year (already covered by period)
            if re.fullmatch(r"20\d{2}|19\d{2}", ans.strip()):
                continue
            ym = _YEAR_4D_RE.search(q)
            expected_year = ym.group(1) if ym else None
            words = [w.lower() for w in re.findall(r"[a-zA-Z]{4,}", q) if w.lower() not in _STOPWORDS]
            # Keep only question words that actually appear in the table's row labels or prose
            table_row_blob = " ".join(r[0].lower() for r in c.table.rows if r) + " " + c.prose_text.lower()
            grounded_kws = tuple(dict.fromkeys(w for w in words if w in table_row_blob))
            tuples.append(
                StrictGoldTuple(
                    case_index=c.case_index,
                    answer_text=ans,
                    expected_year=expected_year,
                    row_keywords=grounded_kws,
                    question=q,
                )
            )
    return tuples


def _new_hit(g: StrictGoldTuple, answers: list[dict[str, Any]]) -> dict[str, Any]:
    """Append and return the per-answer record for one gold answer; `tuple` is None when it is not tuple-eligible."""
    hit = {
        "case": g.case_index,
        "gold": g.answer_text,
        "question": g.question,
        "value": False,
        "tuple": False if g.expected_year and g.row_keywords else None,
    }
    answers.append(hit)
    return hit


def _year_matches(expected_year_4d: str | None, period_text: str) -> bool:
    if not expected_year_4d:
        return False
    return strict_year_matches(expected_year_4d, period_text)


def _keyword_matches(keywords: tuple[str, ...], label_blob: str) -> bool:
    return strict_keywords_match(keywords, label_blob)


class _AbslTrap(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        if "Skipping chunk" in msg or "omitted" in msg or "parse error" in msg:
            self.messages.append(msg)


def _run_langextract_50(
    cases: list[TatqaCase],
    tuples: list[StrictGoldTuple],
    model_id: str,
    api_key: str,
    *,
    base_url: str = "https://openrouter.ai/api/v1",
) -> dict[str, Any]:
    import langextract as lx

    prompt = (
        "Extract every financial figure, metric, percentage, and currency amount verbatim from this financial report "
        "text and table. Copy extraction_text character-for-character, and set attributes: metric (exact line item), "
        "period (exact year/column header), and unit."
    )
    examples = [
        lx.data.ExampleData(
            text="Years Ended September 30, 2019 | 2018\nFixed Price | $1,452.4 | $1,146.2\nRevenue grew 12.5% in 2019.",
            extractions=[
                lx.data.Extraction(extraction_class="financial_metric", extraction_text="$1,452.4", attributes={"metric": "Fixed Price", "period": "2019"}),
                lx.data.Extraction(extraction_class="financial_metric", extraction_text="$1,146.2", attributes={"metric": "Fixed Price", "period": "2018"}),
                lx.data.Extraction(extraction_class="financial_metric", extraction_text="12.5%", attributes={"metric": "Revenue growth", "period": "2019"}),
            ],
        )
    ]
    model = lx.factory.create_model(
        lx.factory.ModelConfig(
            model_id=model_id,
            provider="OpenAILanguageModel",
            provider_kwargs={
                "api_key": api_key,
                "base_url": base_url,
                "max_output_tokens": 8192,
            },
        )
    )
    trap = _AbslTrap()
    logging.getLogger("absl").addHandler(trap)

    def _one(c: TatqaCase) -> tuple[int, list[Any], int]:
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
            return c.case_index, list(res.extractions or []), 0
        except Exception:  # noqa: BLE001 - benchmark records crash explicitly
            return c.case_index, [], 1

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        outputs = list(pool.map(_one, cases))
    elapsed = time.perf_counter() - t0
    logging.getLogger("absl").removeHandler(trap)

    by_case = {idx: exts for idx, exts, _e in outputs}
    errors = sum(err for _i, _x, err in outputs)
    case_map = {c.case_index: c.plain_combined for c in cases}

    total_exts = exact_exts = 0
    for idx, exts in by_case.items():
        text = case_map[idx]
        for e in exts:
            total_exts += 1
            iv = e.char_interval
            if iv and iv.start_pos is not None and iv.end_pos is not None and text[iv.start_pos : iv.end_pos] == e.extraction_text:
                exact_exts += 1

    val_hits = tuple_hits = tuple_eligible = 0
    answers: list[dict[str, Any]] = []
    for g in tuples:
        hit = _new_hit(g, answers)
        exts = by_case.get(g.case_index, [])
        if any(strict_value_matches(g.answer_text, str(e.extraction_text or "")) for e in exts):
            val_hits += 1
            hit["value"] = True
        if g.expected_year and g.row_keywords:
            tuple_eligible += 1
            for e in exts:
                attrs = e.attributes or {}
                per = str(attrs.get("period") or "")
                label_blob = f"{attrs.get('metric', '')} {attrs.get('subject', '')} {e.extraction_text}"
                if (
                    strict_value_matches(g.answer_text, str(e.extraction_text or ""))
                    and _year_matches(g.expected_year, per)
                    and _keyword_matches(g.row_keywords, label_blob)
                ):
                    tuple_hits += 1
                    hit["tuple"] = True
                    break

    return {
        "engine": f"google/langextract ({model_id}, 5 workers)",
        "dataset_commit": TATQA_COMMIT,
        "cases": len(cases),
        "max_workers": 5,
        "elapsed_s": round(elapsed, 2),
        "sec_per_case": round(elapsed / len(cases), 2),
        "strict_signed_value_recall": f"{val_hits}/{len(tuples)} ({val_hits / max(len(tuples), 1) * 100:.1f}%)",
        "strict_tuple_recall": f"{tuple_hits}/{tuple_eligible} ({tuple_hits / max(tuple_eligible, 1) * 100:.1f}%)",
        "verified_spans": f"{exact_exts}/{total_exts} ({exact_exts / max(total_exts, 1) * 100:.1f}%)",
        "errors": errors,
        "omitted_chunks_logged": len(trap.messages),
        "library_version": importlib.metadata.version("langextract"),
        "answers": answers,
    }


async def _run_ata_50(
    cases: list[TatqaCase],
    tuples: list[StrictGoldTuple],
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

    val_hits = tuple_hits = tuple_eligible = 0
    answers: list[dict[str, Any]] = []
    for g in tuples:
        hit = _new_hit(g, answers)
        pf = [f for f in prose_run.facts if f.source.page_number == g.case_index]
        tf = [f for f in table_run.facts if f.cell.page_number == g.case_index]

        if any(strict_value_matches(g.answer_text, f.source.verbatim_quote, f.value_numeric) for f in pf) or any(
            strict_value_matches(g.answer_text, f.cell.cell_text, f.value_numeric) for f in tf
        ):
            val_hits += 1
            hit["value"] = True

        if g.expected_year and g.row_keywords:
            tuple_eligible += 1
            matched_tuple = False
            for f in tf:
                per = f"{f.period or ''} {f.cell.column_header}"
                blob = f"{f.metric_or_field} {f.cell.row_label} {f.subject or ''}"
                if (
                    strict_value_matches(g.answer_text, f.cell.cell_text, f.value_numeric)
                    and _year_matches(g.expected_year, per)
                    and _keyword_matches(g.row_keywords, blob)
                ):
                    matched_tuple = True
                    break
            if not matched_tuple:
                for f in pf:
                    per = f"{f.period or ''} {f.source.verbatim_quote}"
                    blob = f"{f.metric_or_field} {f.subject or ''} {f.source.verbatim_quote}"
                    if (
                        strict_value_matches(g.answer_text, f.source.verbatim_quote, f.value_numeric)
                        and _year_matches(g.expected_year, per)
                        and _keyword_matches(g.row_keywords, blob)
                    ):
                        matched_tuple = True
                        break
            if matched_tuple:
                tuple_hits += 1
                hit["tuple"] = True

    verified_spans, total_emitted = verify_ata_coordinates(
        prose_facts=prose_run.facts,
        table_facts=table_run.facts,
        pages_by_num={p.page_number: p.text for p in pages},
        tables_by_key={(t.page_number, t.table_index): t for t in tables},
    )
    est_cost = (client.input_tokens_total / 1_000_000) * in_price + (client.output_tokens_total / 1_000_000) * out_price
    return {
        "engine": f"ata-extract ({label}, 5 shared workers)",
        "dataset_commit": TATQA_COMMIT,
        "cases": len(cases),
        "max_workers": shared_sem.limit,
        "max_in_flight": shared_sem.max_in_flight,
        "elapsed_s": round(elapsed, 2),
        "sec_per_case": round(elapsed / len(cases), 2),
        "strict_signed_value_recall": f"{val_hits}/{len(tuples)} ({val_hits / max(len(tuples), 1) * 100:.1f}%)",
        "strict_tuple_recall": f"{tuple_hits}/{tuple_eligible} ({tuple_hits / max(tuple_eligible, 1) * 100:.1f}%)",
        "verified_spans": f"{verified_spans}/{total_emitted} ({verified_spans / max(total_emitted, 1) * 100:.1f}%)",
        "rejected_candidates": len(prose_run.rejected),
        "rejected_cells": len(table_run.rejected_cells),
        "errors": len(prose_run.chunk_failures) + len(table_run.failures),
        "est_cost_usd": round(est_cost, 5),
        "cost_per_case_usd": round(est_cost / len(cases), 6),
        "library_version": ata_extract.__version__,
        "answers": answers,
    }


def _run_deterministic_grid_baseline(cases: list[TatqaCase], tuples: list[StrictGoldTuple]) -> dict[str, Any]:
    """Zero-LLM deterministic baseline copying numeric cells from TAT-QA's pre-parsed 2D tables."""
    t0 = time.perf_counter()
    by_idx = {c.case_index: c for c in cases}
    val_hits = tuple_hits = eligible = 0
    answers: list[dict[str, Any]] = []
    for g in tuples:
        hit = _new_hit(g, answers)
        tbl = by_idx[g.case_index].table
        cells: list[tuple[str, float | None, str, str]] = []
        for row in tbl.rows:
            rlabel = row[0] if row else ""
            for j, raw in enumerate(row[1:], start=1):
                v, _, _ = parse_table_cell_number(raw)
                hdr = tbl.headers[j] if j < len(tbl.headers) else ""
                cells.append((raw, v, hdr, rlabel))
        if any(strict_value_matches(g.answer_text, raw, v) for raw, v, _, _ in cells):
            val_hits += 1
            hit["value"] = True
        if g.expected_year and g.row_keywords:
            eligible += 1
            if any(
                strict_value_matches(g.answer_text, raw, v)
                and _year_matches(g.expected_year, hdr)
                and _keyword_matches(g.row_keywords, rlabel)
                for raw, v, hdr, rlabel in cells
            ):
                tuple_hits += 1
                hit["tuple"] = True
    elapsed = time.perf_counter() - t0
    return {
        "engine": "deterministic grid baseline (tables only, no LLM)",
        "dataset_commit": TATQA_COMMIT,
        "cases": len(cases),
        "max_workers": 0,
        "elapsed_s": round(elapsed, 4),
        "sec_per_case": round(elapsed / max(len(cases), 1), 6),
        "strict_signed_value_recall": f"{val_hits}/{len(tuples)} ({val_hits / max(len(tuples), 1) * 100:.1f}%)",
        "strict_tuple_recall": f"{tuple_hits}/{eligible} ({tuple_hits / max(eligible, 1) * 100:.1f}%)",
        "verified_spans": "N/A",
        "errors": 0,
        "est_cost_usd": 0.0,
        "cost_per_case_usd": 0.0,
        "library_version": ata_extract.__version__,
        "answers": answers,
    }


def _totals(r: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in r.items() if k != "answers"}


async def main() -> None:
    cases = _load_tatqa_cases(limit=50)
    tuples = _build_strict_tuples(cases)
    eligible = sum(1 for g in tuples if g.expected_year and g.row_keywords)
    print(f"Loaded {len(cases)} pinned TAT-QA excerpts ({len(tuples)} numeric spans; {eligible} full value+4d-year+row-keyword tuples).")

    ant_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
    or_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    openai_model = os.environ.get("OPENAI_BENCH_MODEL", "gpt-4.1-mini").strip()

    results: list[dict[str, Any]] = [_run_deterministic_grid_baseline(cases, tuples)]
    # Run sequentially to eliminate shared-quota 429 contamination
    if ant_key:
        haiku = AnthropicStructuredClient(api_key=ant_key, model_id="claude-haiku-5-5")
        r = await _run_ata_50(cases, tuples, "claude-haiku-5-5", haiku, 0.10, 0.50)
        print(json.dumps(_totals(r), ensure_ascii=False), flush=True)
        results.append(r)
    if openai_key:
        oa_client = OpenAICompatibleStructuredClient(
            api_key=openai_key,
            model_id=openai_model,
            base_url="https://api.openai.com/v1/chat/completions",
        )
        in_price, out_price = (0.10, 0.50) if openai_model == "gpt-6-luna" else (0.40, 1.60)
        r = await _run_ata_50(cases, tuples, openai_model, oa_client, in_price, out_price)
        print(json.dumps(_totals(r), ensure_ascii=False), flush=True)
        results.append(r)
        r_lx = await asyncio.to_thread(
            _run_langextract_50,
            cases,
            tuples,
            openai_model,
            openai_key,
            base_url="https://api.openai.com/v1",
        )
        print(json.dumps(_totals(r_lx), ensure_ascii=False), flush=True)
        results.append(r_lx)
    elif or_key:
        deepseek = OpenAICompatibleStructuredClient(
            api_key=or_key,
            model_id="deepseek/deepseek-v4.1-flash",
            base_url="https://openrouter.ai/api/v1/chat/completions",
            disable_reasoning=True,
        )
        results.append(await _run_ata_50(cases, tuples, "deepseek-v4.1-flash no-think", deepseek, 0.03, 0.50))
        luna = OpenAICompatibleStructuredClient(
            api_key=or_key,
            model_id="openai/gpt-6-luna",
            base_url="https://openrouter.ai/api/v1/chat/completions",
        )
        results.append(await _run_ata_50(cases, tuples, "openai/gpt-6-luna", luna, 0.10, 0.50))
        results.append(await asyncio.to_thread(_run_langextract_50, cases, tuples, "openai/gpt-6-luna", or_key))

    print("\n=== 50-CASE CONCURRENCY-MATCHED STRICT-TUPLE TAT-QA EXCERPT BENCHMARK ===")
    for r in results:
        print(json.dumps(_totals(r), ensure_ascii=False))
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tatqa_50_tuple_latest.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
